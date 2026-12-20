"""Stage 5: confidence scoring, rejection, and split conformal uncertainty calibration.

Combines match count, RANSAC inlier ratio, and top-2 candidate margin into a
bounded confidence score, rejects unreliable poses ("no reliable position found"),
and calibrates a 90% error radius (plus outage drift expansion) strictly on
validation-region data via finite-sample split conformal prediction.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import yaml

if TYPE_CHECKING:
    from uav_geoloc.pose import PoseEstimate

REJECTION_MESSAGE = "no reliable position found"
ALLOWED_CALIBRATION_SPLITS: frozenset[str] = frozenset({"val"})
VALID_RADIUS_MODES: tuple[str, ...] = ("constant", "score_normalized")
RadiusMode = Literal["constant", "score_normalized"]


def _require_validation_split(split: str) -> None:
    if split not in ALLOWED_CALIBRATION_SPLITS:
        raise ValueError(
            f"Calibration must use validation split ('val') only to prevent leakage; "
            f"got split={split!r}"
        )


def _check_finite_non_negative(name: str, value: float) -> None:
    if not (math.isfinite(value) and value >= 0.0):
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")


def _check_finite_positive(name: str, value: float) -> None:
    if not (math.isfinite(value) and value > 0.0):
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")


@dataclass(frozen=True)
class ConfidenceSignals:
    """Geometric signals produced by Stage 3/4 matching for one pose estimate."""

    match_count: int
    inlier_ratio: float
    top2_margin: float

    def __post_init__(self) -> None:
        if self.match_count < 0:
            raise ValueError(f"match_count must be >= 0, got {self.match_count!r}")
        if not (math.isfinite(self.inlier_ratio) and 0.0 <= self.inlier_ratio <= 1.0):
            raise ValueError(f"inlier_ratio must be within [0, 1], got {self.inlier_ratio!r}")
        _check_finite_non_negative("top2_margin", self.top2_margin)

    @classmethod
    def from_pose_estimate(cls, estimate: PoseEstimate) -> ConfidenceSignals:
        """Extract Stage 5 confidence signals from a Stage 4 ``PoseEstimate``."""
        return cls(
            match_count=estimate.match_count,
            inlier_ratio=estimate.inlier_ratio,
            top2_margin=float(estimate.top2_margin),
        )


@dataclass(frozen=True)
class ConfidenceScorerConfig:
    """Weights and saturation scales for mapping match signals to ``[0, 1]``."""

    weight_match_count: float = 0.35
    weight_inlier_ratio: float = 0.40
    weight_top2_margin: float = 0.25
    match_count_scale: float = 100.0
    top2_margin_scale: float = 20.0

    def __post_init__(self) -> None:
        _check_finite_non_negative("weight_match_count", self.weight_match_count)
        _check_finite_non_negative("weight_inlier_ratio", self.weight_inlier_ratio)
        _check_finite_non_negative("weight_top2_margin", self.weight_top2_margin)
        total_weight = self.weight_match_count + self.weight_inlier_ratio + self.weight_top2_margin
        if total_weight <= 0.0:
            raise ValueError("Sum of confidence scorer weights must be positive")
        _check_finite_positive("match_count_scale", self.match_count_scale)
        _check_finite_positive("top2_margin_scale", self.top2_margin_scale)

    def to_dict(self) -> dict[str, float]:
        """Serialize scorer parameters to a plain dictionary."""
        return {
            "weight_match_count": self.weight_match_count,
            "weight_inlier_ratio": self.weight_inlier_ratio,
            "weight_top2_margin": self.weight_top2_margin,
            "match_count_scale": self.match_count_scale,
            "top2_margin_scale": self.top2_margin_scale,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ConfidenceScorerConfig:
        """Deserialize scorer parameters from a plain dictionary."""
        return cls(
            weight_match_count=float(data.get("weight_match_count", 0.35)),
            weight_inlier_ratio=float(data.get("weight_inlier_ratio", 0.40)),
            weight_top2_margin=float(data.get("weight_top2_margin", 0.25)),
            match_count_scale=float(data.get("match_count_scale", 100.0)),
            top2_margin_scale=float(data.get("top2_margin_scale", 20.0)),
        )


def compute_confidence_score(
    signals: ConfidenceSignals,
    config: ConfidenceScorerConfig | None = None,
) -> float:
    """Compute a bounded confidence score in ``[0.0, 1.0]`` from Stage 4 signals.

    Match count and top-2 margin are mapped smoothly onto ``[0, 1)`` via
    ``x / (x + scale)`` so the score is strictly monotonic in each signal and
    invariant to arbitrarily large correspondence counts. Zero matches always
    yields ``0.0``.
    """
    if signals.match_count == 0:
        return 0.0

    cfg = config if config is not None else ConfidenceScorerConfig()
    match_term = signals.match_count / (signals.match_count + cfg.match_count_scale)
    inlier_term = signals.inlier_ratio
    margin_term = signals.top2_margin / (signals.top2_margin + cfg.top2_margin_scale)

    total_weight = cfg.weight_match_count + cfg.weight_inlier_ratio + cfg.weight_top2_margin
    score = (
        cfg.weight_match_count * match_term
        + cfg.weight_inlier_ratio * inlier_term
        + cfg.weight_top2_margin * margin_term
    ) / total_weight
    return float(min(1.0, max(0.0, score)))


def split_conformal_quantile(
    scores: Sequence[float] | np.ndarray,
    alpha: float = 0.10,
    *,
    allow_infinite: bool = False,
) -> float:
    """Exact finite-sample split conformal quantile at miscoverage level ``alpha``.

    Returns the ``k``-th smallest calibration score (1-indexed), where
    ``k = ceil((n + 1) * (1 - alpha))``. This guarantees marginal coverage of at
    least ``1 - alpha`` on exchangeable test points.
    """
    if not (math.isfinite(alpha) and 0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be within (0, 1), got {alpha!r}")

    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("scores must be a non-empty 1D sequence of finite values")
    if not np.all(np.isfinite(arr)):
        raise ValueError("scores must contain only finite values")

    n = int(arr.size)
    # Subtract a tiny tolerance before ceil to avoid IEEE-754 overshoot on exact integers.
    rank = math.ceil((n + 1) * (1.0 - alpha) - 1e-12)
    if rank > n:
        if allow_infinite:
            return math.inf
        min_samples = math.ceil((1.0 - alpha) / alpha - 1e-12)
        raise ValueError(
            f"Need at least {min_samples} calibration samples for finite conformal quantile "
            f"at alpha={alpha} (got n={n})"
        )

    sorted_scores = np.sort(arr)
    return float(sorted_scores[max(0, rank - 1)])


@dataclass(frozen=True)
class CalibrationSample:
    """Single validation sample pairing a confidence score with true UTM position error."""

    confidence_score: float
    position_error_m: float
    flight_id: str = ""

    def __post_init__(self) -> None:
        if not (math.isfinite(self.confidence_score) and 0.0 <= self.confidence_score <= 1.0):
            raise ValueError(
                f"confidence_score must be within [0, 1], got {self.confidence_score!r}"
            )
        _check_finite_non_negative("position_error_m", self.position_error_m)


@dataclass(frozen=True)
class OutageSample:
    """Flight-level communication outage sample for calibrating drift coefficient ``k_speed``."""

    flight_id: str
    last_error_radius_m: float
    elapsed_s: float
    true_error_m: float

    def __post_init__(self) -> None:
        if not self.flight_id.strip():
            raise ValueError("flight_id must be a non-empty string")
        _check_finite_non_negative("last_error_radius_m", self.last_error_radius_m)
        _check_finite_positive("elapsed_s", self.elapsed_s)
        _check_finite_non_negative("true_error_m", self.true_error_m)

    @property
    def nonconformity_speed_mps(self) -> float:
        """Minimum non-negative drift speed needed to cover ``true_error_m``."""
        return max((self.true_error_m - self.last_error_radius_m) / self.elapsed_s, 0.0)


def _confidence_scale(confidence_score: float, mode: RadiusMode, scale_floor: float) -> float:
    if mode == "constant":
        return 1.0
    if mode == "score_normalized":
        return max(confidence_score, scale_floor)
    raise ValueError(f"radius_mode must be one of {VALID_RADIUS_MODES}, got {mode!r}")


def calibrate_error_radius(
    samples: Sequence[CalibrationSample],
    *,
    confidence_threshold: float = 0.5,
    alpha: float = 0.10,
    radius_mode: RadiusMode = "score_normalized",
    scale_floor: float = 0.1,
    split: str = "val",
    scorer: ConfidenceScorerConfig | None = None,
) -> ConfidenceCalibrationArtifact:
    """Fit a split conformal 90% error-radius calibrator on accepted validation samples."""
    _require_validation_split(split)
    if not (math.isfinite(confidence_threshold) and 0.0 <= confidence_threshold <= 1.0):
        raise ValueError(
            f"confidence_threshold must be within [0, 1], got {confidence_threshold!r}"
        )
    if radius_mode not in VALID_RADIUS_MODES:
        raise ValueError(f"radius_mode must be one of {VALID_RADIUS_MODES}, got {radius_mode!r}")
    _check_finite_positive("scale_floor", scale_floor)

    accepted = [s for s in samples if s.confidence_score >= confidence_threshold]
    if not accepted:
        raise ValueError(
            f"No validation samples met confidence_threshold={confidence_threshold}; "
            "cannot calibrate error radius"
        )

    nonconformity = [
        s.position_error_m * _confidence_scale(s.confidence_score, radius_mode, scale_floor)
        for s in accepted
    ]
    q_hat = split_conformal_quantile(nonconformity, alpha=alpha)
    return ConfidenceCalibrationArtifact(
        calibration_split=split,
        alpha=alpha,
        confidence_threshold=confidence_threshold,
        conformal_quantile=q_hat,
        radius_mode=radius_mode,
        scale_floor=scale_floor,
        num_calibration_samples=len(accepted),
        scorer=scorer if scorer is not None else ConfidenceScorerConfig(),
    )


def calibrate_outage_speed_coeff(
    outage_samples: Sequence[OutageSample],
    *,
    alpha: float = 0.10,
    split: str = "val",
    require_unique_flights: bool = True,
) -> float:
    """Calibrate ``k_speed`` (m/s) via split conformal prediction on validation outage flights."""
    _require_validation_split(split)
    if not outage_samples:
        raise ValueError("outage_samples must be non-empty")

    if require_unique_flights:
        seen: set[str] = set()
        for sample in outage_samples:
            if sample.flight_id in seen:
                raise ValueError(
                    f"Duplicate flight_id {sample.flight_id!r} in outage calibration samples; "
                    "outage calibration requires one sample per separate validation flight"
                )
            seen.add(sample.flight_id)

    speeds = [sample.nonconformity_speed_mps for sample in outage_samples]
    return split_conformal_quantile(speeds, alpha=alpha)


def compute_outage_radius(
    last_error_radius_m: float,
    elapsed_s: float,
    k_speed_mps: float,
) -> float:
    """Expand uncertainty radius during a comms outage: ``r_last + k_speed * dt``."""
    _check_finite_non_negative("last_error_radius_m", last_error_radius_m)
    _check_finite_non_negative("elapsed_s", elapsed_s)
    _check_finite_non_negative("k_speed_mps", k_speed_mps)
    return float(last_error_radius_m + k_speed_mps * elapsed_s)


def predict_error_radius(confidence_score: float, artifact: ConfidenceCalibrationArtifact) -> float:
    """Convert an accepted frame's confidence score into a calibrated error radius (metres)."""
    if not (math.isfinite(confidence_score) and 0.0 <= confidence_score <= 1.0):
        raise ValueError(f"confidence_score must be within [0, 1], got {confidence_score!r}")
    scale = _confidence_scale(confidence_score, artifact.radius_mode, artifact.scale_floor)
    return float(artifact.conformal_quantile / scale)


@dataclass(frozen=True)
class ConfidenceAssessment:
    """Stage 5 output combining acceptance decision, confidence score, and error radius."""

    accepted: bool
    confidence_score: float
    error_radius_m: float | None
    message: str
    signals: ConfidenceSignals


@dataclass(frozen=True)
class ConfidenceCalibrationArtifact:
    """Serializable Stage 5 calibration parameters fitted strictly on validation data."""

    conformal_quantile: float
    confidence_threshold: float = 0.5
    alpha: float = 0.10
    radius_mode: RadiusMode = "score_normalized"
    scale_floor: float = 0.1
    k_speed_mps: float | None = None
    calibration_split: str = "val"
    num_calibration_samples: int = 0
    num_outage_flights: int = 0
    version: str = "1.0"
    scorer: ConfidenceScorerConfig = field(default_factory=ConfidenceScorerConfig)

    def __post_init__(self) -> None:
        _require_validation_split(self.calibration_split)
        _check_finite_non_negative("conformal_quantile", self.conformal_quantile)
        if not (
            math.isfinite(self.confidence_threshold) and 0.0 <= self.confidence_threshold <= 1.0
        ):
            raise ValueError(
                f"confidence_threshold must be within [0, 1], got {self.confidence_threshold!r}"
            )
        if not (math.isfinite(self.alpha) and 0.0 < self.alpha < 1.0):
            raise ValueError(f"alpha must be within (0, 1), got {self.alpha!r}")
        if self.radius_mode not in VALID_RADIUS_MODES:
            raise ValueError(
                f"radius_mode must be one of {VALID_RADIUS_MODES}, got {self.radius_mode!r}"
            )
        _check_finite_positive("scale_floor", self.scale_floor)
        if self.k_speed_mps is not None:
            _check_finite_non_negative("k_speed_mps", self.k_speed_mps)
        if self.num_calibration_samples < 0:
            raise ValueError("num_calibration_samples must be >= 0")
        if self.num_outage_flights < 0:
            raise ValueError("num_outage_flights must be >= 0")

    def with_outage_calibration(
        self,
        outage_samples: Sequence[OutageSample],
        *,
        alpha: float | None = None,
        split: str = "val",
        require_unique_flights: bool = True,
    ) -> ConfidenceCalibrationArtifact:
        """Return a new artifact with ``k_speed_mps`` calibrated on validation outage flights."""
        target_alpha = self.alpha if alpha is None else alpha
        k_speed = calibrate_outage_speed_coeff(
            outage_samples,
            alpha=target_alpha,
            split=split,
            require_unique_flights=require_unique_flights,
        )
        return ConfidenceCalibrationArtifact(
            conformal_quantile=self.conformal_quantile,
            confidence_threshold=self.confidence_threshold,
            alpha=self.alpha,
            radius_mode=self.radius_mode,
            scale_floor=self.scale_floor,
            k_speed_mps=k_speed,
            calibration_split=self.calibration_split,
            num_calibration_samples=self.num_calibration_samples,
            num_outage_flights=len(outage_samples),
            version=self.version,
            scorer=self.scorer,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize calibration parameters to a JSON/YAML-compatible dictionary."""
        return {
            "version": self.version,
            "calibration_split": self.calibration_split,
            "alpha": self.alpha,
            "confidence_threshold": self.confidence_threshold,
            "conformal_quantile": self.conformal_quantile,
            "radius_mode": self.radius_mode,
            "scale_floor": self.scale_floor,
            "k_speed_mps": self.k_speed_mps,
            "num_calibration_samples": self.num_calibration_samples,
            "num_outage_flights": self.num_outage_flights,
            "scorer": self.scorer.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ConfidenceCalibrationArtifact:
        """Deserialize and validate calibration parameters from a dictionary."""
        if not isinstance(data, dict):
            raise ValueError("Calibration artifact data must be a mapping")
        radius_mode = str(data.get("radius_mode", "score_normalized"))
        if radius_mode not in VALID_RADIUS_MODES:
            raise ValueError(
                f"radius_mode must be one of {VALID_RADIUS_MODES}, got {radius_mode!r}"
            )
        mode_typed: RadiusMode = "constant" if radius_mode == "constant" else "score_normalized"
        scorer_raw = data.get("scorer", {})
        if not isinstance(scorer_raw, dict):
            raise ValueError("'scorer' section must be a mapping")
        k_raw = data.get("k_speed_mps")
        return cls(
            version=str(data.get("version", "1.0")),
            calibration_split=str(data.get("calibration_split", "val")),
            alpha=float(data.get("alpha", 0.10)),
            confidence_threshold=float(data.get("confidence_threshold", 0.5)),
            conformal_quantile=float(data["conformal_quantile"]),
            radius_mode=mode_typed,
            scale_floor=float(data.get("scale_floor", 0.1)),
            k_speed_mps=float(k_raw) if k_raw is not None else None,
            num_calibration_samples=int(data.get("num_calibration_samples", 0)),
            num_outage_flights=int(data.get("num_outage_flights", 0)),
            scorer=ConfidenceScorerConfig.from_dict(scorer_raw),
        )

    def save(self, path: Path) -> None:
        """Save calibration parameters to JSON (``.json``) or YAML (``.yaml``/``.yml``)."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_dict()
        suffix = out_path.suffix.lower()
        if suffix == ".json":
            out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        elif suffix in {".yaml", ".yml"}:
            out_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
        else:
            raise ValueError(f"Unsupported artifact extension {suffix!r}; use .json, .yaml or .yml")

    @classmethod
    def load(cls, path: Path) -> ConfidenceCalibrationArtifact:
        """Load and validate a saved JSON or YAML calibration artifact."""
        in_path = Path(path)
        if not in_path.is_file():
            raise FileNotFoundError(f"Calibration artifact not found: {in_path}")
        text = in_path.read_text(encoding="utf-8")
        suffix = in_path.suffix.lower()
        if suffix == ".json":
            data = json.loads(text)
        elif suffix in {".yaml", ".yml"}:
            data = yaml.safe_load(text)
        else:
            raise ValueError(f"Unsupported artifact extension {suffix!r}; use .json, .yaml or .yml")
        return cls.from_dict(data)


class ConfidenceEstimator:
    """Applies calibrated confidence scoring, rejection, and uncertainty radius estimation."""

    def __init__(self, artifact: ConfidenceCalibrationArtifact) -> None:
        self._artifact = artifact

    @property
    def artifact(self) -> ConfidenceCalibrationArtifact:
        return self._artifact

    def assess(self, signals: ConfidenceSignals) -> ConfidenceAssessment:
        """Score a pose estimate, rejecting it if below ``confidence_threshold``."""
        score = compute_confidence_score(signals, self._artifact.scorer)
        if score < self._artifact.confidence_threshold:
            return ConfidenceAssessment(
                accepted=False,
                confidence_score=score,
                error_radius_m=None,
                message=REJECTION_MESSAGE,
                signals=signals,
            )
        radius = predict_error_radius(score, self._artifact)
        return ConfidenceAssessment(
            accepted=True,
            confidence_score=score,
            error_radius_m=radius,
            message="ok",
            signals=signals,
        )

    def assess_pose(self, estimate: PoseEstimate) -> ConfidenceAssessment:
        """Score and accept/reject a Stage 4 ``PoseEstimate``."""
        return self.assess(ConfidenceSignals.from_pose_estimate(estimate))

    def outage_radius(self, last_error_radius_m: float, elapsed_s: float) -> float:
        """Compute outage uncertainty radius using the calibrated ``k_speed_mps``."""
        if self._artifact.k_speed_mps is None:
            raise ValueError(
                "Outage speed coefficient (k_speed_mps) is not calibrated in this artifact"
            )
        return compute_outage_radius(last_error_radius_m, elapsed_s, self._artifact.k_speed_mps)


__all__ = [
    "ALLOWED_CALIBRATION_SPLITS",
    "REJECTION_MESSAGE",
    "VALID_RADIUS_MODES",
    "CalibrationSample",
    "ConfidenceAssessment",
    "ConfidenceCalibrationArtifact",
    "ConfidenceEstimator",
    "ConfidenceScorerConfig",
    "ConfidenceSignals",
    "OutageSample",
    "RadiusMode",
    "calibrate_error_radius",
    "calibrate_outage_speed_coeff",
    "compute_confidence_score",
    "compute_outage_radius",
    "predict_error_radius",
    "split_conformal_quantile",
]
