"""Tab 3: run our pipeline and another method on identical frames, here or on a Colab worker."""

from __future__ import annotations

import json
import math
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from uav_geoloc.baselines.base import (
    BaselineAdapter,
    BaselineMap,
    BaselinePrediction,
    BaselineQuery,
    BaselineSpec,
)
from uav_geoloc.baselines.catalog import default_registry
from uav_geoloc.baselines.ours import (
    DENSE_MATCHERS,
    LOCAL_MATCHERS,
    MATCHER_PACKAGES,
    OURS_SPEC,
    OursCascadedBaseline,
    missing_matcher_packages,
    runnable_matchers,
)
from uav_geoloc.baselines.registry import BaselineRegistry
from uav_geoloc.baselines.runner import evaluate_baseline, runtime_environment, seed_torch
from uav_geoloc.baselines.worker import (
    MAX_BODY_BYTES,
    install_hint,
    map_checksum,
    pack_map,
    pack_query,
)
from uav_geoloc.comms_sim import apply_awgn, simulate_packet_drops
from uav_geoloc.confidence import ConfidenceCalibrationArtifact, ConfidenceEstimator
from uav_geoloc.config import ConditionConfig
from uav_geoloc.data import FlightFrame
from uav_geoloc.datasets.base import DatasetScene, QueryFrame
from uav_geoloc.datasets.swissimage import render_georeferenced_frame
from uav_geoloc.evaluation import (
    DEFAULT_THRESHOLDS_M,
    FrameEvaluationRecord,
    evaluate_records,
    holm_bonferroni,
    mcnemar_test,
    tost_paired_proportions,
    wilcoxon_signed_rank_test,
)
from uav_geoloc.gcs_ui.backends import BackendError, clean_base_url, request_json
from uav_geoloc.gcs_ui.engine import (
    GCSSceneEngine,
    QuerySample,
    _OfflineStubDenseMatcher,
    _OfflineStubLocalMatcher,
    shared_matcher,
)
from uav_geoloc.gcs_ui.jobs import (
    _DEFAULT_SWEEP_CONDITIONS,
    SweepJobManager,
    _json_safe,
    _parse_condition,
    _serialize_metrics,
    _slugify,
    _sweep_samples,
    export_experiment_config,
)
from uav_geoloc.gcs_ui.schema import encode_jpeg_data_url
from uav_geoloc.gcs_ui.steps import report_step
from uav_geoloc.matching import LocalMatcher
from uav_geoloc.perturbations import (
    apply_gaussian_blur,
    apply_motion_blur,
    apply_tilt_perturbation,
    motion_blur_length_px,
)
from uav_geoloc.pipeline import LocalizationPipeline, PipelineConfig
from uav_geoloc.pose import DenseMatcher
from uav_geoloc.retrieval import expand_radius

COMPARISON_SCHEMA = "head2head_comparison/1"
SUCCESS_THRESHOLD_M = 25.0  # for the paired tests on success
REJECTED = "no reliable position found"
_STUB_IDS = frozenset({"stub_baseline"})
_EXTRA_FLAGS = {
    "cv2": "--with-baselines",
    "lightglue": "--with-lightglue",
    "kornia": "--with-loftr",
    "romatch": "--with-roma",
}


def _conflict(message: str) -> BackendError:
    return BackendError(message, status_code=409)


# ---------- the shared query ----------


@dataclass(frozen=True, eq=False)
class SharedQuery:
    """One frame, degraded once, that every method receives unchanged."""

    sample: QuerySample
    image: np.ndarray
    telemetry_heading_deg: float
    telemetry_altitude_m: float
    prior_xy: tuple[float, float] | None
    search_radius_m: float | None
    seed: int
    packet_dropped: bool
    requested_xy: tuple[float, float] | None = None  # the clicked point; None for random frames
    moved_m: float | None = None  # distance from the clicked point to the frame that was used
    map_coverage: float | None = None  # share of a rendered frame that lies on the map


def native_frame_size(engine: GCSSceneEngine) -> int:
    """Return a frame size close to the map resolution, for methods that match local details."""
    return round(min(800.0, max(224.0, engine.footprint_m / abs(engine.transform[0]))))


def make_shared_query(engine: GCSSceneEngine, params: Mapping[str, Any]) -> SharedQuery:
    """Pick and degrade a frame with the parameters of ``/api/localize``.

    Random numbers are drawn in the same order as in ``GCSSceneEngine.localize_at``, so equal
    seeds and settings give the frame that Tab 1 shows.
    """

    def number(name: str, default: float = 0.0) -> float:
        raw = params.get(name)
        value = default if raw is None or raw == "" else float(raw)
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite, got {value!r}")
        return value

    def optional(name: str) -> float | None:
        return None if params.get(name) in (None, "") else number(name)

    seed = int(number("seed"))
    rng = np.random.default_rng(seed)
    col, row = optional("map_col"), optional("map_row")
    clicked = (col, row)
    size = int(number("frame_size", native_frame_size(engine)))
    if not 64 <= size <= 2048:
        raise ValueError(f"frame_size must be within [64, 2048], got {size}")

    frame: FlightFrame | None = None
    heading = 0.0
    if engine.frames:
        frame = engine._pick_frame(col, row, rng)
    else:
        if col is None or row is None:
            min_col, max_col, min_row, max_row = engine._safe_bounds_px()
            col, row = float(rng.uniform(min_col, max_col)), float(rng.uniform(min_row, max_row))
        else:
            col, row = engine._clamp_to_map(col, row)
        given = optional("heading_deg")
        heading = float(rng.uniform(0.0, 360.0)) if given is None else given % 360.0
    drop_prob = number("packet_loss_prob")
    if not 0.0 <= drop_prob <= 1.0:
        raise ValueError(f"packet_loss_prob must be within [0, 1], got {drop_prob!r}")
    dropped = bool(simulate_packet_drops(1, drop_prob, rng=rng)[0])

    if frame is not None:
        sample = engine.load_frame(frame)
    else:
        a, _b, c, _d, e, f = engine.transform
        assert col is not None
        assert row is not None
        east, north = a * col + c, e * row + f
        image = render_georeferenced_frame(
            engine.query_image,
            engine.transform,
            east,
            north,
            heading,
            engine.footprint_m,
            size=size,
            fill=engine.outside_rgb,
        )
        sample = QuerySample(image, east, north, heading, engine.altitude_m, engine.footprint_m)

    # Pixel-based blur is given for a 224 px frame, so it covers the same ground at every size.
    pixel_scale = 1.0 if frame is not None else size / 224.0
    degraded = apply_tilt_perturbation(
        sample.image,
        pitch_deg=number("pitch_deg"),
        roll_deg=number("roll_deg"),
        fov_deg=engine.fov_deg,
    )
    blur_px = number("motion_blur_px") * pixel_scale
    if blur_px == 0.0 and number("speed_mps") > 0.0:
        metres_per_px = sample.footprint_m / sample.image.shape[1]
        blur_px = motion_blur_length_px(number("speed_mps"), number("exposure_s"), metres_per_px)
    if blur_px > 0.0:
        degraded = apply_motion_blur(degraded, blur_px, angle_deg=number("motion_blur_angle_deg"))
    sigma = number("defocus_blur_sigma") * pixel_scale
    if sigma > 0.0:
        degraded = apply_gaussian_blur(degraded, sigma)
    pixels = degraded.astype(np.float64) * number("brightness_gain", 1.0)
    if number("noise_sigma") > 0.0:
        pixels = pixels + rng.normal(0.0, number("noise_sigma"), size=pixels.shape)
    image_u8 = np.clip(np.rint(pixels), 0, 255).astype(np.uint8)
    snr_db = optional("snr_db")
    if snr_db is not None:
        image_u8 = apply_awgn(image_u8, snr_db, rng=rng)

    heading_error = abs(number("heading_error_deg"))
    sign = float(rng.choice([-1.0, 1.0])) if heading_error != 0.0 else 1.0
    prior_xy: tuple[float, float] | None = None
    radius_m: float | None = None
    base_radius = optional("search_radius_m")
    if base_radius is not None and base_radius > 0.0:
        radius_m = expand_radius(
            base_radius,
            int(number("frames_since_fix")),
            number("transmission_interval_s"),
            number("max_speed_mps"),
        )
        angle = float(rng.uniform(0.0, 2.0 * math.pi))
        offset = (base_radius / 2.0) * math.sqrt(float(rng.random()))
        prior_xy = (sample.x + offset * math.cos(angle), sample.y + offset * math.sin(angle))
    requested_xy, moved_m = engine._click_offset(*clicked, sample.x, sample.y)
    return SharedQuery(
        sample=sample,
        image=image_u8,
        telemetry_heading_deg=(sample.heading_deg + sign * heading_error) % 360.0,
        telemetry_altitude_m=max(1.0, sample.altitude_m + number("altitude_error_m")),
        prior_xy=prior_xy,
        search_radius_m=radius_m,
        seed=seed,
        packet_dropped=dropped,
        requested_xy=requested_xy,
        moved_m=moved_m,
        map_coverage=(
            None if frame else engine._map_coverage(sample.x, sample.y, sample.heading_deg)
        ),
    )


# ---------- Colab worker ----------


class ColabWorkerClient:
    """Talks to ``scripts/colab_baseline_server.py``."""

    def __init__(self, url: str, token: str | None, timeout_s: float = 110.0) -> None:
        self.url = clean_base_url(url)
        self._token = token
        self._timeout_s = timeout_s
        self._map: tuple[BaselineMap, str] | None = None
        self.health = self.check()

    def _call(self, method: str, path: str, body: bytes | None, timeout_s: float) -> dict[str, Any]:
        headers = {"Accept": "application/json", "Content-Type": "application/octet-stream"}
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        return request_json(
            self.url, method, path, body, headers=headers, timeout_s=timeout_s, name="Colab worker"
        )

    def check(self) -> dict[str, Any]:
        """Fetch the worker's readiness."""
        health = self._call("GET", "/worker/health", None, 20.0)
        if health.get("service") != "uav-geoloc-baseline-worker":
            raise BackendError("This URL is not a baseline worker", status_code=502)
        self.health = health
        return health

    def ready_ids(self) -> set[str]:
        """Return the baselines the worker can run."""
        return {str(b["id"]) for b in self.health["baselines"] if b["ready"]}

    def hint(self, baseline_id: str) -> str | None:
        """Return the worker's explanation of what a baseline still needs."""
        hints = {b["id"]: str(b["hint"]) for b in self.health["baselines"]}
        return hints.get(baseline_id)

    def _upload(self, reference: BaselineMap, map_id: str) -> None:
        body = pack_map(reference)
        if len(body) > MAX_BODY_BYTES:
            raise BackendError(
                f"The map is {len(body) / 1e6:.0f} MB, too large to upload to the worker. Load "
                "the scene on Colab instead and attach the whole GUI to it.",
                status_code=413,
            )
        self._call("POST", f"/worker/maps/{map_id}", body, self._timeout_s)

    def localize(
        self, baseline_id: str, options: Mapping[str, Any], query: BaselineQuery
    ) -> BaselinePrediction:
        """Localize one frame, uploading the map if the worker does not have it (any more)."""
        if self._map is None or self._map[0] is not query.map:
            self._map = (query.map, map_checksum(query.map))
        map_id = self._map[1]
        body = pack_query(baseline_id, options, query, map_id)
        try:
            raw = self._call("POST", "/worker/localize", body, self._timeout_s)
        except BackendError as exc:
            if exc.status_code != 412:
                raise
            self._upload(query.map, map_id)
            raw = self._call("POST", "/worker/localize", body, self._timeout_s)
        return BaselinePrediction(**raw)


@dataclass(frozen=True)
class RemoteBaseline:
    """A baseline on the Colab worker behind the usual adapter interface."""

    spec: BaselineSpec
    options: Mapping[str, Any]
    client: ColabWorkerClient

    def localize(self, query: BaselineQuery) -> BaselinePrediction:
        return self.client.localize(self.spec.id, self.options, query)


# ---------- routing ----------


@dataclass(frozen=True, eq=False)
class RoutedBaseline:
    """An adapter with a note on where it runs and whether it only stands in for real models."""

    adapter: BaselineAdapter
    executed_on: str  # "local" or "colab"
    environment: dict[str, Any]
    uses_stub: bool

    @property
    def spec(self) -> BaselineSpec:
        return self.adapter.spec

    def describe(self) -> dict[str, Any]:
        """Return the metadata shown next to results."""
        return {
            "id": self.spec.id,
            "name": self.spec.name,
            "citation": self.spec.citation,
            "family": self.spec.family,
            "executed_on": self.executed_on,
            "environment": self.environment,
            "uses_stub": self.uses_stub,
        }


class HybridBaselineRouter:
    """Runs a baseline here if possible, and heavy ones on the attached Colab worker."""

    def __init__(self, registry: BaselineRegistry | None = None) -> None:
        self.registry = registry if registry is not None else default_registry()
        self.worker: ColabWorkerClient | None = None
        self._engine: GCSSceneEngine | None = None
        self._map: BaselineMap | None = None
        self._adapters: dict[tuple[str, str], BaselineAdapter] = {}

    def attach(self, url: str, token: str | None) -> None:
        """Connect to a worker; it must answer with the given token."""
        self.worker = ColabWorkerClient(url, token)

    def detach(self) -> None:
        self.worker = None

    def worker_info(self) -> dict[str, Any]:
        """Describe the connection, never including the token."""
        if self.worker is None:
            return {"connected": False, "url": None, "environment": None}
        return {
            "connected": True,
            "url": self.worker.url,
            "environment": self.worker.health["environment"],
        }

    def reference(self, engine: GCSSceneEngine) -> BaselineMap:
        """Return the scene's map. Adapters cache their features per returned instance."""
        if self._map is None or self._engine is not engine:
            self._engine = engine
            self._map = BaselineMap(
                engine.map_image, engine.transform, tuple(engine.tiles), engine.epsg
            )
            self._adapters.clear()
        return self._map

    def _runs_locally(self, spec: BaselineSpec, engine: GCSSceneEngine) -> bool:
        if spec.id == OURS_SPEC.id:
            return _is_stub_scene(engine) or bool(runnable_matchers())
        if spec.id == "anyloc_vlad" and "vlad" not in engine.tile_descriptors:
            return False
        return self.registry.readiness(spec.id) == "local_ready"

    def status(self, baseline_id: str, engine: GCSSceneEngine) -> dict[str, str]:
        """Return where a baseline would run (``local_ready``, ``colab_connected``) or why not."""
        spec = self.registry.get(baseline_id)
        on_worker = self.worker is not None and baseline_id in self.worker.ready_ids()
        local = self._runs_locally(spec, engine)
        prefers_worker = spec.execution_tier == "colab_heavy" or not local
        if on_worker and prefers_worker:
            return {"status": "colab_connected", "hint": "Runs on the Colab worker"}
        if local:
            return {"status": "local_ready", "hint": "Runs on this machine"}
        hint = install_hint(self.registry, spec)
        if self.worker is not None and (remote := self.worker.hint(baseline_id)):
            hint = f"On the worker: {remote}"
        elif spec.id == "anyloc_vlad":
            hint = (
                "Needs VLAD features, which are only computed for scenes of the dev split. "
                "Load a dev scene with Stub extractor off."
            )
            return {"status": "needs_vlad", "hint": hint}
        heavy = spec.execution_tier == "colab_heavy" or spec.id == OURS_SPEC.id
        return {"status": "colab_only" if heavy else "missing_deps", "hint": hint}

    def route(
        self, baseline_id: str, engine: GCSSceneEngine, options: Mapping[str, Any] | None = None
    ) -> RoutedBaseline:
        """Return a runnable baseline, or raise a 409 ``BackendError`` that says what to do."""
        opts = dict(options or {})
        try:
            spec = self.registry.get(baseline_id)
        except KeyError as exc:
            raise ValueError(str(exc.args[0])) from exc
        self.reference(engine)
        if spec.id == OURS_SPEC.id:
            return self._route_ours(engine, opts)
        state = self.status(baseline_id, engine)
        if state["status"] == "colab_connected":
            return self._remote(spec, opts)
        if state["status"] != "local_ready":
            raise _conflict(f"{spec.name} cannot run now. {state['hint']}.")
        key = (baseline_id, json.dumps(opts, sort_keys=True))
        if key not in self._adapters:
            if spec.id == "anyloc_vlad":
                opts = {"extractor": engine.extractor, **opts}
            self._adapters[key] = self.registry.create(baseline_id, **opts)
        uses_stub = spec.id in _STUB_IDS or (spec.id == "anyloc_vlad" and _is_stub_scene(engine))
        return RoutedBaseline(self._adapters[key], "local", runtime_environment(), uses_stub)

    def _remote(self, spec: BaselineSpec, options: Mapping[str, Any]) -> RoutedBaseline:
        assert self.worker is not None
        return RoutedBaseline(
            RemoteBaseline(spec, options, self.worker),
            "colab",
            dict(self.worker.health["environment"]),
            False,
        )

    def _route_ours(self, engine: GCSSceneEngine, options: dict[str, Any]) -> RoutedBaseline:
        stub_scene = _is_stub_scene(engine)
        default_descriptor = "gem" if "gem" in engine.tile_descriptors else "cls"
        settings = {
            "descriptor": default_descriptor,
            "local_matcher": "stub" if stub_scene else "superpoint_lightglue",
            "dense_matcher": "stub" if stub_scene else "roma",
            "calibration": None,
            **{k: v for k, v in options.items() if v not in (None, "")},
        }
        unknown = set(settings) - {"descriptor", "local_matcher", "dense_matcher", "calibration"}
        if unknown:
            raise ValueError(f"Unknown options for our pipeline: {sorted(unknown)}")
        descriptor = str(settings["descriptor"])
        local, dense = str(settings["local_matcher"]), str(settings["dense_matcher"])
        if descriptor not in engine.tile_descriptors:
            raise ValueError(f"The scene has no {descriptor!r} descriptor")
        if local not in ("stub", *LOCAL_MATCHERS) or dense not in ("stub", *DENSE_MATCHERS):
            raise ValueError(f"Unknown matcher {local!r} or {dense!r}")

        uses_stub = stub_scene or "stub" in (local, dense)
        missing = missing_matcher_packages(local, dense)
        if not missing:
            key = (OURS_SPEC.id, json.dumps(settings, sort_keys=True))
            if key not in self._adapters:
                self._adapters[key] = _ours_for_scene(
                    engine, descriptor, local, dense, settings["calibration"]
                )
            return RoutedBaseline(self._adapters[key], "local", runtime_environment(), uses_stub)
        if uses_stub:
            raise _conflict(f"Not installed here: {', '.join(missing)}")
        if self.worker is None or OURS_SPEC.id not in self.worker.ready_ids():
            raise _conflict(
                f"Our pipeline needs {', '.join(missing)} here, or a Colab worker that has them."
            )
        if settings["calibration"] is not None:
            raise ValueError("A calibration file can only be used when our pipeline runs locally")
        remote_options = {
            "descriptor": descriptor,
            "local_matcher": local,
            "dense_matcher": dense,
            "calibration_path": None,
            "extractor": {"model_name": engine.model_name},
        }
        return self._remote(OURS_SPEC, remote_options)


def _is_stub_scene(engine: GCSSceneEngine) -> bool:
    return engine.model_name.startswith("stub")


def _is_stub_scene_ours(spec: BaselineSpec, engine: GCSSceneEngine) -> bool:
    return spec.id == OURS_SPEC.id and _is_stub_scene(engine)


def _load_calibration(engine: GCSSceneEngine, name: str) -> ConfidenceCalibrationArtifact:
    """Load a calibration file from the artifacts folder, and from nowhere else."""
    if engine.artifacts_dir is None:
        raise ValueError("No artifacts folder is configured")
    root = engine.artifacts_dir.resolve()
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError("The calibration file must be inside the artifacts folder")
    return ConfidenceCalibrationArtifact.load(path)


def _ours_for_scene(
    engine: GCSSceneEngine, descriptor: str, local: str, dense: str, calibration: str | None
) -> OursCascadedBaseline:
    """Build our pipeline on the scene's extractor and tile index, which are already loaded."""
    artifact = _load_calibration(engine, str(calibration)) if calibration is not None else None
    estimator = ConfidenceEstimator(
        artifact
        if artifact is not None
        else ConfidenceCalibrationArtifact(conformal_quantile=0.0, confidence_threshold=0.0)
    )

    def factory(reference: BaselineMap, radius_m: float | None) -> LocalizationPipeline:
        # Loaded at the first frame and not before: this can take minutes.
        local_matcher: LocalMatcher = (
            _OfflineStubLocalMatcher() if local == "stub" else shared_matcher(LOCAL_MATCHERS[local])
        )
        dense_matcher: DenseMatcher = (
            _OfflineStubDenseMatcher() if dense == "stub" else shared_matcher(DENSE_MATCHERS[dense])
        )
        return LocalizationPipeline(
            reference.image,
            reference.transform,
            engine.retriever.indexes[descriptor],
            lambda image: np.asarray(engine.extractor([image])[descriptor][0], dtype=np.float64),
            dense_matcher,
            estimator,
            local_matcher=local_matcher,
            config=PipelineConfig(base_search_radius_m=radius_m),
        )

    return OursCascadedBaseline(factory, calibrated=artifact is not None)


# ---------- results ----------


def _method_result(
    routed: RoutedBaseline, prediction: BaselinePrediction, shared: SharedQuery
) -> dict[str, Any]:
    sample = shared.sample
    record = prediction.to_record(
        frame_id=sample.frame_id or "query",
        flight_id="tab3",
        truth_x=sample.x,
        truth_y=sample.y,
        truth_heading_deg=sample.heading_deg,
        truth_altitude_m=sample.altitude_m,
    )
    xy = [prediction.x, prediction.y] if prediction.accepted else None
    return {
        **routed.describe(),
        "status": "ok" if prediction.accepted else REJECTED,
        "message": prediction.message,
        "predicted_xy": xy,
        "heading_deg": prediction.heading_deg,
        "altitude_m": prediction.altitude_m,
        "horizontal_error_m": record.position_error_m,
        "heading_error_deg": record.heading_error_deg,
        "altitude_error_pct": record.relative_altitude_error_pct,
        "elapsed_ms": prediction.elapsed_s * 1000.0,
        "confidence": prediction.confidence,
        "error_radius_m": prediction.error_radius_m,
        "match_count": prediction.match_count,
        "inlier_count": prediction.inlier_count,
    }


def _delta(a: Mapping[str, Any], b: Mapping[str, Any]) -> dict[str, float | None]:
    """Return B minus A, so positive errors and times are in favour of A."""
    keys = ("horizontal_error_m", "heading_error_deg", "altitude_error_pct", "elapsed_ms")
    delta: dict[str, float | None] = {
        key: float(b[key]) - float(a[key]) if a[key] is not None and b[key] is not None else None
        for key in keys
    }
    both_timed = a["elapsed_ms"] > 0.0 and b["elapsed_ms"] > 0.0
    delta["speedup"] = b["elapsed_ms"] / a["elapsed_ms"] if both_timed else None
    return delta


def compare_records(
    records_a: Sequence[FrameEvaluationRecord],
    records_b: Sequence[FrameEvaluationRecord],
    *,
    alpha: float = 0.05,
    tost_margin: float = 0.05,
) -> dict[str, Any]:
    """Compare two methods frame by frame, per condition.

    A frame without a position counts as a failure in the success tests. The Wilcoxon test uses
    frames that both methods localized. Holm correction covers all tests of all conditions.
    """
    by_key = {(r.condition, r.frame_id): r for r in records_b}
    if len(records_a) != len(records_b) or any(
        (r.condition, r.frame_id) not in by_key for r in records_a
    ):
        raise ValueError("The two runs do not contain the same frames and conditions")
    pairs = [(r, by_key[r.condition, r.frame_id]) for r in records_a]
    if any((a.truth_x, a.truth_y) != (b.truth_x, b.truth_y) for a, b in pairs):
        raise ValueError("The two runs have different ground truth for the same frame")

    rows: list[dict[str, Any]] = []
    labels: list[str] = []
    p_values: list[float] = []
    for condition in dict.fromkeys(r.condition for r in records_a):
        chosen = [(a, b) for a, b in pairs if a.condition == condition]
        hits = [
            [
                r.position_error_m is not None and r.position_error_m <= SUCCESS_THRESHOLD_M
                for r in m
            ]
            for m in zip(*chosen, strict=True)
        ]
        errors = [
            (a.position_error_m, b.position_error_m)
            for a, b in chosen
            if a.position_error_m is not None and b.position_error_m is not None
        ]
        mcnemar = mcnemar_test(hits[0], hits[1], alpha=alpha)
        tost = tost_paired_proportions(hits[0], hits[1], margin=tost_margin, alpha=alpha)
        wilcoxon = (
            wilcoxon_signed_rank_test([e[0] for e in errors], [e[1] for e in errors], alpha=alpha)
            if errors
            else None
        )
        tests: dict[str, tuple[Any, float | None]] = {
            "mcnemar": (mcnemar, mcnemar.p_value_exact),
            "tost": (tost, tost.p_value),
            "wilcoxon": (wilcoxon, wilcoxon.p_value if wilcoxon is not None else None),
        }
        for name, (_, p_value) in tests.items():
            if p_value is not None:
                labels.append(f"{condition}:{name}")
                p_values.append(p_value)
        metrics = [
            _serialize_metrics(evaluate_records(m, thresholds_m=DEFAULT_THRESHOLDS_M))
            for m in ([a for a, _ in chosen], [b for _, b in chosen])
        ]
        rows.append(
            {
                "condition": condition,
                "num_frames": len(chosen),
                "num_both_localized": len(errors),
                "method_a": metrics[0],
                "method_b": metrics[1],
                **{n: asdict(res) if res is not None else None for n, (res, _) in tests.items()},
            }
        )
    result: dict[str, Any] = _json_safe(
        {
            "success_threshold_m": SUCCESS_THRESHOLD_M,
            "alpha": alpha,
            "tost_margin": tost_margin,
            "conditions": rows,
            "holm": asdict(holm_bonferroni(p_values, alpha=alpha, labels=labels)),
        }
    )
    return result


# ---------- service ----------


class Head2HeadService:
    """Implements ``/api/tab3/*``. Holds the Colab connection and loaded methods."""

    ROUTES: Mapping[str, str] = {
        "baselines": "GET",
        "colab": "POST",
        "compare": "POST",
        "sweep": "POST",
        "export-colab": "POST",
    }

    def __init__(self, router: HybridBaselineRouter | None = None) -> None:
        self.router = router if router is not None else HybridBaselineRouter()
        # Methods share the GPU and PyTorch's random generator, so only one job runs at a time.
        self._busy = threading.Lock()

    def handle(
        self,
        route: str,
        params: dict[str, Any],
        engine: GCSSceneEngine,
        manager: SweepJobManager,
    ) -> dict[str, Any]:
        """Dispatch a request to its method."""
        if route == "baselines":
            return self.baselines(engine)
        if route == "colab":
            return self.colab(params, engine)
        if route == "compare":
            return self.compare(params, engine, manager)
        if route == "sweep":
            return self.sweep(params, engine, manager)
        if route == "export-colab":
            return self.export_colab(params)
        raise ValueError(f"Unknown route {route!r}")

    def baselines(self, engine: GCSSceneEngine) -> dict[str, Any]:
        """List all methods by family with their live readiness."""
        worker_error: str | None = None
        if self.router.worker is not None:
            try:
                self.router.worker.check()
            except BackendError as exc:
                worker_error = str(exc)
                self.router.detach()
        families = [
            {
                "family": family,
                "baselines": [
                    {
                        **asdict(spec),
                        **self.router.status(spec.id, engine),
                        "has_adapter": self.router.registry.has_adapter(spec.id),
                        "uses_stub": spec.id in _STUB_IDS or _is_stub_scene_ours(spec, engine),
                    }
                    for spec in specs
                ],
            }
            for family, specs in self.router.registry.by_family().items()
        ]
        return {
            "families": families,
            "colab": {**self.router.worker_info(), "error": worker_error},
        }

    def colab(self, params: Mapping[str, Any], engine: GCSSceneEngine) -> dict[str, Any]:
        """Attach the worker at ``url``, or detach when ``url`` is empty."""
        url = str(params.get("url") or "").strip()
        if url:
            self.router.attach(url, str(params.get("token") or "").strip() or None)
        else:
            self.router.detach()
        return self.baselines(engine)

    def _routes(
        self, params: Mapping[str, Any], engine: GCSSceneEngine
    ) -> tuple[RoutedBaseline, RoutedBaseline]:
        method_b = params.get("method_b")
        if not method_b:
            raise ValueError("'method_b' is required")
        return (
            self.router.route(
                str(params.get("method_a") or OURS_SPEC.id), engine, params.get("options_a")
            ),
            self.router.route(str(method_b), engine, params.get("options_b")),
        )

    def _acquire(self) -> None:
        if not self._busy.acquire(blocking=False):
            raise _conflict("Another comparison is still running. Try again when it has finished.")

    def compare(
        self,
        params: Mapping[str, Any],
        engine: GCSSceneEngine,
        manager: SweepJobManager | None = None,
    ) -> dict[str, Any]:
        """Run both methods on one identical frame, as a job if ``async`` is set."""
        self._acquire()
        try:
            methods = self._routes(params, engine)
            shared = make_shared_query(engine, params)
            reference = self.router.reference(engine)

            def run(_: Any = None) -> dict[str, Any]:
                try:
                    return self._run_compare(methods, engine, reference, shared)
                finally:
                    self._busy.release()

            if params.get("async") is True and manager is not None:
                return manager.submit_custom(run)
        except BaseException:
            self._busy.release()
            raise
        return run()

    def _run_compare(
        self,
        methods: tuple[RoutedBaseline, RoutedBaseline],
        engine: GCSSceneEngine,
        reference: BaselineMap,
        shared: SharedQuery,
    ) -> dict[str, Any]:
        query = BaselineQuery(
            image=shared.image,
            heading_deg=shared.telemetry_heading_deg,
            altitude_m=shared.telemetry_altitude_m,
            fov_deg=engine.fov_deg,
            map=reference,
            prior_xy=shared.prior_xy,
            search_radius_m=shared.search_radius_m,
            seed=shared.seed,
        )
        results = []
        for i, method in enumerate(methods, start=1):
            report_step(f"Running {method.spec.name} ({i} of 2)")
            if shared.packet_dropped:
                prediction = BaselinePrediction(
                    method.spec.id, "rejected", 0.0, message="frame lost in transmission"
                )
            else:
                seed_torch(shared.seed, 0)
                prediction = method.adapter.localize(query)
            results.append(_method_result(method, prediction, shared))
        sample = shared.sample
        payload: dict[str, Any] = _json_safe(
            {
                "query_meta": {
                    "scene": engine.name,
                    "split": engine.split,
                    "seed": shared.seed,
                    "frame_id": sample.frame_id,
                    "frame_size": list(shared.image.shape[:2]),
                    "ground_truth_xy": [sample.x, sample.y],
                    "ground_truth_heading_deg": sample.heading_deg,
                    "ground_truth_altitude_m": sample.altitude_m,
                    "telemetry_heading_deg": shared.telemetry_heading_deg,
                    "telemetry_altitude_m": shared.telemetry_altitude_m,
                    "prior_xy": shared.prior_xy,
                    "effective_search_radius_m": shared.search_radius_m,
                    "packet_dropped": shared.packet_dropped,
                    "requested_xy": shared.requested_xy,
                    "moved_m": shared.moved_m,
                    "map_coverage": shared.map_coverage,
                },
                "original_image": encode_jpeg_data_url(sample.image, max_side=400),
                "manipulated_image": encode_jpeg_data_url(shared.image, max_side=400),
                "method_a": results[0],
                "method_b": results[1],
                "delta": _delta(results[0], results[1]),
            }
        )
        return payload

    def sweep(
        self, params: Mapping[str, Any], engine: GCSSceneEngine, manager: SweepJobManager
    ) -> dict[str, Any]:
        """Start a paired benchmark over several frames and conditions."""
        num_frames = int(params.get("num_frames", 12))
        if num_frames < 1:
            raise ValueError(f"num_frames must be at least 1, got {num_frames}")
        seed = int(params.get("seed", 0))
        raw_conditions = params.get("conditions") or _DEFAULT_SWEEP_CONDITIONS
        conditions = tuple(_parse_condition(c, i) for i, c in enumerate(raw_conditions))
        if len({c.name for c in conditions}) != len(conditions):
            raise ValueError("Condition names must be unique")
        self._acquire()
        try:
            method_a, method_b = self._routes(params, engine)
            reference = self.router.reference(engine)

            def runner(on_progress: Callable[[float], None]) -> dict[str, Any]:
                try:
                    return self._run_sweep(
                        (method_a, method_b),
                        engine,
                        reference,
                        num_frames,
                        conditions,
                        seed,
                        on_progress,
                    )
                finally:
                    self._busy.release()

            return manager.submit_custom(runner)
        except BaseException:
            self._busy.release()
            raise

    def _run_sweep(
        self,
        methods: tuple[RoutedBaseline, RoutedBaseline],
        engine: GCSSceneEngine,
        reference: BaselineMap,
        num_frames: int,
        conditions: tuple[ConditionConfig, ...],
        seed: int,
        on_progress: Callable[[float], None],
    ) -> dict[str, Any]:
        samples = _sweep_samples(
            engine, num_frames, np.random.default_rng(seed), size=native_frame_size(engine)
        )
        scene = DatasetScene(
            name=engine.name,
            split=engine.split,
            map_image=engine.map_image,
            transform=engine.transform,
            epsg=engine.epsg,
            tiles=engine.tiles,
            queries=[
                QueryFrame(s.image, s.x, s.y, s.heading_deg, s.altitude_m, s.footprint_m)
                for s in samples
            ],
            footprint_m=engine.footprint_m,
        )
        total = 2 * len(samples) * len(conditions)
        done = 0

        def advance(_: FrameEvaluationRecord) -> None:
            nonlocal done
            done += 1
            on_progress(done / total)

        records = [
            evaluate_baseline(
                m.adapter, scene, conditions, seed, reference=reference, on_record=advance
            )
            for m in methods
        ]
        return comparison_document(
            methods[0].describe(),
            methods[1].describe(),
            records[0],
            records[1],
            scene={"name": engine.name, "split": engine.split, "source": engine.source_id},
            seed=seed,
        )

    def export_colab(self, params: Mapping[str, Any]) -> dict[str, Any]:
        """Return configs and commands that run the same comparison as batch jobs on Colab."""
        method_b = params.get("method_b")
        if not method_b:
            raise ValueError("'method_b' is required")
        base = export_experiment_config({"frame_size": 800, **params})
        config = yaml.safe_load(base["yaml"])
        del config["retrieval"]
        notes: list[str] = []
        ids = (str(params.get("method_a") or OURS_SPEC.id), str(method_b))
        configs, commands, runs = [], [], []
        for baseline_id in ids:
            try:
                spec = self.router.registry.get(baseline_id)
            except KeyError as exc:
                raise ValueError(str(exc.args[0])) from exc
            options, packages, missing = _batch_options(spec, self.router.registry, params)
            notes.extend(missing)
            run = f"{_slugify(str(config['name']))}_{baseline_id}"
            path = f"configs/{run}.yaml"
            document = {
                **config,
                "name": run,
                "baseline": {"id": baseline_id, **({"options": options} if options else {})},
            }
            configs.append({"path": path, "yaml": yaml.safe_dump(document, sort_keys=False)})
            flags = "".join(f" {_EXTRA_FLAGS[p]}" for p in packages if p in _EXTRA_FLAGS)
            commands.append(
                "python scripts/colab_run.py --script run_baseline"
                f" --config {path} --run-name {run}{flags}"
            )
            runs.append(run)
        commands.append(f"python scripts/compare_baselines.py {runs[0]} {runs[1]}")
        return {
            "configs": configs,
            "commands": commands,
            "artifacts": [*(f"{run}/results.json" for run in runs), f"{runs[1]}/comparison.json"],
            "notes": notes,
        }


def _batch_options(
    spec: BaselineSpec, registry: BaselineRegistry, params: Mapping[str, Any]
) -> tuple[dict[str, Any], tuple[str, ...], list[str]]:
    """Return options, needed packages and open points for running a method from a config."""
    if spec.id == OURS_SPEC.id:
        chosen = dict(params.get("options_a") or {})
        options: dict[str, Any] = {
            "descriptor": chosen.get("descriptor") or "gem",
            "local_matcher": chosen.get("local_matcher") or "superpoint_lightglue",
            "dense_matcher": chosen.get("dense_matcher") or "roma",
            "calibration_path": None,
        }
        # A batch job is for real results, so stand-in models are never exported.
        if options["local_matcher"] == "stub":
            options["local_matcher"] = "superpoint_lightglue"
        if options["dense_matcher"] == "stub":
            options["dense_matcher"] = "roma"
        packages = tuple(MATCHER_PACKAGES[options[k]] for k in ("local_matcher", "dense_matcher"))
        return options, packages, []
    notes = []
    if not registry.has_adapter(spec.id):
        notes.append(install_hint(registry, spec))
    if spec.required_dir_env is not None:
        notes.append(f"Set {spec.required_dir_env} on Colab to your copy of the official code.")
    if spec.id == "anyloc_vlad":
        notes.append("Add options.vlad_model_path: a VLAD vocabulary fitted on the dev split.")
    return {}, spec.optional_packages, notes


def comparison_document(
    method_a: Mapping[str, Any],
    method_b: Mapping[str, Any],
    records_a: Sequence[FrameEvaluationRecord],
    records_b: Sequence[FrameEvaluationRecord],
    *,
    scene: Mapping[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Return the result of a paired benchmark, as shown by Tab 3 and saved on Colab."""
    return {
        "schema": COMPARISON_SCHEMA,
        "scene": dict(scene),
        "seed": seed,
        "method_a": dict(method_a),
        "method_b": dict(method_b),
        **compare_records(records_a, records_b),
    }


def compare_batch_runs(run_a: Path, run_b: Path) -> dict[str, Any]:
    """Compare the ``results.json`` files of two runs of ``scripts/run_baseline.py``."""
    documents = [
        json.loads((run / "results.json").read_text(encoding="utf-8")) for run in (run_a, run_b)
    ]
    for key in ("dataset", "split", "seed", "scene"):
        if documents[0].get(key) != documents[1].get(key):
            raise ValueError(f"The two runs differ in {key!r}, so their frames are not the same")
    known = set(FrameEvaluationRecord.__dataclass_fields__)
    records = [
        [FrameEvaluationRecord(**{k: v for k, v in r.items() if k in known}) for r in d["records"]]
        for d in documents
    ]
    methods = [
        {
            **{k: d["baseline"]["spec"][k] for k in ("id", "name", "citation", "family")},
            "executed_on": "batch",
            "environment": d["environments"][0] if len(d["environments"]) == 1 else None,
            "environments": d["environments"],
            "commit_hash": d["commit_hash"],
            "uses_stub": d["baseline"]["spec"]["id"] in _STUB_IDS,
        }
        for d in documents
    ]
    first = documents[0]
    return comparison_document(
        methods[0],
        methods[1],
        records[0],
        records[1],
        scene={"name": first["dataset"], "split": first["split"], **first["scene"]},
        seed=first["seed"],
    )
