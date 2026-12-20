"""Evaluation metrics and paired statistical tests for UAV visual geo-localization."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

DEFAULT_THRESHOLDS_M: tuple[float, ...] = (5.0, 10.0, 25.0, 50.0)


# ---------------------------------------------------------------------------
# Pure stdlib probability helpers (zero SciPy / statsmodels dependency)
# ---------------------------------------------------------------------------


def _normal_cdf(z: float) -> float:
    """Standard normal cumulative distribution function ``Phi(z)``."""
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def _normal_sf(z: float) -> float:
    """Standard normal survival function ``1 - Phi(z)``."""
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def _normal_ppf(p: float) -> float:
    """Inverse standard normal CDF accurate to near full float64 precision.

    Uses Peter J. Acklam's rational approximation refined by two Halley steps.
    """
    if not (0.0 < p < 1.0):
        raise ValueError(f"p must lie strictly in (0, 1), got {p}")

    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )

    p_low = 0.02425
    p_high = 1.0 - p_low
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    elif p <= p_high:
        q = p - 0.5
        r = q * q
        x = (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
            * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    else:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )

    # Two Halley refinement steps for full double precision.
    inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)
    for _ in range(2):
        err = _normal_cdf(x) - p
        pdf = inv_sqrt_2pi * math.exp(-0.5 * x * x)
        if pdf == 0.0:
            break
        u = err / pdf
        x -= u / (1.0 + 0.5 * x * u)
    return x


def _chi2_df1_sf(x: float) -> float:
    """Survival function of chi-squared distribution with 1 degree of freedom."""
    if x <= 0.0:
        return 1.0
    return math.erfc(math.sqrt(x / 2.0))


def _exact_binom_two_sided_half_p(k: int, n: int) -> float:
    """Exact two-sided binomial p-value for ``H0: p = 0.5`` computed in log space."""
    if n <= 0:
        return 1.0
    tail_k = min(k, n - k)
    log_n_fact = math.lgamma(n + 1)
    log_half_pow_n = -n * math.log(2.0)
    tail_prob = 0.0
    for i in range(tail_k + 1):
        log_pmf = log_n_fact - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half_pow_n
        tail_prob += math.exp(log_pmf)
    return min(1.0, 2.0 * tail_prob)


def _exact_wilcoxon_two_sided_p(w_min: int, n: int) -> float:
    """Exact two-sided Wilcoxon signed-rank p-value via subset-sum DP (no ties)."""
    if n <= 0:
        return 1.0
    max_sum = n * (n + 1) // 2
    target = min(w_min, max_sum - w_min)
    dp = [0] * (target + 1)
    dp[0] = 1
    for rank in range(1, n + 1):
        upper = min(target, rank * (rank + 1) // 2)
        for s in range(upper, rank - 1, -1):
            dp[s] += dp[s - rank]
    tail_count = sum(dp)
    return min(1.0, 2.0 * math.ldexp(tail_count, -n))


def _average_ranks_and_tie_counts(values: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Assign 1-indexed average ranks for ties and return tie-group sizes (> 1)."""
    n = values.size
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    ranks = np.empty(n, dtype=np.float64)
    tie_counts: list[int] = []
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[order[i:j]] = avg_rank
        if j - i > 1:
            tie_counts.append(j - i)
        i = j
    return ranks, tie_counts


def _sigmoid(eta: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    out = np.empty_like(eta, dtype=np.float64)
    pos = eta >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-eta[pos]))
    exp_neg = np.exp(eta[~pos])
    out[~pos] = exp_neg / (1.0 + exp_neg)
    return out


# ---------------------------------------------------------------------------
# Basic geometric / pose error helpers
# ---------------------------------------------------------------------------


def circular_heading_error_deg(pred_deg: float, truth_deg: float) -> float:
    """Unsigned shortest angular difference in degrees, in ``[0, 180]``."""
    return float(abs((pred_deg - truth_deg + 180.0) % 360.0 - 180.0))


def relative_altitude_error_pct(pred_alt_m: float, truth_alt_m: float) -> float:
    """Absolute relative altitude error as a percentage of ground-truth altitude."""
    if truth_alt_m <= 0.0:
        raise ValueError(f"truth_alt_m must be positive, got {truth_alt_m}")
    return float(100.0 * abs(pred_alt_m - truth_alt_m) / truth_alt_m)


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FrameEvaluationRecord:
    """Per-frame prediction and ground-truth record for standardized evaluation."""

    frame_id: str
    flight_id: str
    truth_x: float
    truth_y: float
    truth_heading_deg: float
    truth_altitude_m: float
    pred_x: float | None = None
    pred_y: float | None = None
    pred_heading_deg: float | None = None
    pred_altitude_m: float | None = None
    confidence: float | None = None
    error_radius_m: float | None = None
    runtime_s: float = 0.0
    is_outage: bool = False
    terrain: str | None = None
    condition: str | None = None
    search_radius_m: float | None = None
    retrieved_hit: bool | None = None

    @property
    def has_prediction(self) -> bool:
        """Whether a valid 2D position estimate was produced."""
        return self.pred_x is not None and self.pred_y is not None

    @property
    def position_error_m(self) -> float | None:
        """Euclidean position error in metres, or ``None`` if abstained."""
        if self.pred_x is None or self.pred_y is None:
            return None
        return float(math.hypot(self.pred_x - self.truth_x, self.pred_y - self.truth_y))

    @property
    def heading_error_deg(self) -> float | None:
        """Circular heading error in degrees, or ``None`` if unavailable."""
        if self.pred_heading_deg is None:
            return None
        return circular_heading_error_deg(self.pred_heading_deg, self.truth_heading_deg)

    @property
    def relative_altitude_error_pct(self) -> float | None:
        """Relative altitude error in percent, or ``None`` if unavailable."""
        if self.pred_altitude_m is None:
            return None
        return relative_altitude_error_pct(self.pred_altitude_m, self.truth_altitude_m)


@dataclass(frozen=True)
class WilsonInterval:
    """Wilson score confidence interval for a binomial proportion."""

    estimate: float
    lower: float
    upper: float
    successes: int
    trials: int
    confidence: float


@dataclass(frozen=True)
class BootstrapInterval:
    """Cluster-level percentile bootstrap confidence interval."""

    estimate: float
    lower: float
    upper: float
    confidence: float
    n_boot: int
    n_flights: int


@dataclass(frozen=True)
class LocalizationMetrics:
    """Aggregate localization accuracy, uncertainty calibration, and runtime metrics."""

    total_frames: int
    localized_frames: int
    coverage_rate: float
    success_rates: dict[float, float]
    conditional_success_rates: dict[float, float]
    success_wilson_cis: dict[float, WilsonInterval]
    median_position_error_m: float | None
    mean_position_error_m: float | None
    median_heading_error_deg: float | None
    mean_heading_error_deg: float | None
    median_relative_altitude_error_pct: float | None
    mean_relative_altitude_error_pct: float | None
    mean_runtime_s: float
    median_runtime_s: float
    error_radius_coverage_90: float | None
    outage_frames: int
    outage_coverage_rate: float | None
    retrieval_recall_by_radius: dict[float, float]


@dataclass(frozen=True)
class McNemarResult:
    """Result of paired McNemar's test (exact binomial and continuity-corrected chi2)."""

    n00: int
    n01: int
    n10: int
    n11: int
    statistic_chi2_cc: float
    p_value_chi2_cc: float
    p_value_exact: float
    rejected_exact: bool
    rejected_chi2_cc: bool
    alpha: float


@dataclass(frozen=True)
class WilcoxonResult:
    """Result of paired Wilcoxon signed-rank test (two-sided)."""

    n_total: int
    n_nonzero: int
    statistic_w_pos: float
    statistic_w_neg: float
    statistic_w: float
    z_score: float | None
    p_value: float
    method: Literal["exact", "approx"]
    alpha: float
    rejected: bool


@dataclass(frozen=True)
class HolmResult:
    """Result of Holm-Bonferroni step-down multiple-comparison adjustment."""

    raw_p_values: tuple[float, ...]
    adjusted_p_values: tuple[float, ...]
    rejected: tuple[bool, ...]
    alpha: float
    labels: tuple[str, ...] | None


@dataclass(frozen=True)
class TOSTResult:
    """Result of Two One-Sided Tests (TOST) for paired binary proportions (H1)."""

    diff: float
    se: float
    margin: float
    z_lower: float
    z_upper: float
    p_lower: float
    p_upper: float
    p_value: float
    ci_lower: float
    ci_upper: float
    alpha: float
    equivalent: bool


@dataclass(frozen=True)
class CoverageAccuracyPoint:
    """Single operating point on a confidence-thresholded coverage-accuracy curve."""

    confidence_threshold: float
    coverage: float
    covered_count: int
    selective_accuracy: float | None
    overall_accuracy: float
    selective_median_error_m: float | None
    selective_mean_error_m: float | None
    error_radius_coverage: float | None


@dataclass(frozen=True)
class MixedEffectsLogisticResult:
    """Fitted random-intercept mixed-effects logistic regression (H2)."""

    feature_names: tuple[str, ...]
    intercept: float
    coefficients: tuple[float, ...]
    std_errors: tuple[float, ...]
    z_scores: tuple[float, ...]
    p_values: tuple[float, ...]
    random_intercept_std: float
    log_likelihood: float
    n_obs: int
    n_groups: int
    n_quadrature: int
    converged: bool
    n_iter: int


# ---------------------------------------------------------------------------
# Confidence intervals
# ---------------------------------------------------------------------------


def wilson_confidence_interval(
    successes: int,
    trials: int,
    *,
    confidence: float = 0.95,
) -> WilsonInterval:
    """Compute the Wilson score confidence interval for ``successes / trials``."""
    if isinstance(trials, bool) or trials <= 0:
        raise ValueError(f"trials must be a positive integer, got {trials}")
    if isinstance(successes, bool) or not (0 <= successes <= trials):
        raise ValueError(f"successes must be in range [0, {trials}], got {successes}")
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must lie strictly in (0, 1), got {confidence}")

    z = _normal_ppf(0.5 + 0.5 * confidence)
    z2 = z * z
    p_hat = successes / trials
    denom = 1.0 + z2 / trials
    center = (p_hat + z2 / (2.0 * trials)) / denom
    half_width = (z / denom) * math.sqrt(
        (p_hat * (1.0 - p_hat)) / trials + z2 / (4.0 * trials * trials)
    )
    lower = 0.0 if successes == 0 else max(0.0, center - half_width)
    upper = 1.0 if successes == trials else min(1.0, center + half_width)
    return WilsonInterval(
        estimate=float(p_hat),
        lower=float(lower),
        upper=float(upper),
        successes=int(successes),
        trials=int(trials),
        confidence=float(confidence),
    )


def flight_bootstrap_ci(
    records: Sequence[FrameEvaluationRecord],
    metric_fn: Callable[[list[FrameEvaluationRecord]], float],
    *,
    n_boot: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> BootstrapInterval:
    """Compute a seeded flight-level cluster bootstrap percentile CI."""
    if not records:
        raise ValueError("records must be non-empty")
    if n_boot <= 0:
        raise ValueError(f"n_boot must be positive, got {n_boot}")
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must lie strictly in (0, 1), got {confidence}")

    by_flight: dict[str, list[FrameEvaluationRecord]] = defaultdict(list)
    for rec in records:
        by_flight[rec.flight_id].append(rec)
    flight_ids = sorted(by_flight)
    flights = [by_flight[fid] for fid in flight_ids]
    n_flights = len(flights)

    estimate = float(metric_fn(list(records)))
    rng = np.random.default_rng(seed)
    boot_values = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        indices = rng.integers(0, n_flights, size=n_flights)
        sample: list[FrameEvaluationRecord] = []
        for idx in indices:
            sample.extend(flights[int(idx)])
        boot_values[b] = float(metric_fn(sample))

    alpha = 1.0 - confidence
    lower = float(np.quantile(boot_values, 0.5 * alpha))
    upper = float(np.quantile(boot_values, 1.0 - 0.5 * alpha))
    return BootstrapInterval(
        estimate=estimate,
        lower=lower,
        upper=upper,
        confidence=float(confidence),
        n_boot=int(n_boot),
        n_flights=n_flights,
    )


# ---------------------------------------------------------------------------
# Metrics, stratification, and coverage-accuracy curves
# ---------------------------------------------------------------------------


def compute_retrieval_recall_by_radius(
    radii_m: Sequence[float],
    hits: Sequence[bool],
) -> dict[float, float]:
    """Compute retrieval recall grouped by search radius ``R`` (sorted ascending)."""
    if len(radii_m) != len(hits):
        raise ValueError(
            f"radii_m length ({len(radii_m)}) does not match hits length ({len(hits)})"
        )
    if not radii_m:
        return {}

    buckets: dict[float, list[bool]] = defaultdict(list)
    for radius, hit in zip(radii_m, hits, strict=True):
        buckets[float(radius)].append(bool(hit))

    return {
        radius: sum(bucket) / len(bucket)
        for radius, bucket in sorted(buckets.items(), key=lambda item: item[0])
    }


def evaluate_records(
    records: Sequence[FrameEvaluationRecord],
    *,
    thresholds_m: Sequence[float] = DEFAULT_THRESHOLDS_M,
    confidence: float = 0.95,
) -> LocalizationMetrics:
    """Compute standardized localization, calibration, runtime, and recall metrics."""
    if not records:
        raise ValueError("records must be non-empty")
    if not thresholds_m:
        raise ValueError("thresholds_m must be non-empty")
    for thr in thresholds_m:
        if thr < 0.0:
            raise ValueError(f"Error thresholds must be non-negative, got {thr}")

    total = len(records)
    pos_errors = [r.position_error_m for r in records if r.position_error_m is not None]
    heading_errors = [r.heading_error_deg for r in records if r.heading_error_deg is not None]
    alt_errors = [
        r.relative_altitude_error_pct for r in records if r.relative_altitude_error_pct is not None
    ]
    runtimes = np.array([r.runtime_s for r in records], dtype=np.float64)
    localized = len(pos_errors)

    success_rates: dict[float, float] = {}
    conditional_success_rates: dict[float, float] = {}
    success_wilson_cis: dict[float, WilsonInterval] = {}
    for thr in thresholds_m:
        key = float(thr)
        hits = sum(1 for err in pos_errors if err <= key)
        success_rates[key] = hits / total
        conditional_success_rates[key] = hits / localized if localized > 0 else 0.0
        success_wilson_cis[key] = wilson_confidence_interval(hits, total, confidence=confidence)

    radius_eval = [
        (err, r.error_radius_m)
        for r in records
        if (err := r.position_error_m) is not None and r.error_radius_m is not None
    ]
    error_radius_cov = (
        sum(1 for err, rad in radius_eval if err <= rad) / len(radius_eval) if radius_eval else None
    )

    outage_records = [r for r in records if r.is_outage]
    outage_eval = [
        (err, r.error_radius_m)
        for r in outage_records
        if (err := r.position_error_m) is not None and r.error_radius_m is not None
    ]
    outage_cov = (
        sum(1 for err, rad in outage_eval if err <= rad) / len(outage_eval) if outage_eval else None
    )

    recall_pairs = [
        (r.search_radius_m, r.retrieved_hit)
        for r in records
        if r.search_radius_m is not None and r.retrieved_hit is not None
    ]
    retrieval_recall = (
        compute_retrieval_recall_by_radius(
            [pair[0] for pair in recall_pairs],
            [pair[1] for pair in recall_pairs],
        )
        if recall_pairs
        else {}
    )

    return LocalizationMetrics(
        total_frames=total,
        localized_frames=localized,
        coverage_rate=localized / total,
        success_rates=success_rates,
        conditional_success_rates=conditional_success_rates,
        success_wilson_cis=success_wilson_cis,
        median_position_error_m=float(np.median(pos_errors)) if pos_errors else None,
        mean_position_error_m=float(np.mean(pos_errors)) if pos_errors else None,
        median_heading_error_deg=float(np.median(heading_errors)) if heading_errors else None,
        mean_heading_error_deg=float(np.mean(heading_errors)) if heading_errors else None,
        median_relative_altitude_error_pct=(float(np.median(alt_errors)) if alt_errors else None),
        mean_relative_altitude_error_pct=float(np.mean(alt_errors)) if alt_errors else None,
        mean_runtime_s=float(np.mean(runtimes)),
        median_runtime_s=float(np.median(runtimes)),
        error_radius_coverage_90=error_radius_cov,
        outage_frames=len(outage_records),
        outage_coverage_rate=outage_cov,
        retrieval_recall_by_radius=retrieval_recall,
    )


def _format_edge(value: float) -> str:
    """Format altitude bin edge cleanly (drop trailing ``.0`` for integers)."""
    return str(int(value)) if value.is_integer() else f"{value:g}"


def _altitude_bin_label(altitude_m: float, edges: Sequence[float]) -> str:
    """Map an altitude value to its half-open bin label (last bin closed)."""
    n_bins = len(edges) - 1
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        in_bin = lo <= altitude_m <= hi if i == n_bins - 1 else lo <= altitude_m < hi
        if in_bin:
            right = "]" if i == n_bins - 1 else ")"
            return f"[{_format_edge(lo)}, {_format_edge(hi)}{right}"
    return "out_of_range"


def evaluate_stratified(
    records: Sequence[FrameEvaluationRecord],
    *,
    group_by: Literal["terrain", "condition", "altitude", "flight_id"] = "terrain",
    altitude_bins: Sequence[float] | None = None,
    thresholds_m: Sequence[float] = DEFAULT_THRESHOLDS_M,
    confidence: float = 0.95,
) -> dict[str, LocalizationMetrics]:
    """Compute localization metrics stratified by terrain, condition, altitude, or flight."""
    if not records:
        raise ValueError("records must be non-empty")
    if group_by == "altitude":
        if altitude_bins is None or len(altitude_bins) < 2:
            raise ValueError("altitude_bins with at least 2 sorted edges is required")
        edges = [float(e) for e in altitude_bins]
        if any(edges[i] >= edges[i + 1] for i in range(len(edges) - 1)):
            raise ValueError("altitude_bins must be strictly increasing")
    elif group_by not in ("terrain", "condition", "flight_id"):
        raise ValueError(f"Unsupported group_by: {group_by!r}")

    buckets: dict[str, list[FrameEvaluationRecord]] = defaultdict(list)
    for rec in records:
        if group_by == "terrain":
            key = rec.terrain if rec.terrain is not None else "unknown"
        elif group_by == "condition":
            key = rec.condition if rec.condition is not None else "unknown"
        elif group_by == "flight_id":
            key = rec.flight_id
        else:
            assert altitude_bins is not None
            key = _altitude_bin_label(rec.truth_altitude_m, [float(e) for e in altitude_bins])
        buckets[key].append(rec)

    return {
        label: evaluate_records(
            buckets[label],
            thresholds_m=thresholds_m,
            confidence=confidence,
        )
        for label in sorted(buckets)
    }


def compute_coverage_accuracy_curve(
    records: Sequence[FrameEvaluationRecord],
    *,
    success_threshold_m: float = 25.0,
    thresholds: Sequence[float] | None = None,
) -> list[CoverageAccuracyPoint]:
    """Sweep confidence thresholds and export selective coverage-accuracy operating points."""
    if not records:
        raise ValueError("records must be non-empty")
    if success_threshold_m < 0.0:
        raise ValueError(f"success_threshold_m must be non-negative, got {success_threshold_m}")

    if thresholds is None:
        confs = sorted({float(r.confidence) for r in records if r.confidence is not None})
        sweep = confs
    else:
        sweep = [float(t) for t in thresholds]

    total = len(records)
    curve: list[CoverageAccuracyPoint] = []
    for thr in sweep:
        covered = [
            r
            for r in records
            if r.has_prediction and r.confidence is not None and r.confidence >= thr
        ]
        n_cov = len(covered)
        errors = [err for r in covered if (err := r.position_error_m) is not None]
        hits = sum(1 for err in errors if err <= success_threshold_m)
        rad_pairs = [
            (err, r.error_radius_m)
            for r in covered
            if (err := r.position_error_m) is not None and r.error_radius_m is not None
        ]
        rad_cov = (
            sum(1 for err, rad in rad_pairs if err <= rad) / len(rad_pairs) if rad_pairs else None
        )
        curve.append(
            CoverageAccuracyPoint(
                confidence_threshold=thr,
                coverage=n_cov / total,
                covered_count=n_cov,
                selective_accuracy=hits / n_cov if n_cov > 0 else None,
                overall_accuracy=hits / total,
                selective_median_error_m=float(np.median(errors)) if errors else None,
                selective_mean_error_m=float(np.mean(errors)) if errors else None,
                error_radius_coverage=rad_cov,
            )
        )
    return curve


# ---------------------------------------------------------------------------
# Paired hypothesis tests and multiple-comparison correction
# ---------------------------------------------------------------------------


def _as_binary_array(values: Sequence[bool | int], name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.int64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D sequence")
    if not np.all((arr == 0) | (arr == 1)):
        raise ValueError(f"{name} must contain only binary (bool or 0/1) values")
    return arr


def mcnemar_test(
    outcomes_a: Sequence[bool | int],
    outcomes_b: Sequence[bool | int],
    *,
    alpha: float = 0.05,
) -> McNemarResult:
    """Paired McNemar's test returning exact binomial and continuity-corrected chi2 results."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha}")
    a = _as_binary_array(outcomes_a, "outcomes_a")
    b = _as_binary_array(outcomes_b, "outcomes_b")
    if a.size != b.size:
        raise ValueError(f"Paired arrays must have equal length, got {a.size} and {b.size}")

    n11 = int(np.sum((a == 1) & (b == 1)))
    n10 = int(np.sum((a == 1) & (b == 0)))
    n01 = int(np.sum((a == 0) & (b == 1)))
    n00 = int(np.sum((a == 0) & (b == 0)))

    discordant = n01 + n10
    if discordant == 0:
        chi2_cc = 0.0
        p_chi2_cc = 1.0
        p_exact = 1.0
    else:
        num = max(0.0, abs(n01 - n10) - 1.0)
        chi2_cc = (num * num) / discordant
        p_chi2_cc = _chi2_df1_sf(chi2_cc)
        p_exact = _exact_binom_two_sided_half_p(min(n01, n10), discordant)

    return McNemarResult(
        n00=n00,
        n01=n01,
        n10=n10,
        n11=n11,
        statistic_chi2_cc=float(chi2_cc),
        p_value_chi2_cc=float(p_chi2_cc),
        p_value_exact=float(p_exact),
        rejected_exact=p_exact < alpha,
        rejected_chi2_cc=p_chi2_cc < alpha,
        alpha=float(alpha),
    )


def wilcoxon_signed_rank_test(
    values_a: Sequence[float] | np.ndarray,
    values_b: Sequence[float] | np.ndarray,
    *,
    alpha: float = 0.05,
    method: Literal["auto", "exact", "approx"] = "auto",
    exact_max_n: int = 25,
) -> WilcoxonResult:
    """Two-sided paired Wilcoxon signed-rank test (zero differences dropped)."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha}")
    if method not in ("auto", "exact", "approx"):
        raise ValueError(f"method must be 'auto', 'exact', or 'approx', got {method!r}")

    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if a.ndim != 1 or b.ndim != 1 or a.size == 0:
        raise ValueError("values_a and values_b must be non-empty 1D sequences")
    if a.size != b.size:
        raise ValueError(f"Paired arrays must have equal length, got {a.size} and {b.size}")

    diffs = a - b
    nonzero = diffs[diffs != 0.0]
    n_total = int(a.size)
    n_nonzero = int(nonzero.size)

    if n_nonzero == 0:
        return WilcoxonResult(
            n_total=n_total,
            n_nonzero=0,
            statistic_w_pos=0.0,
            statistic_w_neg=0.0,
            statistic_w=0.0,
            z_score=None,
            p_value=1.0,
            method="exact" if method != "approx" else "approx",
            alpha=float(alpha),
            rejected=False,
        )

    ranks, tie_counts = _average_ranks_and_tie_counts(np.abs(nonzero))
    w_pos = float(np.sum(ranks[nonzero > 0.0]))
    w_neg = float(np.sum(ranks[nonzero < 0.0]))
    w_min = min(w_pos, w_neg)

    use_exact = (method == "exact" and not tie_counts) or (
        method == "auto" and not tie_counts and n_nonzero <= exact_max_n
    )
    if method == "exact" and tie_counts:
        raise ValueError("Exact Wilcoxon method does not support tied absolute differences")

    if use_exact:
        p_val = _exact_wilcoxon_two_sided_p(round(w_min), n_nonzero)
        return WilcoxonResult(
            n_total=n_total,
            n_nonzero=n_nonzero,
            statistic_w_pos=w_pos,
            statistic_w_neg=w_neg,
            statistic_w=w_min,
            z_score=None,
            p_value=float(p_val),
            method="exact",
            alpha=float(alpha),
            rejected=p_val < alpha,
        )

    mu = n_nonzero * (n_nonzero + 1.0) / 4.0
    tie_correction = sum(t * t * t - t for t in tie_counts) / 48.0
    variance = n_nonzero * (n_nonzero + 1.0) * (2.0 * n_nonzero + 1.0) / 24.0 - tie_correction
    if variance <= 0.0:
        z_score = 0.0
        p_val = 1.0
    else:
        diff_from_mean = max(0.0, abs(w_min - mu) - 0.5)
        z_score = diff_from_mean / math.sqrt(variance)
        p_val = min(1.0, 2.0 * _normal_sf(z_score))

    return WilcoxonResult(
        n_total=n_total,
        n_nonzero=n_nonzero,
        statistic_w_pos=w_pos,
        statistic_w_neg=w_neg,
        statistic_w=w_min,
        z_score=float(z_score),
        p_value=float(p_val),
        method="approx",
        alpha=float(alpha),
        rejected=p_val < alpha,
    )


def holm_bonferroni(
    p_values: Sequence[float],
    *,
    alpha: float = 0.05,
    labels: Sequence[str] | None = None,
) -> HolmResult:
    """Apply Holm-Bonferroni step-down multiple-comparison correction."""
    if not p_values:
        raise ValueError("p_values must be non-empty")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha}")
    if labels is not None and len(labels) != len(p_values):
        raise ValueError("labels length must match p_values length")

    raw = tuple(float(p) for p in p_values)
    for p in raw:
        if not (0.0 <= p <= 1.0):
            raise ValueError(f"All p-values must be in [0, 1], got {p}")

    m = len(raw)
    order = sorted(range(m), key=lambda i: raw[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        scaled = min(1.0, (m - rank) * raw[idx])
        running_max = max(running_max, scaled)
        adjusted[idx] = running_max

    adj_tuple = tuple(adjusted)
    rejected = tuple(p < alpha for p in adj_tuple)
    return HolmResult(
        raw_p_values=raw,
        adjusted_p_values=adj_tuple,
        rejected=rejected,
        alpha=float(alpha),
        labels=tuple(labels) if labels is not None else None,
    )


def tost_paired_proportions(
    outcomes_a: Sequence[bool | int],
    outcomes_b: Sequence[bool | int],
    *,
    margin: float = 0.05,
    alpha: float = 0.05,
) -> TOSTResult:
    """Two One-Sided Tests (TOST) for equivalence of paired binary proportions (H1)."""
    if margin <= 0.0 or margin >= 1.0:
        raise ValueError(f"margin must lie strictly in (0, 1), got {margin}")
    if not (0.0 < alpha < 0.5):
        raise ValueError(f"alpha must lie strictly in (0, 0.5), got {alpha}")

    a = _as_binary_array(outcomes_a, "outcomes_a")
    b = _as_binary_array(outcomes_b, "outcomes_b")
    if a.size != b.size:
        raise ValueError(f"Paired arrays must have equal length, got {a.size} and {b.size}")

    n = float(a.size)
    n10 = float(np.sum((a == 1) & (b == 0)))
    n01 = float(np.sum((a == 0) & (b == 1)))
    diff = (n10 - n01) / n
    var_d = max(0.0, (n10 + n01) / n - diff * diff)
    se = math.sqrt(var_d / n)
    z_crit = _normal_ppf(1.0 - alpha)
    ci_lower = diff - z_crit * se
    ci_upper = diff + z_crit * se

    if se == 0.0:
        z_lower = math.inf if diff > -margin else -math.inf
        z_upper = -math.inf if diff < margin else math.inf
        p_lower = 0.0 if diff > -margin else 1.0
        p_upper = 0.0 if diff < margin else 1.0
    else:
        z_lower = (diff + margin) / se
        z_upper = (diff - margin) / se
        p_lower = _normal_sf(z_lower)
        p_upper = _normal_cdf(z_upper)

    p_value = max(p_lower, p_upper)
    return TOSTResult(
        diff=float(diff),
        se=float(se),
        margin=float(margin),
        z_lower=float(z_lower),
        z_upper=float(z_upper),
        p_lower=float(p_lower),
        p_upper=float(p_upper),
        p_value=float(p_value),
        ci_lower=float(ci_lower),
        ci_upper=float(ci_upper),
        alpha=float(alpha),
        equivalent=p_value < alpha,
    )


# ---------------------------------------------------------------------------
# Mixed-effects logistic regression (random intercept, Gauss-Hermite + BFGS)
# ---------------------------------------------------------------------------


def _fit_logistic_irls(y: np.ndarray, x_design: np.ndarray, max_iter: int = 15) -> np.ndarray:
    """Fast Newton-IRLS initializer for unclustered logistic regression."""
    beta = np.zeros(x_design.shape[1], dtype=np.float64)
    ridge = 1e-6 * np.eye(x_design.shape[1], dtype=np.float64)
    for _ in range(max_iter):
        eta = np.clip(x_design @ beta, -30.0, 30.0)
        p = _sigmoid(eta)
        w = np.maximum(p * (1.0 - p), 1e-8)
        grad = x_design.T @ (y - p)
        hess = (x_design * w[:, None]).T @ x_design + ridge
        step = np.linalg.solve(hess, grad)
        beta = beta + step
        if float(np.linalg.norm(step)) < 1e-7:
            break
    return beta


def fit_mixed_effects_logistic(
    y: Sequence[float | int | bool] | np.ndarray,
    x: np.ndarray,
    groups: Sequence[object] | np.ndarray,
    *,
    feature_names: Sequence[str] | None = None,
    n_quadrature: int = 21,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> MixedEffectsLogisticResult:
    """Fit a random-intercept mixed-effects logistic regression via Gauss-Hermite quadrature.

    Model: ``logit(P(y_ij = 1 | u_i)) = beta_0 + x_ij @ beta + u_i``,
    with flight random intercepts ``u_i ~ N(0, sigma_u^2)``.
    Maximizes the marginal log-likelihood in pure NumPy using BFGS with exact
    analytic gradients and Armijo backtracking line search.
    """
    y_arr = np.asarray(y, dtype=np.float64)
    if y_arr.ndim != 1 or y_arr.size == 0:
        raise ValueError("y must be a non-empty 1D array")
    if not np.all((y_arr == 0.0) | (y_arr == 1.0)):
        raise ValueError("y must contain only binary (0/1) outcomes")

    x_arr = np.asarray(x, dtype=np.float64)
    if x_arr.ndim == 1:
        x_arr = x_arr[:, None]
    if x_arr.ndim != 2 or x_arr.shape[0] != y_arr.size:
        raise ValueError(f"x must have shape ({y_arr.size}, P), got {x_arr.shape}")

    groups_arr = np.asarray(groups)
    if groups_arr.ndim != 1 or groups_arr.size != y_arr.size:
        raise ValueError(f"groups must have length {y_arr.size}, got {groups_arr.shape}")
    if n_quadrature < 5:
        raise ValueError(f"n_quadrature must be >= 5, got {n_quadrature}")

    n_obs, n_features = x_arr.shape
    names = (
        tuple(feature_names)
        if feature_names is not None
        else tuple(f"x{i + 1}" for i in range(n_features))
    )
    if len(names) != n_features:
        raise ValueError(f"Expected {n_features} feature_names, got {len(names)}")

    _, group_inv = np.unique(groups_arr, return_inverse=True)
    n_groups = int(group_inv.max()) + 1
    x_design = np.column_stack([np.ones(n_obs, dtype=np.float64), x_arr])
    group_slices = [np.flatnonzero(group_inv == g) for g in range(n_groups)]

    gh_nodes, gh_weights = np.polynomial.hermite.hermgauss(n_quadrature)
    log_gh_weights = np.log(gh_weights) - 0.5 * math.log(math.pi)
    sqrt2_nodes = math.sqrt(2.0) * gh_nodes

    log_sigma_min, log_sigma_max = -8.0, 5.0

    def nll_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        beta = theta[:-1]
        log_sigma = float(np.clip(theta[-1], log_sigma_min, log_sigma_max))
        sigma = math.exp(log_sigma)
        u_nodes = sigma * sqrt2_nodes  # shape (Q,)

        total_ll = 0.0
        grad_beta = np.zeros_like(beta)
        grad_log_sigma = 0.0

        for idx in group_slices:
            xg = x_design[idx]  # (m, P+1)
            yg = y_arr[idx]  # (m,)
            lin = xg @ beta  # (m,)
            eta = lin[:, None] + u_nodes[None, :]  # (m, Q)

            # Log Bernoulli pmf: y*eta - log(1 + exp(eta))
            log_p = yg[:, None] * eta - np.logaddexp(0.0, eta)
            log_joint = log_gh_weights + np.sum(log_p, axis=0)  # (Q,)
            max_lj = float(np.max(log_joint))
            exp_lj = np.exp(log_joint - max_lj)
            sum_exp = float(np.sum(exp_lj))
            total_ll += max_lj + math.log(sum_exp)

            post = exp_lj / sum_exp  # posterior weights (Q,)
            resid = yg[:, None] - _sigmoid(eta)  # (m, Q)
            weighted_resid = resid @ post  # (m,)
            grad_beta += xg.T @ weighted_resid
            grad_log_sigma += float(np.sum(resid.sum(axis=0) * post * u_nodes))

        grad = np.empty_like(theta)
        grad[:-1] = -grad_beta
        grad[-1] = -grad_log_sigma
        if theta[-1] < log_sigma_min or theta[-1] > log_sigma_max:
            grad[-1] = 0.0
        return -total_ll, grad

    beta_init = _fit_logistic_irls(y_arr, x_design)
    theta = np.concatenate([beta_init, np.array([math.log(0.5)], dtype=np.float64)])
    dim = theta.size
    inv_h = np.eye(dim, dtype=np.float64)

    f_val, grad = nll_and_grad(theta)
    converged = False
    n_iter = 0

    for it in range(1, max_iter + 1):
        n_iter = it
        grad_norm = float(np.linalg.norm(grad, ord=np.inf))
        if grad_norm < tol:
            converged = True
            break

        direction = -(inv_h @ grad)
        slope = float(np.dot(grad, direction))
        if slope >= 0.0:
            inv_h = np.eye(dim, dtype=np.float64)
            direction = -grad
            slope = float(np.dot(grad, direction))

        step_size = 1.0
        accepted = False
        theta_new = theta
        f_new = f_val
        grad_new = grad
        for _ in range(25):
            cand = theta + step_size * direction
            cand[-1] = float(np.clip(cand[-1], log_sigma_min, log_sigma_max))
            f_cand, g_cand = nll_and_grad(cand)
            if math.isfinite(f_cand) and f_cand <= f_val + 1e-4 * step_size * slope:
                theta_new, f_new, grad_new = cand, f_cand, g_cand
                accepted = True
                break
            step_size *= 0.5

        if not accepted:
            break

        s = theta_new - theta
        yk = grad_new - grad
        theta, f_val, grad = theta_new, f_new, grad_new

        if float(np.linalg.norm(s, ord=np.inf)) < tol:
            converged = True
            break

        sy = float(np.dot(s, yk))
        if sy > 1e-10:
            rho = 1.0 / sy
            eye = np.eye(dim, dtype=np.float64)
            v = eye - rho * np.outer(s, yk)
            inv_h = v @ inv_h @ v.T + rho * np.outer(s, s)
        else:
            inv_h = np.eye(dim, dtype=np.float64)

    # Observed Fisher information via central finite differences of analytic gradient.
    eps = 1e-5
    hess = np.empty((dim, dim), dtype=np.float64)
    for j in range(dim):
        delta = np.zeros(dim, dtype=np.float64)
        delta[j] = eps
        _, g_plus = nll_and_grad(theta + delta)
        _, g_minus = nll_and_grad(theta - delta)
        hess[:, j] = (g_plus - g_minus) / (2.0 * eps)
    hess = 0.5 * (hess + hess.T)
    cov = np.linalg.pinv(hess)
    diag = np.maximum(np.diag(cov[: n_features + 1, : n_features + 1]), 0.0)
    std_errors = tuple(float(math.sqrt(d)) for d in diag)

    fixed = theta[:-1]
    z_scores = tuple(
        float(b / se) if se > 0.0 else math.nan for b, se in zip(fixed, std_errors, strict=True)
    )
    p_values = tuple(
        float(min(1.0, 2.0 * _normal_sf(abs(z)))) if math.isfinite(z) else math.nan
        for z in z_scores
    )

    return MixedEffectsLogisticResult(
        feature_names=names,
        intercept=float(fixed[0]),
        coefficients=tuple(float(v) for v in fixed[1:]),
        std_errors=std_errors,
        z_scores=z_scores,
        p_values=p_values,
        random_intercept_std=float(math.exp(np.clip(theta[-1], log_sigma_min, log_sigma_max))),
        log_likelihood=float(-f_val),
        n_obs=n_obs,
        n_groups=n_groups,
        n_quadrature=n_quadrature,
        converged=converged,
        n_iter=n_iter,
    )
