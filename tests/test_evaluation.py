"""Offline unit tests for localization metrics and paired statistical tests (#28)."""

from __future__ import annotations

import math

import numpy as np
import pytest

import uav_geoloc
from uav_geoloc.evaluation import (
    FrameEvaluationRecord,
    circular_heading_error_deg,
    compute_coverage_accuracy_curve,
    compute_retrieval_recall_by_radius,
    evaluate_records,
    evaluate_stratified,
    fit_mixed_effects_logistic,
    flight_bootstrap_ci,
    holm_bonferroni,
    mcnemar_test,
    relative_altitude_error_pct,
    tost_paired_proportions,
    wilcoxon_signed_rank_test,
    wilson_confidence_interval,
)


def _rec(
    frame_id: str,
    *,
    flight_id: str = "f1",
    truth_x: float = 0.0,
    truth_y: float = 0.0,
    truth_heading_deg: float = 0.0,
    truth_altitude_m: float = 100.0,
    pred_x: float | None = 0.0,
    pred_y: float | None = 0.0,
    pred_heading_deg: float | None = 0.0,
    pred_altitude_m: float | None = 100.0,
    confidence: float | None = 0.9,
    error_radius_m: float | None = 10.0,
    runtime_s: float = 0.1,
    is_outage: bool = False,
    terrain: str | None = "urban",
    condition: str | None = "clear",
    search_radius_m: float | None = None,
    retrieved_hit: bool | None = None,
) -> FrameEvaluationRecord:
    return FrameEvaluationRecord(
        frame_id=frame_id,
        flight_id=flight_id,
        truth_x=truth_x,
        truth_y=truth_y,
        truth_heading_deg=truth_heading_deg,
        truth_altitude_m=truth_altitude_m,
        pred_x=pred_x,
        pred_y=pred_y,
        pred_heading_deg=pred_heading_deg,
        pred_altitude_m=pred_altitude_m,
        confidence=confidence,
        error_radius_m=error_radius_m,
        runtime_s=runtime_s,
        is_outage=is_outage,
        terrain=terrain,
        condition=condition,
        search_radius_m=search_radius_m,
        retrieved_hit=retrieved_hit,
    )


class TestAngleAndAltitudeErrors:
    @pytest.mark.parametrize(
        ("pred", "truth", "expected"),
        [
            (0.0, 0.0, 0.0),
            (359.0, 1.0, 2.0),
            (1.0, 359.0, 2.0),
            (0.0, 360.0, 0.0),
            (180.0, 0.0, 180.0),
            (270.0, 90.0, 180.0),
            (350.0, 20.0, 30.0),
            (-10.0, 10.0, 20.0),
            (725.0, 355.0, 10.0),
        ],
    )
    def test_circular_heading_error_wrap(self, pred: float, truth: float, expected: float) -> None:
        assert circular_heading_error_deg(pred, truth) == pytest.approx(expected, abs=1e-12)

    def test_relative_altitude_error_pct(self) -> None:
        assert relative_altitude_error_pct(110.0, 100.0) == pytest.approx(10.0)
        assert relative_altitude_error_pct(90.0, 100.0) == pytest.approx(10.0)
        assert relative_altitude_error_pct(50.0, 200.0) == pytest.approx(75.0)

    def test_relative_altitude_error_rejects_nonpositive_truth(self) -> None:
        with pytest.raises(ValueError, match="positive"):
            relative_altitude_error_pct(100.0, 0.0)
        with pytest.raises(ValueError, match="positive"):
            relative_altitude_error_pct(100.0, -50.0)


class TestLocalizationMetrics:
    def test_evaluate_records_exact_values(self) -> None:
        records = [
            # Error 3 m (3-4-5 triangle scaled by 0.6), heading err 2 deg (wrap), alt err 5%
            _rec(
                "1",
                pred_x=3.0,
                pred_y=0.0,
                truth_heading_deg=1.0,
                pred_heading_deg=359.0,
                truth_altitude_m=100.0,
                pred_altitude_m=105.0,
                error_radius_m=5.0,
                runtime_s=0.1,
                search_radius_m=50.0,
                retrieved_hit=True,
            ),
            # Error 8 m, heading err 10 deg, alt err 10%, radius 6 m (miss!)
            _rec(
                "2",
                pred_x=0.0,
                pred_y=8.0,
                truth_heading_deg=10.0,
                pred_heading_deg=20.0,
                truth_altitude_m=100.0,
                pred_altitude_m=90.0,
                error_radius_m=6.0,
                runtime_s=0.2,
                search_radius_m=50.0,
                retrieved_hit=False,
            ),
            # Error 20 m, outage frame covered by radius 25 m
            _rec(
                "3",
                pred_x=12.0,
                pred_y=16.0,
                truth_heading_deg=90.0,
                pred_heading_deg=80.0,
                truth_altitude_m=200.0,
                pred_altitude_m=210.0,
                error_radius_m=25.0,
                runtime_s=0.3,
                is_outage=True,
                search_radius_m=100.0,
                retrieved_hit=True,
            ),
            # Error 40 m, outage frame NOT covered by radius 30 m
            _rec(
                "4",
                pred_x=40.0,
                pred_y=0.0,
                truth_heading_deg=0.0,
                pred_heading_deg=30.0,
                truth_altitude_m=100.0,
                pred_altitude_m=120.0,
                error_radius_m=30.0,
                runtime_s=0.4,
                is_outage=True,
                search_radius_m=100.0,
                retrieved_hit=True,
            ),
            # Abstained frame
            _rec(
                "5",
                pred_x=None,
                pred_y=None,
                pred_heading_deg=None,
                pred_altitude_m=None,
                confidence=0.1,
                error_radius_m=None,
                runtime_s=0.5,
                search_radius_m=100.0,
                retrieved_hit=False,
            ),
        ]

        m = evaluate_records(records)

        assert m.total_frames == 5
        assert m.localized_frames == 4
        assert m.coverage_rate == pytest.approx(0.8)

        # Success rates over ALL 5 frames
        assert m.success_rates[5.0] == pytest.approx(1 / 5)
        assert m.success_rates[10.0] == pytest.approx(2 / 5)
        assert m.success_rates[25.0] == pytest.approx(3 / 5)
        assert m.success_rates[50.0] == pytest.approx(4 / 5)

        # Conditional success rates over the 4 localized frames
        assert m.conditional_success_rates[5.0] == pytest.approx(1 / 4)
        assert m.conditional_success_rates[10.0] == pytest.approx(2 / 4)
        assert m.conditional_success_rates[25.0] == pytest.approx(3 / 4)
        assert m.conditional_success_rates[50.0] == pytest.approx(4 / 4)

        # Position errors: [3, 8, 20, 40] -> mean 17.75, median 14.0
        assert m.mean_position_error_m == pytest.approx(17.75)
        assert m.median_position_error_m == pytest.approx(14.0)

        # Heading errors: [2, 10, 10, 30] -> mean 13.0, median 10.0
        assert m.mean_heading_error_deg == pytest.approx(13.0)
        assert m.median_heading_error_deg == pytest.approx(10.0)

        # Relative altitude errors: [5, 10, 5, 20] -> mean 10.0, median 7.5
        assert m.mean_relative_altitude_error_pct == pytest.approx(10.0)
        assert m.median_relative_altitude_error_pct == pytest.approx(7.5)

        # Runtimes: [0.1, 0.2, 0.3, 0.4, 0.5] -> mean 0.3, median 0.3
        assert m.mean_runtime_s == pytest.approx(0.3)
        assert m.median_runtime_s == pytest.approx(0.3)

        # 90% error-radius empirical coverage: frames 1 and 3 covered -> 2/4 = 0.5
        assert m.error_radius_coverage_90 == pytest.approx(0.5)

        # Outage coverage: frames 3 (covered) and 4 (missed) -> 1/2 = 0.5
        assert m.outage_frames == 2
        assert m.outage_coverage_rate == pytest.approx(0.5)

        # Retrieval recall across R: 50m -> 1/2, 100m -> 2/3
        assert m.retrieval_recall_by_radius[50.0] == pytest.approx(0.5)
        assert m.retrieval_recall_by_radius[100.0] == pytest.approx(2 / 3)

    def test_evaluate_records_all_abstained(self) -> None:
        records = [_rec("1", pred_x=None, pred_y=None, pred_heading_deg=None, pred_altitude_m=None)]
        m = evaluate_records(records)
        assert m.localized_frames == 0
        assert m.coverage_rate == 0.0
        assert m.mean_position_error_m is None
        assert m.median_position_error_m is None
        assert m.error_radius_coverage_90 is None
        assert m.outage_coverage_rate is None
        assert all(v == 0.0 for v in m.success_rates.values())
        assert all(v == 0.0 for v in m.conditional_success_rates.values())

    def test_evaluate_records_rejects_empty(self) -> None:
        with pytest.raises(ValueError, match="non-empty"):
            evaluate_records([])

    def test_compute_retrieval_recall_by_radius(self) -> None:
        recall = compute_retrieval_recall_by_radius(
            [100.0, 50.0, 100.0, 50.0, math.inf],
            [True, True, False, True, True],
        )
        assert recall == {50.0: 1.0, 100.0: 0.5, math.inf: 1.0}


class TestWilsonAndBootstrap:
    def test_wilson_exact_reference_values(self) -> None:
        # k=0, n=10, 95%: z=1.959963984540054, z^2=3.841458820694124
        # lower=0, upper=z^2/(n+z^2) = 3.841458820694124 / 13.841458820694124
        w0 = wilson_confidence_interval(0, 10)
        assert w0.estimate == 0.0
        assert w0.lower == 0.0
        assert w0.upper == pytest.approx(0.2775327999, abs=1e-7)

        # k=10, n=10, 95%: symmetric to k=0
        w1 = wilson_confidence_interval(10, 10)
        assert w1.estimate == 1.0
        assert w1.lower == pytest.approx(1.0 - 0.2775327999, abs=1e-7)
        assert w1.upper == 1.0

        # k=50, n=100, 95%: classical reference [0.4038315, 0.5961685]
        w50 = wilson_confidence_interval(50, 100)
        assert w50.estimate == pytest.approx(0.5)
        assert w50.lower == pytest.approx(0.4038315, abs=1e-6)
        assert w50.upper == pytest.approx(0.5961685, abs=1e-6)

        # k=80, n=100, 95%: analytical Wilson [0.7111708344, 0.8666330667]
        w80 = wilson_confidence_interval(80, 100)
        assert w80.estimate == pytest.approx(0.8)
        assert w80.lower == pytest.approx(0.7111708344, abs=1e-7)
        assert w80.upper == pytest.approx(0.8666330667, abs=1e-7)

    def test_wilson_invalid_inputs(self) -> None:
        with pytest.raises(ValueError, match="positive"):
            wilson_confidence_interval(0, 0)
        with pytest.raises(ValueError, match="range"):
            wilson_confidence_interval(11, 10)
        with pytest.raises(ValueError, match="confidence"):
            wilson_confidence_interval(5, 10, confidence=1.0)

    def test_flight_bootstrap_ci_reproducible_and_respects_clusters(self) -> None:
        records = [_rec(f"f1_{i}", flight_id="f1", pred_x=0.0, pred_y=0.0) for i in range(5)] + [
            _rec(f"f2_{i}", flight_id="f2", pred_x=100.0, pred_y=0.0) for i in range(5)
        ]

        def succ25(batch: list[FrameEvaluationRecord]) -> float:
            return evaluate_records(batch).success_rates[25.0]

        ci1 = flight_bootstrap_ci(records, succ25, n_boot=500, seed=42)
        ci2 = flight_bootstrap_ci(records, succ25, n_boot=500, seed=42)
        assert ci1 == ci2
        assert ci1.n_flights == 2
        assert ci1.estimate == pytest.approx(0.5)
        assert ci1.lower == pytest.approx(0.0)
        assert ci1.upper == pytest.approx(1.0)


class TestMcNemar:
    def test_mcnemar_known_table(self) -> None:
        # Table: n11=40, n10=12, n01=2, n00=6
        # chi2_cc = (|2 - 12| - 1)^2 / 14 = 81 / 14 = 5.7857142857
        # p_chi2_cc = erfc(sqrt(5.7857142857 / 2)) = 0.016156934
        # exact binomial p (two-sided, k=2, n=14) = 2 * (1 + 14 + 91) / 2^14 = 212 / 16384
        a = [True] * 40 + [True] * 12 + [False] * 2 + [False] * 6
        b = [True] * 40 + [False] * 12 + [True] * 2 + [False] * 6

        res = mcnemar_test(a, b, alpha=0.05)
        assert (res.n11, res.n10, res.n01, res.n00) == (40, 12, 2, 6)
        assert res.statistic_chi2_cc == pytest.approx(81.0 / 14.0, abs=1e-12)
        assert res.p_value_chi2_cc == pytest.approx(0.016156934, abs=1e-6)
        assert res.p_value_exact == pytest.approx(212.0 / 16384.0, abs=1e-12)
        assert res.rejected_exact is True
        assert res.rejected_chi2_cc is True

    def test_mcnemar_zero_discordant(self) -> None:
        res = mcnemar_test([True, False, True], [True, False, True])
        assert res.statistic_chi2_cc == 0.0
        assert res.p_value_chi2_cc == 1.0
        assert res.p_value_exact == 1.0
        assert res.rejected_exact is False


class TestWilcoxon:
    def test_wilcoxon_exact_small_sample(self) -> None:
        # Differences d = [1, 2, 3, 4, 5, 6, 7, 8] -> W+ = 36, W- = 0, n = 8
        # Two-sided exact p = 2 / 2^8 = 2 / 256 = 0.0078125
        a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        b = [0.0] * 8
        res = wilcoxon_signed_rank_test(a, b, alpha=0.05)
        assert res.method == "exact"
        assert res.n_nonzero == 8
        assert res.statistic_w_pos == pytest.approx(36.0)
        assert res.statistic_w_neg == pytest.approx(0.0)
        assert res.statistic_w == pytest.approx(0.0)
        assert res.p_value == pytest.approx(2.0 / 256.0, abs=1e-12)
        assert res.rejected is True

    def test_wilcoxon_drops_zeros_and_handles_ties_approx(self) -> None:
        # Differences after dropping zeros: [2, 2, 4, 6, -2, 8] -> n=6
        # |d|: [2, 2, 2, 4, 6, 8] -> ranks: [2, 2, 2, 4, 5, 6]
        # W+ = 2 + 2 + 4 + 5 + 6 = 19, W- = 2 -> W = 2
        # mu = 6*7/4 = 10.5
        # var = 6*7*13/24 - (3^3 - 3)/48 = 22.75 - 0.5 = 22.25
        # |W - mu| - 0.5 = 8.0, z = 8.0 / sqrt(22.25)
        d = [0.0, 2.0, 2.0, 4.0, 6.0, -2.0, 8.0, 0.0]
        res = wilcoxon_signed_rank_test(d, [0.0] * len(d), method="auto")
        assert res.method == "approx"
        assert res.n_total == 8
        assert res.n_nonzero == 6
        assert res.statistic_w_pos == pytest.approx(19.0)
        assert res.statistic_w_neg == pytest.approx(2.0)
        assert res.statistic_w == pytest.approx(2.0)
        expected_z = 8.0 / math.sqrt(22.25)
        expected_p = math.erfc(expected_z / math.sqrt(2.0))
        assert res.z_score == pytest.approx(expected_z, abs=1e-10)
        assert res.p_value == pytest.approx(expected_p, abs=1e-10)

    def test_wilcoxon_all_zero_differences(self) -> None:
        res = wilcoxon_signed_rank_test([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
        assert res.n_nonzero == 0
        assert res.p_value == 1.0
        assert res.rejected is False


class TestHolmAndTOST:
    def test_holm_bonferroni_exact_adjusted_values(self) -> None:
        # Unsorted raw p-values: [0.04, 0.005, 0.02, 0.30]
        # Sorted order: (1: 0.005), (2: 0.02), (0: 0.04), (3: 0.30)
        # Multipliers:   4*0.005=0.02, 3*0.02=0.06, 2*0.04=0.08, 1*0.30=0.30
        res = holm_bonferroni(
            [0.04, 0.005, 0.02, 0.30],
            alpha=0.05,
            labels=["c", "a", "b", "d"],
        )
        assert res.adjusted_p_values == pytest.approx((0.08, 0.02, 0.06, 0.30))
        assert res.rejected == (False, True, False, False)
        assert res.labels == ("c", "a", "b", "d")

    def test_holm_monotonicity_and_capping(self) -> None:
        # Sorted: [0.01, 0.015, 0.5]
        # 3*0.01 = 0.03, 2*0.015 = 0.03 (monotone max), 1*0.5 = 0.5
        res = holm_bonferroni([0.015, 0.8, 0.01], alpha=0.05)
        assert res.adjusted_p_values == pytest.approx((0.03, 0.8, 0.03))
        res_cap = holm_bonferroni([0.4, 0.6], alpha=0.05)
        assert res_cap.adjusted_p_values == pytest.approx((0.8, 0.8))
        assert all(p <= 1.0 for p in res_cap.adjusted_p_values)

    def test_tost_paired_proportions_equivalent(self) -> None:
        # 1000 paired frames, 800 both pass, 190 both fail, 5 A-only, 5 B-only
        # diff = 0.0, var(d_i) = 10/1000 = 0.01, se = sqrt(0.01 / 1000) = sqrt(1e-5)
        a = [True] * 800 + [True] * 5 + [False] * 5 + [False] * 190
        b = [True] * 800 + [False] * 5 + [True] * 5 + [False] * 190
        res = tost_paired_proportions(a, b, margin=0.05, alpha=0.05)
        assert res.diff == pytest.approx(0.0)
        assert res.se == pytest.approx(math.sqrt(1e-5), abs=1e-12)
        assert res.equivalent is True
        assert res.p_value < 1e-10
        assert res.ci_lower > -0.05
        assert res.ci_upper < 0.05

    def test_tost_paired_proportions_not_equivalent(self) -> None:
        # Strong 20 pp difference exceeds 5 pp margin
        a = [True] * 80 + [False] * 20
        b = [True] * 60 + [False] * 40
        res = tost_paired_proportions(a, b, margin=0.05, alpha=0.05)
        assert res.diff == pytest.approx(0.2)
        assert res.equivalent is False
        assert res.p_value > 0.99

    def test_tost_paired_proportions_zero_variance(self) -> None:
        res = tost_paired_proportions([True, False], [True, False], margin=0.05)
        assert res.se == 0.0
        assert res.equivalent is True
        assert res.p_value == 0.0


class TestStratifiedAndCurves:
    def test_evaluate_stratified_by_terrain_condition_and_altitude(self) -> None:
        records = [
            _rec("1", terrain="urban", condition="clear", truth_altitude_m=60.0, pred_x=2.0),
            _rec("2", terrain="urban", condition="noisy", truth_altitude_m=120.0, pred_x=20.0),
            _rec("3", terrain="rural", condition="clear", truth_altitude_m=180.0, pred_x=40.0),
        ]

        by_terrain = evaluate_stratified(records, group_by="terrain")
        assert set(by_terrain) == {"rural", "urban"}
        assert by_terrain["urban"].total_frames == 2
        assert by_terrain["rural"].total_frames == 1

        by_cond = evaluate_stratified(records, group_by="condition")
        assert set(by_cond) == {"clear", "noisy"}
        assert by_cond["clear"].total_frames == 2

        by_alt = evaluate_stratified(
            records,
            group_by="altitude",
            altitude_bins=[50.0, 100.0, 150.0, 200.0],
        )
        assert set(by_alt) == {"[50, 100)", "[100, 150)", "[150, 200]"}
        assert by_alt["[50, 100)"].success_rates[5.0] == pytest.approx(1.0)
        assert by_alt["[100, 150)"].success_rates[25.0] == pytest.approx(1.0)

    def test_coverage_accuracy_curve_exact(self) -> None:
        records = [
            _rec("1", confidence=0.9, pred_x=5.0, error_radius_m=10.0),  # hit @ 25m
            _rec("2", confidence=0.7, pred_x=20.0, error_radius_m=15.0),  # hit @ 25m, radius miss
            _rec("3", confidence=0.4, pred_x=40.0, error_radius_m=50.0),  # miss @ 25m, radius hit
            _rec("4", confidence=0.1, pred_x=None, pred_y=None, error_radius_m=None),  # abstained
        ]
        curve = compute_coverage_accuracy_curve(
            records,
            success_threshold_m=25.0,
            thresholds=[0.2, 0.5, 0.8, 0.95],
        )
        assert len(curve) == 4
        # threshold 0.2 -> frames 1,2,3 covered (3/4), 2/3 hit @25m
        assert curve[0].coverage == pytest.approx(0.75)
        assert curve[0].selective_accuracy == pytest.approx(2 / 3)
        assert curve[0].overall_accuracy == pytest.approx(0.5)
        assert curve[0].error_radius_coverage == pytest.approx(2 / 3)
        # threshold 0.8 -> frame 1 covered (1/4), 1/1 hit
        assert curve[2].coverage == pytest.approx(0.25)
        assert curve[2].selective_accuracy == pytest.approx(1.0)
        # threshold 0.95 -> nothing covered
        assert curve[3].coverage == 0.0
        assert curve[3].selective_accuracy is None


class TestMixedEffectsLogistic:
    def test_recovers_fixed_effect_and_random_intercept(self) -> None:
        rng = np.random.default_rng(12345)
        n_groups = 30
        obs_per_group = 40
        true_intercept = -0.3
        true_beta = 1.4
        true_sigma = 0.9

        u = rng.normal(0.0, true_sigma, size=n_groups)
        groups = np.repeat(np.arange(n_groups), obs_per_group)
        x = rng.normal(0.0, 1.0, size=(n_groups * obs_per_group, 1))
        eta = true_intercept + true_beta * x[:, 0] + u[groups]
        probs = 1.0 / (1.0 + np.exp(-eta))
        y = (rng.random(size=probs.shape) < probs).astype(np.float64)

        fit = fit_mixed_effects_logistic(
            y,
            x,
            groups,
            feature_names=("x1",),
            n_quadrature=21,
        )
        assert fit.converged is True
        assert fit.n_obs == n_groups * obs_per_group
        assert fit.n_groups == n_groups
        assert fit.feature_names == ("x1",)
        assert fit.intercept == pytest.approx(true_intercept, abs=0.35)
        assert fit.coefficients[0] == pytest.approx(true_beta, abs=0.25)
        assert fit.random_intercept_std == pytest.approx(true_sigma, abs=0.35)
        assert fit.std_errors[1] > 0.0
        assert fit.p_values[1] < 1e-6

    def test_public_exports(self) -> None:
        for name in (
            "BootstrapInterval",
            "CoverageAccuracyPoint",
            "FrameEvaluationRecord",
            "HolmResult",
            "LocalizationMetrics",
            "McNemarResult",
            "MixedEffectsLogisticResult",
            "TOSTResult",
            "WilcoxonResult",
            "WilsonInterval",
            "circular_heading_error_deg",
            "compute_coverage_accuracy_curve",
            "compute_retrieval_recall_by_radius",
            "evaluate_records",
            "evaluate_stratified",
            "fit_mixed_effects_logistic",
            "flight_bootstrap_ci",
            "holm_bonferroni",
            "mcnemar_test",
            "relative_altitude_error_pct",
            "tost_paired_proportions",
            "wilcoxon_signed_rank_test",
            "wilson_confidence_interval",
        ):
            assert hasattr(uav_geoloc, name), f"Missing export: {name}"
