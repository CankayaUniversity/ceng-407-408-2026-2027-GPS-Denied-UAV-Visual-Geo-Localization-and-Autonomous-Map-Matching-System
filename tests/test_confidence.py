import math
from pathlib import Path

import numpy as np
import pytest

from uav_geoloc.confidence import (
    REJECTION_MESSAGE,
    CalibrationSample,
    ConfidenceCalibrationArtifact,
    ConfidenceEstimator,
    ConfidenceScorerConfig,
    ConfidenceSignals,
    OutageSample,
    calibrate_error_radius,
    calibrate_outage_speed_coeff,
    compute_confidence_score,
    compute_outage_radius,
    predict_error_radius,
    split_conformal_quantile,
)
from uav_geoloc.pose import PoseEstimate, SimilarityTransform
from uav_geoloc.tiling import Tile


def test_confidence_score_exact_values_and_monotonicity() -> None:
    cfg = ConfidenceScorerConfig(
        weight_match_count=0.35,
        weight_inlier_ratio=0.40,
        weight_top2_margin=0.25,
        match_count_scale=100.0,
        top2_margin_scale=20.0,
    )
    # Zero matches always produces 0.0 regardless of other fields.
    assert compute_confidence_score(ConfidenceSignals(0, 1.0, 100.0), cfg) == 0.0

    # At match_count == scale (0.5), inlier_ratio == 0.5, top2_margin == scale (0.5) -> exact 0.5.
    mid = ConfidenceSignals(match_count=100, inlier_ratio=0.5, top2_margin=20.0)
    assert compute_confidence_score(mid, cfg) == pytest.approx(0.5)

    # Exact weighted combination: 0.35*(300/400) + 0.40*0.8 + 0.25*(60/80) = 0.77.
    high = ConfidenceSignals(match_count=300, inlier_ratio=0.8, top2_margin=60.0)
    assert compute_confidence_score(high, cfg) == pytest.approx(0.77)

    # Monotonicity in each signal individually.
    base = compute_confidence_score(mid, cfg)
    assert compute_confidence_score(ConfidenceSignals(150, 0.5, 20.0), cfg) > base
    assert compute_confidence_score(ConfidenceSignals(100, 0.7, 20.0), cfg) > base
    assert compute_confidence_score(ConfidenceSignals(100, 0.5, 40.0), cfg) > base
    assert 0.0 <= compute_confidence_score(ConfidenceSignals(10**6, 1.0, 10**6), cfg) <= 1.0


def test_split_conformal_quantile_exact_finite_sample_math() -> None:
    # n = 9, alpha = 0.10 -> ceil((9 + 1) * 0.90) = 9 -> 9th order statistic (max = 9.0).
    scores_9 = [9.0, 1.0, 5.0, 3.0, 7.0, 2.0, 8.0, 4.0, 6.0]
    assert split_conformal_quantile(scores_9, alpha=0.10) == pytest.approx(9.0)

    # n = 19, alpha = 0.10 -> ceil(20 * 0.90) = 18 -> 18th smallest out of 1..19 is 18.0.
    scores_19 = list(range(1, 20))
    assert split_conformal_quantile(scores_19, alpha=0.10) == pytest.approx(18.0)

    # n = 10, alpha = 0.10 -> ceil(11 * 0.90) = ceil(9.9) = 10 -> 10th smallest is 10.0.
    scores_10 = list(range(1, 11))
    assert split_conformal_quantile(scores_10, alpha=0.10) == pytest.approx(10.0)

    # Too few samples (n = 8 at alpha = 0.10 -> ceil(8.1) = 9 > 8) raises unless allow_infinite.
    with pytest.raises(ValueError, match="at least 9"):
        split_conformal_quantile(list(range(1, 9)), alpha=0.10)
    assert math.isinf(split_conformal_quantile(list(range(1, 9)), alpha=0.10, allow_infinite=True))


def test_calibration_guards_against_test_split_leakage() -> None:
    samples = [CalibrationSample(0.8, float(i)) for i in range(1, 11)]
    with pytest.raises(ValueError, match="validation split"):
        calibrate_error_radius(samples, split="test")
    with pytest.raises(ValueError, match="validation split"):
        calibrate_error_radius(samples, split="dev")

    outages = [OutageSample(f"flight_{i}", 5.0, 2.0, 10.0) for i in range(10)]
    with pytest.raises(ValueError, match="validation split"):
        calibrate_outage_speed_coeff(outages, split="test")


def test_constant_and_score_normalized_conformal_calibration() -> None:
    # 10 accepted samples with confidence=0.5 (9 below threshold ignored) and errors 1..10 m.
    rejected = [CalibrationSample(0.2, 500.0) for _ in range(5)]
    accepted = [CalibrationSample(0.5, float(e)) for e in range(1, 11)]
    samples = rejected + accepted

    # Constant mode: ceil((10 + 1) * 0.9) = 10 -> 10th accepted error = 10.0 m.
    const_art = calibrate_error_radius(
        samples,
        confidence_threshold=0.5,
        alpha=0.10,
        radius_mode="constant",
        split="val",
    )
    assert const_art.num_calibration_samples == 10
    assert const_art.conformal_quantile == pytest.approx(10.0)
    assert predict_error_radius(0.5, const_art) == pytest.approx(10.0)
    assert predict_error_radius(0.9, const_art) == pytest.approx(10.0)

    # Score-normalized mode: nonconformity = error * max(score, 0.1) = [0.5, 1.0, ..., 5.0].
    # q_hat = 5.0; radius(0.5) = 10.0 m, radius(1.0) = 5.0 m (tighter at higher confidence).
    norm_art = calibrate_error_radius(
        samples,
        confidence_threshold=0.5,
        alpha=0.10,
        radius_mode="score_normalized",
        scale_floor=0.1,
        split="val",
    )
    assert norm_art.conformal_quantile == pytest.approx(5.0)
    assert predict_error_radius(0.5, norm_art) == pytest.approx(10.0)
    assert predict_error_radius(1.0, norm_art) == pytest.approx(5.0)


def test_estimator_rejection_and_pose_estimate_integration() -> None:
    artifact = ConfidenceCalibrationArtifact(
        conformal_quantile=6.0,
        confidence_threshold=0.55,
        alpha=0.10,
        radius_mode="score_normalized",
        scale_floor=0.1,
        k_speed_mps=4.5,
    )
    estimator = ConfidenceEstimator(artifact)

    # Below threshold -> rejected with exact standard message and no radius.
    low_signals = ConfidenceSignals(match_count=10, inlier_ratio=0.2, top2_margin=2)
    low_result = estimator.assess(low_signals)
    assert not low_result.accepted
    assert low_result.error_radius_m is None
    assert low_result.message == REJECTION_MESSAGE

    # Build a synthetic Stage 4 PoseEstimate (score == 0.77 >= 0.55 -> accepted).
    sim = SimilarityTransform(
        a=1.0,
        b=0.0,
        tx=0.0,
        ty=0.0,
        scale=1.0,
        rotation_rad=0.0,
        inlier_mask=np.ones(240, dtype=bool),
        inlier_count=240,
        inlier_ratio=0.8,
        mean_inlier_error_px=0.5,
    )
    pose = PoseEstimate(
        x=500100.0,
        y=4400200.0,
        heading_deg=45.0,
        altitude_m=80.0,
        footprint_m=112.0,
        tile=Tile(col=0, row=0, size=224, x=500100.0, y=4400200.0),
        candidate_index=0,
        match_count=300,
        inlier_count=240,
        inlier_ratio=0.8,
        top2_margin=60,
        mean_inlier_error_px=0.5,
        elapsed_s=0.12,
        similarity=sim,
        candidates_evaluated=(),
    )
    ok_result = estimator.assess_pose(pose)
    assert ok_result.accepted
    assert ok_result.message == "ok"
    assert ok_result.confidence_score == pytest.approx(0.77)
    assert ok_result.error_radius_m == pytest.approx(6.0 / 0.77)
    assert estimator.outage_radius(last_error_radius_m=8.0, elapsed_s=4.0) == pytest.approx(26.0)


def test_outage_speed_calibration_and_expansion() -> None:
    # 19 separate validation flights with nonconformity speeds 1..19 m/s.
    # ceil((19 + 1) * 0.90) = 18 -> exact calibrated k_speed = 18.0 m/s.
    outage_samples = [
        OutageSample(
            flight_id=f"val_flight_{i}",
            last_error_radius_m=10.0,
            elapsed_s=2.0,
            true_error_m=10.0 + 2.0 * float(i),
        )
        for i in range(1, 20)
    ]
    k_speed = calibrate_outage_speed_coeff(outage_samples, alpha=0.10, split="val")
    assert k_speed == pytest.approx(18.0)
    assert compute_outage_radius(10.0, elapsed_s=5.0, k_speed_mps=k_speed) == pytest.approx(100.0)

    # Error already covered by r_last produces non-negative 0.0 speed score.
    covered = OutageSample("f_cov", last_error_radius_m=20.0, elapsed_s=3.0, true_error_m=12.0)
    assert covered.nonconformity_speed_mps == 0.0

    # Duplicate flight IDs are rejected by default to enforce flight-level separation.
    dup_samples = [
        OutageSample("same_flight", 10.0, 2.0, 15.0) if i < 2 else outage_samples[i]
        for i in range(10)
    ]
    with pytest.raises(ValueError, match="Duplicate flight_id"):
        calibrate_outage_speed_coeff(dup_samples, alpha=0.10, split="val")


def test_calibration_artifact_json_and_yaml_roundtrip(tmp_path: Path) -> None:
    val_samples = [CalibrationSample(0.8, float(i)) for i in range(1, 20)]
    outage_samples = [OutageSample(f"val_f_{i}", 5.0, 1.0, 5.0 + float(i)) for i in range(1, 20)]
    artifact = calibrate_error_radius(
        val_samples,
        confidence_threshold=0.6,
        alpha=0.10,
        radius_mode="score_normalized",
        split="val",
    ).with_outage_calibration(outage_samples, split="val")

    assert artifact.num_calibration_samples == 19
    assert artifact.num_outage_flights == 19
    assert artifact.k_speed_mps == pytest.approx(18.0)

    json_path = tmp_path / "artifacts" / "confidence_cal.json"
    yaml_path = tmp_path / "artifacts" / "confidence_cal.yaml"
    artifact.save(json_path)
    artifact.save(yaml_path)

    assert ConfidenceCalibrationArtifact.load(json_path) == artifact
    assert ConfidenceCalibrationArtifact.load(yaml_path) == artifact

    with pytest.raises(ValueError, match="Unsupported artifact extension"):
        artifact.save(tmp_path / "bad.txt")
