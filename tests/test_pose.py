"""Exact-value unit tests for Stage 4 RoMa dense matching and 4-DoF pose estimation."""

from __future__ import annotations

import importlib.util
import math
import sys
import types
from typing import Any

import numpy as np
import pytest

from uav_geoloc.pose import (
    CandidateTile,
    DenseMatchResult,
    RoMaMatcher,
    estimate_pose_from_candidates,
    extract_4dof_pose,
    fit_similarity_ransac,
)
from uav_geoloc.tiling import Tile, ground_footprint_m

UTM_NORTH_UP = (0.5, 0.0, 500000.0, 0.0, -0.5, 4400000.0)


def _exact_correspondences(
    tile: Tile,
    transform: tuple[float, ...],
    east: float,
    north: float,
    heading_deg: float,
    altitude_m: float,
    fov_deg: float,
    query_size: int = 224,
    *,
    prior_heading_deg: float = 0.0,
    n_points: int = 60,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate exact query->tile pixel correspondences matching ``synthetic.render_frame``."""
    rng = np.random.default_rng(seed)
    query_pts = rng.uniform(10.0, query_size - 10.0, size=(n_points, 2))

    footprint_m = ground_footprint_m(altitude_m, fov_deg)
    g_q = footprint_m / query_size
    centre = (query_size - 1) / 2.0

    # Residual heading remaining in the query after optional north alignment.
    residual_rad = math.radians(heading_deg - prior_heading_deg)
    right = (query_pts[:, 0] - centre) * g_q
    forward = -(query_pts[:, 1] - centre) * g_q

    e_world = east + right * math.cos(residual_rad) + forward * math.sin(residual_rad)
    n_world = north - right * math.sin(residual_rad) + forward * math.cos(residual_rad)

    ta, tb, tc, td, te, tf = transform
    det = ta * te - tb * td
    map_col = (te * (e_world - tc) - tb * (n_world - tf)) / det
    map_row = (-td * (e_world - tc) + ta * (n_world - tf)) / det

    tile_u = map_col - tile.col - 0.5
    tile_v = map_row - tile.row - 0.5
    tile_pts = np.stack([tile_u, tile_v], axis=-1)
    return query_pts, tile_pts


def test_fit_similarity_ransac_exact_clean() -> None:
    rng = np.random.default_rng(42)
    src = rng.uniform(0.0, 200.0, size=(40, 2))
    scale = 1.35
    theta = math.radians(28.0)
    a = scale * math.cos(theta)
    b = scale * math.sin(theta)
    tx, ty = 14.5, -22.25
    dst = np.stack([a * src[:, 0] - b * src[:, 1] + tx, b * src[:, 0] + a * src[:, 1] + ty], axis=1)

    sim = fit_similarity_ransac(src, dst, inlier_threshold_px=1.0, seed=0)
    assert sim is not None
    assert sim.inlier_count == 40
    assert sim.inlier_ratio == pytest.approx(1.0)
    assert sim.scale == pytest.approx(scale, rel=1e-6)
    assert sim.rotation_rad == pytest.approx(theta, abs=1e-6)
    assert sim.tx == pytest.approx(tx, abs=1e-5)
    assert sim.ty == pytest.approx(ty, abs=1e-5)
    assert sim.mean_inlier_error_px < 1e-6


def test_fit_similarity_ransac_rejects_outliers() -> None:
    rng = np.random.default_rng(7)
    n_inliers, n_outliers = 50, 35
    src_in = rng.uniform(10.0, 210.0, size=(n_inliers, 2))
    scale = 0.8
    theta = math.radians(-55.0)
    a, b = scale * math.cos(theta), scale * math.sin(theta)
    tx, ty = 30.0, 45.0
    dst_in = np.stack(
        [a * src_in[:, 0] - b * src_in[:, 1] + tx, b * src_in[:, 0] + a * src_in[:, 1] + ty],
        axis=1,
    )

    src_out = rng.uniform(0.0, 224.0, size=(n_outliers, 2))
    dst_out = rng.uniform(0.0, 224.0, size=(n_outliers, 2))
    src = np.vstack([src_in, src_out])
    dst = np.vstack([dst_in, dst_out])

    sim = fit_similarity_ransac(src, dst, inlier_threshold_px=2.0, max_trials=600, seed=3)
    assert sim is not None
    assert sim.inlier_count >= n_inliers
    assert sim.scale == pytest.approx(scale, abs=1e-3)
    assert sim.rotation_rad == pytest.approx(theta, abs=1e-3)
    assert sim.tx == pytest.approx(tx, abs=1e-2)
    assert sim.ty == pytest.approx(ty, abs=1e-2)


def test_fit_similarity_ransac_certainty_filter_and_degenerate_inputs() -> None:
    src = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [10.0, 10.0], [5.0, 5.0]])
    dst = src + np.array([4.0, -3.0])
    dst[4] = np.array([999.0, -999.0])
    cert = np.array([0.9, 0.9, 0.9, 0.9, 0.1])

    sim = fit_similarity_ransac(src, dst, certainties=cert, min_certainty=0.5, min_inliers=4)
    assert sim is not None
    assert sim.inlier_count == 4
    assert sim.inlier_ratio == pytest.approx(1.0)
    assert not sim.inlier_mask[4]

    # Too few points -> None
    assert fit_similarity_ransac(src[:2], dst[:2], min_inliers=4) is None

    with pytest.raises(ValueError, match="matching shape"):
        fit_similarity_ransac(src, dst[:3])


@pytest.mark.parametrize("heading_deg", [0.0, 37.5, 90.0, 180.0, 270.0, 355.0])
@pytest.mark.parametrize("altitude_m", [60.0, 80.0, 120.0])
def test_extract_4dof_pose_exact_recovery(heading_deg: float, altitude_m: float) -> None:
    tile = Tile(col=100, row=200, size=240, x=500110.0, y=4399840.0)
    east, north, fov_deg = 500123.5, 4399832.25, 70.0
    query_size = 224

    q_pts, t_pts = _exact_correspondences(
        tile, UTM_NORTH_UP, east, north, heading_deg, altitude_m, fov_deg, query_size=query_size
    )
    sim = fit_similarity_ransac(q_pts, t_pts, inlier_threshold_px=1.0, seed=0)
    assert sim is not None

    x, y, est_heading, est_alt, est_footprint = extract_4dof_pose(
        sim, tile, UTM_NORTH_UP, query_shape=(query_size, query_size), fov_deg=fov_deg
    )
    assert x == pytest.approx(east, abs=1e-4)
    assert y == pytest.approx(north, abs=1e-4)
    # Angular wrap-safe comparison
    ang_diff = (est_heading - heading_deg + 180.0) % 360.0 - 180.0
    assert abs(ang_diff) < 1e-4
    assert est_alt == pytest.approx(altitude_m, rel=1e-5)
    assert est_footprint == pytest.approx(ground_footprint_m(altitude_m, fov_deg), rel=1e-5)


def test_extract_4dof_pose_with_prior_north_alignment_wrap() -> None:
    tile = Tile(col=0, row=0, size=240, x=500060.0, y=4399940.0)
    east, north, true_heading, prior_heading = 500065.0, 4399935.0, 15.0, 350.0
    altitude_m, fov_deg = 80.0, 70.0

    q_pts, t_pts = _exact_correspondences(
        tile,
        UTM_NORTH_UP,
        east,
        north,
        true_heading,
        altitude_m,
        fov_deg,
        prior_heading_deg=prior_heading,
    )
    sim = fit_similarity_ransac(q_pts, t_pts, inlier_threshold_px=1.0, seed=0)
    assert sim is not None

    x, y, est_heading, est_alt, _ = extract_4dof_pose(
        sim,
        tile,
        UTM_NORTH_UP,
        query_shape=(224, 224),
        fov_deg=fov_deg,
        prior_heading_deg=prior_heading,
    )
    assert x == pytest.approx(east, abs=1e-4)
    assert y == pytest.approx(north, abs=1e-4)
    assert est_heading == pytest.approx(true_heading, abs=1e-4)
    assert est_alt == pytest.approx(altitude_m, rel=1e-5)


class _StubDenseMatcher:
    """Deterministic stub returning pre-configured correspondences per tile id."""

    def __init__(self, responses: dict[int, DenseMatchResult]) -> None:
        self.responses = responses
        self.calls: list[int] = []

    def match(self, query_rgb: np.ndarray, tile_rgb: np.ndarray) -> DenseMatchResult:
        tile_id = int(tile_rgb[0, 0, 0])
        self.calls.append(tile_id)
        return self.responses[tile_id]


def test_estimate_pose_from_candidates_selects_best_and_limits_top_k() -> None:
    tile0 = Tile(col=0, row=0, size=240, x=500060.0, y=4399940.0)
    tile1 = Tile(col=120, row=120, size=240, x=500120.0, y=4399880.0)
    tile2 = Tile(col=240, row=240, size=240, x=500180.0, y=4399820.0)
    tile3 = Tile(col=360, row=360, size=240, x=500240.0, y=4399760.0)

    east, north, heading, altitude, fov = 500128.0, 4399875.0, 125.0, 90.0, 70.0
    q_good, t_good = _exact_correspondences(
        tile1, UTM_NORTH_UP, east, north, heading, altitude, fov, n_points=40, seed=1
    )
    # Candidate 0 has only 12 inliers + 28 outliers; candidate 1 has 40 inliers.
    rng = np.random.default_rng(99)
    q_weak, t_weak = _exact_correspondences(
        tile0, UTM_NORTH_UP, 500060.0, 4399940.0, 0.0, 90.0, fov, n_points=12, seed=2
    )
    q_weak_all = np.vstack([q_weak, rng.uniform(0, 224, (28, 2))])
    t_weak_all = np.vstack([t_weak, rng.uniform(0, 240, (28, 2))])

    # Candidate 2 is pure random noise (fails RANSAC).
    q_noise = rng.uniform(0, 224, (30, 2))
    t_noise = rng.uniform(0, 240, (30, 2))

    matcher = _StubDenseMatcher(
        {
            0: DenseMatchResult(q_weak_all, t_weak_all, np.ones(len(q_weak_all))),
            1: DenseMatchResult(q_good, t_good, np.ones(len(q_good))),
            2: DenseMatchResult(q_noise, t_noise, np.ones(len(q_noise))),
            3: DenseMatchResult(q_good, t_good, np.ones(len(q_good))),
        }
    )

    candidates = [
        CandidateTile(tile=t, image=np.full((240, 240, 3), i, dtype=np.uint8))
        for i, t in enumerate([tile0, tile1, tile2, tile3])
    ]
    query = np.zeros((224, 224, 3), dtype=np.uint8)

    est = estimate_pose_from_candidates(
        query, candidates, UTM_NORTH_UP, fov_deg=fov, matcher=matcher, top_k=3, seed=0
    )
    assert est is not None
    # Must evaluate only top_k=3 candidates (never tile 3).
    assert matcher.calls == [0, 1, 2]
    assert est.candidate_index == 1
    assert est.tile == tile1
    assert est.inlier_count == 40
    assert est.top2_margin == 40 - 12
    assert est.x == pytest.approx(east, abs=1e-4)
    assert est.y == pytest.approx(north, abs=1e-4)
    assert est.heading_deg == pytest.approx(heading, abs=1e-4)
    assert est.altitude_m == pytest.approx(altitude, rel=1e-5)
    assert est.elapsed_s >= 0.0
    assert len(est.candidates_evaluated) == 3


def test_estimate_pose_validation_and_no_valid_candidate() -> None:
    tile = Tile(col=0, row=0, size=100, x=500025.0, y=4399975.0)
    cand = CandidateTile(tile=tile, image=np.zeros((100, 100, 3), dtype=np.uint8))
    query = np.zeros((64, 64, 3), dtype=np.uint8)
    empty_matcher = _StubDenseMatcher(
        {0: DenseMatchResult(np.zeros((2, 2)), np.zeros((2, 2)), np.ones(2))}
    )

    assert (
        estimate_pose_from_candidates(
            query, [cand], UTM_NORTH_UP, fov_deg=70.0, matcher=empty_matcher, top_k=1
        )
        is None
    )

    with pytest.raises(ValueError, match="top_k"):
        estimate_pose_from_candidates(
            query, [cand], UTM_NORTH_UP, fov_deg=70.0, matcher=empty_matcher, top_k=4
        )

    with pytest.raises(ValueError, match="non-empty"):
        estimate_pose_from_candidates(
            query, [], UTM_NORTH_UP, fov_deg=70.0, matcher=empty_matcher, top_k=1
        )


def test_roma_matcher_adapter_with_injected_model() -> None:
    tile = Tile(col=50, row=50, size=240, x=500085.0, y=4399915.0)
    east, north, heading, altitude, fov = 500090.0, 4399910.0, 42.0, 80.0, 70.0
    q_pts, t_pts = _exact_correspondences(
        tile, UTM_NORTH_UP, east, north, heading, altitude, fov, n_points=30, seed=5
    )

    class _FakeRoMaModel:
        def match(self, im_a: Any, im_b: Any, device: str = "cpu") -> tuple[np.ndarray, np.ndarray]:
            return np.zeros((1, 1)), np.ones(len(q_pts))

        def sample(
            self, warp: Any, certainty: Any, num: int = 2000
        ) -> tuple[np.ndarray, np.ndarray]:
            assert num == 64
            return np.zeros((len(q_pts), 4)), np.full(len(q_pts), 0.95)

        def to_pixel_coordinates(
            self, matches: Any, h_a: int, w_a: int, h_b: int, w_b: int
        ) -> tuple[np.ndarray, np.ndarray]:
            assert (h_a, w_a, h_b, w_b) == (224, 224, 240, 240)
            return q_pts, t_pts

    matcher = RoMaMatcher(variant="outdoor", num_samples=64, model=_FakeRoMaModel())
    query = np.zeros((224, 224, 3), dtype=np.uint8)
    cand = CandidateTile(tile=tile, image=np.zeros((240, 240, 3), dtype=np.uint8))

    est = estimate_pose_from_candidates(
        query, [cand], UTM_NORTH_UP, fov_deg=fov, matcher=matcher, top_k=1
    )
    assert est is not None
    assert est.x == pytest.approx(east, abs=1e-4)
    assert est.y == pytest.approx(north, abs=1e-4)
    assert est.heading_deg == pytest.approx(heading, abs=1e-4)
    assert est.altitude_m == pytest.approx(altitude, rel=1e-5)

    with pytest.raises(ValueError, match="num_samples"):
        RoMaMatcher(num_samples=1, model=_FakeRoMaModel())


@pytest.mark.parametrize("installed", [False, True])
def test_roma_uses_the_compiled_correlation_only_if_installed(
    monkeypatch: pytest.MonkeyPatch, installed: bool
) -> None:
    calls: list[dict[str, object]] = []

    def load(**kwargs: object) -> object:
        calls.append(kwargs)
        return object()

    romatch = types.ModuleType("romatch")
    romatch.roma_outdoor = romatch.roma_indoor = load  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "romatch", romatch)
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: object() if installed and name == "local_corr" else None,
    )
    RoMaMatcher(device="cpu")
    assert calls == [{"device": "cpu", "use_custom_corr": installed}]
