import numpy as np
import pytest

from uav_geoloc.comms_sim import LinkFrameEvent, RFChannelConfig, simulate_rf_link
from uav_geoloc.confidence import (
    REJECTION_MESSAGE,
    ConfidenceCalibrationArtifact,
    ConfidenceEstimator,
)
from uav_geoloc.matching import LocalMatchResult
from uav_geoloc.pipeline import (
    LocalizationPipeline,
    PipelineConfig,
    PipelineQuery,
    TrackerState,
)
from uav_geoloc.pose import DenseMatchResult
from uav_geoloc.retrieval import FaissTileIndex
from uav_geoloc.synthetic import make_world, render_frame
from uav_geoloc.tiling import Tile, make_tiles


def _tile_signature(image: np.ndarray) -> np.ndarray:
    """Compact deterministic 12-D color quadrant descriptor for offline unit tests."""
    h, w = image.shape[:2]
    mh, mw = max(1, h // 2), max(1, w // 2)
    quads = (
        image[:mh, :mw],
        image[:mh, mw:],
        image[mh:, :mw],
        image[mh:, mw:],
    )
    return np.concatenate([q.mean(axis=(0, 1)) for q in quads]).astype(np.float32)


class _CountingLocalMatcher:
    """Stub Stage 3 matcher that gives high inliers only on the exact target tile crop."""

    def __init__(self, target_tile_img: np.ndarray, *, high_inliers: int = 24) -> None:
        self.target_mean = target_tile_img.mean(axis=(0, 1))
        self.high_inliers = high_inliers
        self.call_count = 0

    def match(self, query_rgb: np.ndarray, tile_rgb: np.ndarray) -> LocalMatchResult:
        self.call_count += 1
        diff = float(np.linalg.norm(tile_rgb.mean(axis=(0, 1)) - self.target_mean))
        if diff < 1e-6:
            xs = np.linspace(10.0, 70.0, self.high_inliers)
            ys = np.linspace(12.0, 68.0, self.high_inliers)
            pts = np.stack([xs, ys], axis=-1)
            return LocalMatchResult(query_pts=pts, tile_pts=pts.copy())
        return LocalMatchResult(
            query_pts=np.empty((0, 2), dtype=np.float64),
            tile_pts=np.empty((0, 2), dtype=np.float64),
        )


class _CountingDenseMatcher:
    """Stub Stage 4 dense matcher yielding exact identity correspondences on the target tile."""

    def __init__(self, target_tile_img: np.ndarray, *, fail_all: bool = False) -> None:
        self.target_mean = target_tile_img.mean(axis=(0, 1))
        self.fail_all = fail_all
        self.call_count = 0

    def match(self, query_rgb: np.ndarray, tile_rgb: np.ndarray) -> DenseMatchResult:
        self.call_count += 1
        if self.fail_all:
            return DenseMatchResult(
                query_pts=np.empty((0, 2), dtype=np.float64),
                tile_pts=np.empty((0, 2), dtype=np.float64),
                certainties=np.empty((0,), dtype=np.float64),
            )
        diff = float(np.linalg.norm(tile_rgb.mean(axis=(0, 1)) - self.target_mean))
        if diff < 1e-6:
            grid_x, grid_y = np.meshgrid(np.linspace(8.0, 72.0, 12), np.linspace(8.0, 72.0, 12))
            pts = np.stack([grid_x.ravel(), grid_y.ravel()], axis=-1)
            return DenseMatchResult(
                query_pts=pts,
                tile_pts=pts.copy(),
                certainties=np.ones(len(pts), dtype=np.float64),
            )
        # Weak inconsistent correspondences on non-target tiles.
        rng = np.random.default_rng(self.call_count)
        return DenseMatchResult(
            query_pts=rng.uniform(0.0, 80.0, (12, 2)),
            tile_pts=rng.uniform(0.0, 80.0, (12, 2)),
            certainties=np.full(12, 0.4, dtype=np.float64),
        )


def _crop(world: np.ndarray, tile: Tile) -> np.ndarray:
    return world[tile.row : tile.row + tile.size, tile.col : tile.col + tile.size]


def _build_synthetic_scene() -> tuple[np.ndarray, tuple[float, ...], list[Tile], FaissTileIndex]:
    world = make_world(320, seed=11)
    # 1.0 m/px north-up UTM map; tile size 80 px -> 49 tiles with 50% overlap.
    transform = (1.0, 0.0, 500000.0, 0.0, -1.0, 4400000.0)
    tiles = make_tiles(320, 320, 80, transform, overlap=0.5)
    descs = np.stack([_tile_signature(_crop(world, t)) for t in tiles])
    index = FaissTileIndex.build(descs, tiles, descriptor_name="stub")
    return world, transform, tiles, index


def _make_estimator(threshold: float = 0.5, k_speed: float = 12.0) -> ConfidenceEstimator:
    artifact = ConfidenceCalibrationArtifact(
        conformal_quantile=6.0,
        confidence_threshold=threshold,
        alpha=0.10,
        radius_mode="score_normalized",
        scale_floor=0.1,
        k_speed_mps=k_speed,
    )
    return ConfidenceEstimator(artifact)


def test_cascaded_vs_dense_all_mode_and_exact_4dof_pose() -> None:
    world, transform, tiles, index = _build_synthetic_scene()
    target = tiles[len(tiles) // 2]
    target_crop = _crop(world, target)

    # Exact nadir frame centered on target tile (altitude = 40 m with FOV = 90 deg -> 80 m width).
    frame = render_frame(
        world,
        resolution=1.0,
        east=target.x - 500000.0,
        north=target.y - 4400000.0,
        heading_deg=0.0,
        footprint_m=80.0,
        size=80,
    )
    query = PipelineQuery(
        image=frame,
        heading_deg=0.0,
        fov_deg=90.0,
        altitude_m=40.0,
        timestamp_s=0.0,
        frame_id="f0",
    )

    local_matcher = _CountingLocalMatcher(target_crop)
    dense_cascaded = _CountingDenseMatcher(target_crop)
    cascaded = LocalizationPipeline(
        world,
        transform,
        index,
        _tile_signature,
        dense_cascaded,
        _make_estimator(),
        local_matcher=local_matcher,
        config=PipelineConfig(mode="cascaded", retrieval_top_k=8, stage4_top_k=2),
    )
    res_c = cascaded.localize_frame(query)

    assert res_c.accepted
    assert res_c.status == "accepted"
    assert res_c.message == "ok"
    assert res_c.x == pytest.approx(target.x, abs=1e-6)
    assert res_c.y == pytest.approx(target.y, abs=1e-6)
    assert res_c.heading_deg == pytest.approx(0.0, abs=1e-6)
    assert res_c.altitude_m == pytest.approx(40.0, abs=1e-6)
    assert res_c.error_radius_m is not None
    assert res_c.error_radius_m > 0.0
    assert res_c.search_radius_m is None  # no prior -> full-map search
    assert res_c.num_dense_candidates == 2
    assert local_matcher.call_count == 8
    assert dense_cascaded.call_count == 2
    assert res_c.rerank_summary is not None
    assert res_c.timings.total_s >= 0.0
    assert res_c.timings.stage3_s >= 0.0

    # Dense-all mode skips Stage 3 and evaluates DenseMatcher on all Stage 2 candidates (H1).
    dense_all_matcher = _CountingDenseMatcher(target_crop)
    dense_all = LocalizationPipeline(
        world,
        transform,
        index,
        _tile_signature,
        dense_all_matcher,
        _make_estimator(),
        local_matcher=None,
        config=PipelineConfig(mode="dense_all", retrieval_top_k=8),
    )
    res_d = dense_all.localize_frame(query)

    assert res_d.accepted
    assert res_d.x == pytest.approx(target.x, abs=1e-6)
    assert res_d.y == pytest.approx(target.y, abs=1e-6)
    assert res_d.rerank_summary is None
    assert res_d.timings.stage3_s == 0.0
    assert res_d.num_dense_candidates == 8
    assert dense_all_matcher.call_count == 8


def test_rejection_expands_search_radius_and_outage_propagates_uncertainty() -> None:
    world, transform, tiles, index = _build_synthetic_scene()
    target = tiles[len(tiles) // 2]
    target_crop = _crop(world, target)

    frame = render_frame(
        world,
        resolution=1.0,
        east=target.x - 500000.0,
        north=target.y - 4400000.0,
        heading_deg=0.0,
        footprint_m=80.0,
        size=80,
    )

    dense_matcher = _CountingDenseMatcher(target_crop)
    pipeline = LocalizationPipeline(
        world,
        transform,
        index,
        _tile_signature,
        dense_matcher,
        _make_estimator(threshold=0.5, k_speed=10.0),
        local_matcher=_CountingLocalMatcher(target_crop),
        config=PipelineConfig(
            mode="cascaded",
            retrieval_top_k=6,
            stage4_top_k=2,
            base_search_radius_m=60.0,
            transmission_interval_s=2.0,
            max_speed_mps=15.0,
        ),
    )

    # Frame 0: accepted -> establishes prior fix and calibrated r_last.
    r0 = pipeline.localize_frame(
        PipelineQuery(image=frame, heading_deg=0.0, fov_deg=90.0, altitude_m=40.0, timestamp_s=0.0)
    )
    assert r0.accepted
    assert r0.error_radius_m is not None
    r_last = r0.error_radius_m
    assert r0.state_after.frames_since_fix == 0

    # Frame 1: simulated RF outage (dt = 4.0 s) -> outage uncertainty r_last + 10 * 4 = r_last + 40.
    outage_event = LinkFrameEvent(
        tx_index=1,
        frame_index=1,
        timestamp_s=4.0,
        status="outage",
        received=False,
        in_outage=True,
        packet_dropped=False,
        last_rx_frame_index=0,
        last_rx_tx_index=0,
        last_rx_timestamp_s=0.0,
        frames_since_last_rx=1,
        elapsed_s=4.0,
        snr_db=None,
        image=None,
    )
    r1 = pipeline.localize_frame(
        PipelineQuery(
            image=None,
            heading_deg=0.0,
            fov_deg=90.0,
            timestamp_s=4.0,
            frame_id="f1",
            link_event=outage_event,
        )
    )
    assert not r1.accepted
    assert r1.status == "outage"
    assert r1.error_radius_m == pytest.approx(r_last + 40.0)
    assert r1.state_after.frames_since_fix == 1
    assert r1.num_dense_candidates == 0

    # Frame 2: received but dense matcher fails -> rejected ("no reliable position found"),
    # searched with expanded R = 60 + 15 * (1 * 2) = 90 m, and increments frames_since_fix to 2.
    dense_matcher.fail_all = True
    r2 = pipeline.localize_frame(
        PipelineQuery(
            image=frame,
            heading_deg=0.0,
            fov_deg=90.0,
            altitude_m=40.0,
            timestamp_s=6.0,
            frame_id="f2",
        )
    )
    assert not r2.accepted
    assert r2.status == "rejected"
    assert r2.message == REJECTION_MESSAGE
    assert r2.search_radius_m == pytest.approx(90.0)
    assert r2.error_radius_m == pytest.approx(r_last + 60.0)  # dt = 6.0 s, k_speed = 10.0 m/s
    assert r2.state_after.frames_since_fix == 2

    # Frame 3: dense matcher recovers -> R = 60 + 15 * (2 * 2) = 120 m, resets counter.
    dense_matcher.fail_all = False
    r3 = pipeline.localize_frame(
        PipelineQuery(
            image=frame,
            heading_deg=0.0,
            fov_deg=90.0,
            altitude_m=40.0,
            timestamp_s=8.0,
            frame_id="f3",
        )
    )
    assert r3.accepted
    assert r3.search_radius_m == pytest.approx(120.0)
    assert r3.state_after.frames_since_fix == 0


def test_rejected_received_frames_keep_growing_outage_radius() -> None:
    """Regression: received-but-rejected frames must not reset the outage clock.

    ``LinkFrameEvent.elapsed_s`` is 0 for every received frame, so using it made the
    radius stay at ``r_last`` while the drone kept flying without a fix.
    """
    world, transform, tiles, index = _build_synthetic_scene()
    target = tiles[len(tiles) // 2]
    target_crop = _crop(world, target)
    frame = render_frame(
        world,
        resolution=1.0,
        east=target.x - 500000.0,
        north=target.y - 4400000.0,
        heading_deg=0.0,
        footprint_m=80.0,
        size=80,
    )
    dense_matcher = _CountingDenseMatcher(target_crop)
    pipeline = LocalizationPipeline(
        world,
        transform,
        index,
        _tile_signature,
        dense_matcher,
        _make_estimator(threshold=0.5, k_speed=10.0),
        config=PipelineConfig(mode="dense_all", retrieval_top_k=6),
    )

    # Every slot is received; times come only from the link events (no timestamp_s).
    events = simulate_rf_link([0.0, 1.0, 2.0, 3.0], RFChannelConfig(snr_db=None)).events
    assert all(e.received and e.elapsed_s is not None for e in events[1:])
    assert [e.elapsed_s for e in events[1:]] == [0.0, 0.0, 0.0]

    def _query(event: LinkFrameEvent) -> PipelineQuery:
        return PipelineQuery(
            image=frame, heading_deg=0.0, fov_deg=90.0, altitude_m=40.0, link_event=event
        )

    r0 = pipeline.localize_frame(_query(events[0]))
    assert r0.accepted
    assert r0.error_radius_m is not None
    r_last = r0.error_radius_m
    assert r0.state_after.last_reliable_timestamp_s == pytest.approx(0.0)

    dense_matcher.fail_all = True
    radii = []
    for event in events[1:]:
        res = pipeline.localize_frame(_query(event))
        assert res.status == "rejected"
        radii.append(res.error_radius_m)

    # r_last + k_speed * (t - t_fix) with k_speed = 10 m/s and t_fix = 0 s.
    assert radii == pytest.approx([r_last + 10.0, r_last + 20.0, r_last + 30.0])


def test_full_map_fallback_and_run_sequence_validation() -> None:
    world, transform, tiles, index = _build_synthetic_scene()
    target = tiles[0]
    target_crop = _crop(world, target)
    frame = render_frame(
        world,
        resolution=1.0,
        east=target.x - 500000.0,
        north=target.y - 4400000.0,
        heading_deg=0.0,
        footprint_m=80.0,
        size=80,
    )

    with pytest.raises(ValueError, match="local_matcher is required"):
        LocalizationPipeline(
            world,
            transform,
            index,
            _tile_signature,
            _CountingDenseMatcher(target_crop),
            _make_estimator(),
            local_matcher=None,
            config=PipelineConfig(mode="cascaded"),
        )

    pipeline = LocalizationPipeline(
        world,
        transform,
        index,
        _tile_signature,
        _CountingDenseMatcher(target_crop),
        _make_estimator(),
        local_matcher=_CountingLocalMatcher(target_crop),
        config=PipelineConfig(
            mode="cascaded",
            retrieval_top_k=4,
            stage4_top_k=2,
            base_search_radius_m=5.0,
            fallback_to_full_map=True,
        ),
    )

    # Prior far outside the map yields 0 tiles within 5 m -> falls back to full-map search.
    far_prior = TrackerState(last_reliable_xy=(0.0, 0.0), last_error_radius_m=10.0)
    results = pipeline.run_sequence(
        [PipelineQuery(image=frame, heading_deg=0.0, fov_deg=90.0, altitude_m=40.0, frame_id="f0")],
        initial_state=far_prior,
    )
    assert len(results) == 1
    assert results[0].accepted
    assert results[0].search_radius_m is None
    assert results[0].x == pytest.approx(target.x, abs=1e-6)
