"""Offline tests for the baseline contract, registry and local adapters."""

import math
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from uav_geoloc.baselines import (
    BaselineAdapter,
    BaselineMap,
    BaselinePrediction,
    BaselineQuery,
    BaselineRegistry,
    BaselineSpec,
    classical,
    default_registry,
)
from uav_geoloc.baselines.classical import ClassicalBaseline, ClassicalConfig
from uav_geoloc.baselines.superglue import SUPERGLUE_DIR_ENV
from uav_geoloc.confidence import ConfidenceCalibrationArtifact, ConfidenceEstimator
from uav_geoloc.evaluation import circular_heading_error_deg, evaluate_records
from uav_geoloc.matching import LocalMatchResult
from uav_geoloc.pipeline import LocalizationPipeline, PipelineConfig
from uav_geoloc.pose import DenseMatchResult
from uav_geoloc.retrieval import FaissTileIndex
from uav_geoloc.synthetic import make_world, render_frame
from uav_geoloc.tiling import make_tiles

E0, N0 = 500_000.0, 4_400_000.0
RES = 0.5
FOV = 90.0  # footprint is exactly twice the altitude
TRUE_X, TRUE_Y, TRUE_ALT = E0 + 140.0, N0 - 110.0, 50.0

LITERATURE_IDS = {
    "wildnav",
    "xfeat_hierarchical",
    "ortholoc_adhop",
    "anyvisloc_roma",
    "glvl",
    "os_fpi",
    "sample4geo",
    "game4loc",
    "gim_dkm",
}
LOCAL_IDS = {
    "ours_cascaded",
    "classical_sift",
    "classical_orb",
    "wildnav_sift",
    "anyloc_vlad",
    "stub_baseline",
}


@pytest.fixture(scope="module")
def reference() -> BaselineMap:
    transform = (RES, 0.0, E0, 0.0, -RES, N0)
    tiles = make_tiles(500, 500, 200, transform)
    return BaselineMap(make_world(500, seed=3), transform, tuple(tiles), epsg=32636)


def _query(
    reference: BaselineMap,
    *,
    true_heading: float = 0.0,
    x: float = TRUE_X,
    y: float = TRUE_Y,
    **telemetry: object,
) -> BaselineQuery:
    image = render_frame(reference.image, RES, x - E0, y - N0, true_heading, 2 * TRUE_ALT, size=200)
    query = BaselineQuery(image, true_heading, TRUE_ALT, FOV, reference)
    return replace(query, **telemetry)  # type: ignore[arg-type]


def _spec(**changes: object) -> BaselineSpec:
    spec = BaselineSpec("x_method", "X", "Someone, 2024", "classical", "local")
    return replace(spec, **changes)  # type: ignore[arg-type]


# ---------- contract ----------


@pytest.mark.parametrize(
    "changes",
    [{"id": "Bad Id"}, {"id": ""}, {"citation": " "}, {"family": "magic"}, {"execution_tier": "x"}],
)
def test_spec_validation(changes: dict[str, object]) -> None:
    with pytest.raises(ValueError, match=r".+"):
        _spec(**changes)


def test_query_is_isolated_from_callers_and_adapters(reference: BaselineMap) -> None:
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    query = BaselineQuery(image, 0.0, 10.0, FOV, reference)
    image[:] = 255
    assert query.image.max() == 0
    with pytest.raises(ValueError, match="read-only"):
        query.image[0, 0, 0] = 1
    with pytest.raises(ValueError, match="read-only"):
        reference.crop(reference.tiles[0])[0, 0, 0] = 1


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"altitude_m": 0.0}, "altitude_m"),
        ({"fov_deg": 180.0}, "fov_deg"),
        ({"heading_deg": math.nan}, "heading_deg"),
        ({"search_radius_m": 10.0}, "prior_xy"),
        ({"search_radius_m": -1.0, "prior_xy": (0.0, 0.0)}, "positive"),
        ({"image": np.zeros((4, 4, 3))}, "uint8"),
    ],
)
def test_query_validation(reference: BaselineMap, changes: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _query(reference, **changes)


def test_candidate_tiles_touch_the_search_circle(reference: BaselineMap) -> None:
    first = reference.tiles[0]
    corner = (first.x - first.side_m / 2, first.y + first.side_m / 2)
    query = _query(reference, prior_xy=corner, search_radius_m=1.0)
    assert query.candidate_tiles() == (first,)  # its centre is far outside the circle
    assert _query(reference).candidate_tiles() == reference.tiles


def test_prediction_validation() -> None:
    with pytest.raises(ValueError, match="needs x and y"):
        BaselinePrediction("m", "accepted", 0.1)
    with pytest.raises(ValueError, match="must not carry"):
        BaselinePrediction("m", "rejected", 0.1, x=1.0, y=2.0)
    with pytest.raises(ValueError, match="finite"):
        BaselinePrediction("m", "accepted", 0.1, x=math.nan, y=2.0)
    with pytest.raises(ValueError, match="status"):
        BaselinePrediction("m", "maybe", 0.1)  # type: ignore[arg-type]


def test_predictions_feed_the_evaluation_module() -> None:
    truth = {"truth_x": 0.0, "truth_y": 0.0, "truth_heading_deg": 0.0, "truth_altitude_m": 100.0}
    hit = BaselinePrediction("m", "accepted", 0.2, x=3.0, y=4.0, heading_deg=350.0, altitude_m=90.0)
    miss = BaselinePrediction("m", "rejected", 0.4)
    records = [
        p.to_record(frame_id=str(i), flight_id="f", **truth) for i, p in enumerate((hit, miss))
    ]
    assert records[0].position_error_m == pytest.approx(5.0)
    assert records[0].heading_error_deg == pytest.approx(10.0)
    assert records[0].relative_altitude_error_pct == pytest.approx(10.0)
    assert not records[1].has_prediction
    assert evaluate_records(records) is not None


# ---------- registry ----------


def test_default_catalog_is_complete_and_grouped(monkeypatch: pytest.MonkeyPatch) -> None:
    registry = default_registry()
    # WildNav has an adapter, but is only ready once its SuperGlue checkout is configured.
    monkeypatch.delenv(SUPERGLUE_DIR_ENV, raising=False)
    assert {s.id for s in registry.specs()} == LITERATURE_IDS | LOCAL_IDS
    assert {i for i in LITERATURE_IDS if registry.readiness(i) == "colab_only"} == LITERATURE_IDS
    assert {i for i in LOCAL_IDS if registry.readiness(i) == "local_ready"} == LOCAL_IDS
    groups = registry.by_family()
    assert set(groups) == {"coarse_to_fine", "direct_heatmap", "retrieval_only", "classical"}
    assert sum(len(g) for g in groups.values()) == len(registry.specs())
    with pytest.raises(RuntimeError, match="no adapter yet"):
        registry.create("glvl")
    with pytest.raises(KeyError, match="Unknown baseline"):
        registry.get("nope")


def test_readiness_follows_packages_and_factories() -> None:
    registry = BaselineRegistry()
    stub = default_registry().create("stub_baseline")
    missing = ("package_that_does_not_exist",)
    registry.register(_spec(id="needs_pkg", optional_packages=missing), lambda: stub)
    assert registry.readiness("needs_pkg") == "missing_deps"
    with pytest.raises(RuntimeError, match="package_that_does_not_exist"):
        registry.create("needs_pkg")

    registry.register(_spec(id="heavy", execution_tier="colab_heavy"))
    assert registry.readiness("heavy") == "colab_only"
    registry.attach_factory("heavy", lambda: stub)
    assert registry.readiness("heavy") == "local_ready"
    assert registry.create("heavy") is stub

    heavy_missing = _spec(id="heavy2", execution_tier="colab_heavy", optional_packages=missing)
    registry.register(heavy_missing, lambda: stub)
    assert registry.readiness("heavy2") == "colab_only"


def test_registry_rejects_conflicts() -> None:
    registry = default_registry()
    with pytest.raises(ValueError, match="already registered"):
        registry.register(registry.get("wildnav"))
    with pytest.raises(ValueError, match="already has"):
        registry.attach_factory("stub_baseline", lambda: None)  # type: ignore[arg-type, return-value]
    with pytest.raises(ValueError, match="needs an adapter factory"):
        registry.register(_spec())


# ---------- adapters ----------


def test_stub_is_deterministic_and_respects_radius(reference: BaselineMap) -> None:
    stub = default_registry().create("stub_baseline")
    query = _query(reference)
    assert stub.localize(query) == stub.localize(query)
    assert not stub.localize(_query(reference, prior_xy=(0.0, 0.0), search_radius_m=1.0)).accepted


@pytest.mark.parametrize("baseline_id", ["classical_sift", "classical_orb"])
@pytest.mark.parametrize("true_heading", [0.0, 130.0])
def test_classical_recovers_pose_despite_telemetry_errors(
    reference: BaselineMap, baseline_id: str, true_heading: float
) -> None:
    adapter: BaselineAdapter = default_registry().create(baseline_id)
    query = _query(
        reference,
        true_heading=true_heading,
        heading_deg=true_heading + 8.0,
        altitude_m=TRUE_ALT * 1.1,
    )
    result = adapter.localize(query)
    assert result.accepted, result.message
    assert result.x == pytest.approx(TRUE_X, abs=1.0)
    assert result.y == pytest.approx(TRUE_Y, abs=1.0)
    assert result.heading_deg is not None
    assert circular_heading_error_deg(result.heading_deg, true_heading) < 1.0
    assert result.altitude_m == pytest.approx(TRUE_ALT, rel=0.02)
    assert result.error_radius_m is None
    again = adapter.localize(query)
    assert (again.x, again.y, again.inlier_count) == (result.x, result.y, result.inlier_count)


@pytest.mark.parametrize("baseline_id", ["classical_sift", "classical_orb"])
def test_classical_search_radius_and_rejection(reference: BaselineMap, baseline_id: str) -> None:
    adapter = default_registry().create(baseline_id)
    near = _query(reference, prior_xy=(TRUE_X + 10.0, TRUE_Y), search_radius_m=20.0)
    assert adapter.localize(near).x == pytest.approx(TRUE_X, abs=1.0)
    off_map = _query(reference, prior_xy=(0.0, 0.0), search_radius_m=20.0)
    assert not adapter.localize(off_map).accepted
    flat = _query(reference, image=np.full((200, 200, 3), 90, dtype=np.uint8))
    assert not adapter.localize(flat).accepted


def test_classical_config_validation() -> None:
    with pytest.raises(ValueError, match="ratio"):
        ClassicalConfig(ratio=1.0)
    with pytest.raises(ValueError, match="inliers"):
        ClassicalConfig(min_inliers=3)


def _grid_descriptor(image: np.ndarray) -> np.ndarray:
    size = image.shape[0] // 4 * 4
    blocks = image[:size, :size].reshape(4, size // 4, 4, size // 4, 3).mean(axis=(1, 3))
    return (blocks - blocks.mean()).ravel()


def test_anyloc_returns_best_tile_only(reference: BaselineMap) -> None:
    calls: list[int] = []

    def extractor(images: list[np.ndarray]) -> dict[str, np.ndarray]:
        calls.append(len(images))
        return {"vlad": np.stack([_grid_descriptor(i) for i in images])}

    adapter = default_registry().create("anyloc_vlad", extractor=extractor, batch_size=4)
    tile = reference.tiles[4]
    result = adapter.localize(_query(reference, x=tile.x, y=tile.y))
    assert (result.x, result.y) == (tile.x, tile.y)
    assert result.heading_deg is None
    assert result.altitude_m is None
    assert len(reference.tiles) == 16
    assert calls == [4, 4, 4, 4, 1]  # the map tiles in batches, then the query
    adapter.localize(_query(reference))
    assert calls[5:] == [1]  # the map index is reused
    assert not adapter.localize(
        _query(reference, prior_xy=(0.0, 0.0), search_radius_m=1.0)
    ).accepted


def test_anyloc_needs_exactly_one_feature_source() -> None:
    with pytest.raises(ValueError, match="exactly one"):
        default_registry().create("anyloc_vlad")


class _SameImageMatcher:
    """Identity correspondences when the images agree, none otherwise."""

    def _points(self, query_rgb: np.ndarray, tile_rgb: np.ndarray) -> np.ndarray:
        same = np.abs(query_rgb.astype(int) - tile_rgb.astype(int)).mean() < 3.0
        axis = np.linspace(10.0, 190.0, 8)
        grid = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
        return grid if same else np.empty((0, 2))


class _Local(_SameImageMatcher):
    def match(self, query_rgb: np.ndarray, tile_rgb: np.ndarray) -> LocalMatchResult:
        points = self._points(query_rgb, tile_rgb)
        return LocalMatchResult(points, points.copy())


class _Dense(_SameImageMatcher):
    def match(self, query_rgb: np.ndarray, tile_rgb: np.ndarray) -> DenseMatchResult:
        points = self._points(query_rgb, tile_rgb)
        return DenseMatchResult(points, points.copy(), np.ones(len(points)))


def _pipeline(reference: BaselineMap, radius_m: float | None) -> LocalizationPipeline:
    descriptors = np.stack([_grid_descriptor(reference.crop(t)) for t in reference.tiles])
    artifact = ConfidenceCalibrationArtifact(
        conformal_quantile=6.0,
        confidence_threshold=0.5,
        alpha=0.10,
        radius_mode="score_normalized",
        scale_floor=0.1,
        k_speed_mps=12.0,
    )
    return LocalizationPipeline(
        reference.image,
        reference.transform,
        FaissTileIndex.build(descriptors, reference.tiles, descriptor_name="grid"),
        _grid_descriptor,
        _Dense(),
        ConfidenceEstimator(artifact),
        local_matcher=_Local(),
        config=PipelineConfig(base_search_radius_m=radius_m, retrieval_top_k=5),
    )


def test_ours_wraps_the_pipeline_without_state(reference: BaselineMap) -> None:
    adapter = default_registry().create("ours_cascaded", pipeline_factory=_pipeline)
    tile = reference.tiles[4]
    query = _query(reference, x=tile.x, y=tile.y)
    first = adapter.localize(query)
    assert first.accepted, first.message
    assert first.x == pytest.approx(tile.x, abs=1e-6)
    assert first.y == pytest.approx(tile.y, abs=1e-6)
    assert first.altitude_m == pytest.approx(TRUE_ALT, abs=1e-6)
    assert first.error_radius_m is not None
    assert first.inlier_count == 64

    # A frame matching nothing is rejected and does not affect the next call.
    noise = np.random.default_rng(0).integers(0, 255, (200, 200, 3)).astype(np.uint8)
    lost = adapter.localize(replace(query, image=noise))
    assert not lost.accepted
    assert lost.error_radius_m is None
    assert replace(adapter.localize(query), elapsed_s=0.0) == replace(first, elapsed_s=0.0)


def test_ours_uses_the_requested_search_radius(reference: BaselineMap) -> None:
    radii: list[float | None] = []

    def factory(reference: BaselineMap, radius_m: float | None) -> LocalizationPipeline:
        radii.append(radius_m)
        return _pipeline(reference, radius_m)

    tile = reference.tiles[4]
    adapter = default_registry().create("ours_cascaded", pipeline_factory=factory)
    query = _query(reference, x=tile.x, y=tile.y, prior_xy=(tile.x, tile.y), search_radius_m=30.0)
    assert adapter.localize(query).accepted
    adapter.localize(query)
    adapter.localize(replace(query, search_radius_m=None))
    assert radii == [30.0, None]

    wrong = default_registry().create(
        "ours_cascaded", pipeline_factory=lambda m, r: _pipeline(m, 150.0)
    )
    with pytest.raises(ValueError, match="base_search_radius_m"):
        wrong.localize(query)


def test_sift_reads_a_large_map_in_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression: SIFT got the whole map in one call, which filled the memory of Colab."""
    pytest.importorskip("cv2")
    image = make_world(1100, 3)
    whole, _, whole_strength = ClassicalBaseline("sift")._detect(image, 100_000)
    monkeypatch.setattr(classical, "SIFT_BLOCK_PX", 512)
    monkeypatch.setattr(classical, "SIFT_MARGIN_PX", 128)
    baseline = ClassicalBaseline("sift")
    detect = baseline._detect
    sizes: list[int] = []

    def spy(part: np.ndarray, *args: Any) -> Any:
        sizes.append(max(part.shape[:2]))
        return detect(part, *args)

    monkeypatch.setattr(baseline, "_detect", spy)
    points, descriptors = baseline._detect_map(image, 100_000)
    assert len(sizes) == 9
    assert max(sizes) <= 512 + 2 * 128
    assert descriptors is not None
    assert len(points) == len(descriptors)
    # The same features as in one call, except for a few very large ones.
    found = {tuple(p) for p in np.round(points, 1)}
    expected = {tuple(p) for p in np.round(whole, 1)}
    assert len(found & expected) >= 0.97 * len(expected)
    assert len(points) == pytest.approx(len(whole), rel=0.03)  # none twice where blocks overlap

    # The limit keeps the strongest features of the whole map, not of each block.
    few, few_desc = baseline._detect_map(image, 200)
    assert few_desc is not None
    assert (len(few), len(few_desc)) == (200, 200)
    strongest = {tuple(p) for p in np.round(whole[np.argsort(-whole_strength)[:200]], 1)}
    assert len({tuple(p) for p in np.round(few, 1)} & strongest) >= 0.9 * len(strongest)


def test_sift_on_a_small_map_is_unchanged() -> None:
    pytest.importorskip("cv2")
    image = make_world(400, 3)
    baseline = ClassicalBaseline("sift")
    points, descriptors, _ = baseline._detect(image, 500)
    map_points, map_descriptors = baseline._detect_map(image, 500)
    np.testing.assert_array_equal(map_points, points)
    np.testing.assert_array_equal(map_descriptors, descriptors)


@pytest.mark.parametrize("method", ["sift", "orb"])
def test_matching_works_with_more_features_than_opencv_accepts(
    method: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: OpenCV refuses 2**18 or more map features, which a map of 2 km has."""
    pytest.importorskip("cv2")
    rng = np.random.default_rng(0)
    size, dtype = (128, np.float32) if method == "sift" else (32, np.uint8)
    many = rng.integers(0, 256, (1000, size)).astype(dtype)
    query = many[[5, 400, 999]].copy()
    baseline = ClassicalBaseline(method)
    expected = baseline._match(query, many)
    assert expected == [(0, 5), (1, 400), (2, 999)]
    for limit in (300, 999):  # 999 leaves a last part with a single feature
        monkeypatch.setattr(classical, "MATCH_LIMIT", limit, raising=False)
        assert baseline._match(query, many) == expected
    # A second match that is as good in another part still makes a match ambiguous.
    twice = np.concatenate([many, many[5:6]])
    assert baseline._match(query, twice) == expected[1:]
    monkeypatch.undo()
    assert baseline._match(query, np.resize(many, (2**18, size))) == []


@pytest.mark.parametrize("method", ["sift", "orb"])
def test_nearest_features_are_exactly_those_of_opencv(method: Any) -> None:
    cv2 = pytest.importorskip("cv2")
    image = make_world(500, 1)
    baseline = ClassicalBaseline(method)
    _, features, _ = baseline._detect(image, 3000)
    assert features is not None
    # The largest possible distance: an exact result needs whole numbers up to 2**24.
    extreme = np.zeros((2, features.shape[1]), dtype=features.dtype)
    extreme[1] = 255
    query = np.concatenate([features[::7], extreme])
    known = np.concatenate([features[1::2], extreme[:1]])
    norm = cv2.NORM_L2 if method == "sift" else cv2.NORM_HAMMING
    expected = cv2.BFMatcher(norm).knnMatch(query, known, k=2)

    for distances, nearest in (
        classical._two_nearest_torch(query, known, method, "cpu"),
        classical._two_nearest(query, known, method),
    ):
        assert distances.tolist() == [[m.distance for m in pair] for pair in expected]
        for row, pair in enumerate(expected):
            if pair[0].distance < pair[1].distance:  # otherwise both are equally near
                assert nearest[row] == pair[0].trainIdx
