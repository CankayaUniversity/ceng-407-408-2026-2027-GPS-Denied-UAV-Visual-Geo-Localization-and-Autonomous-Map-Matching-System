"""Offline exact-value unit tests for Stage 2 FAISS retrieval and query preprocessing."""

from __future__ import annotations

import math
from pathlib import Path

import faiss
import numpy as np
import pytest

from uav_geoloc.features import l2_normalize
from uav_geoloc.retrieval import (
    FaissTileIndex,
    RetrievalMatch,
    TileRetriever,
    compute_retrieval_recall,
    expand_radius,
    preprocess_query,
)
from uav_geoloc.synthetic import align_north, make_world, render_frame
from uav_geoloc.tiling import Tile, make_tiles, tiles_touching_circle


def _make_tile(idx: int, x: float, y: float, size: int = 64) -> Tile:
    return Tile(col=idx * size, row=0, size=size, x=x, y=y)


# ---------- expand_radius ----------


def test_expand_radius_exact_values() -> None:
    assert expand_radius(100.0, 0, 5.0, 15.0) == pytest.approx(100.0)
    assert expand_radius(100.0, 3, 5.0, 15.0) == pytest.approx(325.0)
    assert expand_radius(50.0, 4, 2.5, 12.0) == pytest.approx(170.0)
    assert expand_radius(100.0, 10, 5.0, 15.0, max_radius_m=400.0) == pytest.approx(400.0)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        (
            {
                "base_radius_m": -1.0,
                "frames_since_fix": 0,
                "transmission_interval_s": 5.0,
                "max_speed_mps": 10.0,
            },
            "base_radius_m",
        ),
        (
            {
                "base_radius_m": 10.0,
                "frames_since_fix": -1,
                "transmission_interval_s": 5.0,
                "max_speed_mps": 10.0,
            },
            "frames_since_fix",
        ),
        (
            {
                "base_radius_m": 10.0,
                "frames_since_fix": 1,
                "transmission_interval_s": -5.0,
                "max_speed_mps": 10.0,
            },
            "transmission_interval_s",
        ),
        (
            {
                "base_radius_m": 10.0,
                "frames_since_fix": 1,
                "transmission_interval_s": 5.0,
                "max_speed_mps": -10.0,
            },
            "max_speed_mps",
        ),
        (
            {
                "base_radius_m": 10.0,
                "frames_since_fix": 1,
                "transmission_interval_s": 5.0,
                "max_speed_mps": 10.0,
                "max_radius_m": -5.0,
            },
            "max_radius_m",
        ),
        (
            {
                "base_radius_m": 10.0,
                "frames_since_fix": True,
                "transmission_interval_s": 5.0,
                "max_speed_mps": 10.0,
            },
            "frames_since_fix",
        ),
    ],
)
def test_expand_radius_validation(kwargs: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        expand_radius(**kwargs)  # type: ignore[arg-type]


# ---------- preprocess_query ----------


@pytest.mark.parametrize("heading_deg", [0.0, 90.0, 180.0, 37.0])
def test_preprocess_query_matches_align_north_bit_for_bit(heading_deg: float) -> None:
    rng = np.random.default_rng(7)
    frame = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
    expected = align_north(frame, heading_deg)
    actual = preprocess_query(frame, heading_deg)
    np.testing.assert_array_equal(actual, expected)


def test_preprocess_query_rectangular_frame_preserves_shape() -> None:
    rng = np.random.default_rng(11)
    frame = rng.integers(0, 256, size=(24, 32, 3), dtype=np.uint8)
    out = preprocess_query(frame, 15.0)
    assert out.shape == (24, 32, 3)
    assert out.dtype == np.uint8


def test_preprocess_query_scale_identity_returns_exact_frame() -> None:
    rng = np.random.default_rng(13)
    frame = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
    # fov=90 => footprint = 2 * altitude. altitude=16, width=32 => 1.0 m/px.
    out = preprocess_query(frame, 0.0, altitude_m=16.0, fov_deg=90.0, tile_resolution_m=1.0)
    np.testing.assert_array_equal(out, frame)


def test_preprocess_query_double_altitude_upscales_and_matches_quadrants() -> None:
    # Build a 4x4 quadrant color image so exact coordinates are trivial to check.
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    frame[:2, :2] = (255, 0, 0)  # top-left red
    frame[:2, 2:] = (0, 255, 0)  # top-right green
    frame[2:, :2] = (0, 0, 255)  # bottom-left blue
    frame[2:, 2:] = (255, 255, 0)  # bottom-right yellow

    # width=4, fov=90, alt=4 => footprint=8 m => query_mpp=2.0; tile_res=1.0 => scale=2.0.
    out = preprocess_query(frame, 0.0, altitude_m=4.0, fov_deg=90.0, tile_resolution_m=1.0)
    assert out.shape == (8, 8, 3)
    np.testing.assert_array_equal(out[0, 0], (255, 0, 0))
    np.testing.assert_array_equal(out[0, 7], (0, 255, 0))
    np.testing.assert_array_equal(out[7, 0], (0, 0, 255))
    np.testing.assert_array_equal(out[7, 7], (255, 255, 0))


def test_preprocess_query_double_altitude_fixed_output_size_matches_tile_crop() -> None:
    world = make_world(200, seed=5)
    # Render a high-altitude frame (footprint 64 m, size 32 => 2.0 m/px) and a tile-scale
    # reference crop (footprint 32 m, size 32 => 1.0 m/px) at the same centre and north-up.
    high_frame = render_frame(
        world, resolution=1.0, east=100.0, north=-100.0, heading_deg=35.0, footprint_m=64.0, size=32
    )
    ref_crop = render_frame(
        world, resolution=1.0, east=100.0, north=-100.0, heading_deg=0.0, footprint_m=32.0, size=32
    )

    # alt=32, fov=90 => footprint=64 m => query_mpp=2.0; tile_res=1.0 => scale=2.0.
    aligned = preprocess_query(
        high_frame,
        35.0,
        altitude_m=32.0,
        fov_deg=90.0,
        tile_resolution_m=1.0,
        output_size=32,
    )
    assert aligned.shape == (32, 32, 3)
    mae = float(np.mean(np.abs(aligned.astype(np.float64) - ref_crop.astype(np.float64))))
    assert mae < 15.0


def test_preprocess_query_half_altitude_pads_outside_with_mean() -> None:
    frame = np.full((16, 16, 3), 120, dtype=np.uint8)
    frame[:, :8] = 80
    frame[:, 8:] = 160
    expected_fill = np.rint(frame.mean(axis=(0, 1))).astype(np.uint8)

    # alt=4, fov=90 => footprint=8 m => query_mpp=0.5; tile_res=1.0 => scale=0.5.
    out = preprocess_query(
        frame,
        0.0,
        altitude_m=4.0,
        fov_deg=90.0,
        tile_resolution_m=1.0,
        output_size=16,
    )
    assert out.shape == (16, 16, 3)
    # Corner pixels lie well outside the half-size ground footprint -> mean fill.
    np.testing.assert_array_equal(out[0, 0], expected_fill)
    np.testing.assert_array_equal(out[15, 15], expected_fill)
    # Interior pixels retain the left/right step pattern.
    np.testing.assert_array_equal(out[8, 6], (80, 80, 80))
    np.testing.assert_array_equal(out[8, 9], (160, 160, 160))


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"altitude_m": 50.0}, "all be provided"),
        ({"altitude_m": 50.0, "fov_deg": 90.0}, "all be provided"),
        ({"altitude_m": 50.0, "tile_resolution_m": 0.5}, "all be provided"),
        ({"fov_deg": 90.0, "tile_resolution_m": 0.5}, "all be provided"),
        ({"altitude_m": -10.0, "fov_deg": 90.0, "tile_resolution_m": 0.5}, "altitude"),
        ({"altitude_m": 50.0, "fov_deg": 180.0, "tile_resolution_m": 0.5}, "FOV"),
        ({"altitude_m": 50.0, "fov_deg": 90.0, "tile_resolution_m": 0.0}, "tile_resolution_m"),
    ],
)
def test_preprocess_query_invalid_scaling_args(kwargs: dict[str, float], match: str) -> None:
    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match=match):
        preprocess_query(frame, 0.0, **kwargs)


# ---------- FaissTileIndex & TileRetriever ----------


def test_faiss_index_topk_ordering_and_exact_scores() -> None:
    tiles = [_make_tile(i, float(i * 10), 0.0) for i in range(4)]
    vecs = np.array(
        [
            [0.0, 1.0, 0.0, 0.0],  # score 0.0
            [0.6, 0.8, 0.0, 0.0],  # score 0.6
            [1.0, 0.0, 0.0, 0.0],  # score 1.0
            [0.8, 0.6, 0.0, 0.0],  # score 0.8
        ],
        dtype=np.float32,
    )
    index = FaissTileIndex.build(vecs, tiles, descriptor_name="cls")
    query = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    matches = index.search(query, k=3)
    assert [m.tile_index for m in matches] == [2, 3, 1]
    assert [m.score for m in matches] == pytest.approx([1.0, 0.8, 0.6], abs=1e-6)
    assert all(m.distance_m is None for m in matches)


def test_faiss_index_boundary_filtering_and_full_map_fallback() -> None:
    prior = (1000.0, 2000.0)
    # Distances from prior: 0.0, 99.9, 100.0, 100.001, 250.0
    tiles = [
        _make_tile(0, 1000.0, 2000.0),
        _make_tile(1, 1099.9, 2000.0),
        _make_tile(2, 1000.0, 2100.0),
        _make_tile(3, 1100.001, 2000.0),
        _make_tile(4, 1250.0, 2000.0),
    ]
    # Excluded tiles (3 and 4) have exact score 1.0, higher than all included tiles.
    vecs = np.array(
        [
            [0.2, 0.9797959, 0.0, 0.0],  # tile 0: inside (0.0 m)
            [0.5, 0.8660254, 0.0, 0.0],  # tile 1: inside (99.9 m)
            [0.7, 0.7141428, 0.0, 0.0],  # tile 2: exact boundary (100.0 m)
            [1.0, 0.0, 0.0, 0.0],  # tile 3: outside (100.001 m)
            [1.0, 0.0, 0.0, 0.0],  # tile 4: outside (250.0 m)
        ],
        dtype=np.float32,
    )
    index = FaissTileIndex.build(vecs, tiles, descriptor_name="gem")
    query = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    bounded = index.search(query, k=5, prior_xy=prior, search_radius_m=100.0)
    # Only 3 valid candidates even though k=5; no -1 sentinel IDs.
    assert [m.tile_index for m in bounded] == [2, 1, 0]
    assert [m.distance_m for m in bounded] == pytest.approx([100.0, 99.9, 0.0], abs=1e-6)

    # Empty candidate set returns [].
    empty = index.search(query, k=5, prior_xy=(5000.0, 5000.0), search_radius_m=10.0)
    assert empty == []

    # Full-map fallback when prior_xy is None finds excluded global best tiles.
    full = index.search(query, k=2)
    assert {m.tile_index for m in full} == {3, 4}
    assert all(m.distance_m is None for m in full)


def test_dynamic_radius_expansion_recovers_distant_true_tile() -> None:
    tiles = [
        _make_tile(0, 0.0, 0.0),  # distractor at prior
        _make_tile(1, 180.0, 0.0),  # true tile 180 m away
    ]
    vecs = np.array([[0.3, 0.9539392], [1.0, 0.0]], dtype=np.float32)
    index = FaissTileIndex.build(vecs, tiles, descriptor_name="vlad")
    query = np.array([1.0, 0.0], dtype=np.float32)

    r0 = expand_radius(50.0, frames_since_fix=0, transmission_interval_s=10.0, max_speed_mps=15.0)
    assert r0 == pytest.approx(50.0)
    miss = index.search(query, k=2, prior_xy=(0.0, 0.0), search_radius_m=r0)
    assert [m.tile_index for m in miss] == [0]

    r2 = expand_radius(50.0, frames_since_fix=2, transmission_interval_s=10.0, max_speed_mps=15.0)
    assert r2 == pytest.approx(350.0)
    r1 = expand_radius(50.0, frames_since_fix=1, transmission_interval_s=10.0, max_speed_mps=15.0)
    assert r1 == pytest.approx(200.0)
    hit = index.search(query, k=2, prior_xy=(0.0, 0.0), search_radius_m=r1)
    assert [m.tile_index for m in hit] == [1, 0]


def test_faiss_index_save_load_roundtrip_and_read_index_compat(tmp_path: Path) -> None:
    rng = np.random.default_rng(21)
    tiles = [_make_tile(i, float(i * 25), float(i * 5)) for i in range(6)]
    vecs = l2_normalize(rng.normal(size=(6, 8)).astype(np.float32))
    index = FaissTileIndex.build(vecs, tiles, descriptor_name="cls")

    out_path = index.save(tmp_path / "indexes" / "cls.faiss")
    assert out_path.is_file()
    raw_faiss = faiss.read_index(str(out_path))
    assert raw_faiss.ntotal == 6
    assert raw_faiss.d == 8

    reloaded = FaissTileIndex.load(out_path)
    assert reloaded.descriptor_name == "cls"
    assert reloaded.ntotal == 6
    assert reloaded.dim == 8
    assert reloaded.tiles == index.tiles

    query = l2_normalize(rng.normal(size=8).astype(np.float32))
    orig_matches = index.search(query, k=4, prior_xy=(50.0, 10.0), search_radius_m=80.0)
    load_matches = reloaded.search(query, k=4, prior_xy=(50.0, 10.0), search_radius_m=80.0)
    assert load_matches == orig_matches


def test_tile_retriever_multi_descriptor_save_load_and_from_npz(tmp_path: Path) -> None:
    rng = np.random.default_rng(31)
    tiles = [_make_tile(i, float(i * 30), float(-i * 10), size=48) for i in range(5)]
    descriptors = {
        "cls": l2_normalize(rng.normal(size=(5, 4)).astype(np.float32)),
        "gem": l2_normalize(rng.normal(size=(5, 6)).astype(np.float32)),
        "vlad": l2_normalize(rng.normal(size=(5, 8)).astype(np.float32)),
    }

    retriever = TileRetriever.from_descriptors(descriptors, tiles)
    assert set(retriever.indexes.keys()) == {"cls", "gem", "vlad"}
    assert retriever.get_index("cls").dim == 4
    assert retriever.get_index("gem").dim == 6
    assert retriever.get_index("vlad").dim == 8

    save_dir = retriever.save(tmp_path / "faiss_store")
    for name in ("cls", "gem", "vlad"):
        assert (save_dir / f"{name}.faiss").is_file()
    assert (save_dir / "metadata.npz").is_file()

    reloaded = TileRetriever.load(save_dir)
    assert set(reloaded.indexes.keys()) == {"cls", "gem", "vlad"}

    for name, mat in descriptors.items():
        q = mat[2]
        assert reloaded.search(name, q, k=3) == retriever.search(name, q, k=3)

    # Also verify loading from extract_tile_features.py .npz format.
    npz_path = tmp_path / "karolar.npz"
    np.savez_compressed(
        npz_path,
        cls=descriptors["cls"],
        gem=descriptors["gem"],
        vlad=descriptors["vlad"],
        xy=np.array([(t.x, t.y) for t in tiles], dtype=np.float64),
        pixel_window=np.array([(t.col, t.row, t.size) for t in tiles], dtype=np.int64),
        epsg=32632,
        model="dinov2_vits14",
    )
    from_npz = TileRetriever.from_npz(npz_path)
    assert set(from_npz.indexes.keys()) == {"cls", "gem", "vlad"}
    assert from_npz.search("vlad", descriptors["vlad"][0], k=1)[0].tile_index == 0


def test_search_batch_matches_single_search() -> None:
    rng = np.random.default_rng(41)
    tiles = [_make_tile(i, float(i * 40), 0.0) for i in range(8)]
    vecs = l2_normalize(rng.normal(size=(8, 6)).astype(np.float32))
    index = FaissTileIndex.build(vecs, tiles, descriptor_name="gem")
    queries = l2_normalize(rng.normal(size=(3, 6)).astype(np.float32))

    batch_full = index.search_batch(queries, k=4)
    for i, q in enumerate(queries):
        assert batch_full[i] == index.search(q, k=4)

    priors: list[tuple[float, float] | None] = [(0.0, 0.0), None, (1000.0, 0.0)]
    radii: list[float | None] = [90.0, None, 10.0]
    batch_filtered = index.search_batch(queries, k=4, priors_xy=priors, search_radii_m=radii)
    for i, q in enumerate(queries):
        assert batch_filtered[i] == index.search(
            q, k=4, prior_xy=priors[i], search_radius_m=radii[i]
        )


# ---------- compute_retrieval_recall ----------


def test_compute_retrieval_recall_exact_values() -> None:
    hit_tile = _make_tile(0, 10.0, 0.0)
    miss_tile = _make_tile(1, 500.0, 0.0)
    truth = np.array([[0.0, 0.0]] * 5, dtype=np.float64)

    def _m(tile: Tile) -> RetrievalMatch:
        return RetrievalMatch(tile_index=0, tile=tile, score=1.0, distance_m=None)

    matches_per_query: list[list[RetrievalMatch]] = [
        [_m(hit_tile)],  # rank 1 hit
        [_m(miss_tile), _m(miss_tile), _m(hit_tile)],  # rank 3 hit
        [_m(miss_tile)] * 6 + [_m(hit_tile)],  # rank 7 hit
        [_m(miss_tile)] * 10,  # miss
        [],  # empty result (miss)
    ]

    recall = compute_retrieval_recall(matches_per_query, truth, hit_radius_m=10.0, ks=(1, 5, 10))
    assert recall[1] == pytest.approx(1 / 5)
    assert recall[5] == pytest.approx(2 / 5)
    assert recall[10] == pytest.approx(3 / 5)


def _overlapping_tiles() -> list[Tile]:
    """7 x 7 tiles of 600 m with 50 % overlap: centres every 300 m from (300, -300)."""
    return make_tiles(240, 240, 60, (10.0, 0.0, 0.0, 0.0, -10.0, 0.0))


def test_radius_search_returns_every_tile_that_touches_the_circle() -> None:
    """Regression: only tiles centred in the circle were searched, often none at all."""
    tiles = _overlapping_tiles()
    assert {t.side_m for t in tiles} == {600.0}
    index = FaissTileIndex.build(np.ones((len(tiles), 2)), tiles)
    # Between four centres: the nearest one is 212 m away.
    found = index.search(np.ones(2), k=100, prior_xy=(1050.0, -1050.0), search_radius_m=100.0)
    # In x and y: centres 750 +- 300 k whose 600 m wide area reaches [950, 1150].
    assert sorted({m.tile.x for m in found}) == [900.0, 1200.0]
    assert sorted({m.tile.y for m in found}) == [-1200.0, -900.0]
    assert found[0].distance_m == pytest.approx(math.hypot(150.0, 150.0))


def test_touching_tiles_exact_boundary() -> None:
    tile = Tile(col=0, row=0, size=60, x=300.0, y=-300.0, side_m=600.0)
    xy, sides = np.array([[tile.x, tile.y]]), np.array([tile.side_m])
    # Past the right edge (x = 600) by 100 m, and past a corner by 30 and 40 m.
    assert tiles_touching_circle(xy, sides, (700.0, -300.0), 100.0).tolist() == [True]
    assert tiles_touching_circle(xy, sides, (700.0, -300.0), 99.9).tolist() == [False]
    assert tiles_touching_circle(xy, sides, (630.0, 40.0), 50.0).tolist() == [True]
    assert tiles_touching_circle(xy, sides, (630.0, 40.0), 49.9).tolist() == [False]
    # Inside the tile even a radius of 0 is enough.
    assert tiles_touching_circle(xy, sides, (10.0, -590.0), 0.0).tolist() == [True]


@pytest.mark.parametrize("radius", [100.0, 250.0, 500.0])
def test_the_tile_that_shows_the_uav_is_always_a_candidate(radius: float) -> None:
    tiles = _overlapping_tiles()
    index = FaissTileIndex.build(np.ones((len(tiles), 2)), tiles)
    rng = np.random.default_rng(0)
    for _ in range(100):
        truth = rng.uniform(0.0, 2400.0, 2) * (1.0, -1.0)
        angle, offset = rng.uniform(0.0, 2.0 * math.pi), radius * rng.random()
        prior = (truth[0] + offset * math.cos(angle), truth[1] + offset * math.sin(angle))
        found = {
            m.tile for m in index.search(np.ones(2), k=100, prior_xy=prior, search_radius_m=radius)
        }
        nearest = min(tiles, key=lambda t: math.hypot(t.x - truth[0], t.y - truth[1]))
        assert nearest in found


def test_saved_indexes_keep_the_tile_side(tmp_path: Path) -> None:
    tiles = _overlapping_tiles()
    index = FaissTileIndex.build(np.ones((len(tiles), 2)), tiles)
    assert FaissTileIndex.load(index.save(tmp_path / "one.faiss")).tiles == tuple(tiles)
    retriever = TileRetriever.from_descriptors({"gem": np.ones((len(tiles), 2))}, tiles)
    assert TileRetriever.load(retriever.save(tmp_path / "all")).tiles == tuple(tiles)

    # Files written before the side was stored fall back to the centre rule.
    meta_path = tmp_path / "one.faiss.meta.npz"
    with np.load(meta_path) as meta:
        old = {name: meta[name] for name in meta.files if name != "tile_side_m"}
    np.savez_compressed(meta_path, **old)
    assert {t.side_m for t in FaissTileIndex.load(tmp_path / "one.faiss").tiles} == {0.0}
