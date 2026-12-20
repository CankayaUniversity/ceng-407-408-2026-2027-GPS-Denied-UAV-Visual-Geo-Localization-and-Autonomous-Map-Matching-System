"""Offline unit tests for Stage 3 SuperPoint+LightGlue matching and RANSAC re-ranking."""

from __future__ import annotations

import math
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import rasterio
import torch
from rasterio.transform import from_origin

from uav_geoloc.datasets.swissimage import render_georeferenced_frame
from uav_geoloc.maps import load_utm_map
from uav_geoloc.matching import (
    LocalMatcher,
    LocalMatchResult,
    LoFTRMatcher,
    SuperPointLightGlueMatcher,
    rerank_candidates,
    verify_matches_ransac,
)
from uav_geoloc.pose import CandidateTile
from uav_geoloc.synthetic import make_world, render_frame
from uav_geoloc.tiling import Tile, make_tiles


def _make_similarity_correspondences(
    n_inliers: int,
    n_outliers: int = 0,
    *,
    scale: float = 1.15,
    rotation_deg: float = 22.0,
    tx: float = 12.0,
    ty: float = -8.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build exact 2D similarity correspondences plus optional random outliers."""
    rng = np.random.default_rng(seed)
    src_in = rng.uniform(10.0, 200.0, size=(n_inliers, 2))
    theta = math.radians(rotation_deg)
    a = scale * math.cos(theta)
    b = scale * math.sin(theta)
    dst_in = np.stack(
        [a * src_in[:, 0] - b * src_in[:, 1] + tx, b * src_in[:, 0] + a * src_in[:, 1] + ty],
        axis=1,
    )
    if n_outliers == 0:
        return src_in, dst_in

    src_out = rng.uniform(0.0, 224.0, size=(n_outliers, 2))
    dst_out = rng.uniform(0.0, 224.0, size=(n_outliers, 2))
    return np.vstack([src_in, src_out]), np.vstack([dst_in, dst_out])


class _StubLocalMatcher:
    """Deterministic LocalMatcher stub keyed by tile_rgb[0, 0, 0]."""

    def __init__(self, responses: dict[int, LocalMatchResult]) -> None:
        self.responses = responses
        self.calls: list[int] = []

    def match(self, query_rgb: np.ndarray, tile_rgb: np.ndarray) -> LocalMatchResult:
        tile_id = int(tile_rgb[0, 0, 0])
        self.calls.append(tile_id)
        return self.responses[tile_id]


class _FakeSuperPoint:
    """Offline stand-in matching cvg/LightGlue SuperPoint.extract() tensor contract."""

    def __init__(self, keypoints_by_mean: list[np.ndarray]) -> None:
        self.keypoints_list = keypoints_by_mean
        self.call_idx = 0
        self.seen_shapes: list[tuple[int, ...]] = []
        self.seen_value_bounds: list[tuple[float, float]] = []

    def extract(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        assert image.ndim == 3
        assert image.shape[0] == 3
        assert image.dtype == torch.float32
        self.seen_shapes.append(tuple(image.shape))
        self.seen_value_bounds.append((float(image.min()), float(image.max())))
        kpts = self.keypoints_list[self.call_idx]
        self.call_idx += 1
        return {
            "keypoints": torch.from_numpy(kpts.astype(np.float32)).unsqueeze(0),
            "descriptors": torch.zeros((1, len(kpts), 256), dtype=torch.float32),
            "keypoint_scores": torch.ones((1, len(kpts)), dtype=torch.float32),
            "image_size": torch.tensor([[image.shape[2], image.shape[1]]], dtype=torch.float32),
        }


class _FakeLightGlue:
    """Offline stand-in matching cvg/LightGlue forward() output contract."""

    def __init__(self, match_pairs: np.ndarray, scores: np.ndarray) -> None:
        self.match_pairs = match_pairs
        self.scores = scores

    def __call__(self, data: dict[str, Any]) -> dict[str, Any]:
        assert "image0" in data
        assert "image1" in data
        return {
            "matches": [torch.from_numpy(self.match_pairs.astype(np.int64))],
            "scores": [torch.from_numpy(self.scores.astype(np.float32))],
        }


def _write_utm_geotiff(path: Path, image: np.ndarray, res: float = 0.5) -> None:
    height, width = image.shape[:2]
    transform = from_origin(500000.0, 5200000.0, res, res)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=3,
        dtype=image.dtype,
        crs="EPSG:32632",
        transform=transform,
    ) as dst:
        dst.write(np.moveaxis(image, -1, 0))


def test_local_match_result_validation() -> None:
    empty = LocalMatchResult(
        query_pts=np.empty((0, 2), dtype=np.float64),
        tile_pts=np.empty((0, 2), dtype=np.float64),
        scores=np.empty((0,), dtype=np.float64),
    )
    assert empty.num_matches == 0

    with pytest.raises(ValueError, match="matching shape"):
        LocalMatchResult(query_pts=np.zeros((3, 2)), tile_pts=np.zeros((2, 2)))
    with pytest.raises(ValueError, match="scores"):
        LocalMatchResult(
            query_pts=np.zeros((3, 2)), tile_pts=np.zeros((3, 2)), scores=np.ones((2,))
        )


def test_verify_matches_ransac_exact_inlier_count_and_ratio() -> None:
    q_pts, t_pts = _make_similarity_correspondences(n_inliers=24, n_outliers=16, seed=1)
    res = verify_matches_ransac(q_pts, t_pts, inlier_threshold_px=2.0, min_inliers=4, seed=0)

    assert res.match_count == 40
    assert res.inlier_count == 24
    assert res.inlier_ratio == pytest.approx(24 / 40, abs=1e-9)
    assert res.similarity is not None
    assert res.mean_inlier_error_px is not None
    assert res.mean_inlier_error_px < 1e-6
    assert res.inlier_mask.shape == (40,)
    assert int(res.inlier_mask.sum()) == 24
    assert np.all(res.inlier_mask[:24])


def test_verify_matches_ransac_degenerate_cases() -> None:
    # 0 matches
    zero = verify_matches_ransac(np.empty((0, 2)), np.empty((0, 2)), min_inliers=4)
    assert zero.match_count == 0
    assert zero.inlier_count == 0
    assert zero.inlier_ratio == 0.0
    assert zero.similarity is None
    assert zero.mean_inlier_error_px is None
    assert zero.inlier_mask.shape == (0,)

    # Fewer matches than min_inliers (3 < 4)
    q3, t3 = _make_similarity_correspondences(n_inliers=3, seed=2)
    few = verify_matches_ransac(q3, t3, min_inliers=4)
    assert few.match_count == 3
    assert few.inlier_count == 0
    assert few.inlier_ratio == 0.0
    assert few.similarity is None
    assert not np.any(few.inlier_mask)

    # All points coincident (zero spatial span -> degenerate similarity denominator)
    coincident = np.ones((10, 2), dtype=np.float64) * 50.0
    deg = verify_matches_ransac(coincident, coincident, min_inliers=4)
    assert deg.match_count == 10
    assert deg.inlier_count == 0
    assert deg.similarity is None

    # Score threshold filters out all matches
    q10, t10 = _make_similarity_correspondences(n_inliers=10, seed=3)
    low_scores = np.full(10, 0.1, dtype=np.float64)
    filtered = verify_matches_ransac(q10, t10, scores=low_scores, min_score=0.5, min_inliers=4)
    assert filtered.match_count == 10
    assert filtered.inlier_count == 0
    assert filtered.similarity is None


def test_rerank_candidates_sorts_by_inliers_ratio_and_stage4_handoff() -> None:
    tiles = [
        Tile(col=0, row=0, size=100, x=500025.0, y=4399975.0),
        Tile(col=50, row=0, size=100, x=500050.0, y=4399975.0),
        Tile(col=100, row=0, size=100, x=500075.0, y=4399975.0),
        Tile(col=150, row=0, size=100, x=500100.0, y=4399975.0),
    ]
    # Candidate 0: 10 inliers / 30 matches (ratio 0.333)
    q0, t0 = _make_similarity_correspondences(10, 20, seed=10)
    # Candidate 1: 10 inliers / 12 matches (ratio 0.833 -> beats Candidate 0 on inlier_ratio tie)
    q1, t1 = _make_similarity_correspondences(10, 2, seed=11)
    # Candidate 2: 25 inliers / 30 matches (highest inliers -> must rank #1)
    q2, t2 = _make_similarity_correspondences(25, 5, seed=12)
    # Candidate 3: 2 matches (< min_inliers=4 -> 0 inliers, ranks last)
    q3, t3 = _make_similarity_correspondences(2, 0, seed=13)

    matcher = _StubLocalMatcher(
        {
            0: LocalMatchResult(q0, t0),
            1: LocalMatchResult(q1, t1),
            2: LocalMatchResult(q2, t2),
            3: LocalMatchResult(q3, t3),
        }
    )
    candidates = [
        CandidateTile(
            tile=t,
            image=np.full((64, 64, 3), idx, dtype=np.uint8),
            retrieval_score=0.9 - 0.1 * idx,
        )
        for idx, t in enumerate(tiles)
    ]
    query = np.zeros((64, 64, 3), dtype=np.uint8)

    summary = rerank_candidates(query, candidates, matcher, min_inliers=4, seed=0)
    assert matcher.calls == [0, 1, 2, 3]
    assert [r.original_index for r in summary.ranked] == [2, 1, 0, 3]
    assert [r.inlier_count for r in summary.ranked] == [25, 10, 10, 0]
    assert summary.ranked[0].inlier_ratio == pytest.approx(25 / 30)
    assert summary.ranked[1].inlier_ratio == pytest.approx(10 / 12)
    assert summary.ranked[3].similarity is None
    assert summary.top2_inlier_margin == 15
    assert summary.elapsed_s >= 0.0
    assert all(r.elapsed_s >= 0.0 for r in summary.ranked)

    # Handoff to Stage 4 CandidateTile preserves top_k order and populates rerank_inliers.
    stage4 = summary.to_stage4_candidates(top_k=3)
    assert len(stage4) == 3
    assert [c.tile for c in stage4] == [tiles[2], tiles[1], tiles[0]]
    assert [c.rerank_inliers for c in stage4] == [25, 10, 10]


def test_rerank_candidates_top_k_and_validation() -> None:
    tile = Tile(col=0, row=0, size=64, x=16.0, y=-16.0)
    cand = CandidateTile(tile=tile, image=np.zeros((64, 64, 3), dtype=np.uint8))
    matcher = _StubLocalMatcher({0: LocalMatchResult(np.empty((0, 2)), np.empty((0, 2)))})
    query = np.zeros((64, 64, 3), dtype=np.uint8)

    res = rerank_candidates(query, [cand], matcher, top_k=1)
    assert len(res.ranked) == 1
    assert res.ranked[0].inlier_count == 0
    assert res.top2_inlier_margin == 0

    with pytest.raises(ValueError, match="non-empty"):
        rerank_candidates(query, [], matcher)
    with pytest.raises(ValueError, match="top_k"):
        rerank_candidates(query, [cand], matcher, top_k=0)
    with pytest.raises(ValueError, match="HxWx3"):
        rerank_candidates(np.zeros((64, 64), dtype=np.uint8), [cand], matcher)


def test_superpoint_lightglue_adapter_on_synthetic_and_geotiff_crops(tmp_path: Path) -> None:
    # 1. Synthetic world tile crop and query frame
    world = make_world(320, seed=5)
    syn_tiles = make_tiles(320, 320, 128, (0.5, 0.0, 0.0, 0.0, -0.5, 0.0))
    syn_crop = world[
        syn_tiles[0].row : syn_tiles[0].row + syn_tiles[0].size,
        syn_tiles[0].col : syn_tiles[0].col + syn_tiles[0].size,
    ]
    syn_query = render_frame(world, 0.5, east=32.0, north=-32.0, heading_deg=15.0, footprint_m=64.0)

    q_pts, t_pts = _make_similarity_correspondences(n_inliers=18, n_outliers=4, seed=21)
    match_indices = np.column_stack([np.arange(len(q_pts)), np.arange(len(t_pts))])
    scores = np.full(len(q_pts), 0.9, dtype=np.float32)

    fake_sp = _FakeSuperPoint([q_pts, t_pts])
    fake_lg = _FakeLightGlue(match_indices, scores)
    adapter = SuperPointLightGlueMatcher(
        max_num_keypoints=512, device="cpu", extractor=fake_sp, matcher=fake_lg
    )

    syn_matches = adapter.match(syn_query, syn_crop)
    assert syn_matches.num_matches == 22
    np.testing.assert_allclose(syn_matches.query_pts, q_pts, atol=1e-5)
    np.testing.assert_allclose(syn_matches.tile_pts, t_pts, atol=1e-5)
    assert syn_matches.scores is not None
    assert fake_sp.seen_shapes == [(3, syn_query.shape[0], syn_query.shape[1]), (3, 128, 128)]
    for lo, hi in fake_sp.seen_value_bounds:
        assert 0.0 <= lo <= hi <= 1.0

    # Verify RANSAC on the adapter's matches
    verified = verify_matches_ransac(syn_matches.query_pts, syn_matches.tile_pts, seed=0)
    assert verified.inlier_count == 18

    # 2. Real UTM GeoTIFF tile crop loaded via load_utm_map
    tiff_path = tmp_path / "utm_map.tif"
    _write_utm_geotiff(tiff_path, world, res=0.5)
    geo_img, geo_transform, epsg = load_utm_map(str(tiff_path))
    assert epsg == 32632
    geo_tiles = make_tiles(geo_img.shape[1], geo_img.shape[0], 128, geo_transform)
    geo_crop = geo_img[
        geo_tiles[0].row : geo_tiles[0].row + geo_tiles[0].size,
        geo_tiles[0].col : geo_tiles[0].col + geo_tiles[0].size,
    ]
    geo_query = render_georeferenced_frame(
        geo_img,
        geo_transform,
        east=geo_tiles[0].x,
        north=geo_tiles[0].y,
        heading_deg=0.0,
        footprint_m=64.0,
        size=128,
    )

    fake_sp_geo = _FakeSuperPoint([q_pts, t_pts])
    geo_adapter = SuperPointLightGlueMatcher(
        max_num_keypoints=512, device="cpu", extractor=fake_sp_geo, matcher=fake_lg
    )
    summary = rerank_candidates(
        geo_query,
        [CandidateTile(tile=geo_tiles[0], image=geo_crop)],
        geo_adapter,
        min_inliers=4,
        seed=0,
    )
    assert summary.ranked[0].inlier_count == 18
    assert summary.ranked[0].inlier_ratio == pytest.approx(18 / 22)

    # 3. Zero-match degenerate output from LightGlue
    empty_sp = _FakeSuperPoint([q_pts[:2], t_pts[:2]])
    empty_lg = _FakeLightGlue(np.empty((0, 2), dtype=np.int64), np.empty((0,), dtype=np.float32))
    empty_adapter = SuperPointLightGlueMatcher(device="cpu", extractor=empty_sp, matcher=empty_lg)
    empty_res = empty_adapter.match(syn_query, syn_crop)
    assert empty_res.num_matches == 0
    assert empty_res.query_pts.shape == (0, 2)
    assert empty_res.tile_pts.shape == (0, 2)

    with pytest.raises(ValueError, match="max_num_keypoints"):
        SuperPointLightGlueMatcher(max_num_keypoints=0, extractor=empty_sp, matcher=empty_lg)
    with pytest.raises(ValueError, match="both extractor and matcher"):
        SuperPointLightGlueMatcher(extractor=empty_sp)
    with pytest.raises(ValueError, match="HxWx3"):
        empty_adapter.match(np.zeros((32, 32), dtype=np.uint8), syn_crop)


class _FakeLoFTR:
    """Offline stand-in matching kornia.feature.LoFTR forward() contract."""

    def __init__(
        self,
        keypoints0: np.ndarray,
        keypoints1: np.ndarray,
        confidence: np.ndarray | None = None,
        *,
        batch_indexes: np.ndarray | None = None,
    ) -> None:
        self.keypoints0 = keypoints0
        self.keypoints1 = keypoints1
        self.confidence = confidence
        self.batch_indexes = batch_indexes
        self.seen_inputs: list[dict[str, torch.Tensor]] = []
        self.eval_called = False
        self.moved_to: str | None = None

    def eval(self) -> _FakeLoFTR:
        self.eval_called = True
        return self

    def to(self, device: str) -> _FakeLoFTR:
        self.moved_to = device
        return self

    def __call__(self, data: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        assert "image0" in data
        assert "image1" in data
        self.seen_inputs.append({"image0": data["image0"], "image1": data["image1"]})
        out: dict[str, torch.Tensor] = {
            "keypoints0": torch.from_numpy(self.keypoints0.astype(np.float32)),
            "keypoints1": torch.from_numpy(self.keypoints1.astype(np.float32)),
        }
        if self.confidence is not None:
            out["confidence"] = torch.from_numpy(self.confidence.astype(np.float32))
        if self.batch_indexes is not None:
            out["batch_indexes"] = torch.from_numpy(self.batch_indexes.astype(np.int64))
        return out


def test_loftr_lazy_loading_and_missing_kornia(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "kornia", None)
    monkeypatch.setitem(sys.modules, "kornia.feature", None)

    # Instantiation must NOT import kornia or trigger any weight download.
    matcher = LoFTRMatcher(pretrained="outdoor", device="cpu")
    assert matcher.pretrained == "outdoor"
    assert matcher._model is None

    # Only the first match() call attempts the optional import.
    query = np.zeros((32, 32, 3), dtype=np.uint8)
    tile = np.zeros((32, 32, 3), dtype=np.uint8)
    with pytest.raises(ImportError, match="kornia"):
        matcher.match(query, tile)

    # Now inject a fake kornia.feature.LoFTR and verify lazy single instantiation.
    init_calls: list[str] = []
    created_models: list[_FakeLoFTR] = []
    q_pts, t_pts = _make_similarity_correspondences(n_inliers=6, seed=31)
    conf = np.linspace(0.5, 0.99, len(q_pts), dtype=np.float32)

    class _FakeKorniaLoFTR(_FakeLoFTR):
        def __init__(self, pretrained: str = "outdoor") -> None:
            init_calls.append(pretrained)
            super().__init__(q_pts, t_pts, conf)
            created_models.append(self)

    fake_kornia = types.ModuleType("kornia")
    fake_feature = types.ModuleType("kornia.feature")
    fake_feature.LoFTR = _FakeKorniaLoFTR  # type: ignore[attr-defined]
    fake_kornia.feature = fake_feature  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "kornia", fake_kornia)
    monkeypatch.setitem(sys.modules, "kornia.feature", fake_feature)

    lazy_matcher = LoFTRMatcher(pretrained="indoor", device="cpu")
    assert init_calls == []
    assert lazy_matcher._model is None

    res1 = lazy_matcher.match(query, tile)
    res2 = lazy_matcher.match(query, tile)

    assert init_calls == ["indoor"]
    assert len(created_models) == 1
    assert created_models[0].eval_called is True
    assert created_models[0].moved_to == "cpu"
    assert res1.num_matches == 6
    assert res2.num_matches == 6


def test_loftr_grayscale_conversion_and_device_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Build an image with pure RGB + white + black pixels to verify exact Rec. 601 weights.
    query_uint8 = np.array(
        [
            [[255, 0, 0], [0, 255, 0], [0, 0, 255]],
            [[255, 255, 255], [0, 0, 0], [128, 128, 128]],
        ],
        dtype=np.uint8,
    )
    tile_float = query_uint8.astype(np.float32) / 255.0
    tile_float_255 = query_uint8.astype(np.float32)

    expected_gray = np.array(
        [
            [0.299, 0.587, 0.114],
            [1.0, 0.0, 128.0 / 255.0],
        ],
        dtype=np.float32,
    )

    fake_model = _FakeLoFTR(
        np.empty((0, 2), dtype=np.float32),
        np.empty((0, 2), dtype=np.float32),
        np.empty((0,), dtype=np.float32),
    )
    matcher = LoFTRMatcher(device="cpu", model=fake_model)
    matcher.match(query_uint8, tile_float)
    matcher.match(tile_float_255, tile_float)

    img0 = fake_model.seen_inputs[0]["image0"]
    img1 = fake_model.seen_inputs[0]["image1"]
    img0_255 = fake_model.seen_inputs[1]["image0"]

    for tensor in (img0, img1, img0_255):
        assert tensor.shape == (1, 1, 2, 3)
        assert tensor.dtype == torch.float32
        assert tensor.device.type == "cpu"
        assert 0.0 <= float(tensor.min()) <= float(tensor.max()) <= 1.0
        np.testing.assert_allclose(tensor[0, 0].numpy(), expected_gray, atol=1e-5)

    # Automatic device selection follows torch.cuda.is_available().
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    cuda_matcher = LoFTRMatcher(pretrained="outdoor")
    assert cuda_matcher.device == "cuda"

    moved_devices: list[str] = []

    class _DeviceRecordingLoFTR(_FakeLoFTR):
        def __init__(self, pretrained: str = "outdoor") -> None:
            super().__init__(
                np.empty((0, 2), dtype=np.float32),
                np.empty((0, 2), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
            )

        def to(self, device: str) -> _DeviceRecordingLoFTR:
            moved_devices.append(device)
            self.moved_to = device
            return self

    fake_kornia = types.ModuleType("kornia")
    fake_feature = types.ModuleType("kornia.feature")
    fake_feature.LoFTR = _DeviceRecordingLoFTR  # type: ignore[attr-defined]
    fake_kornia.feature = fake_feature  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "kornia", fake_kornia)
    monkeypatch.setitem(sys.modules, "kornia.feature", fake_feature)
    cuda_matcher._ensure_model()
    assert moved_devices == ["cuda"]

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    cpu_auto = LoFTRMatcher(pretrained="outdoor")
    assert cpu_auto.device == "cpu"


def test_loftr_output_shapes_dtypes_and_degenerate_cases() -> None:
    query = np.zeros((48, 64, 3), dtype=np.uint8)
    tile = np.zeros((48, 64, 3), dtype=np.uint8)

    # Normal matches with batch_indexes filtering (keeps only batch 0).
    q_pts, t_pts = _make_similarity_correspondences(n_inliers=8, seed=41)
    conf = np.full(8, 0.85, dtype=np.float32)
    batch_idx = np.array([0, 0, 1, 0, 0, 1, 0, 0], dtype=np.int64)
    model = _FakeLoFTR(q_pts, t_pts, conf, batch_indexes=batch_idx)
    matcher: LocalMatcher = LoFTRMatcher(device="cpu", model=model)

    res = matcher.match(query, tile)
    assert res.num_matches == 6
    assert res.query_pts.shape == (6, 2)
    assert res.tile_pts.shape == (6, 2)
    assert res.query_pts.dtype == np.float64
    assert res.tile_pts.dtype == np.float64
    assert res.scores is not None
    assert res.scores.shape == (6,)
    assert res.scores.dtype == np.float64
    keep = batch_idx == 0
    np.testing.assert_allclose(res.query_pts, q_pts[keep], atol=1e-5)
    np.testing.assert_allclose(res.tile_pts, t_pts[keep], atol=1e-5)

    # Single-match edge case preserves (1, 2) and (1,) shapes.
    one_model = _FakeLoFTR(q_pts[:1], t_pts[:1], conf[:1])
    one_res = LoFTRMatcher(device="cpu", model=one_model).match(query, tile)
    assert one_res.num_matches == 1
    assert one_res.query_pts.shape == (1, 2)
    assert one_res.tile_pts.shape == (1, 2)
    assert one_res.scores is not None
    assert one_res.scores.shape == (1,)

    # Zero-match degenerate output.
    empty_model = _FakeLoFTR(
        np.empty((0, 2), dtype=np.float32),
        np.empty((0, 2), dtype=np.float32),
        np.empty((0,), dtype=np.float32),
    )
    empty_res = LoFTRMatcher(device="cpu", model=empty_model).match(query, tile)
    assert empty_res.num_matches == 0
    assert empty_res.query_pts.shape == (0, 2)
    assert empty_res.tile_pts.shape == (0, 2)
    assert empty_res.query_pts.dtype == np.float64
    assert empty_res.tile_pts.dtype == np.float64
    assert empty_res.scores is not None
    assert empty_res.scores.shape == (0,)
    assert empty_res.scores.dtype == np.float64

    # Omitted confidence yields scores=None.
    no_conf_model = _FakeLoFTR(
        np.empty((0, 2), dtype=np.float32),
        np.empty((0, 2), dtype=np.float32),
        None,
    )
    no_conf_res = LoFTRMatcher(device="cpu", model=no_conf_model).match(query, tile)
    assert no_conf_res.num_matches == 0
    assert no_conf_res.scores is None

    # All matches belonging to non-zero batch index -> empty result.
    wrong_batch = _FakeLoFTR(q_pts[:2], t_pts[:2], conf[:2], batch_indexes=np.array([1, 1]))
    wrong_batch_res = LoFTRMatcher(device="cpu", model=wrong_batch).match(query, tile)
    assert wrong_batch_res.num_matches == 0
    assert wrong_batch_res.query_pts.shape == (0, 2)
    assert wrong_batch_res.scores is not None
    assert wrong_batch_res.scores.shape == (0,)

    # Validation checks.
    with pytest.raises(ValueError, match="pretrained"):
        LoFTRMatcher(pretrained="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="HxWx3"):
        LoFTRMatcher(device="cpu", model=empty_model).match(
            np.zeros((32, 32), dtype=np.uint8), tile
        )


def test_loftr_plugs_directly_into_rerank_candidates() -> None:
    world = make_world(256, seed=9)
    tiles = make_tiles(256, 256, 128, (0.5, 0.0, 0.0, 0.0, -0.5, 0.0))
    cand_tiles = [
        CandidateTile(
            tile=tiles[0],
            image=world[
                tiles[0].row : tiles[0].row + tiles[0].size,
                tiles[0].col : tiles[0].col + tiles[0].size,
            ],
            retrieval_score=0.7,
        ),
        CandidateTile(
            tile=tiles[1],
            image=world[
                tiles[1].row : tiles[1].row + tiles[1].size,
                tiles[1].col : tiles[1].col + tiles[1].size,
            ],
            retrieval_score=0.9,
        ),
    ]
    query = render_frame(world, 0.5, east=32.0, north=-32.0, heading_deg=10.0, footprint_m=64.0)

    q0, t0 = _make_similarity_correspondences(n_inliers=20, n_outliers=5, seed=51)
    q1, t1 = _make_similarity_correspondences(n_inliers=7, n_outliers=10, seed=52)
    responses = [
        (q0, t0, np.full(len(q0), 0.9, dtype=np.float32)),
        (q1, t1, np.full(len(q1), 0.8, dtype=np.float32)),
    ]
    call_idx = 0

    class _SeqLoFTR:
        def __call__(self, data: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
            nonlocal call_idx
            kp0, kp1, cf = responses[call_idx]
            call_idx += 1
            return {
                "keypoints0": torch.from_numpy(kp0.astype(np.float32)),
                "keypoints1": torch.from_numpy(kp1.astype(np.float32)),
                "confidence": torch.from_numpy(cf),
            }

    matcher: LocalMatcher = LoFTRMatcher(device="cpu", model=_SeqLoFTR())
    summary = rerank_candidates(query, cand_tiles, matcher, min_inliers=4, seed=0)

    assert call_idx == 2
    assert [r.original_index for r in summary.ranked] == [0, 1]
    assert [r.inlier_count for r in summary.ranked] == [20, 7]
    assert summary.top2_inlier_margin == 13
    stage4 = summary.to_stage4_candidates(top_k=1)
    assert stage4[0].tile == tiles[0]
    assert stage4[0].rerank_inliers == 20
