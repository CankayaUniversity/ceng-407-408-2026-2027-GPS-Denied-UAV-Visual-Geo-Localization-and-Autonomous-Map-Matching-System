"""Offline unit tests for VLAD vocabulary, encoding, PCA projection, and extractor integration."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from uav_geoloc.config import (
    ConditionConfig,
    DatasetConfig,
    ExperimentConfig,
    RetrievalConfig,
    load_experiment_config,
)
from uav_geoloc.features import DinoV2Extractor, VladPCA, fit_kmeans, l2_normalize, vlad_encode

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_experiment import run_experiment


class _StubBackbone(torch.nn.Module):
    """Deterministic tiny backbone mimicking DINOv2 forward_features offline."""

    def __init__(self, embed_dim: int = 8) -> None:
        super().__init__()
        self.embed_dim = embed_dim

    def forward_features(self, batch: torch.Tensor) -> dict[str, torch.Tensor]:
        # Pool spatial 4x4 grid into 16 patch tokens and derive features deterministically.
        b = batch.shape[0]
        pooled = torch.nn.functional.adaptive_avg_pool2d(batch, (4, 4))  # (B, 3, 4, 4)
        tokens_3 = pooled.flatten(2).permute(0, 2, 1)  # (B, 16, 3)
        repeats = (self.embed_dim + 2) // 3
        patches = tokens_3.repeat(1, 1, repeats)[..., : self.embed_dim].contiguous()
        # Add position-dependent variation so patches are non-identical.
        pos = torch.linspace(-0.5, 0.5, steps=16, device=batch.device).view(1, 16, 1)
        patches = patches + pos
        cls = patches.mean(dim=1)
        assert patches.shape == (b, 16, self.embed_dim)
        return {"x_norm_clstoken": cls, "x_norm_patchtokens": patches}


def test_vlad_encode_exact_two_cluster_residuals() -> None:
    centroids = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    # Sample 0 has one patch near cluster 0 and one near cluster 1.
    p0 = np.array([3.0, 4.0])  # L2 -> [0.6, 0.8], assigned to cluster 1 ([0, 1])
    p1 = np.array([4.0, 3.0])  # L2 -> [0.8, 0.6], assigned to cluster 0 ([1, 0])
    # Sample 1 has both patches assigned to cluster 0 -> cluster 1 residual must remain [0, 0].
    p2 = np.array([1.0, 0.0])  # L2 -> [1.0, 0.0], residual [0, 0]
    p3 = np.array([0.8, 0.6])  # L2 -> [0.8, 0.6], assigned to cluster 0, residual [-0.2, 0.6]

    patches = np.array([[p1, p0], [p2, p3]], dtype=np.float64)
    encoded = vlad_encode(patches, centroids)
    assert encoded.shape == (2, 4)

    # Hand-compute Sample 0:
    # p1_norm = [0.8, 0.6] -> cluster 0 ([1, 0]), r0 = [-0.2, 0.6], intra = [-1, 3]/sqrt(10)
    # p0_norm = [0.6, 0.8] -> cluster 1 ([0, 1]), r1 = [0.6, -0.2], intra = [3, -1]/sqrt(10)
    # Concatenated norm is sqrt(1 + 1) = sqrt(2), so global L2 divides by sqrt(20).
    expected_0 = np.array([-1.0, 3.0, 3.0, -1.0]) / np.sqrt(20.0)
    np.testing.assert_allclose(encoded[0], expected_0, atol=1e-12)

    # Hand-compute Sample 1:
    # Both assigned to cluster 0; sum residual = [0, 0] + [-0.2, 0.6] = [-0.2, 0.6].
    # Cluster 0 intra-norm = [-1, 3]/sqrt(10); cluster 1 empty = [0, 0]; global L2 leaves norm 1.
    expected_1 = np.array([-1.0 / np.sqrt(10.0), 3.0 / np.sqrt(10.0), 0.0, 0.0])
    np.testing.assert_allclose(encoded[1], expected_1, atol=1e-12)


def test_fit_kmeans_recovers_well_separated_clusters() -> None:
    rng = np.random.default_rng(7)
    true_centers = l2_normalize(
        np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
    )
    points = np.vstack([c + 0.02 * rng.normal(size=(15, 4)) for c in true_centers])
    points = l2_normalize(points)

    learned = fit_kmeans(points, num_clusters=4, seed=0)
    assert learned.shape == (4, 4)

    # Every true center should match a learned centroid closely.
    sims = l2_normalize(learned) @ true_centers.T
    np.testing.assert_allclose(sims.max(axis=0), np.ones(4), atol=1e-2)

    with pytest.raises(ValueError, match="num_clusters"):
        fit_kmeans(points, num_clusters=0)
    with pytest.raises(ValueError, match="at least num_clusters"):
        fit_kmeans(points[:2], num_clusters=4)


@pytest.mark.parametrize("out_dim", [256, 512])
def test_vlad_pca_configurable_dims_256_and_512(out_dim: int) -> None:
    rng = np.random.default_rng(42)
    # 32 clusters * 16 patch_dim = 512 raw VLAD dim; N=24 (< out_dim) also tests low-rank PCA.
    dev_patches = rng.normal(size=(24, 12, 16)).astype(np.float32)
    query_patches = rng.normal(size=(5, 12, 16)).astype(np.float32)

    model = VladPCA.fit(dev_patches, num_clusters=32, out_dim=out_dim, seed=0)
    assert model.num_clusters == 32
    assert model.patch_dim == 16
    assert model.out_dim == out_dim

    desc = model(query_patches)
    assert desc.shape == (5, out_dim)
    assert desc.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(desc, axis=1), np.ones(5), atol=1e-5)


def test_vlad_pca_full_rank_with_out_dim_slice_and_save_reload(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    dev_patches = rng.normal(size=(40, 10, 8))  # float64, 4 clusters * 8 = 32 raw VLAD dim
    query_patches = rng.normal(size=(7, 10, 8))

    model_16 = VladPCA.fit(dev_patches, num_clusters=4, out_dim=16, seed=3)
    model_8 = VladPCA.fit(dev_patches, num_clusters=4, out_dim=8, seed=3)

    # Slicing top-8 components from the 16-dim model must match fitting out_dim=8 directly.
    sliced_8 = model_16.with_out_dim(8)
    np.testing.assert_allclose(sliced_8(query_patches), model_8(query_patches), atol=1e-12)

    # Save and reload round-trip produces identical descriptors.
    saved_path = model_16.save(tmp_path / "vocab" / "vlad_pca.npz")
    assert saved_path.is_file()
    reloaded = VladPCA.load(saved_path)
    out_orig = model_16(query_patches)
    out_loaded = reloaded(query_patches)
    assert out_loaded.dtype == np.float64
    np.testing.assert_allclose(out_loaded, out_orig, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(out_loaded, axis=1), np.ones(7), atol=1e-12)

    # Whiten option also round-trips cleanly.
    whitened = VladPCA.fit(dev_patches, num_clusters=4, out_dim=8, whiten=True, seed=3)
    w_path = whitened.save(tmp_path / "whitened.npz")
    np.testing.assert_allclose(
        VladPCA.load(w_path)(query_patches), whitened(query_patches), atol=1e-12
    )

    with pytest.raises(ValueError, match="out_dim"):
        VladPCA.fit(dev_patches, num_clusters=4, out_dim=64)


def test_vlad_pca_synthetic_retrieval_recall_is_perfect_on_distinct_tiles() -> None:
    rng = np.random.default_rng(99)
    # Construct 12 distinct synthetic "tiles", each with its own dominant patch subspace signature.
    num_tiles, patches_per_tile, dim = 12, 16, 12
    tile_bases = rng.normal(size=(num_tiles, 2, dim))
    tile_patches = np.stack(
        [
            tile_bases[i, rng.integers(0, 2, size=patches_per_tile)]
            + 0.05 * rng.normal(size=(patches_per_tile, dim))
            for i in range(num_tiles)
        ],
        axis=0,
    )
    query_patches = tile_patches + 0.03 * rng.normal(size=tile_patches.shape)

    vlad = VladPCA.fit(tile_patches, num_clusters=8, out_dim=10, seed=0)
    index_vecs = vlad(tile_patches)
    query_vecs = vlad(query_patches)
    top1 = np.argmax(query_vecs @ index_vecs.T, axis=1)
    assert np.array_equal(top1, np.arange(num_tiles))


def test_dinov2_extractor_with_stub_backbone_and_vlad(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    images = [rng.integers(0, 256, size=(28, 28, 3), dtype=np.uint8) for _ in range(10)]

    extractor = DinoV2Extractor(image_size=28, device="cpu", backbone=_StubBackbone(embed_dim=8))
    base_out = extractor(images[:3])
    assert set(base_out.keys()) == {"cls", "gem"}

    fitted = extractor.fit_vlad(images, num_clusters=4, out_dim=12, batch_size=4, seed=0)
    with_vlad = extractor(images[:3])
    assert set(with_vlad.keys()) == {"cls", "gem", "vlad"}
    assert with_vlad["vlad"].shape == (3, 12)
    assert with_vlad["vlad"].dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(with_vlad["vlad"], axis=1), np.ones(3), atol=1e-5)

    # Reloading via path argument in DinoV2Extractor constructor produces identical VLAD vectors.
    model_path = fitted.save(tmp_path / "stub_vlad.npz")
    reloaded_ext = DinoV2Extractor(
        image_size=28,
        device="cpu",
        vlad=model_path,
        backbone=_StubBackbone(embed_dim=8),
    )
    np.testing.assert_allclose(reloaded_ext(images[:3])["vlad"], with_vlad["vlad"], atol=1e-6)


def test_config_and_run_experiment_vlad_guard_and_stub(tmp_path: Path) -> None:
    yaml_path = tmp_path / "exp.yaml"
    yaml_path.write_text(
        "name: vlad-cfg\n"
        "seed: 0\n"
        "dataset:\n"
        "  name: synthetic\n"
        "  split: dev\n"
        "retrieval:\n"
        "  descriptors: [cls, gem, vlad]\n"
        "  vlad_clusters: 16\n"
        "  vlad_dim: 128\n",
        encoding="utf-8",
    )
    cfg = load_experiment_config(yaml_path)
    assert cfg.retrieval.descriptors == ("cls", "gem", "vlad")
    assert cfg.retrieval.vlad_clusters == 16
    assert cfg.retrieval.vlad_dim == 128

    # With a stub extractor providing cls/gem/vlad, run_experiment logs all 3 descriptors.
    def stub_all(images: list[np.ndarray]) -> dict[str, np.ndarray]:
        means = np.array([img.mean(axis=(0, 1)) for img in images], dtype=np.float32)
        unit = l2_normalize(means)
        return {"cls": unit, "gem": unit, "vlad": unit}

    small_cfg = ExperimentConfig(
        name="vlad-stub-exp",
        seed=0,
        dataset=DatasetConfig(
            name="synthetic",
            split="dev",
            map_size=240,
            resolution_m=1.0,
            altitude_m=40.0,
            fov_deg=90.0,
            num_frames=3,
            frame_size=28,
        ),
        retrieval=RetrievalConfig(batch_size=2, descriptors=("cls", "gem", "vlad")),
        conditions=(ConditionConfig(name="ideal"),),
    )
    res_path = run_experiment(
        small_cfg,
        data_dir=tmp_path / "data",
        artifacts_dir=tmp_path / "artifacts",
        extractor=stub_all,
        run_name="vlad_run",
    )
    payload = json.loads(res_path.read_text(encoding="utf-8"))
    assert [m["descriptor"] for m in payload["metrics"]] == ["cls", "gem", "vlad"]

    # Non-dev splits must not fit a fresh VLAD vocabulary without vlad_model_path.
    val_cfg = ExperimentConfig(
        name="val-no-vocab",
        seed=0,
        dataset=DatasetConfig(
            name="synthetic",
            split="val",
            map_size=240,
            resolution_m=1.0,
            altitude_m=40.0,
            fov_deg=90.0,
            num_frames=2,
            frame_size=28,
        ),
        retrieval=RetrievalConfig(descriptors=("cls", "vlad"), vlad_model_path=None),
        conditions=(ConditionConfig(name="ideal"),),
    )
    with pytest.raises(ValueError, match="vlad_model_path"):
        run_experiment(val_cfg, data_dir=tmp_path / "data", artifacts_dir=tmp_path / "artifacts")
