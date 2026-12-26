"""Offline unit tests for AMP precision, .npz tile-feature cache, and test-split guard."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
import torch

from uav_geoloc.config import (
    ConditionConfig,
    DatasetConfig,
    ExperimentConfig,
    RetrievalConfig,
    load_experiment_config,
    resolve_paths,
)
from uav_geoloc.feature_cache import (
    FeatureCacheKey,
    get_or_compute_tile_features,
    guard_experiment_split,
    load_tile_features,
    save_tile_features,
)
from uav_geoloc.features import DinoV2Extractor, resolve_autocast_dtype

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_run_experiment_module() -> ModuleType:
    script_path = REPO_ROOT / "scripts" / "run_experiment.py"
    spec = importlib.util.spec_from_file_location("run_experiment", script_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _TinyBackbone(torch.nn.Module):
    """Deterministic lightweight stand-in for DINOv2 backbone (no weights or network)."""

    def __init__(self, dim: int = 16, num_patches: int = 4) -> None:
        super().__init__()
        self.dim = dim
        self.num_patches = num_patches
        self.proj = torch.nn.Linear(3, dim, bias=False)
        with torch.no_grad():
            self.proj.weight.copy_(torch.linspace(0.1, 1.0, dim * 3).view(dim, 3))

    def forward_features(self, batch: torch.Tensor) -> dict[str, torch.Tensor]:
        pooled = batch.mean(dim=(2, 3))  # (B, 3)
        cls = self.proj(pooled)  # (B, dim)
        patches = cls.unsqueeze(1).repeat(1, self.num_patches, 1)
        return {"x_norm_clstoken": cls, "x_norm_patchtokens": patches}


def test_resolve_autocast_dtype_cpu_fallback_and_cuda_dtypes() -> None:
    assert resolve_autocast_dtype("fp32", "cpu", torch) is None
    assert resolve_autocast_dtype("bf16", "cpu", torch) is None
    assert resolve_autocast_dtype("fp16", "cpu", torch) is None
    assert resolve_autocast_dtype("fp32", "cuda", torch) is None
    assert resolve_autocast_dtype("bf16", "cuda", torch) is torch.bfloat16
    assert resolve_autocast_dtype("fp16", "cuda:0", torch) is torch.float16
    with pytest.raises(ValueError, match="precision must be one of"):
        resolve_autocast_dtype("int8", "cuda", torch)


def test_dinov2_extractor_precision_cpu_fallback_runs_cleanly() -> None:
    backbone = _TinyBackbone()
    ext = DinoV2Extractor(
        model_name="dinov2_vits14",
        image_size=28,
        device="cpu",
        backbone=backbone,
        precision="bf16",
    )
    assert ext.precision == "bf16"
    assert ext.effective_precision == "fp32"

    imgs = [
        np.full((28, 28, 3), 64, dtype=np.uint8),
        np.full((28, 28, 3), 192, dtype=np.uint8),
    ]
    out = ext(imgs)
    assert out["cls"].shape == (2, 16)
    assert out["gem"].shape == (2, 16)
    assert out["cls"].dtype == np.float32
    assert np.allclose(np.linalg.norm(out["cls"], axis=1), 1.0, atol=1e-5)


def test_retrieval_config_rejects_invalid_precision(tmp_path: Path) -> None:
    bad = tmp_path / "bad_prec.yaml"
    bad.write_text(
        "dataset:\n  name: synthetic\nretrieval:\n  precision: fp8\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"retrieval\.precision"):
        load_experiment_config(bad)


def test_resolve_paths_reads_cache_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("UAV_GEOLOC_CACHE_DIR", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(
        f"UAV_GEOLOC_CACHE_DIR={tmp_path / 'features_cache'}\n",
        encoding="utf-8",
    )
    paths = resolve_paths(env_file=env_file)
    assert paths.cache_dir == tmp_path / "features_cache"


def test_feature_cache_key_is_deterministic_and_descriptor_order_invariant() -> None:
    k1 = FeatureCacheKey(
        dataset="swissimage",
        split="dev",
        map_path="swissimage/dev/orthophoto.tif",
        model_name="dinov2_vits14",
        image_size=224,
        tile_overlap=0.5,
        altitude_m=100.0,
        fov_deg=70.0,
        num_tiles=42,
        descriptors=("cls", "gem"),
        precision="bf16",
    )
    k2 = FeatureCacheKey(
        dataset="swissimage",
        split="dev",
        map_path="swissimage/dev/orthophoto.tif",
        model_name="dinov2_vits14",
        image_size=224,
        tile_overlap=0.5,
        altitude_m=100.0,
        fov_deg=70.0,
        num_tiles=42,
        descriptors=("gem", "cls"),
        precision="bf16",
    )
    k3 = FeatureCacheKey(
        dataset="swissimage",
        split="val",
        map_path="swissimage/val/orthophoto.tif",
        model_name="dinov2_vits14",
        image_size=224,
        tile_overlap=0.5,
        altitude_m=100.0,
        fov_deg=70.0,
        num_tiles=42,
        descriptors=("cls", "gem"),
        precision="bf16",
    )
    assert k1.digest() == k2.digest()
    assert k1.filename() == k2.filename()
    assert k1.digest() != k3.digest()
    assert k1.filename().startswith("swissimage_dev_dinov2_vits14_")
    assert k1.filename().endswith(".npz")


def test_feature_cache_key_separates_synthetic_worlds_and_vlad_inputs() -> None:
    base = FeatureCacheKey(
        dataset="synthetic",
        split="dev",
        model_name="dinov2_vits14",
        image_size=224,
        tile_overlap=0.5,
        altitude_m=80.0,
        fov_deg=70.0,
        num_tiles=49,
        descriptors=("cls", "gem", "vlad"),
        map_size=2000,
        resolution_m=0.5,
        seed=0,
    )
    variants = [
        dataclasses.replace(base, seed=1),
        dataclasses.replace(base, map_size=1600),
        dataclasses.replace(base, resolution_m=1.0),
        dataclasses.replace(base, vlad_model_path="artifacts/a/vlad_pca.npz"),
    ]
    digests = {base.digest(), *(v.digest() for v in variants)}
    assert len(digests) == 1 + len(variants)


def test_feature_cache_key_unused_optional_fields_keep_old_digest() -> None:
    key = FeatureCacheKey(
        dataset="swissimage",
        split="dev",
        map_path="swissimage/dev/orthophoto.tif",
        model_name="dinov2_vits14",
        image_size=224,
        tile_overlap=0.5,
        altitude_m=100.0,
        fov_deg=70.0,
        num_tiles=42,
        descriptors=("cls", "gem"),
    )
    payload = key.canonical_payload()
    for name in (
        "map_size",
        "resolution_m",
        "seed",
        "vlad_model_path",
        "region_id",
        "tile_size_px",
    ):
        assert name not in payload


def test_save_and_load_tile_features_validation(tmp_path: Path) -> None:
    path = tmp_path / "cache" / "bundle.npz"
    cls_arr = np.arange(20, dtype=np.float32).reshape(5, 4)
    gem_arr = np.arange(20, 40, dtype=np.float32).reshape(5, 4)
    meta = {"commit_hash": "abc1234", "epsg": 32632, "split": "dev"}

    save_tile_features(path, {"cls": cls_arr, "gem": gem_arr}, metadata=meta)
    loaded = load_tile_features(path, expected_descriptors=("cls", "gem"), expected_num_tiles=5)
    assert loaded.metadata == meta
    assert np.array_equal(loaded.descriptors["cls"], cls_arr)
    assert np.array_equal(loaded.descriptors["gem"], gem_arr)

    with pytest.raises(ValueError, match="missing descriptors"):
        load_tile_features(path, expected_descriptors=("cls", "vlad"))

    with pytest.raises(ValueError, match="expected 9"):
        load_tile_features(path, expected_num_tiles=9)


def test_guard_experiment_split_blocks_test_without_opt_in() -> None:
    guard_experiment_split("dev")
    guard_experiment_split("val")
    guard_experiment_split("test", allow_test_split=True)
    with pytest.raises(ValueError, match="allow-test-split"):
        guard_experiment_split("test")


def test_get_or_compute_tile_features_hit_and_miss(tmp_path: Path) -> None:
    key = FeatureCacheKey(
        dataset="synthetic",
        split="dev",
        model_name="dinov2_vits14",
        image_size=28,
        tile_overlap=0.5,
        altitude_m=80.0,
        fov_deg=70.0,
        num_tiles=3,
        descriptors=("cls", "gem"),
    )
    calls = 0

    def compute() -> dict[str, np.ndarray]:
        nonlocal calls
        calls += 1
        return {
            "cls": np.ones((3, 8), dtype=np.float32),
            "gem": np.full((3, 8), 2.0, dtype=np.float32),
        }

    first, hit1, path1 = get_or_compute_tile_features(
        tmp_path, key, compute, metadata={"commit_hash": "deadbeef", "split": "dev", "epsg": 32632}
    )
    assert hit1 is False
    assert calls == 1
    assert path1 is not None
    assert path1.is_file()

    second, hit2, path2 = get_or_compute_tile_features(
        tmp_path, key, compute, metadata={"commit_hash": "deadbeef", "split": "dev", "epsg": 32632}
    )
    assert hit2 is True
    assert calls == 1
    assert path2 == path1
    assert np.array_equal(first["cls"], second["cls"])
    assert np.array_equal(first["gem"], second["gem"])


def test_run_experiment_feature_cache_parity_and_test_split_guard(tmp_path: Path) -> None:
    run_exp = _load_run_experiment_module()

    def stub_extractor(images: list[np.ndarray]) -> dict[str, np.ndarray]:
        means = np.array([img.mean(axis=(0, 1)) for img in images], dtype=np.float32)
        norms = np.maximum(np.linalg.norm(means, axis=1, keepdims=True), 1e-12)
        unit = means / norms
        return {"cls": unit, "gem": unit.copy()}

    cfg = ExperimentConfig(
        name="cache-parity",
        seed=0,
        dataset=DatasetConfig(
            name="synthetic",
            split="dev",
            map_size=256,
            resolution_m=1.0,
            altitude_m=40.0,
            fov_deg=70.0,
            num_frames=4,
            frame_size=32,
            tile_overlap=0.5,
        ),
        retrieval=RetrievalConfig(
            model_name="dinov2_vits14",
            image_size=28,
            batch_size=4,
            descriptors=("cls", "gem"),
            precision="bf16",
        ),
        conditions=(ConditionConfig(name="ideal"),),
    )

    cache_dir = tmp_path / "feature_cache"
    artifacts_dir = tmp_path / "artifacts"

    # First run: cache miss -> computes and saves .npz
    res1_path = run_exp.run_experiment(
        cfg,
        data_dir=tmp_path,
        artifacts_dir=artifacts_dir,
        extractor=stub_extractor,
        run_name="run1",
        feature_cache_dir=cache_dir,
    )
    res1: dict[str, Any] = json.loads(res1_path.read_text(encoding="utf-8"))
    assert res1["feature_cache"]["enabled"] is True
    assert res1["feature_cache"]["hit"] is False
    saved_cache = Path(res1["feature_cache"]["path"])
    assert saved_cache.is_file()

    # Second run: cache hit -> reuses cached tile features with identical recall
    res2_path = run_exp.run_experiment(
        cfg,
        data_dir=tmp_path,
        artifacts_dir=artifacts_dir,
        extractor=stub_extractor,
        run_name="run2",
        feature_cache_dir=cache_dir,
    )
    res2: dict[str, Any] = json.loads(res2_path.read_text(encoding="utf-8"))
    assert res2["feature_cache"]["hit"] is True
    assert res2["metrics"] == res1["metrics"]

    # Held-out test split is blocked unless allow_test_split=True
    test_cfg = ExperimentConfig(
        name="blocked-test",
        seed=0,
        dataset=DatasetConfig(
            name="synthetic",
            split="test",
            map_size=256,
            resolution_m=1.0,
            altitude_m=40.0,
            fov_deg=70.0,
            num_frames=2,
            frame_size=32,
        ),
        retrieval=cfg.retrieval,
        conditions=cfg.conditions,
    )
    with pytest.raises(ValueError, match="allow-test-split"):
        run_exp.run_experiment(
            test_cfg,
            data_dir=tmp_path,
            artifacts_dir=artifacts_dir,
            extractor=stub_extractor,
            run_name="blocked",
        )


def test_run_experiment_feature_cache_misses_for_a_different_synthetic_seed(
    tmp_path: Path,
) -> None:
    """Regression: two synthetic worlds with different seeds must not share cached tiles."""
    run_exp = _load_run_experiment_module()

    def stub_extractor(images: list[np.ndarray]) -> dict[str, np.ndarray]:
        means = np.array([img.mean(axis=(0, 1)) for img in images], dtype=np.float32)
        unit = means / np.maximum(np.linalg.norm(means, axis=1, keepdims=True), 1e-12)
        return {"cls": unit, "gem": unit.copy()}

    def _cfg(seed: int) -> ExperimentConfig:
        return ExperimentConfig(
            name="cache-seed",
            seed=seed,
            dataset=DatasetConfig(
                name="synthetic",
                split="dev",
                map_size=256,
                resolution_m=1.0,
                altitude_m=40.0,
                fov_deg=70.0,
                num_frames=4,
                frame_size=32,
                tile_overlap=0.5,
            ),
            retrieval=RetrievalConfig(
                model_name="dinov2_vits14", image_size=28, batch_size=4, descriptors=("cls", "gem")
            ),
            conditions=(ConditionConfig(name="ideal"),),
        )

    cache_dir = tmp_path / "feature_cache"
    results = []
    for seed in (0, 1):
        path = run_exp.run_experiment(
            _cfg(seed),
            data_dir=tmp_path,
            artifacts_dir=tmp_path / "artifacts",
            extractor=stub_extractor,
            run_name=f"seed{seed}",
            feature_cache_dir=cache_dir,
        )
        results.append(json.loads(path.read_text(encoding="utf-8")))

    assert results[0]["feature_cache"]["hit"] is False
    assert results[1]["feature_cache"]["hit"] is False
    assert results[0]["feature_cache"]["path"] != results[1]["feature_cache"]["path"]
