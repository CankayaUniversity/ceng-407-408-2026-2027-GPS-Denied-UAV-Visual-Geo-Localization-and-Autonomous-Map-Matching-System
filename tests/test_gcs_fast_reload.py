"""Loading the same map again: copy of the map, saved VLAD vocabulary and the shown step."""

import os
import shutil
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import rasterio
import torch
from rasterio.transform import from_origin

from uav_geoloc import maps
from uav_geoloc.config import resolve_paths
from uav_geoloc.features import DinoV2Extractor
from uav_geoloc.gcs_ui import engine as engine_module
from uav_geoloc.gcs_ui import load_index_html
from uav_geoloc.gcs_ui.jobs import SweepJobManager
from uav_geoloc.gcs_ui.sources import DataSourceRegistry
from uav_geoloc.gcs_ui.steps import report_step
from uav_geoloc.synthetic import make_world


def _write_map(path: Path, seed: int = 0) -> Path:
    image = make_world(200, seed=seed)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=200,
        width=200,
        count=3,
        dtype="uint8",
        crs="EPSG:32649",
        transform=from_origin(500_000.0, 3_100_000.0, 1.0, 1.0),
    ) as dst:
        dst.write(np.moveaxis(image, -1, 0))
    return path


def test_map_is_read_from_its_file_only_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, cache = _write_map(tmp_path / "map.tif"), tmp_path / "copies"
    direct = maps.load_utm_map(source)
    assert not cache.exists()
    first = maps.load_utm_map(source, cache_dir=cache)

    def fail(paths: Any) -> Any:
        raise AssertionError("read again")

    with monkeypatch.context() as patch:
        patch.setattr(maps, "_read_utm_map", fail)
        again = maps.load_utm_map(source, cache_dir=cache)
    for image, transform, epsg in (first, again):
        assert np.array_equal(image, direct[0])
        assert (transform, epsg) == direct[1:]

    _write_map(source, seed=1)
    os.utime(source, ns=(1, 1))
    changed = maps.load_utm_map(source, cache_dir=cache)[0]
    assert np.array_equal(changed, maps.load_utm_map(source)[0])
    assert not np.array_equal(changed, direct[0])


def test_map_loads_without_a_usable_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source, cache = _write_map(tmp_path / "map.tif"), tmp_path / "copies"
    expected = maps.load_utm_map(source, cache_dir=cache)[0]
    for file in cache.rglob("*.npy"):
        file.write_bytes(b"broken")
    assert np.array_equal(maps.load_utm_map(source, cache_dir=cache)[0], expected)
    assert np.array_equal(maps.load_utm_map(source, cache_dir=cache)[0], expected)

    full = tmp_path / "full"
    usage = shutil.disk_usage(tmp_path)
    monkeypatch.setattr(maps.shutil, "disk_usage", lambda _: usage._replace(free=1000))
    assert np.array_equal(maps.load_utm_map(source, cache_dir=full)[0], expected)
    assert not list(full.rglob("*.npy"))


class _Backbone(torch.nn.Module):
    def forward_features(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        patches = torch.nn.functional.unfold(x, 14, stride=14).transpose(1, 2)[..., ::49]
        return {"x_norm_clstoken": patches.mean(1), "x_norm_patchtokens": patches}


@pytest.fixture
def fits(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Use a tiny model instead of DINOv2, and count how often VLAD is fitted."""
    calls: list[int] = []

    class Tiny(DinoV2Extractor):
        def __init__(self, model_name: str = "", vlad: Any = None) -> None:
            super().__init__(image_size=28, device="cpu", vlad=vlad, backbone=_Backbone())

        def fit_vlad(self, images: list[np.ndarray], **kwargs: Any) -> Any:
            calls.append(len(images))
            return super().fit_vlad(images, **{**kwargs, "num_clusters": 2, "out_dim": 4})

    monkeypatch.setattr(engine_module, "DinoV2Extractor", Tiny)
    return calls


def _load(registry: DataSourceRegistry, tmp_path: Path) -> engine_module.GCSSceneEngine:
    return registry.load_scene(
        "custom_geotiff",
        params={"map_path": str(tmp_path / "map.tif"), "altitude_m": 40.0},
        descriptors=["gem", "vlad"],
        use_stub=False,
    )


def test_vlad_is_fitted_once_and_kept_in_the_cache_folder(tmp_path: Path, fits: list[int]) -> None:
    _write_map(tmp_path / "map.tif")
    cache = tmp_path / "cache"
    before = {p for p in tmp_path.rglob("*")}
    registry = DataSourceRegistry(data_dir=tmp_path, cache_dir=cache)
    first, second = _load(registry, tmp_path), _load(registry, tmp_path)
    assert len(fits) == 1
    np.testing.assert_array_equal(
        first.localize_at(map_col=100, map_row=100, descriptor="vlad", seed=0).predicted_xy,
        second.localize_at(map_col=100, map_row=100, descriptor="vlad", seed=0).predicted_xy,
    )
    new = {p for p in tmp_path.rglob("*")} - before - {cache}
    assert len(new) == 2
    assert all(p.parent == cache for p in new)

    (saved,) = cache.glob("*_vlad.npz")
    saved.write_bytes(b"broken")
    _load(registry, tmp_path)
    _load(registry, tmp_path)
    assert len(fits) == 2


def test_nothing_is_saved_without_a_cache_folder(tmp_path: Path, fits: list[int]) -> None:
    _write_map(tmp_path / "map.tif")
    before = set(tmp_path.rglob("*"))
    _load(DataSourceRegistry(data_dir=tmp_path), tmp_path)
    assert set(tmp_path.rglob("*")) == before


def test_registry_keeps_map_copies_in_the_configured_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("UAV_GEOLOC_MAP_CACHE_DIR", str(tmp_path / "copies"))
    folder = resolve_paths(tmp_path / "none.env").map_cache_dir
    _write_map(tmp_path / "map.tif")
    registry = DataSourceRegistry(data_dir=tmp_path, map_cache_dir=folder)
    registry.load_scene("custom_geotiff", params={"map_path": "map.tif", "altitude_m": 40.0})
    assert len(list((tmp_path / "copies").rglob("*.npy"))) == 1


def test_job_shows_its_current_step() -> None:
    manager, reached, go_on = SweepJobManager(), threading.Event(), threading.Event()

    def run(_: Any) -> dict[str, Any]:
        report_step("Reading the map")
        reached.set()
        go_on.wait(10)
        return {}

    report_step("Outside of a job")  # does nothing
    job_id = manager.submit_custom(run)["job_id"]
    assert reached.wait(10)
    job = manager.get_job(job_id)
    go_on.set()
    assert job is not None
    assert job["step"] == "Reading the map"
    assert "job.step" in load_index_html().decode("utf-8")
