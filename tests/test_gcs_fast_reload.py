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
from gcs_page import run_page_functions
from rasterio.transform import from_origin

from uav_geoloc import maps
from uav_geoloc.config import resolve_paths
from uav_geoloc.features import DinoV2Extractor
from uav_geoloc.gcs_ui import LocalBackend, RemoteHTTPBackend, load_index_html, saved_files
from uav_geoloc.gcs_ui import engine as engine_module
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


@pytest.fixture
def passes(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Record how many images go through the model in each batch."""
    batches: list[int] = []
    original = DinoV2Extractor.forward_tokens

    def counted(self: DinoV2Extractor, images: list[np.ndarray]) -> Any:
        batches.append(len(images))
        return original(self, images)

    monkeypatch.setattr(DinoV2Extractor, "forward_tokens", counted)
    return batches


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


# ---------- a shared folder that loses files ----------


@pytest.fixture
def two_folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> DataSourceRegistry:
    monkeypatch.setattr(saved_files, "_EXPECTED", set())
    monkeypatch.setattr(saved_files, "_ERRORS", {}, raising=False)
    _write_map(tmp_path / "map.tif")
    return DataSourceRegistry(
        data_dir=tmp_path, cache_dir=tmp_path / "drive", map_cache_dir=tmp_path / "own"
    )


def test_features_are_reused_after_the_shared_folder_lost_them(
    two_folders: DataSourceRegistry, tmp_path: Path, fits: list[int], passes: list[int]
) -> None:
    """Regression: Drive dropped the new files, so every load computed them again."""
    first = _load(two_folders, tmp_path)
    shared = sorted(p.name for p in (tmp_path / "drive").iterdir())
    assert len(shared) == 2
    assert saved_files.lost_files() == []
    for file in (tmp_path / "drive").iterdir():
        file.unlink()
    assert saved_files.lost_files() == shared

    passes.clear()
    again = _load(two_folders, tmp_path)
    assert (len(fits), passes) == (1, [])
    for name, values in first.tile_descriptors.items():
        np.testing.assert_array_equal(values, again.tile_descriptors[name])
    assert saved_files.lost_files() == shared
    info = LocalBackend(again).backend_info()
    assert info["lost_files"] == shared
    assert info["lost_file_errors"] == {}  # the copies worked, and the files disappeared later


def test_shared_features_are_used_on_a_new_computer(
    two_folders: DataSourceRegistry, tmp_path: Path, fits: list[int], passes: list[int]
) -> None:
    _load(two_folders, tmp_path)
    shutil.rmtree(tmp_path / "own")
    passes.clear()
    _load(two_folders, tmp_path)
    assert (len(fits), passes) == (1, [])


def test_load_works_when_the_shared_folder_cannot_be_written(
    two_folders: DataSourceRegistry, tmp_path: Path, fits: list[int]
) -> None:
    (tmp_path / "drive").write_text("not a folder")
    _load(two_folders, tmp_path)
    _load(two_folders, tmp_path)
    assert len(fits) == 1
    assert len(saved_files.lost_files()) == 2


def test_tiles_go_through_the_model_once(
    tmp_path: Path, fits: list[int], passes: list[int]
) -> None:
    """Regression: DINOv2 ran over all tiles for the VLAD fit, and again for the features."""
    _write_map(tmp_path / "map.tif")
    engine = _load(DataSourceRegistry(data_dir=tmp_path), tmp_path)
    assert sum(passes) == len(engine.tiles)

    assert isinstance(engine.extractor, DinoV2Extractor)
    crops = [engine.map_image[t.row : t.row + t.size, t.col : t.col + t.size] for t in engine.tiles]
    direct = engine_module._describe_batched(engine.extractor, crops)
    for name in ("gem", "vlad"):
        np.testing.assert_array_equal(engine.tile_descriptors[name], direct[name])


def test_page_warns_about_lost_files(tmp_path: Path) -> None:
    body = """
      showLostFiles({ lost_files: ["a.npz", "b.npz"], lost_file_errors: { "a.npz": "No space" } });
      const banner = elements["lost-files-warning"];
      const shown = [banner.hidden, banner.textContent];
      showLostFiles({ lost_files: ["a.npz"] });  // an older backend does not know the reason
      shown.push(banner.textContent);
      showLostFiles({ mode: "local" });
      console.log(JSON.stringify([...shown, banner.hidden]));
    """
    hidden, text, old_backend, hidden_later = run_page_functions(tmp_path, ("showLostFiles",), body)
    assert (hidden, hidden_later) == (False, True)
    assert "2 saved files" in text
    assert "a.npz (could not be saved: No space)" in text
    assert "b.npz (was saved, but disappeared later)" in text
    assert "Editor" not in text
    assert "a.npz." in old_backend


def test_backend_tells_why_a_copy_failed(
    two_folders: DataSourceRegistry,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fits: list[int],
    passes: list[int],
) -> None:
    real_copy = shutil.copyfile

    def read_only(source: Path, target: Path) -> Any:
        if tmp_path / "drive" in Path(target).parents:
            raise PermissionError(13, "Permission denied", str(target))
        return real_copy(source, target)

    monkeypatch.setattr(saved_files.shutil, "copyfile", read_only)
    engine = _load(two_folders, tmp_path)
    info = LocalBackend(engine).backend_info()
    assert len(info["lost_files"]) == 2
    # Without the path, which can hold the ID of the Drive folder.
    assert info["lost_file_errors"] == dict.fromkeys(info["lost_files"], "Permission denied")

    # A later copy that works clears the error.
    monkeypatch.setattr(saved_files.shutil, "copyfile", real_copy)
    for name in info["lost_files"]:
        saved_files.publish(name, tmp_path / "drive", tmp_path / "own" / "features")
    assert saved_files.lost_files() == []
    assert saved_files.lost_file_errors() == {}


def test_remote_backend_passes_the_errors_on() -> None:
    remote = RemoteHTTPBackend("http://127.0.0.1:9")
    seen = remote._seen_from_here({"lost_files": ["a"], "lost_file_errors": {"a": "No space"}})
    assert seen["lost_file_errors"] == {"a": "No space"}
    assert remote._seen_from_here({})["lost_file_errors"] == {}
