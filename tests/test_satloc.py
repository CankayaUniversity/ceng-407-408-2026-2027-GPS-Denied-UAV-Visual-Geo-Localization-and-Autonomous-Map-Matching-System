"""Offline tests for the SatLoc loader on tiny synthetic files in the published layout."""

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import rasterio
import yaml
from rasterio.transform import from_bounds

from uav_geoloc.config import DatasetConfig
from uav_geoloc.data import FlightDataset, TestSplitAccessError, latlon_to_utm
from uav_geoloc.datasets import ADAPTERS, load_dataset
from uav_geoloc.datasets.satloc import (
    DEFAULT_SATLOC_MANIFEST_PATH,
    SatLocDataset,
    SatLocDatasetAdapter,
    SatLocFrameName,
    load_satloc_manifest,
    parse_satloc_filename,
)

# UTM zone 31N has its central meridian at 3 deg E, where easting is exactly 500 000 m.
WEST, SOUTH, EAST, NORTH = 2.999, 0.0, 3.001, 0.002
FLIGHT = Path("satloc/UAV Data/traj01")
MAP = Path("satloc/Satellite Data/CS_Area1.tif")
# Written out of order: sorting names as text would put frame 10 before frame 9.
NAMES = ("00001@10@3.0002@0.0010.png", "00001@9@3.0000@0.0010.png", "00002@1@3.0000@0.0012.png")
ORDERED = (NAMES[1], NAMES[0], NAMES[2])


def _write_image(path: Path, size: int, value: int, **kwargs: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    driver = "PNG" if path.suffix == ".png" else "GTiff"
    with rasterio.open(
        path, "w", driver=driver, width=size, height=size, count=3, dtype="uint8", **kwargs
    ) as dst:
        dst.write(np.full((3, size, size), value, dtype=np.uint8))


def _write_telemetry(root: Path, names: tuple[str, ...] = NAMES) -> None:
    rows = [f"{name},{-90.0 + i},{40.0 + i}" for i, name in enumerate(names)]
    text = "\n".join(["filename,heading_deg,altitude_m", *rows]) + "\n"
    (root / FLIGHT / "telemetry.csv").write_text(text, encoding="utf-8")


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    transform = from_bounds(WEST, SOUTH, EAST, NORTH, 240, 240)
    _write_image(tmp_path / MAP, 240, 100, crs="EPSG:4326", transform=transform)
    for i, name in enumerate(NAMES):
        _write_image(tmp_path / FLIGHT / name, 8, 10 * (i + 1))
    _write_telemetry(tmp_path)
    return tmp_path


def _dataset(data_dir: Path) -> SatLocDataset:
    return SatLocDataset.from_manifest_path(data_dir, DEFAULT_SATLOC_MANIFEST_PATH)


def test_parse_filename() -> None:
    expected = SatLocFrameName(12, 345, 112.987654, -28.123456)
    assert parse_satloc_filename("00012@345@112.987654@-28.123456.JPG") == expected


@pytest.mark.parametrize(
    "name",
    [
        "1@2@112.9.jpg",
        "a@2@112.9@28.1.jpg",
        "1@2@112.9@28.1",  # no extension: '.1' must not be taken for one
        "1@2@28.1@112.9.jpg",  # latitude and longitude swapped
        "1@2@112.9@28.1.txt",
    ],
)
def test_parse_filename_rejects_malformed_names(name: str) -> None:
    with pytest.raises(ValueError, match="SatLoc image name"):
        parse_satloc_filename(name)


def test_versioned_manifest_is_test_only_and_reads_map_bounds(data_dir: Path) -> None:
    manifest = load_satloc_manifest(DEFAULT_SATLOC_MANIFEST_PATH, data_dir)
    assert manifest.dataset_name == "satloc"
    assert {r.split for r in manifest.regions} == {"test"}
    bounds = manifest.regions[0].bounds
    assert (bounds.west, bounds.south, bounds.east, bounds.north) == pytest.approx(
        (WEST, SOUTH, EAST, NORTH), abs=1e-9
    )


def _split_map_manifest(root: Path) -> Path:
    """Write a manifest whose map comes in a western and a taller eastern part."""
    raw = yaml.safe_load(DEFAULT_SATLOC_MANIFEST_PATH.read_text(encoding="utf-8"))
    raw["regions"] = raw["regions"][:1]
    raw["regions"][0].update(satellite_map=["west.tif", "east.tif"], bounds=None)
    path = root / "split.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    _write_image(
        root / "west.tif",
        8,
        1,
        crs="EPSG:4326",
        transform=from_bounds(2.999, 0.0, 3.0, 0.002, 8, 8),
    )
    _write_image(
        root / "east.tif",
        8,
        2,
        crs="EPSG:4326",
        transform=from_bounds(3.0, -0.001, 3.001, 0.003, 8, 8),
    )
    return path


def test_null_bounds_cover_every_part_of_a_split_map(tmp_path: Path) -> None:
    region = load_satloc_manifest(_split_map_manifest(tmp_path), tmp_path).regions[0]
    assert region.satellite_maps == ("west.tif", "east.tif")
    bounds = region.bounds
    assert (bounds.west, bounds.south, bounds.east, bounds.north) == pytest.approx(
        (2.999, -0.001, 3.001, 0.003), abs=1e-9
    )


def test_missing_part_of_a_split_map_is_named(tmp_path: Path) -> None:
    manifest_path = _split_map_manifest(tmp_path)
    (tmp_path / "east.tif").unlink()
    with pytest.raises(FileNotFoundError, match=r"not found: [^\[]*east\.tif\."):
        load_satloc_manifest(manifest_path, tmp_path)


def test_manifest_fov_is_the_horizontal_share_of_the_diagonal() -> None:
    raw = yaml.safe_load(DEFAULT_SATLOC_MANIFEST_PATH.read_text(encoding="utf-8"))
    half_width = math.tan(math.radians(84.0 / 2)) * 16 / math.hypot(16, 9)
    expected = math.degrees(2 * math.atan(half_width))
    assert raw["regions"][0]["camera"]["fov_deg"] == pytest.approx(expected, abs=0.05)


def test_test_split_guard(data_dir: Path) -> None:
    dataset: FlightDataset = _dataset(data_dir)
    assert dataset.available_splits() == ()
    assert dataset.available_splits(allow_test=True) == ("test",)
    with pytest.raises(TestSplitAccessError):
        list(dataset.iter_frames("test"))
    region = _dataset(data_dir).list_regions("test", allow_test=True)[0]
    with pytest.raises(TestSplitAccessError):
        _dataset(data_dir).load_flight(region)


def test_frames_are_ordered_with_exact_utm_and_telemetry(data_dir: Path) -> None:
    frames = list(_dataset(data_dir).iter_frames("test", allow_test=True))
    assert tuple(f.image_path.name for f in frames) == ORDERED
    assert [f.sequence_index for f in frames] == [0, 1, 2]
    assert {f.epsg for f in frames} == {32631}
    assert frames[0].x == pytest.approx(500_000.0, abs=1e-6)
    # Near the equator 0.001 deg of latitude is 110.574 m, times the UTM scale factor 0.9996.
    assert frames[0].y == pytest.approx(110.574 * 0.9996, abs=1e-2)
    assert (frames[1].x, frames[1].y) == pytest.approx(latlon_to_utm(0.001, 3.0002)[:2])
    # Telemetry is matched by filename, not by row order.
    assert [f.heading_deg for f in frames] == [271.0, 270.0, 272.0]
    assert [f.altitude_m for f in frames] == [41.0, 40.0, 42.0]
    assert int(frames[0].load_image()[0, 0, 0]) == 20


def test_missing_telemetry_is_an_error_not_a_guess(data_dir: Path) -> None:
    _write_telemetry(data_dir, NAMES[:2])
    with pytest.raises(ValueError, match="No telemetry row"):
        list(_dataset(data_dir).iter_frames("test", allow_test=True))

    csv_path = data_dir / FLIGHT / "telemetry.csv"
    csv_path.write_text("filename,heading_deg\n", encoding="utf-8")
    with pytest.raises(ValueError, match="altitude_m"):
        list(_dataset(data_dir).iter_frames("test", allow_test=True))

    csv_path.unlink()
    with pytest.raises(FileNotFoundError, match="no heading or altitude"):
        list(_dataset(data_dir).iter_frames("test", allow_test=True))


def test_rejects_duplicate_and_out_of_region_frames(data_dir: Path) -> None:
    duplicate = data_dir / FLIGHT / "1@9@3.0001@0.0010.png"
    _write_image(duplicate, 8, 0)
    with pytest.raises(ValueError, match="Duplicate SatLoc frame"):
        list(_dataset(data_dir).iter_frames("test", allow_test=True))
    duplicate.unlink()

    outside = "3@1@3.5@0.0010.png"
    _write_image(data_dir / FLIGHT / outside, 8, 0)
    _write_telemetry(data_dir, (*NAMES, outside))
    with pytest.raises(ValueError, match="outside region"):
        list(_dataset(data_dir).iter_frames("test", allow_test=True))


def test_missing_files_explain_the_data_dir(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="UAV_GEOLOC_DATA_DIR"):
        _dataset(tmp_path)


def test_scope_and_dataset_name_are_enforced(data_dir: Path) -> None:
    raw = yaml.safe_load(DEFAULT_SATLOC_MANIFEST_PATH.read_text(encoding="utf-8"))
    path = data_dir / "manifest.yaml"
    raw["regions"][0]["camera"]["modality"] = "thermal"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="modality"):
        load_satloc_manifest(path, data_dir)

    raw["regions"][0]["camera"]["modality"] = "daytime_nadir_rgb"
    raw["dataset"] = "uav_visloc"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="'satloc' manifest"):
        load_satloc_manifest(path, data_dir)


def test_adapter_builds_scene_and_guards_test(data_dir: Path) -> None:
    cfg = DatasetConfig(name="satloc", split="test", num_frames=2)
    assert isinstance(ADAPTERS["satloc"], SatLocDatasetAdapter)
    with pytest.raises(TestSplitAccessError):
        load_dataset(cfg, data_dir=data_dir, seed=0)
    with pytest.raises(ValueError, match="No SatLoc regions"):
        load_dataset(replace(cfg, split="dev"), data_dir=data_dir, seed=0)

    scene = SatLocDatasetAdapter().load(cfg, data_dir, 0, allow_test=True)
    assert (scene.name, scene.split, scene.epsg) == ("satloc", "test", 32631)
    assert len(scene.queries) == 2
    assert scene.tiles
    # Queries and map tiles must share one metric frame.
    query = scene.queries[0]
    assert min(t.x for t in scene.tiles) < query.x < max(t.x for t in scene.tiles)
    assert min(t.y for t in scene.tiles) < query.y < max(t.y for t in scene.tiles)


def test_photos_are_reduced_to_frame_size(data_dir: Path) -> None:
    """Regression: ``frame_size`` was ignored, so every photo stayed at full size."""
    wide = np.zeros((3, 40, 60), dtype=np.uint8)
    path = data_dir / FLIGHT / ORDERED[0]
    with rasterio.open(path, "w", driver="PNG", width=60, height=40, count=3, dtype="uint8") as dst:
        dst.write(wide)
    full, reduced = (
        load_dataset(
            DatasetConfig(name="satloc", split="test", frame_size=size, num_frames=0),
            data_dir,
            seed=0,
            allow_test=True,
        )
        for size in (60, 30)
    )
    # 60 x 40 becomes 30 x 20; the 8 x 8 photos are not enlarged.
    assert [q.image.shape for q in full.queries] == [(40, 60, 3), (8, 8, 3), (8, 8, 3)]
    assert [q.image.shape for q in reduced.queries] == [(20, 30, 3), (8, 8, 3), (8, 8, 3)]
    for a, b in zip(full.queries, reduced.queries, strict=True):
        assert (a.x, a.y, a.heading_deg, a.altitude_m, a.footprint_m) == (
            b.x,
            b.y,
            b.heading_deg,
            b.altitude_m,
            b.footprint_m,
        )
