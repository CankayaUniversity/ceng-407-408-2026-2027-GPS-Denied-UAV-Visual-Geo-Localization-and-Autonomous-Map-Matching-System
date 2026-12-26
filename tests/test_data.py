import importlib.util
import json
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import rasterio
import yaml
from rasterio.errors import NotGeoreferencedWarning
from rasterio.transform import from_origin

from uav_geoloc.config import (
    ConditionConfig,
    DatasetConfig,
    ExperimentConfig,
    RetrievalConfig,
    load_experiment_config,
)
from uav_geoloc.data import (
    CameraMetadata,
    FlightFrame,
    FlightSequence,
    GeoBounds,
    IncompleteRegionError,
    RegionSplit,
    SplitManifest,
    SplitOverlapError,
    TestSplitAccessError,
    UAVVisLocDataset,
    check_region,
    latlon_to_utm,
    load_split_manifest,
    mean_flight_altitude_m,
    normalize_heading_deg,
    summarize_manifest,
    utm_epsg_from_lonlat,
    validate_disjoint_splits,
)
from uav_geoloc.datasets import load_dataset
from uav_geoloc.retrieval_ablation import (
    AblationDatasetConfig,
    AblationEvalConfig,
    AblationRetrievalConfig,
    RetrievalAblationConfig,
    load_uav_visloc_ablation_scenes,
    run_retrieval_ablation,
)
from uav_geoloc.synthetic import make_world


def _write_rgb_tiff(
    path: Path,
    image: np.ndarray,
    *,
    georeferenced: bool = False,
    origin_e: float = 500000.0,
    origin_n: float = 3120000.0,
    res: float = 0.5,
    epsg: int = 32649,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    height, width = image.shape[:2]
    kwargs: dict[str, object] = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": 3,
        "dtype": image.dtype,
    }
    if georeferenced:
        kwargs["crs"] = f"EPSG:{epsg}"
        kwargs["transform"] = from_origin(origin_e, origin_n, res, res)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with rasterio.open(path, "w", **kwargs) as dst:
            dst.write(np.moveaxis(image, -1, 0))


def _make_region(
    region_id: str,
    split: str,
    bounds: GeoBounds,
    terrain: str = "urban",
    epsg: int | None = None,
) -> RegionSplit:
    return RegionSplit(
        region_id=region_id,
        split=split,
        terrain=terrain,
        bounds=bounds,
        camera=CameraMetadata(model="DJI-Test", fov_deg=90.0),
        flight_dir=f"uav_visloc/{region_id}/drone",
        metadata_csv=f"uav_visloc/{region_id}/{region_id}.csv",
        satellite_map=f"uav_visloc/{region_id}/satellite{region_id}.tif",
        epsg=epsg,
    )


def _create_synthetic_uav_visloc_tree(tmp_path: Path) -> tuple[Path, SplitManifest]:
    """Build a tiny synthetic UAV-VisLoc directory with dev, val, and test flights."""
    dev_region = _make_region(
        "01",
        "dev",
        GeoBounds(west=112.98, south=28.22, east=113.02, north=28.26),
        terrain="agricultural",
        epsg=32649,
    )
    val_region = _make_region(
        "07",
        "val",
        GeoBounds(west=116.98, south=32.61, east=117.04, north=32.66),
        terrain="mixed",
        epsg=32650,
    )
    test_region = _make_region(
        "09",
        "test",
        GeoBounds(west=117.22, south=31.82, east=117.28, north=31.87),
        terrain="urban",
        epsg=32650,
    )

    world = make_world(240, seed=5)
    for region, (lat0, lon0) in (
        (dev_region, (28.24, 113.00)),
        (val_region, (32.63, 117.00)),
        (test_region, (31.84, 117.25)),
    ):
        e0, n0, epsg = latlon_to_utm(lat0, lon0, epsg=region.resolved_epsg)
        _write_rgb_tiff(
            tmp_path / region.satellite_maps[0],
            world,
            georeferenced=True,
            origin_e=e0 - 60.0,
            origin_n=n0 + 60.0,
            res=0.5,
            epsg=epsg,
        )
        rows = ["filename,date,lat,lon,height,Phi1,Phi2,Phi3"]
        for i in range(3):
            fname = f"{region.region_id}_{i:04d}.tif"
            frame_img = np.full((16, 16, 3), fill_value=20 + i * 30, dtype=np.uint8)
            _write_rgb_tiff(tmp_path / region.flight_dir / fname, frame_img)
            lat = lat0 + i * 0.0001
            lon = lon0 + i * 0.0001
            heading = (-15.0 + i * 45.0) if i == 0 else (30.0 * i)
            rows.append(
                f"{fname},2024-06-01T10:00:0{i},{lat:.6f},{lon:.6f},{30.0 + i * 5.0},{heading},0,0"
            )
        csv_path = tmp_path / region.metadata_csv
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    manifest = SplitManifest(
        dataset_name="uav_visloc",
        version="test",
        regions=(dev_region, val_region, test_region),
    )
    return tmp_path, manifest


def test_camera_and_frame_schema_validation(tmp_path: Path) -> None:
    cam = CameraMetadata(model="DJI-M300", fov_deg=90.0)
    frame = FlightFrame(
        frame_id="f001",
        flight_id="01_flight",
        sequence_index=0,
        image_path=tmp_path / "f001.tif",
        x=500000.0,
        y=3120000.0,
        epsg=32649,
        heading_deg=-45.0,
        altitude_m=100.0,
        camera=cam,
        terrain="urban",
        timestamp_s=10.0,
        split="dev",
        region_id="01",
    )
    assert frame.heading_deg == pytest.approx(315.0)
    assert frame.footprint_m == pytest.approx(200.0)
    assert normalize_heading_deg(360.0) == 0.0

    with pytest.raises(ValueError, match="modality"):
        CameraMetadata(model="ThermalCam", fov_deg=60.0, modality="thermal")
    with pytest.raises(ValueError, match="modality"):
        CameraMetadata(model="ObliqueCam", fov_deg=60.0, modality="oblique")
    with pytest.raises(ValueError, match="fov_deg"):
        CameraMetadata(model="BadFOV", fov_deg=180.0)
    with pytest.raises(ValueError, match="altitude_m"):
        FlightFrame(
            frame_id="f002",
            flight_id="01_flight",
            sequence_index=1,
            image_path=tmp_path / "f002.tif",
            x=500000.0,
            y=3120000.0,
            epsg=32649,
            heading_deg=0.0,
            altitude_m=0.0,
            camera=cam,
            terrain="urban",
        )


def test_utm_epsg_and_projection_exact_values() -> None:
    # Zone 36N central meridian is 33E; equator at central meridian maps to (500000, 0).
    assert utm_epsg_from_lonlat(33.0, 0.0) == 32636
    assert utm_epsg_from_lonlat(113.0, 28.24) == 32649
    assert utm_epsg_from_lonlat(-46.63, -23.55) == 32723
    assert utm_epsg_from_lonlat(180.0, 10.0) == 32660

    easting, northing, epsg = latlon_to_utm(0.0, 33.0)
    assert epsg == 32636
    assert easting == pytest.approx(500000.0, abs=1e-6)
    assert northing == pytest.approx(0.0, abs=1e-6)


def test_disjoint_split_validation_and_overlap_detection() -> None:
    dev = _make_region("01", "dev", GeoBounds(10.0, 10.0, 11.0, 11.0))
    val_ok = _make_region("02", "val", GeoBounds(12.0, 10.0, 13.0, 11.0))
    test_ok = _make_region("03", "test", GeoBounds(14.0, 10.0, 15.0, 11.0))
    validate_disjoint_splits([dev, val_ok, test_ok])

    # Interior overlap between dev and val
    val_overlap = _make_region("04", "val", GeoBounds(10.5, 10.5, 11.5, 11.5))
    with pytest.raises(SplitOverlapError, match="Geographic overlap"):
        validate_disjoint_splits([dev, val_overlap])

    # Touching boundary between dev and test is rejected conservatively
    test_touching = _make_region("05", "test", GeoBounds(11.0, 10.0, 12.0, 11.0))
    with pytest.raises(SplitOverlapError, match="Geographic overlap"):
        validate_disjoint_splits([dev, test_touching])

    # Duplicate region ID
    dup = _make_region("01", "val", GeoBounds(20.0, 20.0, 21.0, 21.0))
    with pytest.raises(SplitOverlapError, match="Duplicate region_id"):
        validate_disjoint_splits([dev, dup])


def test_versioned_uav_visloc_manifest_is_valid_and_disjoint() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    manifest = load_split_manifest(repo_root / "configs" / "uav_visloc_splits.yaml")
    assert manifest.dataset_name == "uav_visloc"
    assert manifest.available_splits() == ("dev", "val")
    assert manifest.available_splits(allow_test=True) == ("dev", "val", "test")
    assert len(manifest.regions_for_split("dev")) >= 1
    assert len(manifest.regions_for_split("val")) >= 1
    assert len(manifest.regions_for_split("test", allow_test=True)) >= 1

    summary = summarize_manifest(manifest)
    assert set(summary["splits"]) == {"dev", "val"}


def test_uav_visloc_manifest_matches_the_published_map_corners() -> None:
    """Regression: the bounds were of other places, which hid that 08 and 09 overlap."""
    repo_root = Path(__file__).resolve().parents[1]
    manifest = load_split_manifest(repo_root / "configs" / "uav_visloc_splits.yaml")
    # west, south, east, north from the dataset's satellite_coordinates_range.csv, and the UTM zone.
    expected = {
        "01": (115.970635, 29.702283, 115.996851, 29.774065, 32650),
        "02": (116.033769, 29.725402, 116.064566, 29.817376, 32650),
        "03": (119.805926, 32.29029, 119.900052, 32.355491, 32650),
        "04": (119.90598, 32.151018, 119.954509, 32.254036, 32650),
        "05": (102.340055, 24.650422, 102.365252, 24.666899, 32648),
        "06": (109.63516, 32.346944, 109.656837, 32.373177, 32649),
        "08": (120.136489, 30.903521, 120.252951, 30.947227, 32651),
        "09": (120.030076, 30.910733, 120.149648, 30.999512, 32651),
        "10": (115.776356, 40.341475, 115.794041, 40.355093, 32650),
        "11": (101.013109, 38.807825, 101.092483, 38.852301, 32647),
    }
    assert {
        r.region_id: (
            r.bounds.west,
            r.bounds.south,
            r.bounds.east,
            r.bounds.north,
            r.resolved_epsg,
        )
        for r in manifest.regions
    } == expected
    splits = {r.region_id: r.split for r in manifest.regions}
    assert splits["08"] == splits["09"] == "val"
    # Regions seen during development must never become test regions.
    assert {i for i, split in splits.items() if split == "test"} <= {"09", "10", "11"}


def test_uav_visloc_manifest_has_the_ground_heights_and_the_measured_camera_angle() -> None:
    """Regression: heights above sea level were used as heights above ground."""
    repo_root = Path(__file__).resolve().parents[1]
    manifest = load_split_manifest(repo_root / "configs" / "uav_visloc_splits.yaml")
    ground = {r.region_id: r.ground_elevation_m for r in manifest.regions}
    assert ground == {
        "01": 18.0,
        "02": 16.0,
        "03": 4.0,
        "04": 4.0,
        "05": 1938.0,
        "06": 535.0,
        "08": 2.0,
        "09": 3.0,
        "10": 480.0,
        "11": 1795.0,
    }
    assert {r.camera.fov_deg for r in manifest.regions} == {52.4}


def _official_flight(tmp_path: Path, rows: list[str]) -> tuple[UAVVisLocDataset, RegionSplit]:
    """Region 01 of the test tree with other CSV rows: ``name,time,height``. Ground is at 1000 m."""
    data_dir, manifest = _create_synthetic_uav_visloc_tree(tmp_path)
    region = replace(manifest.regions[0], ground_elevation_m=1000.0)
    lines = ["filename,date,lat,lon,height,Phi1"]
    for row in rows:
        name, time, height = row.split(",")
        lines.append(f"{name}.tif,2024-06-01T{time},28.24,113.0,{height},0")
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        _write_rgb_tiff(data_dir / region.flight_dir / f"{name}.tif", image)
    (data_dir / region.metadata_csv).write_text("\n".join(lines) + "\n", encoding="utf-8")
    regions = (region, *manifest.regions[1:])
    return UAVVisLocDataset(data_dir, replace(manifest, regions=regions)), region


def test_heights_above_sea_level_become_heights_above_ground(tmp_path: Path) -> None:
    dataset, region = _official_flight(tmp_path, ["a,10:00:00,1300", "b,10:00:02,1310.5"])
    frames = dataset.load_flight(region).frames
    assert [f.altitude_m for f in frames] == [300.0, 310.5]
    # The angle is 90 deg, so the photo is twice as wide as the drone is high.
    assert [f.footprint_m for f in frames] == pytest.approx([600.0, 621.0])
    csv_path = dataset.data_dir / region.metadata_csv
    folder = dataset.data_dir / region.flight_dir
    assert mean_flight_altitude_m(csv_path, folder, region.ground_elevation_m) == 305.25

    # ``altitude_m`` is above ground already.
    text = csv_path.read_text(encoding="utf-8").replace("height", "altitude_m")
    csv_path.write_text(text, encoding="utf-8")
    assert [f.altitude_m for f in dataset.load_flight(region).frames] == [1300.0, 1310.5]


def test_flight_listed_out_of_order_is_sorted_and_ground_photos_are_left_out(
    tmp_path: Path,
) -> None:
    """Regression: region 06 lists the end of the flight first, then photos taken on the ground."""
    rows = ["d,11:00:05,1300", "e,11:00:07,1302"]  # the end of the flight
    rows += ["x,10:29:11,960", "y,10:29:12,1040"]  # on the ground, which is not flat
    rows += ["b,10:43:23,1298", "c,10:43:25,1300"]
    dataset, region = _official_flight(tmp_path, rows)
    flight = dataset.load_flight(region)
    assert [f.frame_id for f in flight.frames] == ["b", "c", "d", "e"]
    assert [f.sequence_index for f in flight.frames] == [0, 1, 2, 3]
    assert flight.frames_on_ground == 2
    check = check_region(dataset.data_dir, region)
    assert (check.on_ground, check.complete) == (("x.tif", "y.tif"), True)
    # The GCS sizes its tiles with this mean, so it must be the same photos.
    mean = mean_flight_altitude_m(
        dataset.data_dir / region.metadata_csv,
        dataset.data_dir / region.flight_dir,
        region.ground_elevation_m,
    )
    assert mean == 300.0


def test_wrong_ground_height_is_an_error(tmp_path: Path) -> None:
    """A flight below its ground must not turn into an empty or a shorter one."""
    dataset, region = _official_flight(tmp_path, ["a,10:00:00,900", "b,10:00:02,910"])
    with pytest.raises(ValueError, match="altitude_m must be positive"):
        dataset.load_flight(region)
    with pytest.raises(ValueError, match="ground_elevation_m"):
        replace(region, ground_elevation_m=float("nan"))


def test_test_split_guard_blocks_default_access(tmp_path: Path) -> None:
    data_dir, manifest = _create_synthetic_uav_visloc_tree(tmp_path)
    dataset = UAVVisLocDataset(data_dir=data_dir, manifest=manifest)

    assert dataset.available_splits() == ("dev", "val")
    assert dataset.available_splits(allow_test=True) == ("dev", "val", "test")

    with pytest.raises(TestSplitAccessError, match="allow_test=True"):
        dataset.list_regions("test")
    with pytest.raises(TestSplitAccessError, match="allow_test=True"):
        list(dataset.iter_flights("test"))
    with pytest.raises(TestSplitAccessError, match="allow_test=True"):
        list(dataset.iter_frames("test"))

    test_regions = dataset.list_regions("test", allow_test=True)
    assert len(test_regions) == 1
    with pytest.raises(TestSplitAccessError, match="allow_test=True"):
        dataset.load_flight(test_regions[0])

    test_flight = dataset.load_flight(test_regions[0], allow_test=True)
    assert test_flight.split == "test"
    assert len(test_flight.frames) == 3


def test_uav_visloc_loader_yields_sequential_utm_frames(tmp_path: Path) -> None:
    data_dir, manifest = _create_synthetic_uav_visloc_tree(tmp_path)
    dataset = UAVVisLocDataset(data_dir=data_dir, manifest=manifest)

    frames = list(dataset.iter_frames("dev"))
    assert len(frames) == 3
    assert [f.sequence_index for f in frames] == [0, 1, 2]
    assert all(f.epsg == 32649 for f in frames)
    assert all(f.terrain == "agricultural" for f in frames)
    assert all(f.camera.model == "DJI-Test" and f.camera.fov_deg == 90.0 for f in frames)
    # Heading -15 deg wrapped to 345 deg
    assert frames[0].heading_deg == pytest.approx(345.0)
    assert [f.altitude_m for f in frames] == [30.0, 35.0, 40.0]
    # North/east progression matches increasing lat/lon
    assert frames[0].x < frames[1].x < frames[2].x
    assert frames[0].y < frames[1].y < frames[2].y

    img0 = frames[0].load_image()
    assert img0.shape == (16, 16, 3)
    assert img0.dtype == np.uint8
    assert int(img0[0, 0, 0]) == 20


def test_canonical_utm_csv_and_sequential_order_enforcement(tmp_path: Path) -> None:
    region = _make_region("02", "dev", GeoBounds(113.80, 32.38, 113.82, 32.42), epsg=32650)
    for i in range(2):
        _write_rgb_tiff(
            tmp_path / region.flight_dir / f"f{i}.tif",
            np.zeros((8, 8, 3), dtype=np.uint8),
        )

    csv_path = tmp_path / region.metadata_csv
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    # Out-of-order sequence_index (1 before 0) must be rejected by FlightSequence
    csv_path.write_text(
        "frame_id,filename,sequence_index,timestamp_s,x,y,heading_deg,altitude_m\n"
        "f1,f1.tif,1,2.0,200010.0,3590010.0,90.0,80.0\n"
        "f0,f0.tif,0,1.0,200000.0,3590000.0,45.0,80.0\n",
        encoding="utf-8",
    )
    dataset = UAVVisLocDataset(
        data_dir=tmp_path,
        manifest=SplitManifest(dataset_name="uav_visloc", version="test", regions=(region,)),
    )
    with pytest.raises(ValueError, match="strictly increasing"):
        dataset.load_flight(region)

    # Fix sequence order but keep decreasing timestamps -> rejected
    csv_path.write_text(
        "frame_id,filename,sequence_index,timestamp_s,x,y,heading_deg,altitude_m\n"
        "f0,f0.tif,0,5.0,200000.0,3590000.0,45.0,80.0\n"
        "f1,f1.tif,1,2.0,200010.0,3590010.0,90.0,80.0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="non-decreasing"):
        dataset.load_flight(region)

    # Valid sequential order passes
    csv_path.write_text(
        "frame_id,filename,sequence_index,timestamp_s,x,y,heading_deg,altitude_m\n"
        "f0,f0.tif,0,1.0,200000.0,3590000.0,45.0,80.0\n"
        "f1,f1.tif,1,2.0,200010.0,3590010.0,90.0,80.0\n",
        encoding="utf-8",
    )
    flight = dataset.load_flight(region)
    assert isinstance(flight, FlightSequence)
    assert [(f.x, f.y) for f in flight.frames] == [(200000.0, 3590000.0), (200010.0, 3590010.0)]


def test_uav_visloc_adapter_integration_and_test_guard(tmp_path: Path) -> None:
    data_dir, _manifest = _create_synthetic_uav_visloc_tree(tmp_path)
    manifest_file = tmp_path / "manifest.yaml"
    manifest_file.write_text(
        "dataset: uav_visloc\n"
        'version: "1.0"\n'
        "regions:\n"
        '  - id: "01"\n'
        "    split: dev\n"
        "    terrain: agricultural\n"
        "    epsg: 32649\n"
        "    bounds: {west: 112.98, south: 28.22, east: 113.02, north: 28.26}\n"
        "    camera: {model: DJI-Test, fov_deg: 90.0}\n"
        "    flight_dir: uav_visloc/01/drone\n"
        "    metadata_csv: uav_visloc/01/01.csv\n"
        "    satellite_map: uav_visloc/01/satellite01.tif\n"
        '  - id: "09"\n'
        "    split: test\n"
        "    terrain: urban\n"
        "    epsg: 32650\n"
        "    bounds: {west: 117.22, south: 31.82, east: 117.28, north: 31.87}\n"
        "    camera: {model: DJI-Test, fov_deg: 90.0}\n"
        "    flight_dir: uav_visloc/09/drone\n"
        "    metadata_csv: uav_visloc/09/09.csv\n"
        "    satellite_map: uav_visloc/09/satellite09.tif\n",
        encoding="utf-8",
    )

    dev_cfg = DatasetConfig(
        name="uav_visloc",
        split="dev",
        map_path=str(manifest_file),
        num_frames=2,
        tile_overlap=0.5,
    )
    scene = load_dataset(dev_cfg, data_dir=data_dir, seed=0)
    assert scene.name == "uav_visloc"
    assert scene.split == "dev"
    assert scene.epsg == 32649
    assert len(scene.tiles) > 0
    assert len(scene.queries) == 2

    test_cfg = DatasetConfig(name="uav_visloc", split="test", map_path=str(manifest_file))
    with pytest.raises(TestSplitAccessError, match="allow_test=True"):
        load_dataset(test_cfg, data_dir=data_dir, seed=0)


@pytest.mark.parametrize("epsg", [32649, 32650])
def test_frames_use_the_utm_zone_of_the_map(tmp_path: Path, epsg: int) -> None:
    """Regression: with another zone in the manifest, the truth was over 500 km off the map."""
    data_dir, manifest = _create_synthetic_uav_visloc_tree(tmp_path)
    regions = tuple(replace(r, epsg=epsg) if r.region_id == "01" else r for r in manifest.regions)
    path = _write_manifest(tmp_path / "manifest.yaml", replace(manifest, regions=regions))
    cfg = DatasetConfig(name="uav_visloc", split="dev", map_path=str(path))
    scene = load_dataset(cfg, data_dir=data_dir, seed=0)
    (ablation,) = load_uav_visloc_ablation_scenes(
        AblationDatasetConfig(name="uav_visloc", manifest_path=str(path), eval_splits=("dev",)),
        data_dir,
        tmp_path,
    )["dev"]
    assert scene.epsg == 32649
    for i in range(3):
        x, y, _ = latlon_to_utm(28.24 + i * 0.0001, 113.0 + i * 0.0001, epsg=32649)
        for query in (scene.queries[i], ablation.queries[i]):
            assert (query.x, query.y) == pytest.approx((x, y), abs=0.01)


def test_flight_outside_its_region_is_refused(tmp_path: Path) -> None:
    """Regression: the manifest described other places, and nothing noticed."""
    data_dir, manifest = _create_synthetic_uav_visloc_tree(tmp_path)
    region = manifest.regions[0]
    dataset = UAVVisLocDataset(data_dir=data_dir, manifest=manifest)
    moved = replace(region, bounds=GeoBounds(west=115.97, south=29.70, east=116.0, north=29.78))
    with pytest.raises(ValueError, match=r"Only 0 of 3 frames of region 01 lie inside"):
        dataset.load_flight(moved)
    # A few frames past the edge of the map are normal: region 06 has some.
    edge = replace(region, bounds=GeoBounds(west=112.98, south=28.22, east=113.02, north=28.24015))
    assert len(dataset.load_flight(edge).frames) == 3


# ---------- incomplete regions ----------


def test_descriptor_ablation_sees_the_whole_photo(tmp_path: Path) -> None:
    """Regression: photos larger than ``frame_size`` must be reduced, not cut to their centre."""
    data_dir, manifest = _create_synthetic_uav_visloc_tree(tmp_path)
    path = _write_manifest(tmp_path / "manifest.yaml", manifest)
    photo = np.zeros((480, 640, 3), dtype=np.uint8)
    photo[:, :160, 0] = photo[:, 160:480, 1] = photo[:, 480:, 2] = 200  # red, green, blue
    for region in manifest.regions[:2]:
        for frame in sorted((data_dir / region.flight_dir).iterdir()):
            _write_rgb_tiff(frame, photo)
        csv_path = data_dir / region.metadata_csv
        header, *rows = csv_path.read_text(encoding="utf-8").splitlines()
        north_up = [",".join([*row.split(",")[:5], "0", "0", "0"]) for row in rows]
        csv_path.write_text("\n".join([header, *north_up]) + "\n", encoding="utf-8")

    seen: list[np.ndarray] = []

    def tokens(images: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        seen.extend(images)
        patches = np.stack([img[:32, :32].reshape(16, -1) / 255.0 for img in images])
        return patches.mean(axis=1).astype(np.float32), patches.astype(np.float32)

    cfg = RetrievalAblationConfig(
        name="whole-photo",
        seed=0,
        dataset=AblationDatasetConfig(name="uav_visloc", manifest_path=str(path), frame_size=64),
        retrieval=AblationRetrievalConfig(vlad_clusters=2, vlad_dims=(4,), descriptors=("gem",)),
        evaluation=AblationEvalConfig(radii_m=(None,), heading_errors_deg=(0.0,), n_boot=10),
    )
    scenes = load_uav_visloc_ablation_scenes(cfg.dataset, data_dir, tmp_path)
    run_retrieval_ablation(cfg, scenes, tokens)

    queries = [img for img in seen if img.shape == (64, 64, 3)]  # the tiles are larger
    assert len(queries) == 6  # 3 dev and 3 val frames
    for query in queries:
        colours = query[32].argmax(axis=1)
        assert np.bincount(colours, minlength=3).tolist() == [16, 32, 16]


def _remove_frames(data_dir: Path, region: RegionSplit, *indices: int) -> None:
    for i in indices:
        (data_dir / region.flight_dir / f"{region.region_id}_{i:04d}.tif").unlink()


def test_region_check_counts_missing_files(tmp_path: Path) -> None:
    data_dir, manifest = _create_synthetic_uav_visloc_tree(tmp_path)
    region = manifest.regions[0]
    assert check_region(data_dir, region).complete

    _remove_frames(data_dir, region, 0, 2)
    (data_dir / region.satellite_maps[0]).unlink()
    check = check_region(data_dir, region)
    assert (check.frames_listed, check.frames_found) == (3, 1)
    assert check.missing == ("01_0000.tif", "01_0002.tif")
    assert not check.map_present
    assert not check.complete

    (data_dir / region.metadata_csv).unlink()
    check = check_region(data_dir, region)
    assert (check.frames_listed, check.missing, check.complete) == (None, (), False)


def _drop_csv_column(data_dir: Path, region: RegionSplit, column: str) -> None:
    path = data_dir / region.metadata_csv
    rows = [line.split(",") for line in path.read_text(encoding="utf-8").splitlines()]
    index = rows[0].index(column)
    kept = [",".join(row[:index] + row[index + 1 :]) for row in rows]
    path.write_text("\n".join(kept) + "\n", encoding="utf-8")


def test_region_check_refuses_metadata_the_loader_refuses(tmp_path: Path) -> None:
    """Regression: a CSV without headings passed the check, but no frame could be loaded."""
    data_dir, manifest = _create_synthetic_uav_visloc_tree(tmp_path)
    region = manifest.regions[0]
    assert check_region(data_dir, region).metadata_error is None

    _drop_csv_column(data_dir, region, "Phi1")
    check = check_region(data_dir, region)
    assert (check.frames_found, check.missing, check.map_present) == (3, (), True)
    assert check.metadata_error is not None
    assert "missing heading/Phi1" in check.metadata_error
    assert not check.complete
    with pytest.raises(ValueError, match="missing heading/Phi1"):
        UAVVisLocDataset(data_dir, manifest).load_flight(region)


def test_partial_flights_need_explicit_permission(tmp_path: Path) -> None:
    data_dir, manifest = _create_synthetic_uav_visloc_tree(tmp_path)
    region = manifest.regions[0]
    _remove_frames(data_dir, region, 1)
    with pytest.raises(IncompleteRegionError, match=r"region 01 is incomplete: 1 of 3 frame"):
        UAVVisLocDataset(data_dir, manifest).load_flight(region)

    dataset = UAVVisLocDataset(data_dir, manifest, allow_missing_frames=True)
    flight = dataset.load_flight(region)
    assert [f.sequence_index for f in flight.frames] == [0, 2]  # keeps the place in the flight
    assert flight.frames_missing == 1
    assert dataset.load_flight(manifest.regions[1]).frames_missing == 0
    with pytest.raises(TestSplitAccessError):
        dataset.load_flight(manifest.regions[2])

    _remove_frames(data_dir, region, 0, 2)
    with pytest.raises(IncompleteRegionError, match="3 of 3"):
        dataset.load_flight(region)


def _write_manifest(path: Path, manifest: SplitManifest) -> Path:
    regions = []
    for r in manifest.regions:
        regions.append(
            {
                "id": r.region_id,
                "split": r.split,
                "terrain": r.terrain,
                "epsg": r.epsg,
                "bounds": {k: getattr(r.bounds, k) for k in ("west", "south", "east", "north")},
                "camera": {"model": r.camera.model, "fov_deg": r.camera.fov_deg},
                "flight_dir": r.flight_dir,
                "metadata_csv": r.metadata_csv,
                "ground_elevation_m": r.ground_elevation_m,
                "satellite_map": list(r.satellite_maps)
                if len(r.satellite_maps) > 1
                else r.satellite_map,
            }
        )
    path.write_text(yaml.safe_dump({"dataset": "uav_visloc", "regions": regions}), "utf-8")
    return path


def test_partial_flight_is_recorded_in_the_scene(tmp_path: Path) -> None:
    data_dir, manifest = _create_synthetic_uav_visloc_tree(tmp_path)
    path = _write_manifest(tmp_path / "manifest.yaml", manifest)
    _remove_frames(data_dir, manifest.regions[0], 0)
    cfg = DatasetConfig(name="uav_visloc", map_path=str(path), num_frames=0)
    with pytest.raises(IncompleteRegionError):
        load_dataset(cfg, data_dir=data_dir, seed=0)
    allowed = DatasetConfig(
        name="uav_visloc", map_path=str(path), num_frames=0, allow_missing_frames=True
    )
    scene = load_dataset(allowed, data_dir=data_dir, seed=0)
    assert len(scene.queries) == 2
    assert scene.metadata == {
        "region_id": "01",
        "terrain": "agricultural",
        "frames_missing": 1,
        "frames_on_ground": 0,
    }
    (data_dir / manifest.regions[0].satellite_maps[0]).unlink()
    with pytest.raises(FileNotFoundError, match="satellite map not found"):
        load_dataset(allowed, data_dir=data_dir, seed=0)


def test_allow_missing_frames_must_be_a_boolean(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    text = "name: x\ndataset:\n  name: uav_visloc\n  allow_missing_frames: {}\n"
    text += "conditions:\n- name: ideal\n"
    path.write_text(text.format("true"), encoding="utf-8")
    assert load_experiment_config(path).dataset.allow_missing_frames
    path.write_text(text.format("'no'"), encoding="utf-8")
    with pytest.raises(ValueError, match="allow_missing_frames"):
        load_experiment_config(path)


def test_check_script(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    source = Path(__file__).resolve().parents[1] / "scripts" / "check_dataset.py"
    spec = importlib.util.spec_from_file_location("check_dataset", source)
    assert spec is not None
    assert spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    data_dir, manifest = _create_synthetic_uav_visloc_tree(tmp_path)
    args = ["--data-dir", str(data_dir)]
    args += ["--manifest", str(_write_manifest(tmp_path / "manifest.yaml", manifest))]
    assert script.main(args) == 0
    out = capsys.readouterr().out
    assert "2 of 2 region(s) complete" in out
    assert "09" not in out.replace(str(data_dir), "")  # the test region stays out

    _remove_frames(data_dir, manifest.regions[1], 1)
    assert script.main(args) == 1
    assert ["07", "val", "2/3", "1", "yes"] in [
        line.split() for line in capsys.readouterr().out.splitlines()
    ]
    csv_path = data_dir / manifest.regions[0].metadata_csv
    rows = csv_path.read_text(encoding="utf-8")
    csv_path.write_text(rows + "01_0002.tif,2024-06-01T10:00:09,28.24,113.0,1,0,0,0\n", "utf-8")
    script.main(args)
    assert "region 01: 1 photo(s) taken on the ground are not used" in capsys.readouterr().out
    csv_path.write_text(rows, encoding="utf-8")
    _drop_csv_column(data_dir, manifest.regions[0], "Phi1")
    assert script.main(args) == 1
    out = capsys.readouterr().out
    assert "region 01: metadata not usable: " in out
    assert "missing heading/Phi1" in out
    assert "0 of 2 region(s) complete" in out
    assert script.main([*args, "--split", "test"]) == 2
    assert "allow_test" in capsys.readouterr().err


def test_flight_with_a_map_in_parts(tmp_path: Path) -> None:
    data_dir, manifest = _create_synthetic_uav_visloc_tree(tmp_path)
    region = manifest.regions[0]
    assert isinstance(region.satellite_map, str)
    path = _write_manifest(tmp_path / "manifest.yaml", manifest)
    cfg = DatasetConfig(name="uav_visloc", map_path=str(path), num_frames=0)
    whole = load_dataset(cfg, data_dir=data_dir, seed=0)

    names = []
    with rasterio.open(data_dir / region.satellite_map) as src:
        pixels = np.moveaxis(src.read(), 0, -1)
        origin_e, origin_n = src.transform.c, src.transform.f
    (data_dir / region.satellite_map).unlink()
    for i, (c0, c1) in enumerate([(0, 100), (100, 240)]):
        names.append(f"uav_visloc/01/part{i}.tif")
        _write_rgb_tiff(
            data_dir / names[-1],
            pixels[:, c0:c1],
            georeferenced=True,
            origin_e=origin_e + c0 * 0.5,
            origin_n=origin_n,
        )
    split = replace(region, satellite_map=tuple(names))
    regions = (split, *manifest.regions[1:])
    _write_manifest(path, replace(manifest, regions=regions))
    joined = load_dataset(cfg, data_dir=data_dir, seed=0)
    assert np.array_equal(joined.map_image, whole.map_image)
    assert joined.transform == whole.transform
    assert joined.tiles == whole.tiles

    (data_dir / names[1]).unlink()
    assert not check_region(data_dir, split).map_present
    with pytest.raises(FileNotFoundError, match=r"part1\.tif"):
        load_dataset(cfg, data_dir=data_dir, seed=0)


def test_region_and_frame_stride_can_be_chosen(tmp_path: Path) -> None:
    data_dir, manifest = _create_synthetic_uav_visloc_tree(tmp_path)
    path = _write_manifest(tmp_path / "manifest.yaml", manifest)
    cfg = DatasetConfig(name="uav_visloc", map_path=str(path), num_frames=0)
    first = load_dataset(cfg, data_dir=data_dir, seed=0)
    assert first.metadata["region_id"] == "01"
    chosen = load_dataset(replace(cfg, region_id="01", frame_stride=2), data_dir=data_dir, seed=0)
    assert [(q.x, q.y) for q in chosen.queries] == [(q.x, q.y) for q in first.queries[::2]]
    # A region of another split is refused, also when that is the test split.
    others = [r.region_id for r in manifest.regions if r.split != "dev"]
    assert others
    for region_id in others:
        with pytest.raises(ValueError, match="is not in split 'dev'"):
            load_dataset(replace(cfg, region_id=region_id), data_dir=data_dir, seed=0)


def test_feature_cache_is_not_shared_between_regions_or_tile_sizes(tmp_path: Path) -> None:
    """Regression: equal tile counts must not make two different sets of tiles look the same."""
    source = Path(__file__).resolve().parents[1] / "scripts" / "run_experiment.py"
    spec = importlib.util.spec_from_file_location("run_experiment", source)
    assert spec is not None
    assert spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    data_dir, manifest = _create_synthetic_uav_visloc_tree(tmp_path)
    first, second = manifest.regions[0], replace(manifest.regions[1], split="dev")
    path = _write_manifest(tmp_path / "manifest.yaml", replace(manifest, regions=(first, second)))

    def mean_colour(images: list[np.ndarray]) -> dict[str, np.ndarray]:
        means = np.array([img.mean(axis=(0, 1)) for img in images], dtype=np.float32)
        return {"gem": means / np.linalg.norm(means, axis=1, keepdims=True)}

    def run(name: str, region_id: str, num_frames: int) -> tuple[bool, int]:
        cfg = ExperimentConfig(
            name=name,
            seed=0,
            dataset=DatasetConfig(
                name="uav_visloc", map_path=str(path), region_id=region_id, num_frames=num_frames
            ),
            retrieval=RetrievalConfig(descriptors=("gem",)),
            conditions=(ConditionConfig(name="ideal"),),
        )
        result = script.run_experiment(
            cfg, data_dir, tmp_path / "out", mean_colour, name, tmp_path / "cache"
        )
        payload = json.loads(result.read_text(encoding="utf-8"))
        return payload["feature_cache"]["hit"], payload["metrics"][0]["num_tiles"]

    hit, num_tiles = run("first", first.region_id, 1)
    assert not hit
    assert run("again", first.region_id, 1) == (True, num_tiles)
    assert run("other_region", second.region_id, 1) == (False, num_tiles)
    # Frame 2 is taken from higher up, so the mean footprint and with it the tiles are larger.
    assert run("other_tile_size", first.region_id, 2) == (False, num_tiles)
