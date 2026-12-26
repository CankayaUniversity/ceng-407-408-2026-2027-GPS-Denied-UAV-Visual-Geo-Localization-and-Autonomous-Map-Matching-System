"""Offline tests for GUI data source adapters, the tile-feature cache and real UAV frames."""

import importlib.util
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from uav_geoloc.config import ConditionConfig, DatasetConfig, ExperimentConfig, RetrievalConfig
from uav_geoloc.data import (
    TestSplitAccessError,
    latlon_to_utm,
    mean_flight_altitude_m,
    read_rgb_image,
)
from uav_geoloc.datasets.swissimage import render_georeferenced_frame
from uav_geoloc.gcs_ui import engine as engine_module
from uav_geoloc.gcs_ui.engine import GCSSceneEngine, make_offline_stub_extractor
from uav_geoloc.gcs_ui.jobs import SweepJobManager
from uav_geoloc.gcs_ui.sources import (
    DataSourceRegistry,
    SceneRequest,
    SourceContext,
    SyntheticSource,
    default_adapters,
)
from uav_geoloc.synthetic import make_world

RUN_EXPERIMENT = Path(__file__).resolve().parents[1] / "scripts" / "run_experiment.py"
EPSG = 32649
E0, N0, _ = latlon_to_utm(28.24, 113.0, epsg=EPSG)
MAP_PX = 400
FOV = 90.0  # footprint is exactly twice the altitude
# Per frame: offset from the map centre (m), heading (deg), altitude (m).
FLIGHT = [((-40.0, 30.0), 0.0, 28.0), ((10.0, -20.0), 90.0, 30.0), ((45.0, 40.0), 200.0, 32.0)]


def _write_tiff(
    path: Path, image: np.ndarray, *, georeferenced: bool = False, east: float = E0
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    profile: dict[str, Any] = {
        "driver": "GTiff",
        "height": image.shape[0],
        "width": image.shape[1],
        "count": 3,
        "dtype": "uint8",
    }
    if georeferenced:
        half = image.shape[0] / 2
        profile.update(crs=f"EPSG:{EPSG}", transform=from_origin(east - half, N0 + half, 1.0, 1.0))
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(np.moveaxis(image, -1, 0))


def _region(region_id: str, split: str, west: float) -> str:
    base = f"uav_visloc/{region_id}"
    return f"""
  - id: "{region_id}"
    split: {split}
    terrain: rural
    epsg: {EPSG}
    bounds: {{west: {west}, south: 28.2, east: {west + 0.1}, north: 28.3}}
    camera: {{model: cam, fov_deg: {FOV}, modality: daytime_nadir_rgb}}
    flight_dir: {base}/drone
    metadata_csv: {base}/{region_id}.csv
    satellite_map: {base}/satellite{region_id}.tif
"""


@pytest.fixture(scope="module")
def registry(tmp_path_factory: pytest.TempPathFactory) -> DataSourceRegistry:
    """Three regions: 01 (dev) has no files, 02 (dev) and 09 (test) are complete."""
    root = tmp_path_factory.mktemp("sources")
    manifest = root / "splits.yaml"
    manifest.write_text(
        "dataset: uav_visloc\nversion: '1'\nregions:"
        + _region("01", "dev", 112.5)
        + _region("02", "dev", 112.95)
        + _region("09", "test", 113.5),
        encoding="utf-8",
    )
    world = make_world(MAP_PX, seed=5)
    transform = (1.0, 0.0, E0 - MAP_PX / 2, 0.0, -1.0, N0 + MAP_PX / 2)
    # Region 09 lies about half a degree further east, inside its own bounds.
    for region, east in (("02", E0), ("09", E0 + 54_000.0)):
        folder = root / "data" / "uav_visloc" / region
        _write_tiff(folder / f"satellite{region}.tif", world, georeferenced=True, east=east)
        rows = ["filename,x,y,altitude_m,heading_deg"]
        for i, ((dx, dy), heading, altitude) in enumerate(FLIGHT):
            frame = render_georeferenced_frame(
                world, transform, E0 + dx, N0 + dy, heading, 2 * altitude, size=96
            )
            _write_tiff(folder / "drone" / f"f{i}.tif", frame)
            rows.append(f"f{i}.tif,{east + dx},{N0 + dy},{altitude},{heading}")
        rows.append(f"not_synced.tif,{east},{N0},500,0")
        (folder / f"{region}.csv").write_text("\n".join(rows), encoding="utf-8")
    _write_tiff(root / "data" / "swissimage" / "dev" / "ortho.tif", world, georeferenced=True)
    return DataSourceRegistry(
        data_dir=root / "data", manifest_path=manifest, cache_dir=root / "cache"
    )


REAL = {"split": "dev", "query_frames": "real"}


# ---------- adapters ----------


def test_new_source_needs_only_an_adapter() -> None:
    class Extra:
        source_id = "extra"

        def probe(self, ctx: SourceContext) -> dict[str, Any]:
            return {"id": self.source_id, "status": "ready"}

        def load(self, ctx: SourceContext, request: SceneRequest) -> GCSSceneEngine:
            return SyntheticSource().load(ctx, request)

    registry = DataSourceRegistry(adapters=[*default_adapters(), Extra()])
    assert [s["id"] for s in registry.list_sources()][-1] == "extra"
    assert registry.load_scene("extra", params={"map_size": 400}).map_metadata.width == 400
    with pytest.raises(TestSplitAccessError):
        registry.load_scene("extra", params={"split": "test"})
    with pytest.raises(ValueError, match="Unknown data source"):
        registry.get_source_info("nope")
    with pytest.raises(ValueError, match="Duplicate"):
        DataSourceRegistry(adapters=[Extra(), Extra()])


# ---------- real UAV frames ----------


def test_map_crops_stay_the_default(registry: DataSourceRegistry) -> None:
    # Region 01 is listed first, but only 02 has files.
    scene = registry.load_scene("uav_visloc", params={"split": "dev", "altitude_m": 30.0})
    assert scene.name == "satellite02"
    assert scene.frames == ()
    result = scene.localize_at(map_col=200, map_row=200, heading_deg=15.0, seed=0)
    assert result.ground_truth_heading_deg == 15.0
    assert "frame_id" not in result.to_dict()


def test_map_crops_use_the_flight_altitude(registry: DataSourceRegistry) -> None:
    """Regression: a fixed 80 m gave a large map tens of thousands of tiles."""
    params = {"split": "dev"}
    crops = registry.load_scene("uav_visloc", params=params)
    real = registry.load_scene("uav_visloc", params={**params, "query_frames": "real"})
    assert crops.altitude_m == pytest.approx(30.0)
    assert crops.tiles == real.tiles
    assert mean_flight_altitude_m(Path("missing.csv"), Path("missing")) is None


def test_real_frames_use_recorded_pose(registry: DataSourceRegistry) -> None:
    scene = registry.load_scene("uav_visloc", params=REAL)
    assert [f.frame_id for f in scene.frames] == ["f0", "f1", "f2"]  # not_synced is left out
    assert scene.altitude_m == pytest.approx(30.0)
    assert scene.footprint_m == pytest.approx(60.0)

    # A click near the second frame selects it; the given heading is ignored.
    result = scene.localize_at(map_col=205.0, map_row=215.0, heading_deg=15.0, seed=0)
    assert result.frame_id == "f1"
    assert result.ground_truth_xy == pytest.approx((E0 + 10.0, N0 - 20.0))
    assert result.ground_truth_heading_deg == 90.0
    assert result.altitude_m == 30.0
    # The page can tell how far the photo is from the click.
    assert result.requested_xy is not None
    assert result.moved_m == pytest.approx(
        math.dist(result.requested_xy, (E0 + 10.0, N0 - 20.0)), abs=1e-6
    )
    assert result.moved_m > 0.0
    assert result.map_coverage is None
    assert type(result).from_dict(result.to_dict()) == result
    assert result.horizontal_error_m is not None
    assert result.horizontal_error_m <= scene.footprint_m / 2

    # Without a click, frames are drawn at random but reproducibly.
    drawn = [scene.localize_at(seed=s).frame_id for s in range(12)]
    assert set(drawn) == {"f0", "f1", "f2"}
    assert drawn == [scene.localize_at(seed=s).frame_id for s in range(12)]


def test_sweep_runs_on_real_frames(registry: DataSourceRegistry) -> None:
    scene = registry.load_scene("uav_visloc", params=REAL)
    manager = SweepJobManager()
    job = manager.submit_sweep(scene, num_frames=10, conditions=["ideal"], descriptors=["gem"])
    done = manager.wait(job["job_id"], timeout=60)
    assert done is not None
    assert done["status"] == "completed", done
    assert done["result"]["num_frames"] == 3  # each photo is used once
    assert done["result"]["r_at_5"] == 1.0


def test_real_frame_errors(registry: DataSourceRegistry, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="query_frames"):
        registry.load_scene("uav_visloc", params={"split": "dev", "query_frames": "other"})
    with pytest.raises(FileNotFoundError, match="satellite map not found"):
        registry.load_scene("uav_visloc", params={**REAL, "region_id": "01"})
    with pytest.raises(TestSplitAccessError):
        registry.load_scene("uav_visloc", params={**REAL, "split": "test"})
    with pytest.raises(ValueError, match="'09' not found in split 'dev'"):
        registry.load_scene("uav_visloc", params={**REAL, "region_id": "09"})
    unlocked = registry.load_scene("uav_visloc", params={**REAL, "split": "test"}, allow_test=True)
    assert len(unlocked.frames) == 3

    scene = registry.load_scene("uav_visloc", params=REAL)
    with pytest.raises(ValueError, match="EPSG"):
        GCSSceneEngine.from_geotiff(
            registry.context.data_dir / "swissimage" / "dev" / "ortho.tif",
            altitude_m=30.0,
            extractor=make_offline_stub_extractor(),
            frames=[f.__class__(**{**f.__dict__, "epsg": 32650}) for f in scene.frames],
        )


def test_large_photos_are_reduced_without_distortion(tmp_path: Path) -> None:
    image = np.zeros((60, 100, 3), dtype=np.uint8)
    image[:, 50:] = 200
    path = tmp_path / "photo.tif"
    _write_tiff(path, image)
    small = read_rgb_image(path, max_side=50)
    assert small.shape == (30, 50, 3)
    assert (small[:, :25] == 0).all()
    assert (small[:, 25:] == 200).all()
    assert np.array_equal(read_rgb_image(path, max_side=100), image)
    with pytest.raises(ValueError, match="max_side"):
        read_rgb_image(path, max_side=0)


# ---------- tile-feature cache ----------


class FakeDino:
    """Stands in for DinoV2Extractor and counts the images it describes."""

    images = 0

    def __init__(self, model_name: str = "dinov2_vits14", vlad: Any = None, **_: Any) -> None:
        self.model_name, self.vlad = model_name, vlad
        self.image_size, self.precision = 224, "fp32"
        self._describe = make_offline_stub_extractor()

    def __call__(self, images: list[np.ndarray]) -> dict[str, np.ndarray]:
        type(self).images += len(images)
        return self._describe(images)


@pytest.fixture
def fake_dino(monkeypatch: pytest.MonkeyPatch) -> type[FakeDino]:
    monkeypatch.setattr(engine_module, "DinoV2Extractor", FakeDino)
    monkeypatch.setattr(FakeDino, "images", 0)
    return FakeDino


@pytest.mark.parametrize(
    ("source", "params"),
    [
        ("uav_visloc", REAL),
        ("uav_visloc", {"split": "dev", "altitude_m": 30.0}),
        ("custom_geotiff", {"map_path": "swissimage/dev/ortho.tif", "altitude_m": 30.0}),
    ],
)
def test_cache_hit_equals_fresh_extraction(
    registry: DataSourceRegistry,
    fake_dino: type[FakeDino],
    tmp_path: Path,
    source: str,
    params: dict[str, Any],
) -> None:
    context = registry.context
    cached = DataSourceRegistry(
        data_dir=context.data_dir, manifest_path=context.manifest_path, cache_dir=tmp_path / "c"
    )
    first = cached.load_scene(source, params=params, use_stub=False)
    assert fake_dino.images == len(first.tiles)
    second = cached.load_scene(source, params=params, use_stub=False)
    assert fake_dino.images == len(first.tiles)  # nothing was recomputed
    for name, values in first.tile_descriptors.items():
        assert np.array_equal(values, second.tile_descriptors[name])
    a, b = (s.localize_at(seed=3) for s in (first, second))
    assert [t.tile_index for t in a.top_k_tiles] == [t.tile_index for t in b.top_k_tiles]
    assert a.predicted_xy == b.predicted_xy

    # Other tiles must not reuse the same features.
    cached.load_scene(source, params={**params, "tile_overlap": 0.25}, use_stub=False)
    assert fake_dino.images > len(first.tiles) + 2


def test_stub_features_are_never_cached(registry: DataSourceRegistry, tmp_path: Path) -> None:
    cached = DataSourceRegistry(data_dir=registry.context.data_dir, cache_dir=tmp_path / "c")
    cached.load_scene("swissimage", params={"altitude_m": 30.0})
    assert not (tmp_path / "c").exists()


def test_features_from_run_experiment_are_reused(
    registry: DataSourceRegistry, fake_dino: type[FakeDino], tmp_path: Path
) -> None:
    spec = importlib.util.spec_from_file_location("run_experiment", RUN_EXPERIMENT)
    assert spec is not None
    assert spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    data_dir = registry.context.data_dir
    cfg = ExperimentConfig(
        name="cache",
        seed=0,
        conditions=(ConditionConfig(name="ideal"),),
        dataset=DatasetConfig(
            name="swissimage",
            map_path="swissimage/dev/ortho.tif",
            altitude_m=30.0,
            fov_deg=FOV,
            num_frames=2,
        ),
        retrieval=RetrievalConfig(descriptors=("cls", "gem")),
    )
    script.run_experiment(
        cfg,
        data_dir=data_dir,
        artifacts_dir=tmp_path / "out",
        extractor=make_offline_stub_extractor(),
        feature_cache_dir=tmp_path / "c",
    )
    assert len(list((tmp_path / "c").glob("*.npz"))) == 1
    gui = DataSourceRegistry(data_dir=data_dir, cache_dir=tmp_path / "c")
    params = {"map_path": "swissimage/dev/ortho.tif", "altitude_m": 30, "fov_deg": FOV}
    gui.load_scene("swissimage", params=params, use_stub=False)
    assert fake_dino.images == 0


# ---------- choosing a region ----------


@pytest.fixture
def region_list(tmp_path: Path) -> DataSourceRegistry:
    """dev: 01 without heading, 02 complete, 03 without files, 04 not in time order. test: 09."""
    manifest = tmp_path / "splits.yaml"
    manifest.write_text(
        "dataset: uav_visloc\nversion: '1'\nregions:"
        + "".join(_region(f"0{i}", "dev", 112.0 + i / 2) for i in (1, 2, 3, 4))
        + _region("09", "test", 115.5),
        encoding="utf-8",
    )
    world = make_world(MAP_PX, seed=5)
    rows = {
        "01": f"f0.tif,1,{E0},{N0},30,\nf1.tif,2,{E0},{N0},30,",
        "02": f"f0.tif,1,{E0},{N0},30,0\nf1.tif,2,{E0},{N0},30,0",
        "04": f"f0.tif,2,{E0},{N0},30,0\nf1.tif,1,{E0},{N0},30,0",
    }
    for region, lines in rows.items():
        folder = tmp_path / "uav_visloc" / region
        _write_tiff(folder / f"satellite{region}.tif", world, georeferenced=True)
        _write_tiff(folder / "drone" / "f0.tif", world[:96, :96])
        header = "filename,timestamp_s,x,y,altitude_m,heading_deg\n"
        (folder / f"{region}.csv").write_text(header + lines, encoding="utf-8")
    return DataSourceRegistry(data_dir=tmp_path, manifest_path=manifest)


def test_regions_are_listed_with_their_problems(region_list: DataSourceRegistry) -> None:
    listed = {r["id"]: r for r in region_list.get_source_info("uav_visloc")["regions"]}
    assert set(listed) == {"01", "02", "03", "04"}  # never a test region
    assert {r["split"] for r in listed.values()} == {"dev"}
    assert listed["02"] == {"id": "02", "split": "dev", "problem": None, "photo_problem": None}
    assert listed["03"]["problem"] == "map missing"
    # Map crops need no headings, so only the real photos are affected.
    assert listed["01"]["problem"] is None
    assert listed["01"]["photo_problem"] == "Row 0 in 01.csv is missing heading/Phi1"
    assert listed["04"]["photo_problem"]

    csv_path = region_list.context.data_dir / "uav_visloc" / "01" / "01.csv"
    # Region 01 has bounds of its own, and a flight outside them is refused.
    x, y, _ = latlon_to_utm(28.24, 112.55, epsg=EPSG)
    csv_path.write_text(f"filename,x,y,altitude_m,heading_deg\nf0.tif,{x},{y},30,5", "utf-8")
    again = {r["id"]: r for r in region_list.get_source_info("uav_visloc")["regions"]}
    assert again["01"]["photo_problem"] is None


def test_auto_skips_regions_that_cannot_be_loaded(region_list: DataSourceRegistry) -> None:
    """Regression: the first region with a map was taken, although it had no headings."""
    assert region_list.load_scene("uav_visloc", params=REAL).name == "satellite02"
    crops = region_list.load_scene("uav_visloc", params={"split": "dev"})
    assert crops.name == "satellite01"


@pytest.mark.parametrize("region_id", ["2", 2, "02", " 02 "])
def test_region_id_needs_no_leading_zero(region_list: DataSourceRegistry, region_id: Any) -> None:
    scene = region_list.load_scene("uav_visloc", params={**REAL, "region_id": region_id})
    assert scene.name == "satellite02"


def test_unknown_region_names_the_choices(region_list: DataSourceRegistry) -> None:
    with pytest.raises(ValueError, match=r"'9' not found in split 'dev'.*01, 02, 03, 04"):
        region_list.load_scene("uav_visloc", params={**REAL, "region_id": "9"})


def test_sweep_has_a_curve_for_each_limit(registry: DataSourceRegistry) -> None:
    scene = registry.load_scene("uav_visloc", params=REAL)
    manager = SweepJobManager()
    job = manager.submit_sweep(
        scene, num_frames=10, conditions=["ideal"], descriptors=["gem"], curve_threshold_m=12.0
    )
    done = manager.wait(job["job_id"], timeout=60)
    assert done is not None
    result = done["result"]
    curves = {round(c["limit_m"], 6): c for c in result["accuracy_curves"]}
    # 30 m is half the 60 m footprint: a tile centre that near counts as a hit for R@1.
    assert list(curves) == [10.0, 12.0, 25.0, 30.0, 50.0, 100.0]
    assert [m for m, c in curves.items() if c["is_tile_limit"]] == [30.0]
    assert curves[12.0]["curve"] == result["coverage_accuracy_curve"]
    # Tile centres are 30 m apart and start 30 m from the map's corner at (-200, 200): x at -50,
    # -20, 10, 40 m and y at 50, 20, -10 m. The photos at (-40, 30), (10, -20) and (45, 40) m are
    # 14.1, 10.0 and 11.2 m away from the nearest centre.
    assert curves[12.0]["best_possible"] == pytest.approx(2 / 3)
    assert curves[25.0]["best_possible"] == 1.0
    everything = max(curves[30.0]["curve"], key=lambda p: p["coverage"])
    assert everything["coverage"] == 1.0
    assert everything["selective_accuracy"] == pytest.approx(result["r_at_1"])
