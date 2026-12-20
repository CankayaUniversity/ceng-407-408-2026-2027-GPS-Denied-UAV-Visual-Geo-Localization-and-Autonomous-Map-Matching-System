import json
import sys
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from uav_geoloc.config import ConditionConfig, DatasetConfig, ExperimentConfig, RetrievalConfig
from uav_geoloc.datasets import load_dataset
from uav_geoloc.datasets.swissimage import render_georeferenced_frame
from uav_geoloc.synthetic import make_world

# Allow importing scripts/run_experiment.py in unit tests.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_experiment import run_experiment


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


def test_synthetic_adapter_loads_scene(tmp_path: Path) -> None:
    cfg = DatasetConfig(
        name="synthetic",
        split="dev",
        map_size=400,
        resolution_m=1.0,
        altitude_m=50.0,
        fov_deg=90.0,
        num_frames=4,
        frame_size=64,
    )
    scene = load_dataset(cfg, data_dir=tmp_path, seed=42)
    assert scene.name == "synthetic"
    assert scene.epsg is None
    assert len(scene.tiles) > 0
    assert len(scene.queries) == 4
    assert scene.queries[0].image.shape == (64, 64, 3)


def test_render_georeferenced_frame_exact_crop() -> None:
    world = make_world(200, seed=1)
    transform = (1.0, 0.0, 500000.0, 0.0, -1.0, 5200000.0)
    # Centre at col=100, row=80 (east=500100, north=5199920); 60x60 crop -> [50:110, 70:130]
    frame = render_georeferenced_frame(
        world, transform, east=500100.0, north=5199920.0, heading_deg=0.0, footprint_m=60.0, size=60
    )
    np.testing.assert_array_equal(frame, world[50:110, 70:130])


def test_swissimage_adapter_loads_utm_geotiff(tmp_path: Path) -> None:
    tiff_path = tmp_path / "swissimage" / "dev" / "tile.tif"
    tiff_path.parent.mkdir(parents=True)
    world = make_world(300, seed=3)
    _write_utm_geotiff(tiff_path, world, res=0.5)

    cfg = DatasetConfig(
        name="swissimage",
        split="dev",
        map_path="swissimage/dev/tile.tif",
        altitude_m=25.0,
        fov_deg=90.0,
        num_frames=3,
        frame_size=48,
    )
    scene = load_dataset(cfg, data_dir=tmp_path, seed=7)
    assert scene.name == "swissimage"
    assert scene.epsg == 32632
    assert len(scene.tiles) > 0
    assert len(scene.queries) == 3
    assert all(500000.0 < q.x < 500150.0 for q in scene.queries)
    assert all(5199850.0 < q.y < 5200000.0 for q in scene.queries)


def test_swissimage_missing_file_raises_helpful_error(tmp_path: Path) -> None:
    cfg = DatasetConfig(name="swissimage", map_path="missing.tif")
    with pytest.raises(FileNotFoundError, match="UAV_GEOLOC_DATA_DIR"):
        load_dataset(cfg, data_dir=tmp_path, seed=0)


def test_run_experiment_logs_results_with_stub_extractor(tmp_path: Path) -> None:
    def stub_extractor(images: list[np.ndarray]) -> dict[str, np.ndarray]:
        means = np.array([img.mean(axis=(0, 1)) for img in images], dtype=np.float32)
        norms = np.maximum(np.linalg.norm(means, axis=-1, keepdims=True), 1e-12)
        unit = means / norms
        return {"cls": unit, "gem": unit}

    exp = ExperimentConfig(
        name="unit-test-exp",
        seed=0,
        dataset=DatasetConfig(
            name="synthetic",
            split="dev",
            map_size=300,
            resolution_m=1.0,
            altitude_m=40.0,
            fov_deg=90.0,
            num_frames=3,
            frame_size=32,
        ),
        retrieval=RetrievalConfig(batch_size=2, descriptors=("cls", "gem")),
        conditions=(
            ConditionConfig(name="ideal"),
            ConditionConfig(name="r100", search_radius_m=100.0),
        ),
    )

    results_path = run_experiment(
        exp,
        data_dir=tmp_path / "data",
        artifacts_dir=tmp_path / "artifacts",
        extractor=stub_extractor,
        run_name="fixed_run",
    )
    assert results_path == tmp_path / "artifacts" / "fixed_run" / "results.json"
    data = json.loads(results_path.read_text(encoding="utf-8"))
    assert data["experiment"] == "unit-test-exp"
    assert data["split"] == "dev"
    assert "commit_hash" in data
    assert len(data["metrics"]) == 4  # 2 conditions x 2 descriptors
    assert all("r_at_10" in m for m in data["metrics"])
