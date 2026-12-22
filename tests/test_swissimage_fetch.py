"""Offline tests for pulling SWISSIMAGE areas by position."""

import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from uav_geoloc.config import AreaConfig, DatasetConfig, load_experiment_config, parse_area
from uav_geoloc.data import TestSplitAccessError, latlon_to_utm
from uav_geoloc.datasets import swissimage_fetch as fetch
from uav_geoloc.datasets.swissimage import SwissImageDatasetAdapter
from uav_geoloc.datasets.swissimage_fetch import SwissArea, SwissImageError
from uav_geoloc.gcs_ui.jobs import export_experiment_config
from uav_geoloc.gcs_ui.sources import DataSourceRegistry
from uav_geoloc.maps import load_utm_map

REPO_ROOT = Path(__file__).resolve().parents[1]
# LV95 (2600000, 1200000) in Bern: the corner of four 1 km tiles.
LAT, LON = 46.951083, 7.438632
CORNER = [(e, n) for e in (2599, 2600) for n in (1199, 1200)]
AREA = SwissArea(split="dev", lat=LAT, lon=LON, size_m=300.0, map_year=2021, query_year=2024)


class FakeSwisstopo:
    """Serves tiny local tiles whose red and green encode the position, and blue the year."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.requests: list[str] = []
        self.years = {2021: CORNER, 2024: CORNER, 2018: CORNER[:1]}
        for year, tiles in self.years.items():
            for tile in tiles:
                self._write(year, *tile)

    def _write(self, year: int, east_km: int, north_km: int) -> None:
        px = 200  # 5 m per pixel
        east = (np.arange(px) + 0.5) * 5.0 + (east_km - 2599) * 1000.0
        north = 1000.0 - (np.arange(px) + 0.5) * 5.0 + (north_km - 1199) * 1000.0
        image = np.zeros((3, px, px), dtype=np.uint8)
        image[0] = np.round((east - 750.0) / 2.0).clip(0, 255)[None, :]
        image[1] = np.round((north - 750.0) / 2.0).clip(0, 255)[:, None]
        image[2] = year - 2000
        with rasterio.open(
            self.folder / f"{year}_{east_km}-{north_km}.tif",
            "w",
            driver="GTiff",
            height=px,
            width=px,
            count=3,
            dtype="uint8",
            crs="EPSG:2056",
            transform=from_origin(east_km * 1000.0, (north_km + 1) * 1000.0, 5.0, 5.0),
        ) as dst:
            dst.write(image)

    def get_json(self, url: str) -> dict[str, Any]:
        """Return the items over two pages."""
        self.requests.append(url)
        items = [
            {
                "id": f"swissimage-dop10_{year}_{e}-{n}",
                "assets": {
                    f"x_{year}_{e}-{n}_2_2056.tif": {"href": "coarse.tif"},
                    f"x_{year}_{e}-{n}_0.1_2056.tif": {
                        "href": str(self.folder / f"{year}_{e}-{n}.tif")
                    },
                },
            }
            for year, tiles in self.years.items()
            for e, n in tiles
        ]
        if url == "page2":
            return {"features": items[4:], "links": []}
        return {"features": items[:4], "links": [{"rel": "next", "href": "page2"}]}


@pytest.fixture
def swisstopo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeSwisstopo:
    folder = tmp_path / "remote"
    folder.mkdir()
    fake = FakeSwisstopo(folder)
    monkeypatch.setattr(fetch, "_get_json", fake.get_json)
    return fake


# ---------- pulling ----------


def test_area_across_four_tiles_is_joined_and_georeferenced(
    swisstopo: FakeSwisstopo, tmp_path: Path
) -> None:
    path = fetch.fetch_area(AREA, 2021, 2.5, tmp_path)
    assert path == tmp_path / "swissimage" / "dev" / "46.95108_7.43863_300m_2.5mpp_2021.tif"
    image, transform, epsg = load_utm_map(str(path))
    x, y, expected_epsg = latlon_to_utm(LAT, LON)
    assert epsg == expected_epsg == 32632
    assert image.shape == (120, 120, 3)
    assert transform == pytest.approx((2.5, 0.0, x - 150.0, 0.0, -2.5, y + 150.0))
    assert (image[..., 2] == 21).all()  # every tile was filled in, from the right year

    # Red and green encode LV95 offsets, so pixels must agree with an independent projection.
    for row, col in ((5, 5), (60, 60), (30, 100), (115, 10)):
        px, py = transform[2] + (col + 0.5) * 2.5, transform[5] - (row + 0.5) * 2.5
        from rasterio.warp import transform as project

        (east,), (north,) = project(f"EPSG:{epsg}", "EPSG:2056", [px], [py])
        assert float(image[row, col, 0]) == pytest.approx((east - 2_599_750.0) / 2.0, abs=1.5)
        assert float(image[row, col, 1]) == pytest.approx((north - 1_199_750.0) / 2.0, abs=1.5)


def test_area_on_disk_needs_no_network(
    swisstopo: FakeSwisstopo, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = fetch.fetch_area(AREA, 2021, 2.5, tmp_path)
    assert len(swisstopo.requests) == 2  # both result pages

    def offline(url: str) -> dict[str, Any]:
        raise OSError("offline")

    monkeypatch.setattr(fetch, "_get_json", offline)
    assert fetch.fetch_area(AREA, 2021, 2.5, tmp_path) == path
    with pytest.raises(SwissImageError, match="Could not reach the swisstopo API"):
        fetch.fetch_area(AREA, 2024, 2.5, tmp_path)
    assert [p.name for p in path.parent.iterdir()] == [path.name]


def test_clear_errors(swisstopo: FakeSwisstopo, tmp_path: Path) -> None:
    with pytest.raises(SwissImageError, match="complete years: 2021, 2024"):
        fetch.fetch_area(AREA, 2018, 2.5, tmp_path)  # one of four tiles only
    with pytest.raises(SwissImageError, match="the limit is"):
        fetch.fetch_area(SwissArea("dev", LAT, LON, 3000.0), 2021, 0.1, tmp_path)
    with pytest.raises(SwissImageError, match="at least 0"):
        fetch.fetch_area(AREA, 2021, 0.05, tmp_path)
    with pytest.raises(SwissImageError, match="not in Switzerland"):
        SwissArea("dev", 39.9, 32.8, 500.0)
    with pytest.raises(SwissImageError, match="map_year"):
        fetch.fetch_map_and_queries(SwissArea("dev", LAT, LON, 300.0), 2.5, tmp_path)
    (swisstopo.folder / "2024_2599-1199.tif").write_bytes(b"broken")
    with pytest.raises(SwissImageError, match="Could not read"):
        fetch.fetch_area(AREA, 2024, 2.5, tmp_path)
    assert not (tmp_path / fetch.area_path(AREA, 2024, 2.5)).exists()


# ---------- splits ----------


def test_manifest_is_disjoint_and_covers_all_splits() -> None:
    areas = fetch.load_areas()
    assert {a.split for a in areas} == {"dev", "val", "test"}
    assert all(a.map_year and a.query_year and a.map_year < a.query_year for a in areas)


def test_overlapping_manifest_is_rejected(tmp_path: Path) -> None:
    row = "  - {{id: {}, split: {}, terrain: urban, lat: {}, lon: 7.44, size_m: 1000, "
    row += "map_year: 2021, query_year: 2024}}\n"
    path = tmp_path / "areas.yaml"
    path.write_text("areas:\n" + row.format("a", "dev", 46.94) + row.format("b", "val", 46.945))
    with pytest.raises(ValueError, match="a and b overlap"):
        fetch.load_areas(path)


def test_split_guard() -> None:
    test_area = next(a for a in fetch.load_areas() if a.split == "test")
    by_id = AreaConfig(id=test_area.area_id)
    nearby = AreaConfig(lat=test_area.lat + 0.01, lon=test_area.lon, size_m=500, map_year=2023)
    for request in (by_id, nearby):
        for split in ("dev", "val", "test"):
            with pytest.raises(TestSplitAccessError):
                fetch.resolve_area(request, split)
    # Opting in to test unlocks test areas as 'test' only.
    assert fetch.resolve_area(by_id, "test", allow_test=True).area_id == test_area.area_id
    with pytest.raises(TestSplitAccessError):
        fetch.resolve_area(nearby, "dev", allow_test=True)

    val_area = next(a for a in fetch.load_areas() if a.split == "val")
    with pytest.raises(ValueError, match="belongs to split 'val'"):
        fetch.resolve_area(AreaConfig(id=val_area.area_id), "dev")
    with pytest.raises(SwissImageError, match="overlaps 'val' area"):
        fetch.resolve_area(AreaConfig(lat=val_area.lat, lon=val_area.lon), "dev")
    # Enlarging a dev area until it reaches a held-out one is refused too.
    with pytest.raises(SwissImageError, match="overlaps"):
        fetch.resolve_area(AreaConfig(id="bern_city", size_m=150_000), "dev")
    with pytest.raises(SwissImageError, match="Unknown area"):
        fetch.resolve_area(AreaConfig(id="nope"), "dev")
    with pytest.raises(SwissImageError, match="'lat' and 'lon'"):
        fetch.resolve_area(AreaConfig(lat=46.9), "dev")


def test_parse_area() -> None:
    assert parse_area(None) is None
    assert parse_area({"id": "", "lat": None}) is None
    parsed = parse_area({"lat": "46.9", "lon": 7, "map_year": "2021", "query_year": ""})
    assert parsed == AreaConfig(lat=46.9, lon=7.0, map_year=2021)
    with pytest.raises(ValueError, match="Unknown area fields"):
        parse_area({"latitude": 46.9})
    with pytest.raises(ValueError, match="mapping"):
        parse_area("bern")


# ---------- scenes ----------

POSITION = {"lat": LAT, "lon": LON, "size_m": 300, "map_year": 2021, "query_year": 2024}


def test_dataset_queries_come_from_the_other_year(swisstopo: FakeSwisstopo, tmp_path: Path) -> None:
    cfg = DatasetConfig(
        name="swissimage",
        area=parse_area(POSITION),
        resolution_m=2.5,
        altitude_m=30.0,
        num_frames=5,
        frame_size=32,
    )
    scene = SwissImageDatasetAdapter().load(cfg, tmp_path, seed=0)
    assert (scene.map_image[..., 2] == 21).all()
    for q in scene.queries:
        assert (q.image[..., 2] == 24).all()
        # The frame centre shows the same place as the map at the ground-truth position.
        a, _, c, _, e, f = scene.transform
        on_map = scene.map_image[int((q.y - f) / e), int((q.x - c) / a)]
        assert q.image[15:17, 15:17, :2].mean((0, 1)) == pytest.approx(on_map[:2], abs=2.5)
    assert scene.metadata["map_year"] == 2021
    assert scene.metadata["query_year"] == 2024
    assert (scene.metadata["lat"], scene.metadata["size_m"]) == (LAT, 300.0)
    assert (tmp_path / scene.metadata["map_path"]).is_file()

    with pytest.raises(ValueError, match="not both"):
        SwissImageDatasetAdapter().load(
            DatasetConfig(name="swissimage", map_path="x.tif", area=cfg.area), tmp_path, seed=0
        )


def test_gui_loads_area_by_position(swisstopo: FakeSwisstopo, tmp_path: Path) -> None:
    registry = DataSourceRegistry(data_dir=tmp_path)
    offered = registry.get_source_info("swissimage")["areas"]
    assert {a["split"] for a in offered} == {"dev", "val"}

    params = {"area": POSITION, "resolution_m": 2.5, "altitude_m": 30.0}
    scene = registry.load_scene("swissimage", params=params)
    assert (scene.map_image[..., 2] == 21).all()
    assert (scene.query_image[..., 2] == 24).all()
    result = scene.localize_at(map_col=60, map_row=60, heading_deg=0.0, seed=0)
    assert result.status == "ok"

    held_out = next(a for a in fetch.load_areas() if a.split == "test")
    with pytest.raises(TestSplitAccessError):
        registry.load_scene(
            "swissimage", params={"area": {**POSITION, "lat": held_out.lat, "lon": held_out.lon}}
        )


def test_area_configs_load_and_export(tmp_path: Path) -> None:
    cfg = load_experiment_config(REPO_ROOT / "configs" / "swissimage_cross_year_dev.yaml")
    assert cfg.dataset.area is not None
    area = fetch.resolve_area(cfg.dataset.area, cfg.dataset.split)
    assert (area.map_year, area.query_year) == (2021, 2024)

    exported = export_experiment_config({"source": "swissimage", "area": POSITION})
    text = next(v for v in exported.values() if isinstance(v, str) and "dataset:" in v)
    path = tmp_path / "exported.yaml"
    path.write_text(text, encoding="utf-8")
    assert load_experiment_config(path).dataset.area == parse_area(POSITION)
    assert re.search(r"map_year: 2021", text)
