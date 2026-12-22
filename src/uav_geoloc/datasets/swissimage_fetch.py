"""Pull SWISSIMAGE areas by position from swisstopo's public API.

The full mosaic is far too large to store. It is published as 1 km cloud-optimized GeoTIFFs per
survey year, so only the pixels of the requested square are read. Each pulled square is saved
under ``data/swissimage/<split>/`` and reused from there.

Areas of the same position, size and resolution share one pixel grid whatever their survey year,
so frames rendered from one year have exact ground truth on the map of another year.
"""

from __future__ import annotations

import json
import math
import re
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from uav_geoloc.config import AreaConfig
from uav_geoloc.data import VALID_SPLITS, VALID_TERRAINS, TestSplitAccessError, latlon_to_utm

DEFAULT_AREAS_PATH = Path(__file__).resolve().parents[3] / "configs" / "swissimage_areas.yaml"
STAC_ITEMS_URL = (
    "https://data.geo.admin.ch/api/stac/v1/collections/ch.swisstopo.swissimage-dop10/items"
)
SWISS_EPSG = 2056  # CH1903+ / LV95, the grid of the published tiles
TILE_M = 1000
MAX_SIDE_PX = 12_000  # about 430 MB in memory
DEFAULT_SIZE_M = 1000.0
_ITEM_ID = re.compile(r"_(\d{4})_(\d{4})-(\d{4})$")
_ASSET = re.compile(r"_([\d.]+)_2056\.tif$")


class SwissImageError(ValueError):
    """An area cannot be pulled: bad request, no coverage, or a network failure."""


@dataclass(frozen=True)
class SwissArea:
    """A square centred on a WGS84 position, with the survey years to use."""

    split: str
    lat: float
    lon: float
    size_m: float
    map_year: int | None = None
    query_year: int | None = None
    area_id: str | None = None
    terrain: str = "mixed"

    def __post_init__(self) -> None:
        if self.split not in VALID_SPLITS:
            raise ValueError(f"split must be one of {VALID_SPLITS}, got {self.split!r}")
        if self.terrain not in VALID_TERRAINS:
            raise ValueError(f"Invalid terrain {self.terrain!r}")
        if not (45.7 <= self.lat <= 47.9 and 5.8 <= self.lon <= 10.6):
            raise SwissImageError(f"Position ({self.lat}, {self.lon}) is not in Switzerland")
        if not (math.isfinite(self.size_m) and self.size_m > 0.0):
            raise SwissImageError(f"size_m must be positive, got {self.size_m!r}")

    def overlaps(self, other: SwissArea) -> bool:
        """Return whether the two squares intersect."""
        ax, ay, _ = latlon_to_utm(self.lat, self.lon, epsg=SWISS_EPSG)
        bx, by, _ = latlon_to_utm(other.lat, other.lon, epsg=SWISS_EPSG)
        # sqrt(2) covers the rotation between the UTM square and the Swiss grid.
        reach = (self.size_m + other.size_m) / 2.0 * math.sqrt(2.0)
        return abs(ax - bx) < reach and abs(ay - by) < reach

    def _checked(self, known: tuple[SwissArea, ...]) -> SwissArea:
        """Return self, or raise if it reaches into an area of another split."""
        for other in known:
            if other.split != self.split and self.overlaps(other):
                message = f"This position overlaps {other.split!r} area {other.area_id!r}"
                raise (
                    TestSplitAccessError(message)
                    if other.split == "test"
                    else SwissImageError(message)
                )
        return self


@cache
def load_areas(path: Path = DEFAULT_AREAS_PATH) -> tuple[SwissArea, ...]:
    """Load the area manifest and check that areas of different splits are disjoint."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    areas = tuple(
        SwissArea(
            area_id=str(item["id"]),
            split=str(item["split"]),
            terrain=str(item["terrain"]),
            lat=float(item["lat"]),
            lon=float(item["lon"]),
            size_m=float(item["size_m"]),
            map_year=int(item["map_year"]),
            query_year=int(item["query_year"]),
        )
        for item in raw["areas"]
    )
    if len({a.area_id for a in areas}) != len(areas):
        raise ValueError(f"Duplicate area ids in {path}")
    for i, first in enumerate(areas):
        for second in areas[i + 1 :]:
            if first.split != second.split and first.overlaps(second):
                raise ValueError(f"Areas {first.area_id} and {second.area_id} overlap")
    return areas


def resolve_area(
    request: AreaConfig,
    split: str,
    *,
    allow_test: bool = False,
    areas: tuple[SwissArea, ...] | None = None,
) -> SwissArea:
    """Turn a requested area id or free position into an area that ``split`` may use."""
    if split == "test" and not allow_test:
        raise TestSplitAccessError("SWISSIMAGE test areas are locked; pass allow_test explicitly")
    known = areas if areas is not None else load_areas()
    if request.id is not None:
        area = next((a for a in known if a.area_id == request.id), None)
        if area is None:
            names = ", ".join(a.area_id or "" for a in known if a.split == split)
            raise SwissImageError(f"Unknown area {request.id!r}; {split} areas: {names}")
        if area.split != split:
            message = f"Area {request.id!r} belongs to split {area.split!r}, not {split!r}"
            raise TestSplitAccessError(message) if area.split == "test" else ValueError(message)
        return SwissArea(
            split=split,
            lat=area.lat,
            lon=area.lon,
            size_m=request.size_m if request.size_m is not None else area.size_m,
            map_year=request.map_year or area.map_year,
            query_year=request.query_year or area.query_year,
            area_id=area.area_id,
            terrain=area.terrain,
        )._checked(known)
    if request.lat is None or request.lon is None:
        raise SwissImageError("An area needs an 'id', or 'lat' and 'lon'")
    return SwissArea(
        split=split,
        lat=request.lat,
        lon=request.lon,
        size_m=request.size_m if request.size_m is not None else DEFAULT_SIZE_M,
        map_year=request.map_year,
        query_year=request.query_year,
    )._checked(known)


def _get_json(url: str) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=30) as response:
        payload: dict[str, Any] = json.load(response)
    return payload


Tiles = dict[tuple[int, int], str]


def find_tiles(bounds: tuple[float, float, float, float]) -> dict[int, Tiles]:
    """Return, per survey year, the tile URLs covering all of ``bounds`` (LV95 metres)."""
    from rasterio.warp import transform_bounds

    west, south, east, north = bounds
    needed = {
        (e, n)
        for e in range(math.floor(west / TILE_M), math.ceil(east / TILE_M))
        for n in range(math.floor(south / TILE_M), math.ceil(north / TILE_M))
    }
    box = transform_bounds(f"EPSG:{SWISS_EPSG}", "EPSG:4326", *bounds)
    url: str | None = f"{STAC_ITEMS_URL}?bbox={','.join(f'{v:.7f}' for v in box)}&limit=100"
    years: dict[int, Tiles] = defaultdict(dict)
    while url is not None:
        try:
            page = _get_json(url)
        except (OSError, json.JSONDecodeError) as exc:
            raise SwissImageError(f"Could not reach the swisstopo API: {exc}") from exc
        for item in page.get("features", []):
            parsed = _ITEM_ID.search(str(item["id"]))
            assets = [
                (float(match.group(1)), str(asset["href"]))
                for name, asset in item["assets"].items()
                if (match := _ASSET.search(name))
            ]
            if parsed and assets:
                year, tile_e, tile_n = map(int, parsed.groups())
                if (tile_e, tile_n) in needed:
                    years[year][tile_e, tile_n] = min(assets)[1]  # finest resolution
        url = next((x["href"] for x in page.get("links", []) if x["rel"] == "next"), None)
    return {year: tiles for year, tiles in sorted(years.items()) if set(tiles) == needed}


def _read_tile(
    href: str, tile: tuple[int, int], bounds: tuple[float, float, float, float], res: float
) -> tuple[int, int, np.ndarray]:
    """Read the part of one tile inside ``bounds``; return its mosaic row, column and pixels."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import from_bounds

    west, south, east, north = bounds
    left, right = max(west, tile[0] * TILE_M), min(east, (tile[0] + 1) * TILE_M)
    bottom, top = max(south, tile[1] * TILE_M), min(north, (tile[1] + 1) * TILE_M)
    col0, col1 = round((left - west) / res), round((right - west) / res)
    row0, row1 = round((north - top) / res), round((north - bottom) / res)
    remote = href.startswith("http")
    with (
        rasterio.Env(
            GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR" if remote else "FALSE",
            GDAL_HTTP_MAX_RETRY="3",
            GDAL_HTTP_RETRY_DELAY="1",
            GDAL_HTTP_TIMEOUT="60",
        ),
        rasterio.open(f"/vsicurl/{href}" if remote else href) as src,
    ):
        pixels = src.read(
            [1, 2, 3],
            window=from_bounds(left, bottom, right, top, src.transform),
            out_shape=(3, row1 - row0, col1 - col0),
            resampling=Resampling.average,
        )
    return row0, col0, pixels


def area_path(area: SwissArea, year: int, resolution_m: float) -> Path:
    """Return the file of an area and year, relative to the data directory."""
    name = f"{area.lat:.5f}_{area.lon:.5f}_{area.size_m:g}m_{resolution_m:g}mpp_{year}.tif"
    return Path("swissimage") / area.split / name


def fetch_area(area: SwissArea, year: int, resolution_m: float, data_dir: Path) -> Path:
    """Return the local GeoTIFF of an area, pulling it first if it is not on disk yet.

    The file is a north-up UTM square whose grid does not depend on ``year``.
    """
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import from_origin
    from rasterio.warp import reproject, transform_bounds

    if not (math.isfinite(resolution_m) and resolution_m >= 0.1):
        raise SwissImageError(f"resolution_m must be at least 0.1, got {resolution_m!r}")
    side = round(area.size_m / resolution_m)
    if not 1 <= side <= MAX_SIDE_PX:
        raise SwissImageError(
            f"{area.size_m:g} m at {resolution_m:g} m/px is {side} px per side; "
            f"the limit is {MAX_SIDE_PX}"
        )
    path = data_dir / area_path(area, year, resolution_m)
    if path.is_file():
        return path

    x, y, epsg = latlon_to_utm(area.lat, area.lon)
    half = side * resolution_m / 2.0
    utm_bounds = (x - half, y - half, x + half, y + half)
    raw = transform_bounds(f"EPSG:{epsg}", f"EPSG:{SWISS_EPSG}", *utm_bounds, densify_pts=21)
    # Pad for interpolation and snap to metres so tiles join on whole pixels where possible.
    pad = 2.0 * resolution_m
    west, south = math.floor(raw[0] - pad), math.floor(raw[1] - pad)
    east, north = math.ceil(raw[2] + pad), math.ceil(raw[3] + pad)
    bounds = (float(west), float(south), float(east), float(north))

    available = find_tiles(bounds)
    if year not in available:
        years = ", ".join(map(str, available)) or "none"
        raise SwissImageError(
            f"SWISSIMAGE {year} does not cover this whole area; complete years: {years}"
        )
    width = round((east - west) / resolution_m)
    height = round((north - south) / resolution_m)
    mosaic = np.zeros((3, height, width), dtype=np.uint8)
    try:
        with ThreadPoolExecutor(max_workers=6) as pool:
            parts = pool.map(
                lambda entry: _read_tile(entry[1], entry[0], bounds, resolution_m),
                available[year].items(),
            )
            for row, col, pixels in parts:
                mosaic[:, row : row + pixels.shape[1], col : col + pixels.shape[2]] = pixels
    except rasterio.errors.RasterioError as exc:
        raise SwissImageError(f"Could not read SWISSIMAGE tiles: {exc}") from exc

    transform = from_origin(x - half, y + half, resolution_m, resolution_m)
    image = np.zeros((3, side, side), dtype=np.uint8)
    reproject(
        mosaic,
        image,
        src_transform=from_origin(west, north, (east - west) / width, (north - south) / height),
        src_crs=f"EPSG:{SWISS_EPSG}",
        dst_transform=transform,
        dst_crs=f"EPSG:{epsg}",
        resampling=Resampling.bilinear,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    with rasterio.open(
        partial,
        "w",
        driver="GTiff",
        height=side,
        width=side,
        count=3,
        dtype="uint8",
        crs=f"EPSG:{epsg}",
        transform=transform,
        compress="deflate",
        tiled=True,
    ) as dst:
        dst.write(image)
        dst.update_tags(SOURCE="swisstopo SWISSIMAGE 10 cm", SURVEY_YEAR=str(year))
    partial.replace(path)  # an interrupted pull never leaves a half-written map
    return path


@dataclass(frozen=True)
class FetchedArea:
    """Local files of an area: the reference map and the imagery that query frames come from."""

    area: SwissArea
    map_path: Path
    query_path: Path
    metadata: dict[str, Any]


def fetch_map_and_queries(area: SwissArea, resolution_m: float, data_dir: Path) -> FetchedArea:
    """Pull the map year and the query year of an area; without a query year they are the same."""
    if area.map_year is None:
        raise SwissImageError("An area given by position needs 'map_year'")
    query_year = area.query_year if area.query_year is not None else area.map_year
    map_path = fetch_area(area, area.map_year, resolution_m, data_dir)
    query_path = fetch_area(area, query_year, resolution_m, data_dir)
    return FetchedArea(
        area=area,
        map_path=map_path,
        query_path=query_path,
        metadata={
            "area_id": area.area_id,
            "lat": area.lat,
            "lon": area.lon,
            "size_m": area.size_m,
            "resolution_m": resolution_m,
            "map_year": area.map_year,
            "query_year": query_year,
            "map_path": area_path(area, area.map_year, resolution_m).as_posix(),
        },
    )
