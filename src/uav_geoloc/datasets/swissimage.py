"""SWISSIMAGE (by position) and generic UTM GeoTIFF dataset adapter."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from uav_geoloc.config import DatasetConfig
from uav_geoloc.datasets.base import DatasetScene, QueryFrame
from uav_geoloc.datasets.swissimage_fetch import fetch_map_and_queries, resolve_area
from uav_geoloc.maps import load_utm_map
from uav_geoloc.synthetic import _offsets, sample
from uav_geoloc.tiling import ground_footprint_m, make_tiles


def render_georeferenced_frame(
    map_image: np.ndarray,
    transform: tuple[float, ...],
    east: float,
    north: float,
    heading_deg: float,
    footprint_m: float,
    size: int = 224,
    fill: np.ndarray | float | None = None,
) -> np.ndarray:
    """Render a nadir RGB view from a north-up UTM map at (east, north).

    Ground outside the map gets the colour ``fill``. Without it, the border pixels are repeated.

    ``transform`` is the 6-tuple affine ``(a, b, c, d, e, f)`` where
    ``x = a*col + c`` and ``y = e*row + f`` (with ``a > 0``, ``e < 0``, ``b = d = 0``).
    """
    cols, rows = _frame_map_pixels(transform, east, north, heading_deg, footprint_m, size)
    return sample(map_image, cols, rows, fill=fill)


def frame_map_coverage(
    map_shape: tuple[int, ...],
    transform: tuple[float, ...],
    east: float,
    north: float,
    heading_deg: float,
    footprint_m: float,
    size: int = 224,
) -> float:
    """Return the share of a frame's pixels, from 0 to 1, that lie on the map."""
    cols, rows = _frame_map_pixels(transform, east, north, heading_deg, footprint_m, size)
    height, width = map_shape[:2]
    inside = (cols >= -0.5) & (cols <= width - 0.5) & (rows >= -0.5) & (rows <= height - 0.5)
    return float(np.mean(inside))


def _frame_map_pixels(
    transform: tuple[float, ...],
    east: float,
    north: float,
    heading_deg: float,
    footprint_m: float,
    size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the map column and row of every frame pixel."""
    a, b, c, d, e, f = transform
    if b != 0 or d != 0 or a <= 0 or e >= 0:
        raise ValueError("Expected a north-up metric affine transform (a > 0, e < 0, b = d = 0)")

    right, forward = _offsets(size, footprint_m / size)
    h = np.radians(heading_deg)
    world_e = east + right * np.cos(h) + forward * np.sin(h)
    world_n = north - right * np.sin(h) + forward * np.cos(h)

    cols = (world_e - c) / a - 0.5
    rows = (world_n - f) / e - 0.5
    return cols, rows


class SwissImageDatasetAdapter:
    """Loads a UTM GeoTIFF (e.g. SWISSIMAGE orthophoto) and samples nadir query frames."""

    def load(
        self,
        cfg: DatasetConfig,
        data_dir: Path,
        seed: int,
        *,
        allow_test: bool = False,
    ) -> DatasetScene:
        metadata: dict[str, Any] = {}
        query_file: Path | None = None
        if cfg.area is not None:
            if cfg.map_path:
                raise ValueError("Set either 'dataset.map_path' or 'dataset.area', not both")
            area = resolve_area(cfg.area, cfg.split, allow_test=allow_test)
            fetched = fetch_map_and_queries(area, cfg.resolution_m, data_dir)
            map_file, query_file, metadata = fetched.map_path, fetched.query_path, fetched.metadata
        elif cfg.map_path:
            raw_path = Path(cfg.map_path)
            map_file = raw_path if raw_path.is_absolute() else data_dir / raw_path
        else:
            raise ValueError("swissimage dataset requires 'dataset.map_path' or 'dataset.area'")
        if not map_file.is_file():
            raise FileNotFoundError(
                f"Map file not found: {map_file}. "
                "Set UAV_GEOLOC_DATA_DIR in your environment or .env file."
            )

        image, transform, epsg = load_utm_map(str(map_file))
        # Areas of one position share a pixel grid, so poses carry over between survey years.
        query_image = load_utm_map(str(query_file))[0] if query_file is not None else image
        a, _b, c, _d, e, f = transform
        metres_per_pixel = abs(a)
        footprint = ground_footprint_m(cfg.altitude_m, cfg.fov_deg)
        tile_size = round(footprint / metres_per_pixel)
        height, width = image.shape[:2]
        tiles = make_tiles(width, height, tile_size, transform, overlap=cfg.tile_overlap)

        # Sample interior query centres so rotated footprints stay inside the map bounds.
        margin_m = footprint * (np.sqrt(2.0) / 2.0)
        min_e = c + margin_m
        max_e = c + width * a - margin_m
        max_n = f - margin_m
        min_n = f + height * e + margin_m
        if min_e >= max_e or min_n >= max_n:
            raise ValueError(
                f"Map ({width}x{height} px at {metres_per_pixel:.3f} m/px) is too small "
                f"for footprint {footprint:.1f} m"
            )

        rng = np.random.default_rng(seed)
        eastings = rng.uniform(min_e, max_e, cfg.num_frames)
        northings = rng.uniform(min_n, max_n, cfg.num_frames)
        headings = rng.uniform(0.0, 360.0, cfg.num_frames)

        queries = [
            QueryFrame(
                image=render_georeferenced_frame(
                    query_image,
                    transform,
                    float(east),
                    float(north),
                    float(heading),
                    footprint,
                    size=cfg.frame_size,
                ),
                x=float(east),
                y=float(north),
                heading_deg=float(heading),
                altitude_m=cfg.altitude_m,
                footprint_m=footprint,
            )
            for east, north, heading in zip(eastings, northings, headings, strict=True)
        ]

        return DatasetScene(
            name=cfg.name,
            split=cfg.split,
            map_image=image,
            transform=transform,
            epsg=epsg,
            tiles=tiles,
            queries=queries,
            footprint_m=footprint,
            metadata=metadata,
        )
