"""Reference map tiling (Stage 1 of the methodology)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Tile:
    col: int  # left edge in map pixels
    row: int  # top edge in map pixels
    size: int  # side length in map pixels
    x: float  # centre easting, metres
    y: float  # centre northing, metres
    side_m: float = 0.0  # side length on the ground, metres (0 if unknown)


def ground_footprint_m(altitude_m: float, fov_deg: float) -> float:
    """Ground width seen by a nadir camera at the given height above ground."""
    if altitude_m <= 0 or not 0 < fov_deg < 180:
        raise ValueError("altitude must be positive and FOV within (0, 180)")
    return 2 * altitude_m * math.tan(math.radians(fov_deg) / 2)


def tiles_touching_circle(
    tile_xy: np.ndarray, sides_m: np.ndarray, center: tuple[float, float], radius_m: float
) -> np.ndarray:
    """Return a mask of the tiles whose area has a point within ``radius_m`` of ``center``.

    A position can lie up to half a tile from the tile's centre, so comparing the centres with the
    radius would drop tiles that show it. Tiles of unknown side count as points.
    """
    outside = np.abs(tile_xy - np.asarray(center, dtype=np.float64)) - sides_m[:, None] / 2.0
    outside = np.maximum(outside, 0.0)
    mask: np.ndarray = np.hypot(outside[:, 0], outside[:, 1]) <= radius_m
    return mask


def _offsets(length: int, size: int, stride: int) -> list[int]:
    offsets = list(range(0, length - size + 1, stride))
    if offsets[-1] != length - size:
        offsets.append(length - size)  # cover the far edge
    return offsets


def make_tiles(
    width: int, height: int, tile_size: int, transform: tuple[float, ...], overlap: float = 0.5
) -> list[Tile]:
    """Split a map into square tiles.

    transform is (a, b, c, d, e, f) in a projected, metric CRS:
    x = a*col + b*row + c and y = d*col + e*row + f.
    """
    if not 0 <= overlap < 1:
        raise ValueError("overlap must be within [0, 1)")
    if not 0 < tile_size <= min(width, height):
        raise ValueError("tile size must fit inside the map")
    a, b, c, d, e, f = transform
    stride = max(1, round(tile_size * (1 - overlap)))
    side_m = tile_size * math.hypot(a, d)
    tiles = []
    for row in _offsets(height, tile_size, stride):
        for col in _offsets(width, tile_size, stride):
            cc, cr = col + tile_size / 2, row + tile_size / 2
            x, y = a * cc + b * cr + c, d * cc + e * cr + f
            tiles.append(Tile(col, row, tile_size, x, y, side_m))
    return tiles
