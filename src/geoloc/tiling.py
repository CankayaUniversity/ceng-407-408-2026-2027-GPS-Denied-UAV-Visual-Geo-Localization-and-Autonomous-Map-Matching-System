"""Reference map tiling (Stage 1 of the methodology)."""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Tile:
    col: int  # left edge in map pixels
    row: int  # top edge in map pixels
    size: int  # side length in map pixels
    x: float  # centre easting, metres
    y: float  # centre northing, metres


def ground_footprint_m(altitude_m: float, fov_deg: float) -> float:
    """Ground width seen by a nadir camera at the given height above ground."""
    if altitude_m <= 0 or not 0 < fov_deg < 180:
        raise ValueError("altitude must be positive and FOV within (0, 180)")
    return 2 * altitude_m * math.tan(math.radians(fov_deg) / 2)


def _offsets(length: int, size: int, stride: int) -> list[int]:
    offsets = list(range(0, length - size + 1, stride))
    if offsets[-1] != length - size:
        offsets.append(length - size)  # cover the far edge
    return offsets


def make_tiles(width: int, height: int, tile_size: int,
               transform: tuple[float, ...], overlap: float = 0.5) -> list[Tile]:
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
    tiles = []
    for row in _offsets(height, tile_size, stride):
        for col in _offsets(width, tile_size, stride):
            cc, cr = col + tile_size / 2, row + tile_size / 2
            tiles.append(Tile(col, row, tile_size,
                              a * cc + b * cr + c, d * cc + e * cr + f))
    return tiles
