"""Synthetic map and nadir camera frames with exact ground truth.

For checking the pipeline only; results say nothing about real imagery.
Coordinates are metres east/north of the map's top-left corner (north <= 0).
"""

from __future__ import annotations

import numpy as np


def sample(
    image: np.ndarray,
    cols: np.ndarray,
    rows: np.ndarray,
    fill: np.ndarray | float | None = None,
) -> np.ndarray:
    """Bilinear sampling; pixel (0, 0) has its centre at col=0, row=0."""
    h, w = image.shape[:2]
    outside = (cols < -0.5) | (cols > w - 0.5) | (rows < -0.5) | (rows > h - 0.5)
    cols, rows = np.clip(cols, 0, w - 1), np.clip(rows, 0, h - 1)
    c0, r0 = np.floor(cols).astype(int), np.floor(rows).astype(int)
    c1, r1 = np.minimum(c0 + 1, w - 1), np.minimum(r0 + 1, h - 1)
    fc, fr = (cols - c0)[..., None], (rows - r0)[..., None]
    out = (image[r0, c0] * (1 - fc) + image[r0, c1] * fc) * (1 - fr) + (
        image[r1, c0] * (1 - fc) + image[r1, c1] * fc
    ) * fr
    if fill is not None:
        out[outside] = fill
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _offsets(size: int, metres_per_pixel: float) -> tuple[np.ndarray, np.ndarray]:
    """East/right and north/up offsets of every pixel from the image centre."""
    axis = (np.arange(size) - (size - 1) / 2) * metres_per_pixel
    e, n = np.meshgrid(axis, -axis)
    return e, n


def render_frame(
    world: np.ndarray,
    resolution: float,
    east: float,
    north: float,
    heading_deg: float,
    footprint_m: float,
    size: int = 224,
) -> np.ndarray:
    """Nadir view at (east, north); heading is clockwise from north."""
    right, forward = _offsets(size, footprint_m / size)
    h = np.radians(heading_deg)
    e = east + right * np.cos(h) + forward * np.sin(h)
    n = north - right * np.sin(h) + forward * np.cos(h)
    return sample(world, e / resolution - 0.5, -n / resolution - 0.5)


def align_north(frame: np.ndarray, heading_deg: float) -> np.ndarray:
    """Rotate a frame to north-up. Unseen corners get the mean colour."""
    size = frame.shape[0]
    e, n = _offsets(size, 1.0)
    h = np.radians(heading_deg)
    right = e * np.cos(h) - n * np.sin(h)
    forward = e * np.sin(h) + n * np.cos(h)
    centre = (size - 1) / 2
    return sample(frame, centre + right, centre - forward, fill=frame.mean((0, 1)))


def make_world(size: int, seed: int = 0) -> np.ndarray:
    """Textured size x size RGB map: fields, vegetation, roads and buildings."""
    rng = np.random.default_rng(seed)

    def noise(cell: int) -> np.ndarray:
        grid = rng.random((size // cell + 2, size // cell + 2, 1))
        pos = np.arange(size) / cell
        i = pos.astype(int)
        f = (pos - i)[:, None, None]
        rows = grid[i] * (1 - f) + grid[i + 1] * f
        f = f.swapaxes(0, 1)
        return rows[:, i] * (1 - f) + rows[:, i + 1] * f

    palette = np.array(
        [[96, 128, 62], [150, 132, 90], [70, 100, 55], [172, 160, 118], [120, 112, 100]], float
    )
    world = np.zeros((size, size, 3))
    for _ in range(size * size // 6000):  # fields
        r, c = rng.integers(-100, size, 2).clip(0)
        h, w = rng.integers(40, 220, 2)
        world[r : r + h, c : c + w] = palette[rng.integers(len(palette))]
    world[world.sum(2) == 0] = palette[0]
    world += (noise(64) - 0.5) * 50 + (noise(8) - 0.5) * 35 + (noise(2) - 0.5) * 20
    for _ in range(max(2, size // 250)):  # roads
        a, b = rng.random(2) * size, rng.random(2) * size
        t = np.linspace(-1, 2, size * 6)[:, None]
        for r, c in (a + t * (b - a)).astype(int):
            if 0 <= r < size - 6 and 0 <= c < size - 6:
                world[r : r + 6, c : c + 6] = 85
    for _ in range(size * size // 5000):  # buildings with shadows
        r, c = rng.integers(0, size - 40, 2)
        h, w = rng.integers(8, 30, 2)
        world[r + 4 : r + h + 4, c + 4 : c + w + 4] *= 0.45
        world[r : r + h, c : c + w] = rng.integers(90, 235, 3)
    return np.clip(world, 0, 255).astype(np.uint8)
