"""Pose from an image-to-map homography, shared by the homography-based baselines."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HomographyPose:
    """Pose of the query centre. Heading is relative to the image's assumed north-up direction."""

    x: float
    y: float
    residual_heading_deg: float
    metres_per_pixel: float
    mirrored: bool


def project_points(homography: np.ndarray, points: np.ndarray) -> np.ndarray | None:
    """Project ``(N, 2)`` pixels, or return ``None`` if any lands at or behind the horizon."""
    homogeneous = np.column_stack([points, np.ones(len(points))]) @ np.asarray(homography).T
    if not np.all(homogeneous[:, 2] > 1e-9):
        return None
    return homogeneous[:, :2] / homogeneous[:, 2:]


def pixels_to_utm(pixels: np.ndarray, transform: tuple[float, ...]) -> np.ndarray:
    """Convert ``(N, 2)`` map pixels, with (0, 0) the centre of the first pixel, to UTM metres."""
    a, b, c, d, e, f = transform
    return (pixels + 0.5) @ np.array([[a, b], [d, e]]).T + np.array([c, f])


def pose_from_homography(
    homography: np.ndarray,
    image_shape: tuple[int, int],
    transform: tuple[float, ...],
    *,
    offset_px: tuple[float, float] = (0.0, 0.0),
) -> HomographyPose | None:
    """Derive the pose from a homography mapping query pixels to map (or map crop) pixels.

    ``offset_px`` is the ``(col, row)`` of the crop's top-left pixel in the full map.
    """
    height, width = image_shape
    ahead_px = height / 4.0
    centre = np.array([(width - 1) / 2.0, (height - 1) / 2.0])
    probes = centre + np.array([[0.0, 0.0], [0.0, -ahead_px], [ahead_px, 0.0]])
    pixels = project_points(homography, probes)
    if pixels is None:
        return None
    utm = pixels_to_utm(pixels + np.array(offset_px), transform)
    forward, right = utm[1] - utm[0], utm[2] - utm[0]
    length_m = float(np.hypot(*forward))
    if not (math.isfinite(length_m) and length_m > 0.0):
        return None
    return HomographyPose(
        x=float(utm[0, 0]),
        y=float(utm[0, 1]),
        residual_heading_deg=math.degrees(math.atan2(forward[0], forward[1])),
        metres_per_pixel=length_m / ahead_px,
        mirrored=bool(forward[1] * right[0] - forward[0] * right[1] <= 0.0),
    )
