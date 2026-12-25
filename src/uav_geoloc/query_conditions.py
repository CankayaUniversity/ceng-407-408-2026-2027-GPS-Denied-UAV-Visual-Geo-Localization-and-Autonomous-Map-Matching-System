"""Apply an experiment condition to a scene's frames, identically for every method under test."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from uav_geoloc.config import ConditionConfig
from uav_geoloc.datasets.base import DatasetScene, QueryFrame
from uav_geoloc.perturbations import (
    apply_gaussian_blur,
    apply_motion_blur,
    apply_tilt_perturbation,
    motion_blur_length_px,
)


@dataclass(frozen=True, eq=False)
class PerturbedQuery:
    """Degraded frame and telemetry given to a method; ``truth`` is for scoring only."""

    truth: QueryFrame
    image: np.ndarray
    heading_deg: float
    prior_xy: tuple[float, float] | None


def query_fov_deg(query: QueryFrame) -> float:
    """Return the horizontal field of view implied by a frame's footprint and altitude."""
    return math.degrees(2.0 * math.atan(query.footprint_m / (2.0 * query.altitude_m)))


def iter_perturbed_queries(
    scene: DatasetScene, cond: ConditionConfig, seed: int
) -> Iterator[PerturbedQuery]:
    """Yield the scene's frames under ``cond``. Equal seeds give identical frames.

    Noise and heading-error sign of a frame are paired across conditions: they depend only on the
    seed and the frame's index, not on the search radius or on the frames before it.
    """
    for index, q in enumerate(scene.queries):
        local = np.random.default_rng([seed + 1, index])
        if cond.pitch_deg != 0.0 or cond.roll_deg != 0.0:
            base_img = apply_tilt_perturbation(
                q.image,
                pitch_deg=cond.pitch_deg,
                roll_deg=cond.roll_deg,
                fov_deg=query_fov_deg(q),
            )
        else:
            base_img = q.image
        if cond.motion_blur_px > 0.0:
            motion_px = cond.motion_blur_px
        elif cond.speed_mps > 0.0:
            query_mpp = q.footprint_m / q.image.shape[1]
            motion_px = motion_blur_length_px(cond.speed_mps, cond.exposure_s, query_mpp)
        else:
            motion_px = 0.0
        if motion_px > 0.0:
            base_img = apply_motion_blur(base_img, motion_px, angle_deg=cond.motion_blur_angle_deg)
        if cond.defocus_blur_sigma > 0.0:
            base_img = apply_gaussian_blur(base_img, cond.defocus_blur_sigma)
        noisy = base_img * cond.brightness_gain + local.normal(0, 1, base_img.shape) * (
            cond.noise_sigma
        )
        noisy_u8 = np.clip(noisy, 0, 255).astype(np.uint8)
        err = cond.heading_error_deg * float(local.choice([-1, 1]))
        prior: tuple[float, float] | None = None
        if cond.search_radius_m is not None:
            angle = float(local.uniform(0, 2 * np.pi))
            offset = cond.search_radius_m / 2 * float(np.sqrt(local.random()))
            prior = (q.x + offset * np.cos(angle), q.y + offset * np.sin(angle))
        yield PerturbedQuery(q, noisy_u8, q.heading_deg + err, prior)
