"""Perturbations must be paired: only the condition's own settings may change a frame."""

from __future__ import annotations

import numpy as np

from uav_geoloc.config import ConditionConfig
from uav_geoloc.datasets.base import DatasetScene, QueryFrame
from uav_geoloc.query_conditions import iter_perturbed_queries


def _scene(sizes: list[int]) -> DatasetScene:
    queries = [
        QueryFrame(
            image=np.full((size, size, 3), 128, dtype=np.uint8),
            x=0.0,
            y=0.0,
            heading_deg=0.0,
            altitude_m=100.0,
            footprint_m=140.0,
        )
        for size in sizes
    ]
    return DatasetScene(
        name="paired",
        split="dev",
        map_image=np.zeros((8, 8, 3), dtype=np.uint8),
        transform=(1.0, 0.0, 0.0, 0.0, -1.0, 0.0),
        epsg=None,
        tiles=[],
        queries=queries,
        footprint_m=140.0,
    )


def _condition(radius_m: float | None) -> ConditionConfig:
    return ConditionConfig(
        name="c", heading_error_deg=10.0, search_radius_m=radius_m, noise_sigma=20.0
    )


def test_noise_and_heading_sign_do_not_depend_on_search_radius() -> None:
    scene = _scene([8] * 8)
    full_map, small, large = (
        list(iter_perturbed_queries(scene, _condition(r), seed=0)) for r in (None, 100.0, 500.0)
    )
    for a, b, c in zip(full_map, small, large, strict=True):
        assert a.heading_deg == b.heading_deg == c.heading_deg
        assert np.array_equal(a.image, b.image)
        assert np.array_equal(a.image, c.image)
        assert a.prior_xy is None
        # The prior keeps its direction and grows with R, so radii are comparable frame by frame.
        assert b.prior_xy is not None
        assert c.prior_xy is not None
        np.testing.assert_allclose(c.prior_xy, np.multiply(b.prior_xy, 5.0))
    assert {q.heading_deg for q in full_map} == {-10.0, 10.0}


def test_frame_does_not_depend_on_the_frames_before_it() -> None:
    first = list(iter_perturbed_queries(_scene([8, 8]), _condition(100.0), seed=0))
    second = list(iter_perturbed_queries(_scene([16, 8]), _condition(100.0), seed=0))
    assert np.array_equal(first[1].image, second[1].image)
    assert (first[1].heading_deg, first[1].prior_xy) == (
        second[1].heading_deg,
        second[1].prior_xy,
    )
    assert not np.array_equal(first[0].image, first[1].image)  # frames still differ
