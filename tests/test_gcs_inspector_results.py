"""The inspector's altitude error and failed poses give the same results as the pipeline."""

from __future__ import annotations

import numpy as np
import pytest

from uav_geoloc.gcs_ui import GCSSceneEngine, make_offline_stub_extractor
from uav_geoloc.pose import DenseMatchResult


class RecordingMatcher:
    """Finds no matches, and keeps the queries that it was given."""

    def __init__(self) -> None:
        self.queries: list[np.ndarray] = []

    def match(self, query_rgb: np.ndarray, tile_rgb: np.ndarray) -> DenseMatchResult:
        self.queries.append(query_rgb)
        return DenseMatchResult(np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0))


def _scene(altitude_m: float) -> tuple[GCSSceneEngine, list[np.ndarray]]:
    """Return a scene, and the list of images that its extractor is given."""
    stub = make_offline_stub_extractor()
    seen: list[np.ndarray] = []

    def extractor(images: list[np.ndarray]) -> dict[str, np.ndarray]:
        seen.extend(images)
        return stub(images)

    engine = GCSSceneEngine.from_synthetic(map_size=900, altitude_m=altitude_m, extractor=extractor)
    seen.clear()
    return engine, seen


def _localize(engine: GCSSceneEngine, error_m: float, matcher: RecordingMatcher) -> None:
    engine.localize_at(
        map_col=450,
        map_row=450,
        heading_deg=0.0,
        seed=1,
        altitude_error_m=error_m,
        stage4_pose="stub",
        dense_matcher=matcher,
    )


# At 160 m a tile has twice as many pixels as the query.
@pytest.mark.parametrize("altitude_m", [80.0, 160.0])
def test_a_tiny_altitude_error_changes_almost_nothing(altitude_m: float) -> None:
    engine, seen = _scene(altitude_m)
    for error_m in (0.0, 0.001):
        _localize(engine, error_m, RecordingMatcher())
    exact, tiny = (image.astype(np.float64) for image in seen)
    assert np.abs(exact - tiny).mean() < 0.5


@pytest.mark.parametrize("altitude_m", [80.0, 160.0])
def test_twice_the_altitude_zooms_the_query_by_two(altitude_m: float) -> None:
    engine, seen = _scene(altitude_m)
    matcher = RecordingMatcher()
    _localize(engine, altitude_m, matcher)
    zoomed = seen[0].astype(np.float64)
    query = matcher.queries[0].astype(np.float64)
    assert zoomed.shape == query.shape == (224, 224, 3)
    # Pixel 0 of the zoomed image lies at 111.5 - 111.5 / 2 = 55.75 in the query.
    near = 0.25 * query[55] + 0.75 * query[56]
    expected = 0.25 * near[55] + 0.75 * near[56]
    np.testing.assert_allclose(zoomed[0, 0], expected, atol=1.0)


def test_stage4_gets_the_query_without_the_zoom() -> None:
    engine, _ = _scene(160.0)
    plain, with_error = RecordingMatcher(), RecordingMatcher()
    _localize(engine, 0.0, plain)
    _localize(engine, 40.0, with_error)
    np.testing.assert_array_equal(plain.queries[0], with_error.queries[0])


def test_a_frame_without_a_pose_is_rejected() -> None:
    engine, _ = _scene(80.0)
    result = engine.localize_at(
        map_col=450, map_row=450, seed=1, stage4_pose="stub", dense_matcher=RecordingMatcher()
    )
    assert result.stage4 == {"matcher": "stub", "pose_found": False}
    assert result.status == "no reliable position found"
    assert result.predicted_xy is None
    assert result.horizontal_error_m is None
    assert result.error_radius_m is None
    assert result.confidence == 0.0
    assert result.stage5 is not None
    assert result.stage5["accepted"] is False
    # Without Stage 4, the best tile is still the answer.
    tile_only = engine.localize_at(map_col=450, map_row=450, seed=1)
    assert tile_only.status == "ok"
