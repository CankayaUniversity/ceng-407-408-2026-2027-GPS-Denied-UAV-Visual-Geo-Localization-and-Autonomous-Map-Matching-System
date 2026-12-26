"""A map click is localized where it is, also at the map edge (issue #119)."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest

from uav_geoloc.baselines.base import BaselineQuery
from uav_geoloc.datasets.swissimage import frame_map_coverage, render_georeferenced_frame
from uav_geoloc.gcs_ui import (
    GCSSceneEngine,
    LocalizationPayload,
    dispatch_request,
    load_index_html,
    make_offline_stub_extractor,
)
from uav_geoloc.gcs_ui.head2head import HybridBaselineRouter, make_shared_query

TRANSFORM = (0.5, 0.0, 0.0, 0.0, -0.5, 0.0)


@pytest.fixture(scope="module")
def engine() -> GCSSceneEngine:
    # 400 m wide map with a 100 m camera footprint
    return GCSSceneEngine.from_synthetic(
        map_size=800,
        resolution_m=0.5,
        altitude_m=50.0,
        fov_deg=90.0,
        seed=0,
        extractor=make_offline_stub_extractor(),
    )


def _localize(engine: GCSSceneEngine, **params: Any) -> dict[str, Any]:
    status, _, body = dispatch_request(
        engine, "POST", "/api/localize", json.dumps({"seed": 1, **params}).encode()
    )
    assert status == 200
    result = json.loads(body)
    assert isinstance(result, dict)
    return result


@pytest.mark.parametrize(
    ("east", "north", "heading_deg", "expected"),
    [
        (200.0, -200.0, 30.0, 1.0),  # far from the edge
        (0.0, -200.0, 0.0, 0.5),  # on the left edge
        (0.0, 0.0, 0.0, 0.25),  # on a corner
        (0.0, 0.0, 90.0, 0.25),
        (25.0, -200.0, 0.0, 0.75),
    ],
)
def test_map_coverage(east: float, north: float, heading_deg: float, expected: float) -> None:
    share = frame_map_coverage((800, 800, 3), TRANSFORM, east, north, heading_deg, 100.0, size=200)
    assert share == pytest.approx(expected, abs=0.01)


def test_ground_outside_the_map_gets_the_fill_colour() -> None:
    white = np.full((800, 800, 3), 255, dtype=np.uint8)
    frame = render_georeferenced_frame(
        white, TRANSFORM, 0.0, -200.0, 0.0, 100.0, size=100, fill=np.array([10.0, 20.0, 30.0])
    )
    assert np.all(frame[:, :49] == (10, 20, 30))
    assert np.all(frame[:, 51:] == 255)


@pytest.mark.parametrize(
    ("col", "row"), [(400.0, 300.0), (20.0, 300.0), (790.0, 300.0), (10.0, 10.0), (0.0, 800.0)]
)
def test_click_is_localized_where_it_is(engine: GCSSceneEngine, col: float, row: float) -> None:
    clicked = pytest.approx([col * 0.5, -row * 0.5])
    result = _localize(engine, map_col=col, map_row=row, heading_deg=30.0)
    assert result["ground_truth_xy"] == clicked
    assert result["requested_xy"] == clicked
    assert result["moved_m"] == pytest.approx(0.0)
    shared = make_shared_query(engine, {"map_col": col, "map_row": row, "heading_deg": 30.0})
    assert [shared.sample.x, shared.sample.y] == clicked
    assert shared.map_coverage == pytest.approx(result["map_coverage"])


def test_result_tells_how_much_of_the_frame_is_on_the_map(engine: GCSSceneEngine) -> None:
    assert _localize(engine, map_col=400, map_row=400, heading_deg=0)["map_coverage"] == 1.0
    for extra in ({}, {"packet_loss_prob": 1.0}, {"search_radius_m": 0.001}):
        result = _localize(engine, map_col=0, map_row=400, heading_deg=0, **extra)
        assert result["map_coverage"] == pytest.approx(0.5, abs=0.01)


def test_random_frames_stay_completely_on_the_map(engine: GCSSceneEngine) -> None:
    for seed in range(20):
        result = _localize(engine, seed=seed)
        assert result["requested_xy"] is None
        assert result["map_coverage"] == 1.0


def test_a_matcher_finds_the_position_near_the_edge(engine: GCSSceneEngine) -> None:
    pytest.importorskip("cv2")
    router = HybridBaselineRouter()
    sift = router.registry.create("classical_sift")
    for col, row in [(400.0, 400.0), (60.0, 400.0), (400.0, 740.0)]:
        shared = make_shared_query(engine, {"map_col": col, "map_row": row, "heading_deg": 40.0})
        found = sift.localize(
            BaselineQuery(
                image=shared.image,
                heading_deg=shared.telemetry_heading_deg,
                altitude_m=shared.telemetry_altitude_m,
                fov_deg=engine.fov_deg,
                map=router.reference(engine),
                prior_xy=None,
                search_radius_m=None,
                seed=0,
            )
        )
        assert found.x == pytest.approx(col * 0.5, abs=1.0)
        assert found.y == pytest.approx(-row * 0.5, abs=1.0)


def test_payload_roundtrip_and_older_snapshots(engine: GCSSceneEngine) -> None:
    payload = engine.localize_at(map_col=10.0, map_row=300.0, seed=1)
    data = json.loads(json.dumps(payload.to_dict()))
    assert LocalizationPayload.from_dict(data) == payload
    new = ("requested_xy", "moved_m", "map_coverage")
    old = LocalizationPayload.from_dict({k: v for k, v in data.items() if k not in new})
    assert (old.requested_xy, old.moved_m, old.map_coverage) == (None, None, None)


def test_page_marks_the_click_and_has_a_place_for_the_message() -> None:
    page = load_index_html().decode("utf-8")
    assert 'id="map-click-note"' in page
    assert 'id="h2h-click-note"' in page
    assert page.count("Clicked Point") == 2  # legends of the inspector and of head-to-head
