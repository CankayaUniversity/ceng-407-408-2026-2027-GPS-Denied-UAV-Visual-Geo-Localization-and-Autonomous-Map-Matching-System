"""The inspector says whether a pose was estimated or only a tile was found."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from gcs_page import page_html, run_page_functions

from uav_geoloc.gcs_ui import GCSSceneEngine, dispatch_request, make_offline_stub_extractor

TILE = ["Centre of the most similar tile", "Altitude (Telemetry)", "Heading (Telemetry/GT)"]
POSE = ["Predicted 4-DoF Pose", "Altitude", "Heading (Est/GT)"]


@pytest.fixture(scope="module")
def engine() -> GCSSceneEngine:
    return GCSSceneEngine.from_synthetic(
        map_size=300, altitude_m=40.0, fov_deg=70.0, extractor=make_offline_stub_extractor()
    )


def _localize(engine: GCSSceneEngine, **settings: Any) -> dict[str, Any]:
    body = json.dumps({"map_col": 150, "map_row": 150, "heading_deg": 0, **settings}).encode()
    status, _, raw = dispatch_request(engine, "POST", "/api/localize", body)
    assert status == 200
    result = json.loads(raw)
    assert isinstance(result, dict)
    return result


@pytest.mark.parametrize(
    ("stage4", "expected"),
    [(None, TILE), ({"pose_found": False}, TILE), ({"pose_found": True}, POSE)],
)
def test_labels_follow_the_stage4_pose(
    tmp_path: Path, stage4: dict[str, bool] | None, expected: list[str]
) -> None:
    body = f"""
    showEstimateLabels({json.dumps({"stage4": stage4})});
    const ids = ["legend-estimate", "kpi-alt-label", "kpi-hdg-label"];
    console.log(JSON.stringify(ids.map((id) => $(id).textContent)));
    """
    assert run_page_functions(tmp_path, ("showEstimateLabels",), body) == expected


def test_page_starts_with_the_labels_of_the_default_settings() -> None:
    html = page_html()
    for text in TILE:
        assert f">{text}<" in html
    assert ">Predicted 4-DoF Pose<" not in html


def test_without_a_pose_the_telemetry_values_are_returned(engine: GCSSceneEngine) -> None:
    result = _localize(engine, heading_error_deg=10.0, altitude_error_m=5.0)
    assert result["stage4"] is None
    assert result["altitude_m"] == pytest.approx(45.0)
    assert abs((result["heading_deg"] + 180.0) % 360.0 - 180.0) == pytest.approx(10.0)
    rejected = _localize(engine, altitude_error_m=5.0, confidence_threshold=1.0)
    assert rejected["altitude_m"] == pytest.approx(45.0)


def test_a_lost_frame_has_no_telemetry(engine: GCSSceneEngine) -> None:
    result = _localize(engine, packet_loss_prob=1.0)
    assert result["packet_dropped"] is True
    assert result["altitude_m"] is None
