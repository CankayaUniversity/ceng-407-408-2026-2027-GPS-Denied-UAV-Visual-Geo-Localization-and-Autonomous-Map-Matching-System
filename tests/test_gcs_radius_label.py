"""The inspector claims 90% coverage only for a calibrated error radius."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from gcs_page import page_html, run_page_functions

from uav_geoloc.gcs_ui import (
    GCSSceneEngine,
    LocalizationPayload,
    dispatch_request,
    make_offline_stub_extractor,
)

PREVIEW = "Preview radius (not calibrated)"


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        ({"error_radius_calibrated": False}, [PREVIEW, PREVIEW]),
        ({}, [PREVIEW, PREVIEW]),
        ({"error_radius_calibrated": True}, ["90% Error Radius", "90% Error Circle"]),
    ],
)
def test_90_percent_is_shown_only_for_a_calibrated_radius(
    tmp_path: Path, result: dict[str, bool], expected: list[str]
) -> None:
    body = f"""
    showRadiusLabels({json.dumps(result)});
    console.log(JSON.stringify([$("kpi-rad-label").textContent, $("legend-radius").textContent]));
    """
    assert run_page_functions(tmp_path, ("showRadiusLabels",), body) == expected


def test_inspector_starts_without_a_90_percent_claim() -> None:
    inspector = page_html().split('id="panel-inspector"')[1].split('id="panel-')[0]
    assert "90%" not in inspector
    assert len(re.findall(re.escape(PREVIEW), inspector)) == 2


def test_api_says_that_the_radius_is_not_calibrated() -> None:
    engine = GCSSceneEngine.from_synthetic(
        map_size=300, altitude_m=40.0, fov_deg=70.0, extractor=make_offline_stub_extractor()
    )
    body = json.dumps({"map_col": 150, "map_row": 150}).encode()
    status, _, raw = dispatch_request(engine, "POST", "/api/localize", body)
    result = json.loads(raw)
    assert status == 200
    assert result["error_radius_m"] > 0
    assert result["error_radius_calibrated"] is False
    result["error_radius_calibrated"] = True
    assert LocalizationPayload.from_dict(result).to_dict()["error_radius_calibrated"] is True
