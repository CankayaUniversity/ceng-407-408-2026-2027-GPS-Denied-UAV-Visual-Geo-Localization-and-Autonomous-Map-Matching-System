"""The inspector keeps the last fix on the map when a frame is lost or rejected."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from gcs_page import page_html, run_page_functions

from uav_geoloc.gcs_ui import GCSSceneEngine, dispatch_request, make_offline_stub_extractor
from uav_geoloc.pipeline import PipelineConfig, TrackerState

FUNCTIONS = ("nextLastFix", "lastFixNote", "clearLastFix", "trackLastFix")
SENT = {"search_radius_m": 250.0, "max_speed_mps": 15.0, "transmission_interval_s": 2.0}


def _track(tmp_path: Path, positions: list[list[float] | None], sent: dict[str, object]) -> list:
    """Return the tracked fix and the note after each frame. ``None`` means no position."""
    body = f"""
    const state = {{ lastFix: null }};
    const steps = {json.dumps(positions)}.map((xy) => {{
      trackLastFix({{ predicted_xy: xy }}, {json.dumps(sent)});
      const note = $("last-fix-note");
      return [state.lastFix, note.hidden ? "" : note.textContent];
    }});
    console.log(JSON.stringify(steps));
    """
    return run_page_functions(tmp_path, FUNCTIONS, body)


def test_radius_grows_as_in_the_pipeline_until_the_next_fix(tmp_path: Path) -> None:
    steps = _track(tmp_path, [[10.0, 20.0], None, None, None, [30.0, 40.0], None], SENT)
    fixes = [fix for fix, _ in steps]
    assert [f["xy"] for f in fixes] == [[10, 20]] * 4 + [[30, 40]] * 2
    assert [f["missed"] for f in fixes] == [0, 1, 2, 3, 0, 1]
    assert [f["radius_m"] for f in fixes] == [None, 280, 310, 340, None, 280]
    config = PipelineConfig(
        base_search_radius_m=250.0, max_speed_mps=15.0, transmission_interval_s=2.0
    )
    for missed in (1, 2, 3):
        tracker = TrackerState(last_reliable_xy=(10.0, 20.0), frames_since_fix=missed)
        assert fixes[missed]["radius_m"] == pytest.approx(tracker.search_radius_m(config))
    assert steps[0][1] == ""
    assert "2 frames" in steps[2][1]
    assert "310 m" in steps[2][1]
    assert steps[4][1] == ""


def test_full_map_search_has_no_radius(tmp_path: Path) -> None:
    fix, note = _track(tmp_path, [[1.0, 2.0], None], {**SENT, "search_radius_m": None})[1]
    assert (fix["missed"], fix["radius_m"]) == (1, None)
    assert "full map" in note


def test_nothing_is_kept_before_the_first_fix_or_after_a_new_scene(tmp_path: Path) -> None:
    assert _track(tmp_path, [None], SENT) == [[None, ""]]
    body = """
    const state = { lastFix: { xy: [1, 2], missed: 2, radius_m: 300 } };
    clearLastFix();
    console.log(JSON.stringify([state.lastFix, $("last-fix-note").hidden]));
    """
    assert run_page_functions(tmp_path, FUNCTIONS, body) == [None, True]
    apply_map = re.search(r"^    function applyMapHeader\(.*?^    }$", page_html(), re.S | re.M)
    assert apply_map is not None
    assert "clearLastFix();" in apply_map.group(0)


@pytest.mark.parametrize("setting", [{"packet_loss_prob": 1.0}, {"confidence_threshold": 1.0}])
def test_lost_and_rejected_frames_have_no_position(setting: dict[str, float]) -> None:
    engine = GCSSceneEngine.from_synthetic(
        map_size=300, altitude_m=40.0, fov_deg=70.0, extractor=make_offline_stub_extractor()
    )
    body = json.dumps({"map_col": 150, "map_row": 150, **setting}).encode()
    status, _, raw = dispatch_request(engine, "POST", "/api/localize", body)
    assert status == 200
    assert json.loads(raw)["predicted_xy"] is None
