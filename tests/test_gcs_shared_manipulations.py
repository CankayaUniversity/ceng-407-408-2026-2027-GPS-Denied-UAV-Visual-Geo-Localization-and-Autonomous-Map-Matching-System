"""The Inspector and Head-to-Head use the same manipulation cards, with their own values."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from gcs_page import page_html, run_page_functions

from uav_geoloc.gcs_ui import GCSSceneEngine, dispatch_request, make_offline_stub_extractor

PARAMS = ("isManipEnabled", "manipulationParams", "collectInspectorParams", "h2hHeading")


def _start_values() -> str:
    """Return JavaScript that gives the fake elements of both tabs the start values of the page."""
    html = page_html()
    values = dict(re.findall(r'<input id="(ctrl-[\w-]+)"[^>]*? value="([^"]*)"', html))
    selects = re.findall(r'<select id="(ctrl-[\w-]+)"[^>]*>\s*<option value="([^"]*)"', html)
    values.update(selects)
    return f"""
      for (const [id, value] of Object.entries({json.dumps(values)})) {{
        $(id).value = value;
        $("h2h-" + id).value = value;
      }}
    """


def test_cards_are_defined_once() -> None:
    html = page_html()
    for name in ("pitch_deg", "motion_blur_px", "speed_mps", "snr_db", "frames_since_fix"):
        assert len(re.findall(rf'name="(?:h2h_)?{name}"', html)) == 1, name
    assert "H2H_PARAMS" not in html
    # The copies are made before anything uses them.
    assert html.index("    h2hAddManipulations();") < html.index("    h2hResetManipulations();")


def test_each_tab_sends_its_own_values(tmp_path: Path) -> None:
    body = f"""
      {_start_values()}
      $("ctrl-desc").value = "gem";
      $("toggle-tilt").checked = true;
      $("ctrl-pitch").value = "12";
      $("h2h-toggle-motion").checked = true;
      $("h2h-ctrl-motion-mode").value = "physical";
      $("h2h-ctrl-speed").value = "20";
      $("h2h-ctrl-exposure").value = "0.01";
      $("h2h-ctrl-motion-angle").value = "90";
      $("h2h-ctrl-radius").value = "250";
      $("h2h-ctrl-bright").value = "1.2";  // not switched on
      console.log(JSON.stringify([collectInspectorParams(null, 0), manipulationParams("h2h-")]));
    """
    inspector, h2h = run_page_functions(tmp_path, PARAMS, body)
    clean = {
        "heading_error_deg": 0,
        "altitude_error_m": 0,
        "pitch_deg": 0,
        "roll_deg": 0,
        "defocus_blur_sigma": 0,
        "motion_blur_px": 0,
        "motion_blur_angle_deg": 0,
        "speed_mps": 0,
        "exposure_s": 0,
        "brightness_gain": 1,
        "snr_db": None,
        "noise_sigma": 0,
        "packet_loss_prob": 0,
        "search_radius_m": None,
        "frames_since_fix": 0,
        "transmission_interval_s": 1,
        "max_speed_mps": 15,
    }
    moving = {"speed_mps": 20, "exposure_s": 0.01, "motion_blur_angle_deg": 90}
    assert h2h == {**clean, **moving, "search_radius_m": 250}
    assert {k: inspector[k] for k in clean} == {**clean, "pitch_deg": 12}
    others = {"map_col", "map_row", "heading_deg", "descriptor", "top_k", "stage3_matcher"}
    others |= {"stage4_pose", "confidence_threshold", "include_perturbation_strip"}
    assert set(inspector) == set(clean) | others


def test_head_to_head_turns_frames_at_random_unless_told_otherwise(tmp_path: Path) -> None:
    body = f"""
      {_start_values()}
      const headings = [h2hHeading()];
      $("h2h-toggle-rotation").checked = true;
      headings.push(h2hHeading());
      $("h2h-ctrl-rotation-mode").value = "manual";
      $("h2h-ctrl-rotation-deg").value = "130";
      headings.push(h2hHeading());
      console.log(JSON.stringify([headings, manipulationParams("h2h-")]));
    """
    headings, start = run_page_functions(tmp_path, PARAMS, body)
    assert headings == [0, None, 130]

    engine = GCSSceneEngine.from_synthetic(map_size=300, extractor=make_offline_stub_extractor())

    def compare(**extra: Any) -> dict[str, Any]:
        methods = {"method_a": "stub_baseline", "method_b": "stub_baseline", "seed": 1}
        raw = json.dumps({**start, **methods, **extra}).encode()
        status, _, answer = dispatch_request(engine, "POST", "/api/tab3/compare", raw)
        result: dict[str, Any] = json.loads(answer)
        assert status == 200, result
        return result

    # The start values leave the frame unchanged, and turn it like before the cards were shared.
    result = compare(heading_deg=None)
    assert result["original_image"] == result["manipulated_image"]
    assert result["query_meta"] == compare()["query_meta"]
    assert compare(heading_deg=130)["query_meta"]["ground_truth_heading_deg"] == 130


def test_rotation_returns_to_its_start_value_after_real_photos(tmp_path: Path) -> None:
    body = """
      const show = (p) => [true, false].map((real) => {
        showRotationControl(real, p);
        return [$(p + "toggle-rotation").checked, $(p + "toggle-rotation").disabled];
      });
      console.log(JSON.stringify([show(""), show("h2h-")]));
    """
    inspector, h2h = run_page_functions(tmp_path, ("showRotationControl",), body)
    assert inspector == [[False, True], [False, False]]
    assert h2h == [[False, True], [True, False]]
