"""The inspector says when a setting has no effect, and errors show their cause."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from gcs_page import page_html, run_page_functions

from uav_geoloc.gcs_ui import GCSSceneEngine, dispatch_request, make_offline_stub_extractor
from uav_geoloc.gcs_ui.schema import MapMetadataPayload


@pytest.fixture(scope="module")
def engine() -> GCSSceneEngine:
    return GCSSceneEngine.from_synthetic(map_size=300, extractor=make_offline_stub_extractor())


def test_outage_settings_say_that_they_need_a_radius(tmp_path: Path) -> None:
    body = """
      const texts = ["", "250"].map((radius) => {
        $("ctrl-radius").value = radius;
        showOutageHint();
        return [$("outage-hint").textContent, $("outage-hint").hidden];
      });
      console.log(JSON.stringify(texts));
    """
    full, limited = run_page_functions(tmp_path, ("showOutageHint",), body)
    assert "Search Radius R" in full[0]
    assert "Full Map" in full[0]
    assert full[1] is False
    assert limited[1] is True


def test_rotation_is_switched_off_for_real_photos(tmp_path: Path) -> None:
    body = """
      $("toggle-rotation").checked = true;
      const show = (real) => {
        showRotationControl(real);
        const toggle = $("toggle-rotation");
        return [toggle.checked, toggle.disabled, $("card-rotation").title];
      };
      console.log(JSON.stringify([show(false), show(true), show(false)]));
    """
    crops, real, again = run_page_functions(tmp_path, ("showRotationControl",), body)
    assert crops == [True, False, ""]
    assert real[:2] == [False, True]
    assert "Real UAV photos" in real[2]
    assert again == [False, False, ""]


def test_scene_says_whether_it_has_real_photos(engine: GCSSceneEngine) -> None:
    data = engine.map_metadata.to_dict()
    assert data["real_photos"] is False
    photo: Any = SimpleNamespace(epsg=None)
    with_photos = GCSSceneEngine(
        name="flight",
        map_image=engine.map_image,
        transform=engine.transform,
        epsg=None,
        tiles=engine.tiles,
        tile_descriptors=engine.tile_descriptors,
        footprint_m=engine.footprint_m,
        altitude_m=engine.altitude_m,
        fov_deg=engine.fov_deg,
        model_name=engine.model_name,
        extractor=engine.extractor,
        frames=(photo,),
    )
    assert with_photos.map_metadata.real_photos is True
    assert MapMetadataPayload.from_dict({**data, "real_photos": True}).real_photos is True
    del data["real_photos"]  # an older backend
    assert MapMetadataPayload.from_dict(data).real_photos is False


def test_changed_settings_are_marked_until_the_next_run(tmp_path: Path) -> None:
    body = """
      let settings = { top_k: 3 };
      const collectInspectorParams = () => settings;
      const state = { busy: false, shownSettings: null };
      const hidden = () => { showStaleNote(); return $("stale-note").hidden; };
      const steps = [hidden()];               // no result yet
      state.shownSettings = inspectorSettings();
      steps.push(hidden());                   // as in the result
      settings = { top_k: 5 };
      steps.push(hidden());                   // changed
      state.busy = true;
      steps.push(hidden());                   // a new result is on its way
      state.busy = false;
      settings = { top_k: 3 };
      steps.push(hidden());                   // changed back
      console.log(JSON.stringify(steps));
    """
    steps = run_page_functions(tmp_path, ("inspectorSettings", "showStaleNote"), body)
    assert steps == [True, True, False, True, True]
    html = page_html()
    for event in ("input", "change"):
        assert f'$("panel-inspector").addEventListener("{event}", showStaleNote);' in html


def test_badge_does_not_guess_a_backend_that_failed(tmp_path: Path) -> None:
    body = """
      const seen = [];
      const applyBackendBadge = (backend) => seen.push(backend);
      let fetch;
      const answers = [
        async () => ({ ok: false, status: 502 }),
        async () => { throw new Error("offline"); },
        async () => ({ ok: false, status: 404 }),
      ];
      (async () => {
        for (const answer of answers) {
          fetch = answer;
          await fetchBackendInfo();
        }
        console.log(JSON.stringify(seen));
      })();
    """
    page = page_html()
    start = page.index("    async function fetchBackendInfo() {")
    source = page[start : page.index("\n    }\n", start) + 7]
    failed, offline, old_server = run_page_functions(tmp_path, (), source + body)
    assert failed is None
    assert offline is None
    assert old_server == {"mode": "local", "device": "cpu"}


def test_unexpected_errors_are_answered_and_logged(
    engine: GCSSceneEngine, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def out_of_memory(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(engine, "localize_at", out_of_memory)
    status, _, raw = dispatch_request(engine, "POST", "/api/localize", b"{}")
    assert status == 500
    assert json.loads(raw) == {"error": "RuntimeError: CUDA out of memory"}
    assert "Traceback" in capsys.readouterr().err
