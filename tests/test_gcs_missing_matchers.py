"""A missing matcher package gives a readable answer instead of a closed connection."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from gcs_page import run_page_functions

from uav_geoloc.baselines import ours
from uav_geoloc.gcs_ui import (
    GCSSceneEngine,
    LocalBackend,
    dispatch_request,
    make_offline_stub_extractor,
)


@pytest.fixture(scope="module")
def engine() -> GCSSceneEngine:
    return GCSSceneEngine.from_synthetic(
        map_size=300, altitude_m=40.0, fov_deg=70.0, extractor=make_offline_stub_extractor()
    )


@pytest.mark.parametrize(
    ("setting", "matcher", "package"),
    [
        ("stage3_matcher", "superpoint_lightglue", "lightglue"),
        ("stage3_matcher", "loftr", "kornia"),
        ("stage4_pose", "roma", "romatch"),
    ],
)
def test_localize_names_the_missing_package(
    engine: GCSSceneEngine,
    monkeypatch: pytest.MonkeyPatch,
    setting: str,
    matcher: str,
    package: str,
) -> None:
    pytest.importorskip("torch")
    for name in (package, "kornia.feature") if package == "kornia" else (package,):
        monkeypatch.setitem(sys.modules, name, None)
    body = json.dumps({"map_col": 150, "map_row": 150, setting: matcher}).encode()
    status, ctype, raw = dispatch_request(engine, "POST", "/api/localize", body)
    assert status == 501
    assert ctype.startswith("application/json")
    error = json.loads(raw)["error"]
    assert f"'{package}'" in error
    assert "uv pip install" in error


def test_backend_lists_only_the_missing_packages(
    engine: GCSSceneEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ours, "find_spec", lambda name: None if name == "romatch" else object())
    info = LocalBackend(engine).backend_info()
    assert info["capabilities"]["missing_packages"] == {"roma": "romatch"}


def test_menus_mark_missing_matchers(tmp_path: Path) -> None:
    body = """
    const menu = (...names) => names.map((value) => ({ value, textContent: value }));
    $("ctrl-stage3").options = menu("none", "superpoint_lightglue", "loftr");
    $("ctrl-stage4").options = menu("none", "roma");
    const texts = () => ["ctrl-stage3", "ctrl-stage4"]
      .map((id) => $(id).options.map((o) => o.textContent));
    const missing = { loftr: "kornia", roma: "romatch" };
    markMissingMatchers({ capabilities: { missing_packages: missing } });
    const marked = texts();
    markMissingMatchers(null);
    console.log(JSON.stringify([marked, texts()]));
    """
    marked, cleared = run_page_functions(tmp_path, ("markMissingMatchers",), body)
    assert marked == [
        ["none", "superpoint_lightglue", "loftr (kornia not installed)"],
        ["none", "roma (romatch not installed)"],
    ]
    assert cleared == [["none", "superpoint_lightglue", "loftr"], ["none", "roma"]]
