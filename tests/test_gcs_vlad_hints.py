"""Each place that offers VLAD says that it needs a scene of the dev split."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from gcs_page import page_html, run_page_functions

from uav_geoloc.gcs_ui import (
    GCSSceneEngine,
    export_experiment_config,
    make_offline_stub_extractor,
)
from uav_geoloc.gcs_ui.head2head import HybridBaselineRouter


def test_anyloc_asks_for_a_dev_scene(tmp_path: Path) -> None:
    engine = GCSSceneEngine.from_synthetic(
        map_size=300, split="val", extractor=make_offline_stub_extractor()
    )
    status = HybridBaselineRouter().status("anyloc_vlad", engine)
    assert status["status"] == "needs_vlad"
    assert "dev split" in status["hint"]

    body = """
      const method = { status: "needs_vlad", has_adapter: true, hint: "Server hint" };
      const m = h2hDescribeMethod(method, false);
      console.log(JSON.stringify([m.label, m.hint, m.ready]));
    """
    shown = run_page_functions(tmp_path, ("h2hDescribeMethod",), body)
    assert shown == ["NEEDS A DEV SCENE", "Server hint", False]


@pytest.mark.parametrize(
    ("change", "warned"),
    [
        ({}, True),
        ({"split": "dev"}, False),
        ({"descriptors": ["gem"]}, False),
        ({"vlad_model_path": "vlad.npz"}, False),
    ],
)
def test_export_warns_about_vlad_outside_dev(change: dict[str, Any], warned: bool) -> None:
    params = {"source": "swissimage", "split": "val", "descriptors": ["gem", "vlad"], **change}
    notes = export_experiment_config(params)["notes"]
    assert any("VLAD" in n and "dev split" in n for n in notes) is warned


def test_descriptor_list_shows_missing_ones_with_the_reason(tmp_path: Path) -> None:
    body = """
      const document = { createElement: () => ({ disabled: false, title: "" }) };
      const show = (available) => descriptorOptions(available)
        .map((o) => [o.value, o.textContent, o.disabled, o.title]);
      console.log(JSON.stringify([["cls", "gem"], ["cls", "gem", "vlad"]].map(show)));
    """
    names = ("missingDescriptorReason", "descriptorOptions")
    val, dev = run_page_functions(tmp_path, names, body)
    assert val[:2] == [["cls", "CLS", False, ""], ["gem", "GEM", False, ""]]
    assert val[2][:3] == ["vlad", "VLAD (needs a dev scene)", True]
    assert "only allowed on the dev split" in val[2][3]
    assert dev[2] == ["vlad", "VLAD", False, ""]
    # Head-to-Head copies the list of the inspector.
    assert '$("h2h-desc").innerHTML = $("ctrl-desc").innerHTML;' in page_html()
