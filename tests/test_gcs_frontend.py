"""Offline structural and contract tests for the multi-tab GCS web workbench HTML."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import pytest
import yaml
from gcs_page import page_html, run_page_functions

from uav_geoloc.config import ConditionConfig
from uav_geoloc.gcs_ui import (
    GCSSceneEngine,
    dispatch_request,
    export_static_bundle,
    load_index_html,
    make_offline_stub_extractor,
)
from uav_geoloc.gcs_ui.jobs import _parse_condition, export_experiment_config

VOID_TAGS = frozenset(
    {
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "param",
        "source",
        "track",
        "wbr",
    }
)

SVG_NS = "http://www.w3.org/2000/svg"


class _StructureParser(HTMLParser):
    """Strict HTML parser recording tag balance, IDs, attributes, scripts, and styles."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.stack: list[str] = []
        self.errors: list[str] = []
        self.ids: list[str] = []
        self.names: set[str] = set()
        self.external_refs: list[str] = []
        self.scripts: list[str] = []
        self.styles: list[str] = []
        self._in_script = False
        self._in_style = False
        self._buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        if attr_map.get("id"):
            self.ids.append(attr_map["id"])
        if attr_map.get("name"):
            self.names.add(attr_map["name"])
        if tag == "script" and "src" in attr_map:
            self.external_refs.append(f"<script src={attr_map['src']!r}>")
        if tag == "link" and "href" in attr_map:
            self.external_refs.append(f"<link href={attr_map['href']!r}>")
        if tag == "script":
            self._in_script = True
            self._buf = []
        if tag == "style":
            self._in_style = True
            self._buf = []
        if tag not in VOID_TAGS:
            self.stack.append(tag)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        if attr_map.get("id"):
            self.ids.append(attr_map["id"])
        if attr_map.get("name"):
            self.names.add(attr_map["name"])
        if tag == "script" and "src" in attr_map:
            self.external_refs.append(f"<script src={attr_map['src']!r}>")
        if tag == "link" and "href" in attr_map:
            self.external_refs.append(f"<link href={attr_map['href']!r}>")

    def handle_endtag(self, tag: str) -> None:
        if tag == "script" and self._in_script:
            self.scripts.append("".join(self._buf))
            self._in_script = False
            self._buf = []
        if tag == "style" and self._in_style:
            self.styles.append("".join(self._buf))
            self._in_style = False
            self._buf = []
        if tag in VOID_TAGS:
            return
        if not self.stack:
            self.errors.append(f"Unexpected closing tag </{tag}> with empty stack")
            return
        top = self.stack.pop()
        if top != tag:
            self.errors.append(f"Mismatched closing tag </{tag}> (expected </{top}>)")

    def handle_data(self, data: str) -> None:
        if self._in_script or self._in_style:
            self._buf.append(data)


def _parse_index() -> tuple[str, _StructureParser]:
    html = load_index_html().decode("utf-8")
    parser = _StructureParser()
    parser.feed(html)
    parser.close()
    return html, parser


def _check_js_delimiters(source: str) -> list[str]:
    """Check balanced {}, (), [] ignoring comments, strings, regexes, and template literals."""
    stack: list[str] = []
    pairs = {")": "(", "]": "[", "}": "{"}
    regex_prev = frozenset("(=:,[!&|?{};")
    errors: list[str] = []
    i = 0
    n = len(source)
    last_sig = ""

    def _consume_template(start: int) -> int:
        pos = start
        while pos < n:
            if source[pos] == "\\":
                pos += 2
                continue
            if source[pos] == "$" and pos + 1 < n and source[pos + 1] == "{":
                stack.append("${")
                return pos + 2
            if source[pos] == "`":
                return pos + 1
            pos += 1
        return pos

    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""

        # Line comment
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and source[i] != "\n":
                i += 1
            continue
        # Block comment
        if ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (source[i] == "*" and source[i + 1] == "/"):
                i += 1
            i += 2
            continue
        # Regex literal (heuristic for expression-start positions)
        if ch == "/" and last_sig in regex_prev:
            i += 1
            in_class = False
            while i < n:
                if source[i] == "\\":
                    i += 2
                    continue
                if source[i] == "[":
                    in_class = True
                elif source[i] == "]":
                    in_class = False
                elif source[i] == "/" and not in_class:
                    i += 1
                    break
                i += 1
            last_sig = "r"
            continue
        # Single or double quoted string
        if ch in ("'", '"'):
            quote = ch
            i += 1
            while i < n:
                if source[i] == "\\":
                    i += 2
                    continue
                if source[i] == quote:
                    i += 1
                    break
                i += 1
            last_sig = "s"
            continue
        # Template literal
        if ch == "`":
            i = _consume_template(i + 1)
            last_sig = "s"
            continue

        if ch in "([{":
            stack.append(ch)
            last_sig = ch
        elif ch in ")]}":
            if not stack:
                errors.append(f"Unmatched closing {ch!r} at offset {i}")
            else:
                top = stack.pop()
                expected = "{" if top == "${" else top
                if expected != pairs[ch]:
                    errors.append(f"Mismatched {ch!r} vs {top!r} at offset {i}")
                elif top == "${":
                    i = _consume_template(i + 1)
                    last_sig = "s"
                    continue
            last_sig = ch
        elif not ch.isspace():
            last_sig = ch
        i += 1

    if stack:
        errors.append(f"Unclosed delimiters at EOF: {stack!r}")
    return errors


def test_index_html_balanced_markup_and_unique_ids() -> None:
    html, parser = _parse_index()
    assert html.lower().startswith("<!doctype html>")
    assert not parser.errors, f"HTML errors: {parser.errors}"
    assert not parser.stack, f"Unclosed tags: {parser.stack}"
    assert len(parser.styles) == 1
    assert len(parser.scripts) == 1

    duplicates = sorted({el_id for el_id in parser.ids if parser.ids.count(el_id) > 1})
    assert not duplicates, f"Duplicate element IDs found: {duplicates}"


def test_index_html_has_balanced_js_delimiters() -> None:
    _, parser = _parse_index()
    assert len(parser.scripts) == 1
    errors = _check_js_delimiters(parser.scripts[0])
    assert not errors, f"JS delimiter errors: {errors}"


def test_index_html_zero_external_cdn_dependencies() -> None:
    html, parser = _parse_index()
    assert not parser.external_refs, f"External tags forbidden: {parser.external_refs}"
    assert "@import" not in parser.styles[0].lower()

    # Check every http:// or https:// literal; only the SVG XML namespace is allowed.
    urls = re.findall(r"https?://[^\s\"'<>)+]+", html)
    disallowed = [u for u in urls if u != SVG_NS]
    assert not disallowed, f"Disallowed external URLs found: {disallowed}"


def test_index_html_preserves_static_export_compatibility(tmp_path: Path) -> None:
    html, _ = _parse_index()
    for token in (
        "UAV Visual Geo-Localization",
        "./demo_data.json",
        "/api/state",
        "Static Snapshot",
        "sample_points",
        "query_images",
        "tile_images",
        "scenarios",
    ):
        assert token in html, f"Missing static compatibility token: {token!r}"

    engine = GCSSceneEngine.from_synthetic(
        map_size=300,
        altitude_m=40.0,
        fov_deg=70.0,
        seed=0,
        extractor=make_offline_stub_extractor(),
    )
    out_dir = export_static_bundle(
        engine,
        tmp_path / "web",
        num_points=2,
        descriptors=("cls", "gem"),
        heading_errors_deg=(0.0, 10.0),
        search_radii_m=(None, 100.0),
        seed=1,
    )
    exported = (out_dir / "index.html").read_text(encoding="utf-8")
    assert exported == html


def test_index_html_declares_required_tabs_and_header_elements() -> None:
    html, parser = _parse_index()
    ids = set(parser.ids)

    required_ids = {
        "badge-mode",
        "badge-backend",
        "badge-map",
        "badge-crs",
        "badge-tiles",
        "badge-model",
        "ctrl-source",
        "ctrl-source-split",
        "ctrl-source-stub",
        "badge-latency",
        "status-latency",
        "btn-load-scene",
        "tab-inspector",
        "tab-sweep",
        "panel-inspector",
        "panel-sweep",
    }
    missing = sorted(required_ids - ids)
    assert not missing, f"Missing header/tab element IDs: {missing}"
    assert "Single-Query Inspector" in html
    assert "Batch Sweep &amp; Colab Runs" in html or "Batch Sweep & Colab Runs" in html
    assert "Local CPU" in html
    assert "Colab Remote" in html


def test_index_html_declares_inspector_controls_and_perturbation_strip() -> None:
    html, parser = _parse_index()
    ids = set(parser.ids)

    required_ids = {
        "map-stage",
        "map-img",
        "map-svg",
        "btn-random",
        "btn-rerun",
        "btn-reset",
        "ctrl-desc",
        "ctrl-top-k",
        "ctrl-stage3",
        "ctrl-stage4",
        "ctrl-thresh",
        "ctrl-rotation-mode",
        "ctrl-rotation-deg",
        "ctrl-heading-err",
        "ctrl-alt-err",
        "ctrl-pitch",
        "ctrl-roll",
        "ctrl-defocus",
        "ctrl-motion-mode",
        "ctrl-motion-px",
        "ctrl-motion-angle",
        "ctrl-speed",
        "ctrl-exposure",
        "ctrl-bright",
        "ctrl-snr",
        "ctrl-noise",
        "ctrl-packet-loss",
        "ctrl-radius",
        "ctrl-frames-since-fix",
        "ctrl-tx-interval",
        "ctrl-max-speed",
        "perturbation-strip",
        "strip-original",
        "strip-manipulated",
        "manipulated-tag",
        "img-query",
        "img-aligned",
        "tiles-grid",
        "kpi-err",
        "kpi-conf",
        "kpi-rad",
        "kpi-alt",
        "kpi-hdg",
        "kpi-utm",
        "kpi-eff-r",
        "kpi-inliers",
        "kpi-packet",
    }
    missing = sorted(required_ids - ids)
    assert not missing, f"Missing inspector element IDs: {missing}"

    required_names = {
        "descriptor",
        "top_k",
        "stage3_matcher",
        "stage4_pose",
        "confidence_threshold",
        "heading_deg",
        "heading_error_deg",
        "altitude_error_m",
        "pitch_deg",
        "roll_deg",
        "defocus_blur_sigma",
        "motion_blur_px",
        "motion_blur_angle_deg",
        "speed_mps",
        "exposure_s",
        "brightness_gain",
        "snr_db",
        "noise_sigma",
        "packet_loss_prob",
        "search_radius_m",
        "frames_since_fix",
        "transmission_interval_s",
        "max_speed_mps",
    }
    missing_names = sorted(required_names - parser.names)
    assert not missing_names, f"Missing form control name attributes: {missing_names}"

    # Verify optional Stage 3/4 selector values
    for val in ("superpoint_lightglue", "loftr", "roma"):
        assert val in html, f"Missing stage selector option: {val!r}"

    # Verify 2-card Original vs Manipulated query comparison labels
    for label in ("Original", "Manipulated"):
        assert label in html, f"Missing query comparison label: {label!r}"


def test_index_html_declares_sweep_comparison_and_export_panels() -> None:
    html, parser = _parse_index()
    ids = set(parser.ids)

    required_ids = {
        "sweep-num-frames",
        "sweep-seed",
        "btn-run-sweep",
        "sweep-status",
        "sweep-progress-bar",
        "sweep-progress-text",
        "sweep-results-tbody",
        "coverage-svg",
        "artifacts-section",
        "artifacts-tbody",
        "compare-run-a",
        "compare-run-b",
        "compare-metric",
        "btn-compare",
        "compare-results",
        "btn-export-config",
        "export-yaml",
        "export-colab-cmd",
        "export-local-cmd",
        "btn-copy-yaml",
        "btn-copy-colab",
        "btn-copy-local",
    }
    missing = sorted(required_ids - ids)
    assert not missing, f"Missing sweep/compare/export element IDs: {missing}"

    for token in (
        "R@1",
        "R@5",
        "R@10",
        "5 m",
        "10 m",
        "25 m",
        "50 m",
        "Wilson",
        "McNemar",
        "Wilcoxon",
        "Holm",
        "TOST",
        "scripts/colab_run.py",
    ):
        assert token in html, f"Missing Batch Sweep / Stats / Export label: {token!r}"


def test_index_html_binds_all_shared_api_endpoints() -> None:
    html, _ = _parse_index()
    endpoints = (
        "/api/state",
        "/api/backend",
        "/api/sources",
        "/api/scene/load",
        "/api/localize",
        "/api/sweep",
        "/api/jobs/",
        "/api/compare",
        "/api/export-config",
    )
    for ep in endpoints:
        assert ep in html, f"Missing API endpoint binding: {ep!r}"


def test_index_html_served_by_dispatch_request() -> None:
    engine = GCSSceneEngine.from_synthetic(
        map_size=300,
        altitude_m=40.0,
        fov_deg=70.0,
        seed=0,
        extractor=make_offline_stub_extractor(),
    )
    status, ctype, body = dispatch_request(engine, "GET", "/")
    assert status == 200
    assert "text/html" in ctype
    assert body == load_index_html()


def test_index_html_declares_toggleable_manipulation_cards() -> None:
    html, parser = _parse_index()
    ids = set(parser.ids)
    keys = ("rotation", "heading", "tilt", "alt", "defocus", "motion", "bright", "noise", "comms")
    required = {"manipulations-section"}
    for key in keys:
        required.add(f"card-{key}")
        required.add(f"toggle-{key}")
        required.add(f"config-{key}")
    missing = sorted(required - ids)
    assert not missing, f"Missing manipulation toggle card IDs: {missing}"
    # The switches show what is on, so there are no extra status labels.
    assert "manip-summary" not in html
    assert "manip-count" not in html


@pytest.mark.parametrize(
    ("colab", "can_disconnect", "start_hidden", "manual_hidden"),
    [
        ("idle", False, False, False),
        ("starting", False, False, True),
        ("running", True, False, True),  # connected by the Start Colab button
        ("idle", True, True, False),  # connected by address
        ("failed", False, False, False),
    ],
)
def test_only_the_used_way_to_connect_is_shown(
    tmp_path: Path, colab: str, can_disconnect: bool, start_hidden: bool, manual_hidden: bool
) -> None:
    body = (
        'const COLAB_BUSY = ["starting", "approval", "running", "stopping"];'
        f"let colabState = {json.dumps(colab)}, canDisconnect = {json.dumps(can_disconnect)};"
        "showConnectionRows();"
        'console.log(JSON.stringify([$("colab-bar").hidden, $("conn-manual").hidden]));'
    )
    shown = run_page_functions(tmp_path, ("showConnectionRows",), body)
    assert shown == [start_hidden, manual_hidden]


def test_connection_error_is_outside_of_the_rows_that_can_be_hidden() -> None:
    html, _ = _parse_index()
    row = html[html.index('id="conn-manual"') :]
    assert row.index("\n    </div>\n") < row.index('id="conn-error"')


def test_configuration_header_has_no_radius_text() -> None:
    html, _ = _parse_index()
    assert "<span>Configuration</span>" in html
    assert "Pipeline Stages" not in html
    assert "effective-radius-preview" not in html


def test_script_is_valid_javascript(tmp_path: Path) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is not installed")
    script = tmp_path / "index.js"
    script.write_text(_parse_index()[1].scripts[0], encoding="utf-8")
    result = subprocess.run([node, "--check", str(script)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_every_element_used_by_the_script_exists() -> None:
    _, parser = _parse_index()
    used = set(re.findall(r"\$\(\"([\w-]+)\"\)", parser.scripts[0]))
    assert len(used) > 100
    assert sorted(used - set(parser.ids)) == []


def test_head2head_tab_has_all_parts() -> None:
    html, parser = _parse_index()
    required = {
        "tab-head2head",
        "panel-head2head",
        "h2h-method-a",
        "h2h-method-b",
        "h2h-status-a",
        "h2h-status-b",
        "h2h-cite-b",
        "h2h-worker-url",
        "h2h-worker-token",
        "btn-h2h-connect",
        "btn-h2h-disconnect",
        "btn-h2h-export",
        "btn-h2h-load",
        "btn-h2h-random",
        "btn-h2h-rerun",
        "h2h-img-original",
        "h2h-img-manipulated",
        "h2h-svg-a",
        "h2h-svg-b",
        "h2h-combined",
        "h2h-score-tbody",
        "btn-h2h-sweep",
        "h2h-batch-tbody",
        "h2h-tests-tbody",
    }
    assert sorted(required - set(parser.ids)) == []
    for endpoint in ("baselines", "colab", "compare", "sweep", "export-colab"):
        assert f"/api/tab3/{endpoint}" in html
    for text in (
        "LOCAL READY",
        "COLAB CONNECTED",
        "COLAB ONLY",
        "Horizontal Error",
        "Heading Error",
        "Altitude Error",
        "Latency",
        "90% Error Radius",
        "Inliers",
        "Stand-in models",
        "head2head_comparison/1",
    ):
        assert text in html, text
    # The token must not be readable on screen or kept by the browser.
    token_input = re.search(r'<input id="h2h-worker-token"[^>]*>', html)
    assert token_input is not None
    assert 'type="password"' in token_input.group(0)
    assert "localStorage" not in html


def test_head2head_requests_are_accepted_by_the_server() -> None:
    html, _ = _parse_index()
    conditions = re.findall(r'name="h2h_conditions" value="([^"]+)"', html)
    assert "ideal" in conditions
    for name in conditions:
        assert _parse_condition(name, 0).name == name

    table = html[html.index("const H2H_PARAMS") : html.index("const H2H_COLORS")]
    fields = re.findall(r'\["(\w+)", "(h2h-[\w-]+)", "([^"]*)"\]', table)
    assert len(fields) == 14
    engine = GCSSceneEngine.from_synthetic(map_size=300, extractor=make_offline_stub_extractor())
    body = {name: float(clean) if clean else None for name, _, clean in fields}
    options = {"descriptor": "gem", "local_matcher": "", "dense_matcher": "", "calibration": ""}
    request = {**body, "method_a": "ours_cascaded", "method_b": "stub_baseline"}
    payload = json.dumps({**request, "options_a": options, "seed": 1}).encode()
    status, _, raw = dispatch_request(engine, "POST", "/api/tab3/compare", payload)
    result = json.loads(raw)
    assert status == 200, result
    # The start values of the controls leave the frame unchanged.
    assert result["original_image"] == result["manipulated_image"]


@pytest.mark.parametrize("group", ["sweep_conditions", "h2h_conditions"])
def test_every_offered_condition_runs_and_exports(group: str) -> None:
    html, _ = _parse_index()
    offered = re.findall(rf'name="{group}" value="([^"]+)"', html)
    assert "tilt_15" in offered
    for name in offered:
        condition = _parse_condition(name, 0)
        assert condition.name == name
        assert (condition != ConditionConfig(name)) == (name != "ideal"), f"{name} has no effect"
    exported = yaml.safe_load(export_experiment_config({"conditions": offered})["yaml"])
    assert [c["name"] for c in exported["conditions"]] == offered


def _run_page_function(tmp_path: Path, name: str, body: str) -> Any:
    """Run ``body`` in Node.js with one function of the page, and return what it prints as JSON."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is not installed")
    pattern = rf"^    function {name}\(.*?^    }}$"
    found = re.search(pattern, _parse_index()[0], re.DOTALL | re.MULTILINE)
    assert found is not None, name
    script = tmp_path / "part.js"
    script.write_text(f"{found.group(0)}\n{body}", encoding="utf-8")
    result = subprocess.run([node, str(script)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


@pytest.mark.parametrize(
    ("name", "model", "expected"),
    [
        ("synthetic_1200px_seed0", "dinov2_vits14", {"stub": False, "px": 1200, "hidden": True}),
        ("synthetic_1200px_seed0", "stub-offline", {"stub": True, "px": 1200, "hidden": False}),
        ("satellite08", "dinov2_vits14", {"stub": False, "px": 900, "hidden": True}),
    ],
)
def test_scene_controls_show_the_loaded_scene(
    tmp_path: Path, name: str, model: str, expected: dict[str, object]
) -> None:
    scene = json.dumps({"name": name, "width": 1200, "model_name": model})
    body = f"""
    const el = {{
      "ctrl-source-stub": {{ checked: null }},
      "ctrl-map-size": {{ value: 900 }},
      "stub-warning": {{ hidden: null }},
    }};
    const $ = (id) => el[id];
    $("stub-warning").classList = {{
      toggle(_name, on) {{ $("stub-warning").hidden = on; }},
    }};
    syncSceneControls({scene});
    console.log(JSON.stringify({{
      stub: el["ctrl-source-stub"].checked,
      px: Number(el["ctrl-map-size"].value),
      hidden: el["stub-warning"].hidden,
    }}));
    """
    assert _run_page_function(tmp_path, "syncSceneControls", body) == expected


def test_stub_name_matches_the_engine_and_is_off_by_default() -> None:
    engine = GCSSceneEngine.from_synthetic(
        map_size=300, altitude_m=40.0, fov_deg=70.0, extractor=make_offline_stub_extractor()
    )
    html = _parse_index()[0]
    assert f'map.model_name === "{engine.model_name}"' in html
    assert '<input id="ctrl-source-stub" type="checkbox" />' in html


def test_vlad_is_only_requested_where_it_may_be_fitted(tmp_path: Path) -> None:
    cases = "[[false, 'dev'], [false, 'val'], [true, 'dev']]"
    calls = f"{cases}.map(([stub, split]) => sceneDescriptors(stub, split))"
    chosen = _run_page_function(
        tmp_path, "sceneDescriptors", f"console.log(JSON.stringify({calls}));"
    )
    assert chosen == [["cls", "gem", "vlad"], ["cls", "gem"], ["cls", "gem"]]


def test_region_dropdown_follows_split_and_query_frames(tmp_path: Path) -> None:
    body = """
      const src = { regions: [
        { id: "01", split: "dev", problem: null, photo_problem: "no heading" },
        { id: "02", split: "dev", problem: null, photo_problem: null },
        { id: "03", split: "dev", problem: "map missing", photo_problem: null },
        { id: "08", split: "val", problem: null, photo_problem: null },
      ] };
      console.log(JSON.stringify([
        regionOptions(src, "dev", "real"),
        regionOptions(src, "dev", "map_crops"),
        regionOptions(src, "val", "real"),
        regionOptions({}, "dev", "real"),
      ]));
    """
    real, crops, val, older_server = run_page_functions(tmp_path, ("regionOptions",), body)
    auto = {"value": "", "label": "auto", "disabled": False}
    assert real == [
        auto,
        {"value": "01", "label": "01 (no heading)", "disabled": True},
        {"value": "02", "label": "02", "disabled": False},
        {"value": "03", "label": "03 (map missing)", "disabled": True},
    ]
    assert [o["disabled"] for o in crops] == [False, False, False, True]
    assert [o["value"] for o in val] == ["", "08"]
    assert older_server == [auto]
    assert '<select id="ctrl-region-id"' in page_html()


def test_mode_badge_is_only_shown_for_special_modes(tmp_path: Path) -> None:
    html = page_html()
    assert "Live PyTorch" not in html
    assert '<span class="badge hidden" id="badge-mode">' in html
    assert 'showMode("Colab session lost")' in html
    assert 'showMode("Static Snapshot (Vercel)")' in html
    body = """
      showMode("Colab session lost");
      const shown = [elements["badge-mode"].hidden, elements["mode-text"].textContent];
      console.log(JSON.stringify(shown));
    """
    assert run_page_functions(tmp_path, ("showMode",), body) == [False, "Colab session lost"]


def test_sweep_curve_names_its_limit_and_the_best_possible_share(tmp_path: Path) -> None:
    body = """
      const result = { hit_radius_m: 304.1, coverage_accuracy_curve: ["old"], accuracy_curves: [
        { limit_m: 25, is_tile_limit: false, best_possible: 0.021, curve: ["a"] },
        { limit_m: 304.1, is_tile_limit: true, best_possible: 1, curve: ["b"] },
      ] };
      console.log(JSON.stringify([
        sweepCurves(result).map((c) => [c.label, c.curve]),
        sweepCurves({ coverage_accuracy_curve: ["old"] }).map((c) => [c.label, c.curve]),
        sweepCurves(result).map(curveCaption),
        curveCaption(sweepCurves({ coverage_accuracy_curve: ["old"] })[0]),
        curveCaption(sweepCurves({})[0]),
      ]));
    """
    shown, older, captions, older_caption, empty = run_page_functions(
        tmp_path, ("sweepCurves", "curveCaption"), body
    )
    assert shown == [["25 m", ["a"]], ["304 m (right tile)", ["b"]]]
    assert older == [["25 m", ["old"]]]
    assert "within 25 m" in captions[0]
    assert "centre of the best tile" in captions[0]
    assert "at most 2.1%" in captions[0]
    assert "R@1" in captions[1]
    assert "within 25 m" in older_caption
    assert "at most" not in older_caption
    assert empty == ""


def test_sweep_tab_has_no_technical_texts() -> None:
    html = page_html()
    for text in ("Triggers POST", "Inline SVG", "sweep-job-id", "coverage-caption"):
        assert text not in html
    assert "Run the sweep for first results." in html


def test_sweep_cards_have_plain_titles() -> None:
    html = page_html()
    assert "McNemar &middot; Wilcoxon" not in html
    assert "<span>POST /api/export-config</span>" not in html
    title = html.index("<span>Paired Run Comparison</span>")
    intro = html.index("Compares with McNemar, Wilcoxon, Holm and TOST tests.")
    assert title < intro < html.index('id="compare-run-a"')


def test_comparison_methods_say_where_they_run(tmp_path: Path) -> None:
    def label(status: str, has_adapter: bool, on_colab: bool) -> list[Any]:
        method = json.dumps({"status": status, "has_adapter": has_adapter, "hint": "Server hint"})
        body = f"""
          const m = h2hDescribeMethod({method}, {json.dumps(on_colab)});
          console.log(JSON.stringify([m.label, m.hint, m.ready]));
        """
        return list(run_page_functions(tmp_path, ("h2hDescribeMethod",), body))

    assert label("local_ready", True, False) == ["LOCAL READY", "Server hint", True]
    assert label("local_ready", True, True) == [
        "COLAB READY",
        "Runs on the connected Colab backend",
        True,
    ]
    for on_colab in (False, True):
        # Without an adapter, a method cannot run anywhere, so Colab is not the answer.
        assert label("colab_only", False, on_colab) == ["NOT IMPLEMENTED", "Server hint", False]
        assert label("missing_deps", False, on_colab)[0] == "NOT IMPLEMENTED"
        assert label("colab_only", True, on_colab) == ["COLAB ONLY", "Server hint", False]
        assert label("missing_deps", True, on_colab) == ["NOT INSTALLED", "Server hint", False]
        # A worker can have an adapter that this machine lacks.
        assert label("colab_connected", False, on_colab)[::2] == ["COLAB CONNECTED", True]


def test_worker_connection_is_hidden_on_a_colab_backend(tmp_path: Path) -> None:
    def card(colab: dict[str, Any], on_colab: bool) -> list[Any]:
        body = f"""
          h2hShowWorker({json.dumps(colab)}, {json.dumps(on_colab)});
          const hidden = ["h2h-worker-fields", "h2h-worker-buttons", "h2h-worker-status"]
            .map((id) => $(id).hidden);
          const texts = ["title", "status", "hint"].map((t) => $(`h2h-worker-${{t}}`).textContent);
          console.log(JSON.stringify([hidden, ...texts]));
        """
        return list(run_page_functions(tmp_path, ("h2hShowWorker",), body))

    # The export and load buttons stay outside the hidden parts.
    hidden, title, _, hint = card({"connected": False}, True)
    assert (hidden, title) == ([True] * 3, "Saved Comparisons")
    assert "worker" not in hint
    hidden, title, status, hint = card({"connected": False}, False)
    assert (hidden, title, status) == ([False] * 3, "Colab Worker", "Not connected")
    assert "scripts/colab_serve.py --serve worker" in hint
    # A connected worker can always be disconnected.
    worker = {"connected": True, "url": "https://w", "environment": {"gpu": "T4"}}
    for on_colab in (False, True):
        hidden, title, status, _ = card(worker, on_colab)
        assert (hidden, title) == ([False] * 3, "Colab Worker")
        assert status == "Connected: https://w (T4)"


def test_sweep_offers_only_descriptors_of_the_scene(tmp_path: Path) -> None:
    body = """
      const boxes = ["gem", "cls", "vlad"].map((value) => {
        const label = { title: "", classList: { toggle(_name, on) { label.off = on; } } };
        return { value, checked: true, disabled: false, label, closest: () => label };
      });
      const document = { querySelectorAll: () => boxes };
      const show = (descriptors) => {
        showSweepDescriptors(descriptors);
        return boxes.map((b) => [b.checked, b.disabled, b.label.off, b.label.title]);
      };
      const scenes = [["cls", "gem"], ["gem", "cls", "vlad"], ["vlad"]];
      console.log(JSON.stringify(scenes.map(show)));
    """
    names = ("missingDescriptorReason", "showSweepDescriptors")
    val, dev, only_vlad = run_page_functions(tmp_path, names, body)
    assert val[0] == val[1] == [True, False, False, ""]
    assert val[2][:3] == [False, True, True]
    assert "only allowed on the dev split" in val[2][3]
    assert "Stub extractor" in val[2][3]
    # Available again, but only ticked by the user.
    assert dev[2] == [False, False, False, ""]
    assert only_vlad[0] == [False, True, True, "The loaded scene has no GEM features."]
    assert "showSweepDescriptors(map.descriptors);" in page_html()


def test_page_has_simple_titles_and_explains_the_sweep() -> None:
    html = page_html()
    name = "UAV Visual Geo-Localization - Project Demo"
    assert f"<title>{name}</title>" in html
    assert f"<span>{name}</span>" in html
    assert "<span>Batch Sweep Results</span>" in html
    for text in ("GCS Workbench", "Threshold Success", "Both methods get exactly the same frame"):
        assert text not in html
    # The note comes before the first card of the tab.
    panel = html[html.index('id="panel-sweep"') :]
    note = panel[: panel.index('<div class="panel">')]
    assert "only runs the tile search (Stage 2)" in note
    assert "Paired Batch Comparison" in note


def test_sweep_results_name_their_scene(tmp_path: Path) -> None:
    body = """
      const result = { scene: "zurich", num_frames: 20, seed: 4 };
      const state = { lastSweepResult: null, map: { name: "zurich" } };
      const texts = [];
      const show = () => {
        showSweepScene();
        texts.push($("sweep-summary-meta").textContent.replaceAll("·", "-"));
      };
      show();
      state.lastSweepResult = result;
      show();
      state.map = { name: "bern" };
      show();
      console.log(JSON.stringify(texts));
    """
    before, same, other = run_page_functions(tmp_path, ("showSweepScene",), body)
    assert before == ""
    assert same == "Scene: zurich - 20 frames - seed 4"
    assert other == same + " - NOT the scene that is loaded now"


def test_export_sends_the_selected_scene_settings() -> None:
    html = page_html()
    export = html[html.index("async function exportConfig()") :]
    payload = export[: export.index("fetch(")]
    # The seed of a synthetic map comes after the sweep's seed, because it decides the map.
    assert payload.index("seed: Number") < payload.index("...collectSceneParams()")
    assert "data.notes" in export
    assert "current Inspector and Sweep settings" not in html


def test_frame_cards_without_an_image_show_a_note() -> None:
    html = page_html()
    for image in ("img-query", "img-aligned", "h2h-img-original", "h2h-img-manipulated"):
        card = re.search(rf'<img id="{image}"[^>]*/>\s*<p class="strip-empty">([^<]+)</p>', html)
        assert card is not None, image
        assert "Random UAV Frame" in card.group(1)
    # Only one of the two is visible, depending on whether the image has a source.
    assert ".strip-card img:not([src]) { display: none; }" in html
    assert ".strip-card img[src] + .strip-empty { display: none; }" in html


def test_results_can_be_downloaded(tmp_path: Path) -> None:
    body = """
      const saved = [];
      class Blob { constructor(parts) { this.text = parts.join(""); } }
      const URL = { createObjectURL: (blob) => blob.text, revokeObjectURL: () => {} };
      const link = { click() { saved.push([this.download, JSON.parse(this.href)]); } };
      const document = { createElement: () => link };
      const setTimeout = (run) => run();
      downloadJson({ seed: 4 }, "sweep_a b/c_seed4");
      console.log(JSON.stringify(saved));
    """
    assert run_page_functions(tmp_path, ("downloadJson",), body) == [
        ["sweep_a_b_c_seed4.json", {"seed": 4}]
    ]


def test_result_cards_offer_a_download_and_say_that_nothing_is_saved() -> None:
    html = page_html()
    for button in ("btn-sweep-download", "btn-h2h-download"):
        # Nothing to download until there is a result.
        assert re.search(rf'<button id="{button}"[^>]* disabled>', html)
        assert f'$("{button}").disabled = false;' in html
        assert f'$("{button}").addEventListener("click"' in html
    assert html.count("Results are not saved") == 2


def test_page_waits_for_a_comparison_job(tmp_path: Path) -> None:
    page = page_html()
    start = page.index("    async function h2hJobResult(")
    source = page[start : page.index("\n    }\n", start) + 7]
    body = """
      const setTimeout = (run) => run();
      const answers = [
        { status: "running", step: "Running SIFT (1 of 2)" },
        { status: "completed", result: 7 },
      ];
      const paths = [];
      const h2hRequest = async (path) => { paths.push(path); return answers.shift(); };
      (async () => {
        const steps = [];
        const show = (job) => steps.push(job.step || "");
        const done = await h2hJobResult({ job_id: "a b", status: "queued" }, show);
        const failed = await h2hJobResult({ status: "failed", error: "No memory" }, show)
          .catch((err) => err.message);
        // An older backend answers with the result itself.
        const old = await h2hJobResult({ query_meta: {} }, show);
        console.log(JSON.stringify([done, steps, paths[0], failed, old]));
      })();
    """
    done, steps, path, failed, old = run_page_functions(tmp_path, (), source + body)
    assert done == 7
    assert steps == ["", "Running SIFT (1 of 2)"]
    assert path == "/api/jobs/a%20b"
    assert failed == "No memory"
    assert old == {"query_meta": {}}
    assert 'h2hRequest("/api/tab3/compare", { ...body, async: true })' in page
