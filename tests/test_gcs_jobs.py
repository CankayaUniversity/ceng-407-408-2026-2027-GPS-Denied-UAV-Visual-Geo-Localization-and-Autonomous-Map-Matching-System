"""Offline unit tests for async sweep jobs, run comparison, and YAML export."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any

import pytest
import yaml

from uav_geoloc import gcs_ui
from uav_geoloc.config import load_experiment_config
from uav_geoloc.evaluation import (
    holm_bonferroni,
    mcnemar_test,
    tost_paired_proportions,
    wilcoxon_signed_rank_test,
    wilson_confidence_interval,
)
from uav_geoloc.gcs_ui import (
    GCSSceneEngine,
    SweepJobManager,
    compare_runs,
    dispatch_request,
    export_experiment_config,
    make_offline_stub_extractor,
)

INDEX_HTML = Path(gcs_ui.__file__).parent / "static" / "index.html"


def _make_engine(artifacts_dir: Path | None = None) -> GCSSceneEngine:
    return GCSSceneEngine.from_synthetic(
        map_size=300,
        altitude_m=40.0,
        fov_deg=70.0,
        seed=0,
        extractor=make_offline_stub_extractor(),
        artifacts_dir=artifacts_dir,
    )


def _write_results(
    base_dir: Path,
    run_name: str,
    metrics: list[dict[str, Any]],
    **extra: Any,
) -> Path:
    run_dir = base_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "experiment": run_name,
        "dataset": "synthetic",
        "split": "dev",
        "commit_hash": "a421ea50",
        "metrics": metrics,
        **extra,
    }
    path = run_dir / "results.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_job_manager_lifecycle_queued_running_completed() -> None:
    manager = SweepJobManager()
    started = threading.Event()
    release = threading.Event()

    def _runner(on_progress: Any) -> dict[str, Any]:
        started.set()
        on_progress(0.4)
        release.wait(timeout=5.0)
        return {"ok": True, "r_at_1": 0.75}

    queued = manager.submit_custom(_runner)
    assert queued["status"] == "queued"
    job_id = queued["job_id"]

    assert started.wait(timeout=5.0)
    mid = manager.get_job(job_id)
    assert mid is not None
    assert mid["status"] == "running"
    assert mid["progress"] == pytest.approx(0.4)
    assert mid["result"] is None
    assert mid["error"] is None

    release.set()
    done = manager.wait(job_id, timeout=5.0)
    assert done is not None
    assert done["status"] == "completed"
    assert done["progress"] == pytest.approx(1.0)
    assert done["result"] == {"ok": True, "r_at_1": 0.75}
    assert done["error"] is None


def test_job_manager_failure_and_unknown_job() -> None:
    manager = SweepJobManager()
    assert manager.get_job("nonexistent") is None

    def _failing(_on_progress: Any) -> dict[str, Any]:
        raise RuntimeError("boom in sweep worker")

    queued = manager.submit_custom(_failing)
    done = manager.wait(queued["job_id"], timeout=5.0)
    assert done is not None
    assert done["status"] == "failed"
    assert done["result"] is None
    assert done["error"] == "boom in sweep worker"


def test_sweep_result_includes_recall_wilson_and_coverage_curve() -> None:
    engine = _make_engine()
    manager = SweepJobManager()

    queued = manager.submit_sweep(
        engine,
        num_frames=6,
        conditions=[
            {"name": "ideal", "heading_error_deg": 0.0},
            {"name": "blur_tilt", "pitch_deg": 5.0, "defocus_blur_sigma": 1.0},
        ],
        descriptors=["cls", "gem"],
        seed=42,
    )
    job = manager.wait(queued["job_id"], timeout=15.0)
    assert job is not None
    assert job["status"] == "completed"
    assert job["progress"] == pytest.approx(1.0)

    result = job["result"]
    assert result["num_frames"] == 6
    assert result["seed"] == 42
    assert set(result["recall"]) == {"R@1", "R@5", "R@10"}
    assert 0.0 <= result["r_at_1"] <= result["r_at_5"] <= result["r_at_10"] <= 1.0
    assert set(result["success_rates"]) == {"5", "10", "25", "50"}
    assert set(result["wilson_95"]) == {"5", "10", "25", "50"}

    # Verify Wilson 95% CI matches uav_geoloc.evaluation analytically.
    w25 = result["wilson_95"]["25"]
    expected_w25 = wilson_confidence_interval(w25["successes"], w25["trials"], confidence=0.95)
    assert w25["estimate"] == pytest.approx(expected_w25.estimate)
    assert w25["lower"] == pytest.approx(expected_w25.lower)
    assert w25["upper"] == pytest.approx(expected_w25.upper)

    curve = result["coverage_accuracy_curve"]
    assert len(curve) >= 1
    assert all(0.0 <= pt["coverage"] <= 1.0 for pt in curve)
    assert len(result["metrics"]) == 4  # 2 conditions * 2 descriptors
    row0 = result["metrics"][0]
    assert set(row0["recall"]) == {"R@1", "R@5", "R@10"}
    assert len(row0["per_frame_errors_m"]) == 6
    assert len(row0["per_frame_success_25m"]) == 6


def _page_function(name: str) -> str:
    """Return the source of one top-level function of the page's script."""
    html = INDEX_HTML.read_text(encoding="utf-8")
    match = re.search(rf"^    function {name}\(.*?^    \}}$", html, re.DOTALL | re.MULTILINE)
    assert match is not None, f"index.html has no function {name}"
    return match[0]


def test_page_shows_the_rates_and_curve_of_a_sweep(tmp_path: Path) -> None:
    """Run the page's own functions on a real sweep result, so their field names can't drift."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is not installed")
    manager = SweepJobManager()
    queued = manager.submit_sweep(
        _make_engine(), num_frames=6, conditions=["ideal"], descriptors=["cls"], seed=42
    )
    job = manager.wait(queued["job_id"], timeout=15.0)
    assert job is not None
    result = job["result"]
    # A rate that is neither 0 nor 1, and a last point that accepts no frame.
    interval = wilson_confidence_interval(3, 6, confidence=0.95)
    result["metrics"][0]["success_rates"]["25"] = interval.estimate
    result["metrics"][0]["wilson_95"]["25"].update(lower=interval.lower, upper=interval.upper)
    point = result["coverage_accuracy_curve"][0]
    result["coverage_accuracy_curve"] = [
        {**point, "coverage": 1.0, "selective_accuracy": 0.5},
        {**point, "coverage": 0.5, "selective_accuracy": 0.75},
        {**point, "coverage": 0.0, "selective_accuracy": None},
    ]

    result["accuracy_curves"] = [
        {"limit_m": 25.0, "is_tile_limit": False, "curve": result["coverage_accuracy_curve"]}
    ]

    names = (
        "escHtml",
        "fmtPct",
        "rateWithCi",
        "curvePoints",
        "sweepCurves",
        "curveCaption",
        "renderSweepCurve",
        "showSweepScene",
        "renderSweepResults",
    )
    script = tmp_path / "sweep.js"
    script.write_text(
        "const state = {}; const elements = {}; const rows = []; let curve = null;\n"
        "const $ = (id) => (elements[id] ??= { appendChild: (row) => rows.push(row.innerHTML) });\n"
        "const document = { createElement: () => ({}) };\n"
        "function updateCurveLimits() {}\n"
        "function renderCoverageCurve(points) { curve = curvePoints(points); }\n"
        + "\n".join(_page_function(name) for name in names)
        + f"\nrenderSweepResults({json.dumps(result)});\n"
        "console.log(JSON.stringify({ rows, curve }));\n",
        encoding="utf-8",
    )
    run = subprocess.run([node, str(script)], capture_output=True, text=True, encoding="utf-8")
    assert run.returncode == 0, run.stderr
    shown = json.loads(run.stdout)

    assert shown["curve"] == [{"cov": 0.5, "acc": 0.75}, {"cov": 1, "acc": 0.5}]
    cells = re.findall(r"<td>(.*?)</td>", shown["rows"][0], re.DOTALL)
    header = re.search(r'id="sweep-results-table".*?</thead>', INDEX_HTML.read_text("utf-8"), re.S)
    assert header is not None
    assert len(cells) == header[0].count("<th>") == 10
    # Wilson 95% interval of 3 out of 6 is 0.188 to 0.812.
    assert cells[7] == '50.0%<br /><span class="hint">[18.8%, 81.2%]</span>'
    assert all("%<br />" in cell for cell in cells[5:9])


def test_submit_sweep_validation_errors() -> None:
    engine = _make_engine()
    manager = SweepJobManager()
    with pytest.raises(ValueError, match="num_frames"):
        manager.submit_sweep(engine, num_frames=0)
    with pytest.raises(ValueError, match="conditions"):
        manager.submit_sweep(engine, num_frames=2, conditions=[])
    with pytest.raises(ValueError, match="Unknown condition preset"):
        manager.submit_sweep(engine, num_frames=2, conditions=["does_not_exist"])
    with pytest.raises(ValueError, match="Unknown descriptor"):
        manager.submit_sweep(engine, num_frames=2, descriptors=["vlad"])


def test_compare_runs_inline_exact_values() -> None:
    success_a = [1, 1, 1, 1, 1, 1, 1, 1, 0, 0]
    success_b = [1, 1, 1, 1, 0, 0, 0, 0, 1, 0]
    errors_a = [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 30.0, 40.0]
    errors_b = [2.5, 3.5, 4.5, 5.5, 28.0, 32.0, 35.0, 38.0, 15.0, 42.0]

    res = compare_runs(
        success_a=success_a,
        success_b=success_b,
        errors_a=errors_a,
        errors_b=errors_b,
        alpha=0.05,
        tost_margin=0.05,
    )
    exp_mc = mcnemar_test(success_a, success_b, alpha=0.05)
    exp_wx = wilcoxon_signed_rank_test(errors_a, errors_b, alpha=0.05)
    exp_tost = tost_paired_proportions(success_a, success_b, margin=0.05, alpha=0.05)
    exp_holm = holm_bonferroni(
        [exp_mc.p_value_exact, exp_tost.p_value, exp_wx.p_value],
        alpha=0.05,
        labels=["mcnemar_exact", "tost", "wilcoxon"],
    )

    assert res["mode"] == "inline"
    assert res["n_pairs"] == 10
    assert res["mcnemar"]["p_value_exact"] == pytest.approx(exp_mc.p_value_exact)
    assert res["mcnemar"]["n10"] == 4
    assert res["mcnemar"]["n01"] == 1
    assert res["wilcoxon"]["p_value"] == pytest.approx(exp_wx.p_value)
    assert res["tost"]["p_value"] == pytest.approx(exp_tost.p_value)
    assert res["holm"]["adjusted_p_values"] == pytest.approx(list(exp_holm.adjusted_p_values))


def test_compare_runs_errors_only_derives_binary_success() -> None:
    res = compare_runs(
        errors_a=[5.0, 10.0, 20.0, 30.0],
        errors_b=[12.0, 15.0, 28.0, 35.0],
        metric="success_10m",
    )
    assert res["mcnemar"]["n10"] == 2
    assert res["mcnemar"]["n01"] == 0
    assert res["wilcoxon"] is not None
    assert res["tost"] is not None
    assert res["holm"] is not None


def test_compare_runs_from_saved_artifacts_and_traversal_guard(tmp_path: Path) -> None:
    artifacts_dir = tmp_path / "artifacts"
    # Aggregate-only results.json (as produced by scripts/run_experiment.py)
    _write_results(
        artifacts_dir,
        "run_a",
        [
            {"condition": "ideal", "descriptor": "cls", "r_at_1": 0.90},
            {"condition": "ideal", "descriptor": "gem", "r_at_1": 0.95},
            {"condition": "h10", "descriptor": "cls", "r_at_1": 0.80},
            {"condition": "h10", "descriptor": "gem", "r_at_1": 0.88},
        ],
    )
    _write_results(
        artifacts_dir,
        "run_b",
        [
            {"condition": "ideal", "descriptor": "cls", "r_at_1": 0.70},
            {"condition": "ideal", "descriptor": "gem", "r_at_1": 0.75},
            {"condition": "h10", "descriptor": "cls", "r_at_1": 0.60},
            {"condition": "h10", "descriptor": "gem", "r_at_1": 0.68},
        ],
    )
    agg = compare_runs(run_a="run_a", run_b="run_b", metric="r_at_1", artifacts_dir=artifacts_dir)
    assert agg["mode"] == "artifacts"
    assert agg["n_pairs"] == 4
    assert agg["wilcoxon"] is not None
    assert agg["mcnemar"] is None
    assert agg["holm"]["labels"] == ["wilcoxon"]
    assert agg["summary"]["mean_diff"] == pytest.approx(0.2)

    # Frame-level results.json unlocks all 4 statistical tests.
    _write_results(
        artifacts_dir,
        "frame_a",
        [{"condition": "ideal", "descriptor": "gem", "r_at_1": 1.0}],
        per_frame_errors_m=[2.0, 4.0, 6.0, 8.0, 12.0],
    )
    _write_results(
        artifacts_dir,
        "frame_b",
        [{"condition": "ideal", "descriptor": "gem", "r_at_1": 0.4}],
        per_frame_errors_m=[28.0, 30.0, 32.0, 9.0, 35.0],
    )
    framed = compare_runs(
        run_a="frame_a", run_b="frame_b", metric="success_25m", artifacts_dir=artifacts_dir
    )
    assert framed["mcnemar"] is not None
    assert framed["wilcoxon"] is not None
    assert framed["tost"] is not None
    assert framed["holm"] is not None

    with pytest.raises(ValueError, match="traversal"):
        compare_runs(run_a="../escape", run_b="run_b", artifacts_dir=artifacts_dir)
    with pytest.raises(FileNotFoundError):
        compare_runs(run_a="missing_run", run_b="run_b", artifacts_dir=artifacts_dir)


def test_export_experiment_config_roundtrips_yaml(tmp_path: Path) -> None:
    exported = export_experiment_config(
        {
            "name": "UI Sweep Demo",
            "seed": 7,
            "source": "synthetic",
            "split": "val",
            "map_size": 1200,
            "altitude_m": 65.0,
            "fov_deg": 72.0,
            "num_frames": 20,
            "descriptors": ["cls", "gem"],
            "heading_error_deg": 10.0,
            "pitch_deg": 4.0,
            "roll_deg": -3.0,
            "defocus_blur_sigma": 1.2,
            "speed_mps": 12.0,
            "exposure_s": 0.01,
            "search_radius_m": 150.0,
            "run_name": "colab_val_check",
        }
    )
    assert "scripts/colab_run.py" in exported["colab_command"]
    assert "scripts/run_experiment.py" in exported["local_command"]
    assert "--run-name colab_val_check" in exported["colab_command"]

    cfg_path = tmp_path / "exported.yaml"
    cfg_path.write_text(exported["yaml"], encoding="utf-8")
    loaded = load_experiment_config(cfg_path)
    assert loaded.name == "UI Sweep Demo"
    assert loaded.seed == 7
    assert loaded.dataset.split == "val"
    assert loaded.dataset.map_size == 1200
    assert loaded.dataset.altitude_m == pytest.approx(65.0)
    assert loaded.retrieval.descriptors == ("cls", "gem")
    assert loaded.conditions[0].pitch_deg == pytest.approx(4.0)
    assert loaded.conditions[0].roll_deg == pytest.approx(-3.0)
    assert loaded.conditions[0].defocus_blur_sigma == pytest.approx(1.2)
    assert loaded.conditions[0].speed_mps == pytest.approx(12.0)
    assert loaded.conditions[0].exposure_s == pytest.approx(0.01)

    with pytest.raises(ValueError, match="split"):
        export_experiment_config({"split": "invalid"})
    with pytest.raises(ValueError, match="not both"):
        export_experiment_config({"motion_blur_px": 3.0, "speed_mps": 10.0, "exposure_s": 0.01})


def test_http_routing_sweep_jobs_compare_and_export(tmp_path: Path) -> None:
    artifacts_dir = tmp_path / "artifacts"
    _write_results(
        artifacts_dir,
        "a",
        [
            {"condition": "ideal", "descriptor": "cls", "r_at_1": 0.8},
            {"condition": "ideal", "descriptor": "gem", "r_at_1": 0.9},
        ],
    )
    _write_results(
        artifacts_dir,
        "b",
        [
            {"condition": "ideal", "descriptor": "cls", "r_at_1": 0.6},
            {"condition": "ideal", "descriptor": "gem", "r_at_1": 0.7},
        ],
    )
    engine = _make_engine(artifacts_dir=artifacts_dir)
    manager = SweepJobManager()

    # Unknown job -> 404
    status, _, body = dispatch_request(engine, "GET", "/api/jobs/unknown123", job_manager=manager)
    assert status == 404
    assert "not found" in json.loads(body.decode("utf-8"))["error"].lower()

    # Submit sweep -> 202
    sweep_req = json.dumps(
        {
            "num_frames": 4,
            "conditions": [{"name": "ideal", "heading_error_deg": 0.0}],
            "descriptors": ["gem"],
            "seed": 3,
        }
    ).encode("utf-8")
    status, _, body = dispatch_request(
        engine, "POST", "/api/sweep", body=sweep_req, job_manager=manager
    )
    assert status == 202
    created = json.loads(body.decode("utf-8"))
    assert created["status"] == "queued"
    job_id = created["job_id"]

    # Wait and poll via HTTP GET /api/jobs/<id>
    manager.wait(job_id, timeout=15.0)
    status, _, body = dispatch_request(engine, "GET", f"/api/jobs/{job_id}", job_manager=manager)
    assert status == 200
    polled = json.loads(body.decode("utf-8"))
    assert polled["status"] == "completed"
    assert polled["progress"] == pytest.approx(1.0)
    assert "wilson_95" in polled["result"]
    assert "coverage_accuracy_curve" in polled["result"]

    # Invalid sweep -> 400
    bad_sweep = json.dumps({"num_frames": 0}).encode("utf-8")
    assert (
        dispatch_request(engine, "POST", "/api/sweep", body=bad_sweep, job_manager=manager)[0]
        == 400
    )

    # Compare saved artifacts -> 200
    cmp_req = json.dumps({"run_a": "a", "run_b": "b", "metric": "r_at_1"}).encode("utf-8")
    status, _, body = dispatch_request(
        engine, "POST", "/api/compare", body=cmp_req, job_manager=manager
    )
    assert status == 200
    cmp_data = json.loads(body.decode("utf-8"))
    assert cmp_data["wilcoxon"] is not None
    assert cmp_data["summary"]["mean_diff"] == pytest.approx(0.2)

    # Missing artifact -> 404
    missing_cmp = json.dumps({"run_a": "nope", "run_b": "b", "metric": "r_at_1"}).encode("utf-8")
    assert (
        dispatch_request(engine, "POST", "/api/compare", body=missing_cmp, job_manager=manager)[0]
        == 404
    )

    # Export config -> 200
    exp_req = json.dumps(
        {
            "name": "http_export",
            "seed": 5,
            "descriptors": ["cls", "gem"],
            "heading_error_deg": 15.0,
        }
    ).encode("utf-8")
    status, _, body = dispatch_request(
        engine, "POST", "/api/export-config", body=exp_req, job_manager=manager
    )
    assert status == 200
    exp_data = json.loads(body.decode("utf-8"))
    assert "scripts/colab_run.py" in exp_data["colab_command"]
    assert "scripts/run_experiment.py" in exp_data["local_command"]
    assert "http_export" in exp_data["yaml"]

    # Bad JSON -> 400
    assert (
        dispatch_request(engine, "POST", "/api/export-config", body=b"{bad", job_manager=manager)[0]
        == 400
    )


def test_sweep_with_perturbations_and_abstention() -> None:
    engine = _make_engine()
    manager = SweepJobManager()
    queued = manager.submit_sweep(
        engine,
        num_frames=3,
        conditions=[
            {
                "name": "motion_noise_radius",
                "heading_error_deg": 10.0,
                "search_radius_m": 120.0,
                "noise_sigma": 5.0,
                "speed_mps": 10.0,
                "exposure_s": 0.01,
            },
            "low_light",
        ],
        descriptors=["gem"],
        confidence_threshold=0.9999,
        seed=9,
    )
    job = manager.wait(queued["job_id"], timeout=15.0)
    assert job is not None
    assert job["status"] == "completed"
    assert job["result"]["coverage_rate"] == pytest.approx(0.0)
    assert job["result"]["median_position_error_m"] is None


def test_compare_runs_row_level_frame_errors_and_misaligned_none(tmp_path: Path) -> None:
    artifacts_dir = tmp_path / "artifacts"
    # None at different indices must never shift the pairs.
    _write_results(
        artifacts_dir,
        "pa",
        [{"condition": "ideal", "descriptor": "gem", "r_at_1": 0.5}],
        per_frame_errors_m=[None, 5.0, 10.0, 30.0, 4.0],
    )
    _write_results(
        artifacts_dir,
        "pb",
        [{"condition": "ideal", "descriptor": "gem", "r_at_1": 0.5}],
        per_frame_errors_m=[1.0, 28.0, None, 35.0, 6.0],
    )
    res = compare_runs(run_a="pa", run_b="pb", metric="success_25m", artifacts_dir=artifacts_dir)
    # Only indices 1, 3, 4 have an error in both -> 3 pairs for the Wilcoxon test.
    assert res["n_pairs"] == 3
    assert res["wilcoxon"]["n_total"] == 3
    # A frame without a position is a failure: A wins frames 1 and 2, and B wins frame 0.
    assert res["n_frames"] == 5
    assert res["mcnemar"]["n10"] == 2
    assert res["mcnemar"]["n01"] == 1

    # Nested sweep-style rows with per_frame_errors_m inside metrics.
    _write_results(
        artifacts_dir,
        "ra",
        [{"condition": "ideal", "descriptor": "gem", "per_frame_errors_m": [2.0, 4.0, 6.0]}],
    )
    _write_results(
        artifacts_dir,
        "rb",
        [{"condition": "ideal", "descriptor": "gem", "per_frame_errors_m": [28.0, 30.0, 32.0]}],
    )
    nested = compare_runs(run_a="ra", run_b="rb", metric="success_25m", artifacts_dir=artifacts_dir)
    assert nested["n_pairs"] == 3
    assert nested["mcnemar"]["n10"] == 3
    assert nested["wilcoxon"] is not None

    # per_frame_success only.
    _write_results(
        artifacts_dir,
        "sa",
        [{"condition": "ideal", "descriptor": "gem", "r_at_1": 0.75}],
        per_frame_success=[1, 1, 1, 0],
    )
    _write_results(
        artifacts_dir,
        "sb",
        [{"condition": "ideal", "descriptor": "gem", "r_at_1": 0.25}],
        per_frame_success=[0, 0, 1, 0],
    )
    succ = compare_runs(run_a="sa", run_b="sb", metric="r_at_1", artifacts_dir=artifacts_dir)
    assert succ["mcnemar"]["n10"] == 2
    assert succ["wilcoxon"] is None


def test_export_experiment_config_nested_roundtrip(tmp_path: Path) -> None:
    exported = export_experiment_config(
        {
            "name": "Nested Demo",
            "seed": 3,
            "dataset": {"name": "swissimage", "split": "dev", "num_frames": 10},
            "retrieval": {
                "model_name": "dinov2_vitb14",
                "descriptors": ["cls", "gem", "vlad"],
                "batch_size": 8,
            },
            "conditions": [{"name": "ideal"}, {"name": "h10", "heading_error_deg": 10.0}],
        }
    )
    cfg_path = tmp_path / "nested.yaml"
    cfg_path.write_text(exported["yaml"], encoding="utf-8")
    loaded = load_experiment_config(cfg_path)
    assert loaded.dataset.name == "swissimage"
    assert loaded.retrieval.model_name == "dinov2_vitb14"
    assert loaded.retrieval.descriptors == ("cls", "gem", "vlad")
    assert loaded.retrieval.batch_size == 8
    assert len(loaded.conditions) == 2


def _write_row(folder: Path, name: str, errors: list[float | None], r_at_1: float) -> None:
    row = {"condition": "ideal", "descriptor": "gem", "r_at_1": r_at_1}
    _write_results(folder, name, [{**row, "per_frame_errors_m": errors}])


def test_compare_runs_counts_rejected_frames_as_failures(tmp_path: Path) -> None:
    _write_row(tmp_path, "half", [5.0] * 10 + [None] * 10, 0.5)
    _write_row(tmp_path, "full", [5.0] * 20, 1.0)
    _write_row(tmp_path, "none", [None] * 20, 0.0)
    res = compare_runs(run_a="half", run_b="full", metric="success_25m", artifacts_dir=tmp_path)
    assert (res["mcnemar"]["n10"], res["mcnemar"]["n01"]) == (0, 10)
    assert res["mcnemar"]["p_value_exact"] == pytest.approx(2 / 2**10)
    assert (res["n_frames"], res["n_pairs"]) == (20, 10)
    # Without a frame that both localized, only the success tests are possible.
    res = compare_runs(run_a="none", run_b="full", metric="success_25m", artifacts_dir=tmp_path)
    assert res["mcnemar"]["n01"] == 20
    assert res["wilcoxon"] is None


def test_compare_runs_never_replaces_recall_by_errors(tmp_path: Path) -> None:
    _write_row(tmp_path, "a", [20.0] * 3, 0.25)
    _write_row(tmp_path, "b", [20.0] * 3, 0.75)
    res = compare_runs(run_a="a", run_b="b", metric="r_at_1", artifacts_dir=tmp_path)
    assert (res["summary"]["mean_a"], res["summary"]["mean_b"]) == (0.25, 0.75)
    assert res["mcnemar"] is None


def test_export_keeps_the_region_and_names_what_it_leaves_out() -> None:
    ticked = {"conditions": ["ideal"], "descriptors": ["gem"]}
    plain = export_experiment_config({**ticked, "source": "synthetic"})
    assert plain["notes"] == []

    visloc = {**ticked, "source": "uav_visloc", "split": "val"}
    chosen = export_experiment_config({**visloc, "region_id": "09", "query_frames": "real"})
    assert yaml.safe_load(chosen["yaml"])["dataset"]["region_id"] == "09"
    assert chosen["notes"] == []
    automatic = export_experiment_config({**visloc, "query_frames": "map_crops"})
    assert any("first region of the split" in n for n in automatic["notes"])
    assert any("real UAV photos" in n for n in automatic["notes"])

    settings = {"search_radius_m": 250.0, "stage3_matcher": "loftr", "stage4_pose": "roma"}
    inspector = {**settings, "heading_error_deg": 25.0, "brightness_gain": 1.0}
    (note,) = export_experiment_config({**ticked, **inspector})["notes"]
    for name in ("heading error", "search radius", "Stage 3 matcher", "Stage 4 pose"):
        assert name in note
    assert "brightness" not in note
    # Without ticked conditions, the sliders are the condition.
    (note,) = export_experiment_config(inspector)["notes"]
    assert "Stage 3 matcher" in note
    assert "search radius" not in note

    (note,) = export_experiment_config({**ticked, "source": "custom_geotiff"})["notes"]
    assert "cannot load" in note
