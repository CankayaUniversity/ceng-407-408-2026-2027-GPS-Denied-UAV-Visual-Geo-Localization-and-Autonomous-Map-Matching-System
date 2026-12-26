"""Offline tests for the Group A experiment runner and its statistics."""

import importlib.util
import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from uav_geoloc.baselines import default_registry
from uav_geoloc.config import load_experiment_config
from uav_geoloc.datasets import load_dataset
from uav_geoloc.evaluation import FrameEvaluationRecord, wilson_confidence_interval
from uav_geoloc.group_a import (
    GroupARun,
    analyse_group_a,
    equivalence_p_value,
    load_group_a_config,
    run_group_a,
    sensitivity_design,
    write_run_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS = REPO_ROOT / "configs"
ANALYSIS = {
    "success_threshold_m": 25.0,
    "alpha": 0.05,
    "tost_margin": 0.05,
    "altitude_bins_m": [0.0, 100.0, 200.0],
    "n_boot": 50,
    "dense_variant": None,
}


def _load_script() -> Any:
    spec = importlib.util.spec_from_file_location(
        "run_group_a", REPO_ROOT / "scripts" / "run_group_a.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _config(tmp_path: Path, **changes: Any) -> Path:
    document = {
        "name": "trial",
        "seed": 3,
        "dataset": {"name": "synthetic", "split": "dev", "map_size": 700, "num_frames": 3},
        "reference": "a",
        "variants": {"a": {"id": "stub_baseline"}, "b": {"id": "stub_baseline"}},
        "conditions": [{"name": "r250", "search_radius_m": 250.0}, {"name": "full_map"}],
        "analysis": ANALYSIS,
        **changes,
    }
    path = tmp_path / "group.yaml"
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    return path


def _record(i: int, error: float | None, **changes: Any) -> FrameEvaluationRecord:
    values: dict[str, Any] = {
        "frame_id": f"{i:05d}",
        "flight_id": "f1",
        "truth_x": 0.0,
        "truth_y": 0.0,
        "truth_heading_deg": 0.0,
        "truth_altitude_m": 80.0,
        "pred_x": error,
        "pred_y": None if error is None else 0.0,
        "runtime_s": 1.0,
        "terrain": "urban",
        "condition": "full_map",
        **changes,
    }
    return FrameEvaluationRecord(**values)


def _write_results(
    folder: Path, run: str, records: Sequence[FrameEvaluationRecord], commit: str = "abc"
) -> None:
    (folder / run).mkdir(parents=True, exist_ok=True)
    document = {
        "commit_hash": commit,
        "scene": {},
        "environments": [{"gpu": "x", "num_frames": len(records)}],
        "records": [asdict(r) for r in records],
    }
    (folder / run / "results.json").write_text(json.dumps(document), encoding="utf-8")


def test_validation_config_covers_the_issue(tmp_path: Path) -> None:
    cfg = load_group_a_config(CONFIGS / "group_a_val.yaml")
    assert cfg.raw["dataset"]["split"] == "val"
    assert set(cfg.regions) == {"08", "09"}
    assert set(cfg.variants) == {"gem", "cls", "vlad", "loftr", "dense_all", "wildnav"}
    assert {c.get("heading_error_deg", 0) for c in cfg.raw["conditions"]} == {0, 10, 30}
    assert {c.get("search_radius_m") for c in cfg.raw["conditions"]} == {100, 250, 500, None}
    # Every variant of ours differs from the reference in one factor.
    reference = cfg.variants["gem"]["options"]
    changed = {
        name: {k for k in {*v["options"], *reference} if v["options"].get(k) != reference.get(k)}
        for name, v in cfg.variants.items()
        if v["id"] == "ours_cascaded"
    }
    assert changed == {
        "gem": set(),
        "cls": {"descriptor"},
        "vlad": {"descriptor", "extractor"},
        "loftr": {"local_matcher"},
        "dense_all": {"mode", "local_matcher"},
    }
    assert len(cfg.runs()) == 12
    for run in cfg.runs():
        single = load_experiment_config(write_run_config(cfg, run, tmp_path, tmp_path / "out"))
        assert single.dataset.region_id == run.region
        assert single.dataset.frame_stride == 5
        if run.variant != "wildnav":  # models load on first use, so this only checks the options
            raw = yaml.safe_load((tmp_path / "out/configs" / f"{run.folder}.yaml").read_text())
            adapter = default_registry().create("ours_cascaded", **raw["baseline"]["options"])
            assert adapter.spec.id == (
                "ours_dense_all" if run.variant == "dense_all" else "ours_cascaded"
            )
    vlad = yaml.safe_load((tmp_path / "out/configs/vlad_08.yaml").read_text(encoding="utf-8"))
    assert vlad["baseline"]["options"]["extractor"]["vlad"] == (
        f"{tmp_path.as_posix()}/uav_visloc_retrieval/vlad_pca_256.npz"
    )


def test_validation_runs_find_the_region_list(tmp_path: Path) -> None:
    """Regression: the list was searched in the data folder, so no run of issue #55 could start."""
    cfg = load_group_a_config(CONFIGS / "group_a_val.yaml")
    for run in cfg.runs():
        dataset = load_experiment_config(write_run_config(cfg, run, tmp_path, tmp_path)).dataset
        # Without any data, the first file that is missing must be the flight of the right region.
        with pytest.raises(FileNotFoundError, match=rf"CSV not found: .*{run.region}\.csv"):
            load_dataset(dataset, data_dir=tmp_path, seed=0)


def test_swiss_trial_config_is_valid(tmp_path: Path) -> None:
    cfg = load_group_a_config(CONFIGS / "group_a_swissimage_dev.yaml")
    assert cfg.runs() == [GroupARun(v, None) for v in ("gem", "cls", "dense_all", "wildnav")]
    for run in cfg.runs():
        write_run_config(cfg, run, tmp_path, tmp_path)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"dataset": {"name": "uav_visloc", "split": "test"}}, "dev or val only"),
        ({"dataset": {"name": "uav_visloc"}}, "dev or val only"),
        ({"reference": "c"}, "'reference' must be"),
        ({"variants": {"a": {}}}, "'variants' must"),
        ({"regions": {"07": {"split": "test"}}}, "cannot change"),
        ({"analysis": {"alpha": 0.05}}, "exactly these settings"),
        ({"analysis": {**ANALYSIS, "success_threshold_m": 7.0}}, "success_threshold_m"),
        ({"analysis": {**ANALYSIS, "dense_variant": "c"}}, "dense_variant"),
    ],
)
def test_wrong_configs_are_refused(tmp_path: Path, changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        load_group_a_config(_config(tmp_path, **changes))


def test_runs_and_analysis_on_synthetic_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("UAV_GEOLOC_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    cli = _load_script()
    path = str(_config(tmp_path))
    assert cli.main(["--config", path, "--dry-run"]) == 0
    assert not (tmp_path / "artifacts").exists()
    assert cli.main(["--config", path, "--variants", "a"]) == 0
    assert cli.main(["--config", path, "--analyse-only"]) == 1
    assert "not finished: b" in capsys.readouterr().err

    records = tmp_path / "artifacts/trial/a/records.jsonl"
    before = records.read_bytes()
    assert cli.main(["--config", path]) == 0
    assert records.read_bytes() == before  # finished frames are not repeated
    result = json.loads((tmp_path / "artifacts/trial/analysis.json").read_text(encoding="utf-8"))
    assert result["variants"]["a"]["conditions"] == result["variants"]["b"]["conditions"]
    assert {t["p_holm"] for t in result["tests"] if t["test"] == "mcnemar"} == {1.0}
    assert any("1 flight" in w for w in result["warnings"])
    assert result["sensitivity"]["skipped"] == "needs at least two flights"
    assert "| a | r250 | 3 |" in capsys.readouterr().out
    with pytest.raises(ValueError, match="Unknown variants: c"):
        run_group_a(
            load_group_a_config(Path(path)),
            data_dir=tmp_path,
            artifacts_dir=tmp_path,
            variants=["c"],
        )


def test_exact_values_of_the_analysis(tmp_path: Path) -> None:
    cfg = load_group_a_config(
        _config(
            tmp_path,
            regions={"07": None, "08": None},
            conditions=[{"name": "full_map"}],
            analysis={**ANALYSIS, "dense_variant": "b"},
        )
    )
    # Ten frames in two flights with equal frame ids. a: 9 hits; b: 3 hits and two without a pose.
    a_errors = [[1.0] * 5, [2.0] * 4 + [30.0]]
    b_errors: list[list[float | None]] = [
        [3.0, 3.0, 3.0, 40.0, 41.0],
        [42.0, 43.0, 44.0, None, None],
    ]
    for i, region in enumerate(("07", "08")):
        flight = {"flight_id": f"v_{region}"}
        _write_results(
            tmp_path, f"a_{region}", [_record(k, e, **flight) for k, e in enumerate(a_errors[i])]
        )
        _write_results(
            tmp_path,
            f"b_{region}",
            [_record(k, e, runtime_s=4.0, **flight) for k, e in enumerate(b_errors[i])],
        )
    result = analyse_group_a(cfg, tmp_path)
    a, b = (result["variants"][v]["conditions"]["full_map"] for v in "ab")
    assert (a["frames"], a["flights"], a["success"]["25"]) == (10, 2, 0.9)
    assert (b["coverage"], b["success"]["25"], b["median_error_m"]) == (0.8, 0.3, 40.5)
    # Flights have success 1.0 and 0.8, so resampling them stays within these.
    assert a["flight_bootstrap_95"] == [0.8, 1.0]

    tests = {t["test"]: t for t in result["tests"]}
    assert set(tests) == {"mcnemar", "wilcoxon_error", "tost_success", "wilcoxon_runtime"}
    # Six frames only a got right, none only b: 2 * 0.5**6.
    assert tests["mcnemar"]["p_value"] == pytest.approx(0.03125)
    assert tests["wilcoxon_error"]["detail"]["n_total"] == 8
    assert tests["tost_success"]["detail"]["diff"] == pytest.approx(0.6)
    # Holm over all four tests: the smallest p-value is multiplied by 4, the next by 3.
    ordered = sorted(result["tests"], key=lambda t: t["p_value"])
    assert ordered[0]["p_holm"] == pytest.approx(4 * ordered[0]["p_value"])
    assert ordered[1]["p_holm"] == pytest.approx(
        max(ordered[0]["p_holm"], 3 * ordered[1]["p_value"])
    )
    assert (tmp_path / "analysis.md").is_file()


def test_unequal_frames_are_refused_and_mixed_commits_reported(tmp_path: Path) -> None:
    cfg = load_group_a_config(_config(tmp_path, conditions=[{"name": "full_map"}]))
    _write_results(tmp_path, "a", [_record(0, 1.0), _record(1, 1.0)])
    _write_results(tmp_path, "b", [_record(0, 1.0)])
    with pytest.raises(ValueError, match="same frames"):
        analyse_group_a(cfg, tmp_path)
    _write_results(tmp_path, "b", [_record(0, 1.0), _record(1, 1.0, truth_x=5.0)])
    with pytest.raises(ValueError, match="different ground truth"):
        analyse_group_a(cfg, tmp_path)
    _write_results(tmp_path, "b", [_record(0, 1.0), _record(1, 1.0)], commit="def")
    assert any("2 different code" in w for w in analyse_group_a(cfg, tmp_path)["warnings"])


def test_identical_outcomes_are_no_proof_of_equivalence_with_few_frames() -> None:
    few, many = [True] * 8, [True] * 59
    assert equivalence_p_value(few, few, 0.0, 0.05) == pytest.approx(0.6634204312890623)
    assert equivalence_p_value(many[:58], many[:58], 0.0, 0.05) > 0.05
    assert equivalence_p_value(many, many, 0.0, 0.05) < 0.05
    assert equivalence_p_value([True, False], [True, True], 0.3, 0.05) == 0.3


def test_sensitivity_predictors() -> None:
    conditions = {
        "near": {"search_radius_m": 125.0},
        "turned": {"search_radius_m": 250.0, "heading_error_deg": 30.0},
        "full": {},
    }
    records = [
        _record(i, 1.0, condition=c, flight_id=f, terrain=t, truth_altitude_m=alt)
        for i, (c, f, t, alt) in enumerate(
            [("near", "1", "a", 100.0), ("turned", "2", "b", 200.0), ("full", "3", "b", 50.0)]
        )
    ]
    x, names, notes = sensitivity_design(records, conditions)
    assert names == [
        "heading_error_per_10deg",
        "log2_radius_over_250m",
        "full_map",
        "altitude_per_100m",
        "terrain_b_vs_a",
    ]
    expected = [[0, -1, 0, 1, 0], [3, 0, 0, 2, 1], [0, 0, 1, 0.5, 1]]
    assert np.array_equal(x, np.array(expected, dtype=float))
    assert notes == []
    # With one flight per terrain, terrain and flight cannot be told apart.
    x, names, notes = sensitivity_design(records[:2], conditions)
    assert not any(n.startswith("terrain") for n in names)
    assert any("terrain left out" in n for n in notes)
    assert x.shape == (2, 3)


def test_strata_count_each_frame_once(tmp_path: Path) -> None:
    """Regression: strata pooled all conditions, so 10 frames in 2 conditions counted as 20."""
    names = ("full_map", "r100")
    cfg = load_group_a_config(
        _config(
            tmp_path,
            conditions=[{"name": names[0]}, {"name": names[1], "search_radius_m": 100.0}],
        )
    )
    for run in ("a", "b"):
        records = [
            _record(k, 1.0 if k < 8 else 90.0, condition=name) for name in names for k in range(10)
        ]
        _write_results(tmp_path, run, records)
    result = analyse_group_a(cfg, tmp_path)
    expected = wilson_confidence_interval(8, 10)
    for name in names:
        entry = result["variants"]["a"]["conditions"][name]
        for stratum in (entry["terrain"]["urban"], entry["altitude"]["[0, 100)"]):
            assert stratum["frames"] == 10
            assert stratum["wilson_95"]["25"] == pytest.approx([expected.lower, expected.upper])
