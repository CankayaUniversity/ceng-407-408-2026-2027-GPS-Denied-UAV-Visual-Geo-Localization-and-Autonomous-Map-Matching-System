"""Offline unit tests for Stage 1-2 retrieval ablation, stratification, and Holm-McNemar stats."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from uav_geoloc.evaluation import holm_bonferroni, mcnemar_test, wilson_confidence_interval
from uav_geoloc.retrieval_ablation import (
    AblationDatasetConfig,
    AblationEvalConfig,
    AblationRetrievalConfig,
    QueryRecallOutcome,
    RetrievalAblationConfig,
    build_synthetic_ablation_scenes,
    compute_paired_mcnemar_holm,
    fit_and_persist_dev_vlad_models,
    format_markdown_report,
    load_retrieval_ablation_config,
    render_recall_vs_radius_svg,
    run_retrieval_ablation,
    summarize_ablation_outcomes,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_retrieval_ablation import execute_ablation_cli


def _stub_token_extractor(images: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic offline token extractor producing (B, 16) CLS and (B, 16, 16) patches."""
    cls_list: list[np.ndarray] = []
    patch_list: list[np.ndarray] = []
    for img in images:
        arr = img.astype(np.float32) / 255.0
        h, w = arr.shape[:2]
        gh, gw = max(1, h // 4), max(1, w // 4)
        tokens: list[np.ndarray] = []
        for r in range(4):
            for c in range(4):
                cell = arr[r * gh : (r + 1) * gh, c * gw : (c + 1) * gw]
                means = cell.mean(axis=(0, 1))
                stds = cell.std(axis=(0, 1))
                # Build a 16-D deterministic descriptor per spatial patch
                vec = np.array(
                    [
                        means[0],
                        means[1],
                        means[2],
                        stds[0],
                        stds[1],
                        stds[2],
                        means[0] - means[2],
                        means[1] - means[0],
                        (r - 1.5) * 0.2,
                        (c - 1.5) * 0.2,
                        float(cell[..., 0].max()),
                        float(cell[..., 1].max()),
                        float(cell[..., 2].max()),
                        float(cell.mean()),
                        float(cell[..., 0].min()),
                        float(cell[..., 2].min()),
                    ],
                    dtype=np.float32,
                )
                tokens.append(vec)
        patch_mat = np.stack(tokens, axis=0)  # (16, 16)
        patch_list.append(patch_mat)
        cls_list.append(patch_mat.mean(axis=0))
    return np.stack(cls_list, axis=0), np.stack(patch_list, axis=0)


def test_ablation_yaml_configs_load_and_enforce_no_test_leakage(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    visloc_cfg = load_retrieval_ablation_config(
        repo_root / "configs" / "uav_visloc_retrieval_val.yaml"
    )
    assert visloc_cfg.dataset.name == "uav_visloc"
    assert visloc_cfg.dataset.fit_split == "dev"
    assert visloc_cfg.dataset.eval_splits == ("dev", "val")
    assert visloc_cfg.retrieval.vlad_dims == (256, 512)
    assert visloc_cfg.evaluation.radii_m == (100.0, 250.0, 500.0, None)
    assert visloc_cfg.evaluation.heading_errors_deg == (0.0, 10.0, 30.0)

    syn_cfg = load_retrieval_ablation_config(
        repo_root / "configs" / "synthetic_retrieval_ablation.yaml"
    )
    assert syn_cfg.dataset.name == "synthetic"
    assert syn_cfg.dataset.eval_splits == ("dev", "val")

    # Test split is strictly forbidden in retrieval ablation configs
    bad_test = tmp_path / "bad_test.yaml"
    bad_test.write_text(
        "dataset:\n  name: uav_visloc\n  fit_split: dev\n  eval_splits: [dev, test]\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="test"):
        load_retrieval_ablation_config(bad_test)

    # Non-dev VLAD fitting is strictly forbidden
    bad_fit = tmp_path / "bad_fit.yaml"
    bad_fit.write_text(
        "dataset:\n  name: uav_visloc\n  fit_split: val\n  eval_splits: [val]\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="fit_split='dev'"):
        load_retrieval_ablation_config(bad_fit)


def test_dev_only_vlad_fitting_guard_rejects_val_scenes() -> None:
    ds_cfg = AblationDatasetConfig(
        name="synthetic",
        map_size=240,
        resolution_m=1.0,
        fov_deg=90.0,
        max_frames_per_region=4,
        frame_size=32,
        synthetic_altitudes_m=(40.0,),
    )
    scenes = build_synthetic_ablation_scenes(ds_cfg, seed=0)
    with pytest.raises(ValueError, match="non-dev"):
        fit_and_persist_dev_vlad_models(
            scenes["val"],
            _stub_token_extractor,
            num_clusters=4,
            vlad_dims=(8,),
            batch_size=8,
            seed=0,
        )


def test_summary_stratification_and_paired_mcnemar_holm_exact_values() -> None:
    outcomes: list[QueryRecallOutcome] = []
    # 20 paired queries across 2 flights/terrains/altitudes:
    # vlad512 hits 18/20, cls hits 8/20 (10 wins for vlad512, 0 for cls), gem hits 12/20.
    for i in range(20):
        flight = "f1" if i < 10 else "f2"
        terrain = "urban" if i < 10 else "forest"
        alt = 60.0 if i < 10 else 150.0
        for desc, hit1 in (
            ("cls", i < 8),
            ("gem", i < 12),
            ("vlad256", i < 16),
            ("vlad512", i < 18),
        ):
            outcomes.append(
                QueryRecallOutcome(
                    query_id=f"q{i}",
                    flight_id=flight,
                    region_id=flight,
                    split="val",
                    terrain=terrain,
                    altitude_m=alt,
                    descriptor=desc,
                    search_radius_m=250.0,
                    heading_error_deg=0.0,
                    hits_at_k={1: hit1, 5: True, 10: True},
                    latency_ms=5.0,
                )
            )

    summary = summarize_ablation_outcomes(
        outcomes,
        {"cls": 0.5, "gem": 0.5, "vlad256": 0.4, "vlad512": 0.8},
        ks=(1, 5, 10),
        altitude_bins_m=(0.0, 100.0, 200.0),
        alpha=0.05,
        confidence=0.95,
        n_boot=100,
        seed=0,
    )

    # Exact Wilson CI check for vlad512 (18/20)
    expected_ci = wilson_confidence_interval(18, 20, confidence=0.95)
    v512_row = next(r for r in summary["by_radius"] if r["descriptor"] == "vlad512")
    assert v512_row["r_at_1"] == pytest.approx(expected_ci.estimate)
    assert v512_row["r_at_1_ci_low"] == pytest.approx(expected_ci.lower)
    assert v512_row["r_at_1_ci_high"] == pytest.approx(expected_ci.upper)
    assert "r_at_1_boot_low" in v512_row

    # Stratification covers both terrains and both altitude bins
    terrains = {r["terrain"] for r in summary["by_terrain"]}
    alt_bins = {r["altitude_bin"] for r in summary["by_altitude"]}
    assert terrains == {"urban", "forest"}
    assert alt_bins == {"[0, 100)", "[100, 200]"}

    # Exact Holm-McNemar verification against uav_geoloc.evaluation primitives
    mcnemar_rows = compute_paired_mcnemar_holm(outcomes, k=1, alpha=0.05)
    assert len(mcnemar_rows) == 6
    expected_raw = [
        mcnemar_test([i < 18 for i in range(20)], [i < 8 for i in range(20)]).p_value_exact,
        mcnemar_test([i < 18 for i in range(20)], [i < 12 for i in range(20)]).p_value_exact,
        mcnemar_test([i < 16 for i in range(20)], [i < 8 for i in range(20)]).p_value_exact,
        mcnemar_test([i < 16 for i in range(20)], [i < 12 for i in range(20)]).p_value_exact,
        mcnemar_test([i < 18 for i in range(20)], [i < 16 for i in range(20)]).p_value_exact,
        mcnemar_test([i < 12 for i in range(20)], [i < 8 for i in range(20)]).p_value_exact,
    ]
    expected_holm = holm_bonferroni(expected_raw, alpha=0.05)
    for row, exp_adj, exp_rej in zip(
        mcnemar_rows, expected_holm.adjusted_p_values, expected_holm.rejected, strict=True
    ):
        assert row["p_holm"] == pytest.approx(exp_adj, abs=1e-12)
        assert row["significant_holm"] is exp_rej
    assert mcnemar_rows[0]["significant_holm"] is True


def test_end_to_end_offline_ablation_and_cli_artifacts(tmp_path: Path) -> None:
    cfg = RetrievalAblationConfig(
        name="tiny-offline-ablation",
        seed=0,
        dataset=AblationDatasetConfig(
            name="synthetic",
            fit_split="dev",
            eval_splits=("dev", "val"),
            map_size=260,
            resolution_m=1.0,
            fov_deg=90.0,
            tile_overlap=0.5,
            max_frames_per_region=6,
            frame_size=32,
            synthetic_altitudes_m=(40.0, 90.0),
        ),
        retrieval=AblationRetrievalConfig(
            batch_size=8,
            vlad_clusters=4,
            vlad_dims=(8, 16),
            descriptors=("cls", "gem", "vlad8", "vlad16"),
        ),
        evaluation=AblationEvalConfig(
            radii_m=(100.0, 250.0, None),
            heading_errors_deg=(0.0, 10.0),
            ks=(1, 5),
            altitude_bins_m=(0.0, 70.0, 150.0),
            n_boot=50,
        ),
    )
    scenes = build_synthetic_ablation_scenes(cfg.dataset, seed=0)
    summary = run_retrieval_ablation(
        cfg, scenes, _stub_token_extractor, vlad_save_dir=tmp_path / "models"
    )
    assert (tmp_path / "models" / "vlad_pca_8.npz").is_file()
    assert (tmp_path / "models" / "vlad_pca_16.npz").is_file()
    assert len(summary["by_radius"]) == 2 * 4 * 3  # 2 splits x 4 descriptors x 3 radii

    svg = render_recall_vs_radius_svg(summary, split="val", metric="r_at_1")
    assert svg.startswith("<svg")
    assert "</svg>" in svg
    md = format_markdown_report(summary, split="val")
    assert "Retrieval Ablation Summary (`val` split)" in md
    assert "Paired McNemar" in md

    # Exercise CLI helper end-to-end with a tiny YAML file
    cfg_yaml = tmp_path / "tiny.yaml"
    cfg_yaml.write_text(
        "name: cli-tiny\n"
        "seed: 0\n"
        "dataset:\n"
        "  name: synthetic\n"
        "  fit_split: dev\n"
        "  eval_splits: [val]\n"
        "  map_size: 240\n"
        "  resolution_m: 1.0\n"
        "  fov_deg: 90.0\n"
        "  max_frames_per_region: 4\n"
        "  frame_size: 32\n"
        "  synthetic_altitudes_m: [40.0]\n"
        "retrieval:\n"
        "  batch_size: 8\n"
        "  vlad_clusters: 4\n"
        "  vlad_dims: [8, 16]\n"
        "  descriptors: [cls, gem, vlad8, vlad16]\n"
        "evaluation:\n"
        "  radii_m: [100.0, null]\n"
        "  heading_errors_deg: [0.0]\n"
        "  ks: [1, 5]\n"
        "  altitude_bins_m: [0.0, 100.0]\n"
        "  n_boot: 20\n",
        encoding="utf-8",
    )
    res_path = execute_ablation_cli(
        cfg_yaml,
        data_dir=tmp_path / "data",
        artifacts_dir=tmp_path / "artifacts",
        run_name="tiny_run",
        token_extractor=_stub_token_extractor,
    )
    assert res_path.is_file()
    assert (res_path.parent / "report.md").is_file()
    assert (res_path.parent / "recall_vs_radius_r1.svg").is_file()
    payload = json.loads(res_path.read_text(encoding="utf-8"))
    assert payload["experiment"] == "cli-tiny"
    assert "commit_hash" in payload


def _repeated_outcomes(n: int = 40) -> list[QueryRecallOutcome]:
    """``n`` photos under 4 radii x 3 heading errors; ``cls`` misses 3 photos that ``gem`` finds."""
    return [
        QueryRecallOutcome(
            query_id=f"q{i}",
            flight_id="f1" if i < n // 2 else "f2",
            region_id="08",
            split="val",
            terrain="agricultural",
            altitude_m=550.0,
            descriptor=desc,
            search_radius_m=radius,
            heading_error_deg=heading,
            hits_at_k={1: desc == "gem" or i >= 3, 5: True},
            latency_ms=1.0,
        )
        for i in range(n)
        for desc in ("cls", "gem")
        for radius in (100.0, 250.0, 500.0, None)
        for heading in (0.0, 10.0, 30.0)
    ]


def test_mcnemar_counts_each_photo_once() -> None:
    """Regression: 12 conditions of a photo were 12 pairs, which made p = 0.25 significant."""
    rows = compute_paired_mcnemar_holm(_repeated_outcomes(), pairs=[("gem", "cls")])
    assert [(r["radius"], r["heading_error_deg"]) for r in rows] == [
        (radius, heading)
        for radius in ("100m", "250m", "500m", "full")
        for heading in (0.0, 10.0, 30.0)
    ]
    for row in rows:
        assert (row["n_paired"], row["n10"], row["n01"]) == (40, 3, 0)
        assert row["p_exact"] == pytest.approx(0.25)  # 2 * 0.5 ** 3
        assert row["p_holm"] == 1.0  # Holm over all 12 rows
        assert not row["significant_holm"]


def test_every_interval_counts_each_photo_once() -> None:
    """Regression: rows by radius, heading, terrain and altitude counted a photo 3 to 12 times."""
    summary = summarize_ablation_outcomes(
        _repeated_outcomes(), {}, ks=(1, 5), altitude_bins_m=(400.0, 700.0), n_boot=20
    )
    expected = wilson_confidence_interval(37, 40)
    for name, rows in (
        ("by_condition", 2 * 12),
        ("by_radius", 2 * 4),
        ("by_heading", 2 * 3),
        ("by_terrain", 2 * 12),
        ("by_altitude", 2 * 12),
    ):
        table = summary[name]
        assert len(table) == rows, name
        assert {r["n_queries"] for r in table} == {40}, name
        lows = [r["r_at_1_ci_low"] for r in table if r["descriptor"] == "cls"]
        assert lows == pytest.approx([expected.lower] * len(lows)), name
    # The tables of one factor hold the other one fixed, and say at which value.
    assert {r["heading_error_deg"] for r in summary["by_radius"]} == {0.0}
    assert {r["radius"] for r in summary["by_heading"]} == {"full"}
    report = format_markdown_report(summary, split="val")
    assert "heading error ±0°" in report
    assert "search radius `full`" in report


def test_uav_visloc_altitude_bins_cover_the_recorded_heights() -> None:
    """Heights in the dev and val CSVs range from 402 m (region 02) to 2319 m (region 05)."""
    cfg = load_retrieval_ablation_config(
        Path(__file__).resolve().parents[1] / "configs" / "uav_visloc_retrieval_val.yaml"
    )
    edges = cfg.evaluation.altitude_bins_m
    assert edges[0] <= 402.0
    assert edges[-1] >= 2319.0
