"""Run the Stage 1-2 retrieval ablation (CLS, GeM, VLAD+PCA) across search radii."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from uav_geoloc.config import resolve_paths
from uav_geoloc.retrieval_ablation import (
    TokenExtractorFn,
    build_synthetic_ablation_scenes,
    format_markdown_report,
    load_retrieval_ablation_config,
    load_uav_visloc_ablation_scenes,
    make_dinov2_token_extractor,
    render_recall_vs_radius_svg,
    run_retrieval_ablation,
)


def _git_commit_hash() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def execute_ablation_cli(
    config_path: Path,
    *,
    data_dir: Path,
    artifacts_dir: Path,
    run_name: str | None = None,
    token_extractor: TokenExtractorFn | None = None,
) -> Path:
    """Load config & scenes, run FAISS retrieval ablation, and write artifacts."""
    repo_root = Path(__file__).resolve().parents[1]
    cfg = load_retrieval_ablation_config(config_path)

    if cfg.dataset.name == "synthetic":
        scenes_by_split = build_synthetic_ablation_scenes(cfg.dataset, seed=cfg.seed)
    elif cfg.dataset.name == "uav_visloc":
        scenes_by_split = load_uav_visloc_ablation_scenes(
            cfg.dataset, data_dir=data_dir, repo_root=repo_root
        )
    else:
        raise ValueError(
            f"Unsupported ablation dataset {cfg.dataset.name!r}; expected 'synthetic'/'uav_visloc'"
        )

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_dir = artifacts_dir / (run_name or f"{cfg.name}_{timestamp}")
    out_dir.mkdir(parents=True, exist_ok=True)

    extractor = (
        token_extractor
        if token_extractor is not None
        else make_dinov2_token_extractor(cfg.retrieval.model_name, cfg.retrieval.image_size)
    )
    summary = run_retrieval_ablation(
        cfg,
        scenes_by_split,
        extractor,
        vlad_save_dir=out_dir,
    )

    payload = {
        "experiment": cfg.name,
        "commit_hash": _git_commit_hash(),
        "timestamp_utc": timestamp,
        **summary,
    }
    results_path = out_dir / "results.json"
    results_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    primary_split = "val" if "val" in cfg.dataset.eval_splits else cfg.dataset.eval_splits[0]
    (out_dir / "report.md").write_text(
        format_markdown_report(summary, split=primary_split), encoding="utf-8"
    )
    (out_dir / "recall_vs_radius_r1.svg").write_text(
        render_recall_vs_radius_svg(summary, split=primary_split, metric="r_at_1"),
        encoding="utf-8",
    )
    (out_dir / "recall_vs_radius_r5.svg").write_text(
        render_recall_vs_radius_svg(summary, split=primary_split, metric="r_at_5"),
        encoding="utf-8",
    )
    return results_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Path to ablation YAML config")
    parser.add_argument("--env-file", type=Path, default=None, help="Optional path to .env file")
    parser.add_argument("--run-name", type=str, default=None, help="Optional output folder name")
    args = parser.parse_args()

    paths = resolve_paths(env_file=args.env_file)
    results_path = execute_ablation_cli(
        args.config,
        data_dir=paths.data_dir,
        artifacts_dir=paths.artifacts_dir,
        run_name=args.run_name,
    )
    report_path = results_path.parent / "report.md"
    print(report_path.read_text(encoding="utf-8"))
    print(f"\nSaved ablation artifacts to {results_path.parent}")


if __name__ == "__main__":
    main()
