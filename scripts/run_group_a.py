"""Run the Group A experiment on dev or val regions, or analyse finished runs."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from uav_geoloc.config import resolve_paths
from uav_geoloc.group_a import analyse_group_a, load_group_a_config, run_group_a


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="e.g. configs/group_a_val.yaml")
    parser.add_argument("--env-file", type=Path, default=None, help="Optional path to .env file")
    parser.add_argument("--run-name", default=None, help="Output folder; default: experiment name")
    parser.add_argument("--variants", nargs="+", default=(), help="Run only these variants")
    parser.add_argument("--dry-run", action="store_true", help="List the runs, change nothing")
    parser.add_argument("--analyse-only", action="store_true", help="Use finished runs")
    args = parser.parse_args(argv)
    paths = resolve_paths(env_file=args.env_file)
    try:
        cfg = load_group_a_config(args.config)
        if args.dry_run:
            for run in cfg.runs():
                print(run.folder)
            print(f"{len(cfg.runs())} run(s) with {len(cfg.raw['conditions'])} condition(s) each")
            return 0
        folder = paths.artifacts_dir / (args.run_name or cfg.name)
        if not args.analyse_only:
            run_group_a(
                cfg,
                data_dir=paths.data_dir,
                artifacts_dir=paths.artifacts_dir,
                run_name=args.run_name,
                variants=args.variants,
                on_start=lambda run: print(f"--- {run.folder}", flush=True),
            )
        if args.variants and not args.analyse_only:
            print(f"Runs are in {folder}. Use --analyse-only when all variants are finished.")
            return 0
        analyse_group_a(cfg, folder)
        print((folder / "analysis.md").read_text(encoding="utf-8"))
        print(f"Saved the analysis to {folder}")
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
