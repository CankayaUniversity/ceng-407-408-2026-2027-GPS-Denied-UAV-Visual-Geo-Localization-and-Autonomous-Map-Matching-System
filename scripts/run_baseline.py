"""Run a localization baseline from a YAML config and write results.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from uav_geoloc.baselines.runner import run_baseline_experiment
from uav_geoloc.config import resolve_paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML baseline config")
    parser.add_argument("--env-file", type=Path, default=None, help="Optional path to .env file")
    parser.add_argument("--run-name", type=str, default=None, help="Optional output folder name")
    parser.add_argument(
        "--allow-test-split",
        action="store_true",
        help="Explicit opt-in required when running a config targeting dataset.split='test'",
    )
    args = parser.parse_args()
    paths = resolve_paths(env_file=args.env_file)
    results_path = run_baseline_experiment(
        args.config,
        data_dir=paths.data_dir,
        artifacts_dir=paths.artifacts_dir,
        run_name=args.run_name,
        allow_test_split=args.allow_test_split,
    )
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    print(f"{payload['baseline']['spec']['name']} (commit {payload['commit_hash'][:8]})")
    print(
        f"{'condition':16s}{'coverage':>9s}{'<=5m':>7s}{'<=25m':>7s}{'median m':>10s}"
        f"{'s/frame':>9s}"
    )
    for row in payload["metrics"]:
        median = row["median_position_error_m"]
        print(
            f"{row['condition']:16s}{row['coverage_rate']:9.0%}{row['success_rates']['5.0']:7.0%}"
            f"{row['success_rates']['25.0']:7.0%}"
            f"{'-' if median is None else format(median, '.2f'):>10s}{row['mean_runtime_s']:9.2f}"
        )
    print(f"Saved results to {results_path}")


if __name__ == "__main__":
    main()
