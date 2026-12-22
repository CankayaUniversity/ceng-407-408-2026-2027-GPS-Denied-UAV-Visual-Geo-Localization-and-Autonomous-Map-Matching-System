"""Compare two finished runs of scripts/run_baseline.py and write comparison.json for Tab 3."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from uav_geoloc.config import resolve_paths
from uav_geoloc.gcs_ui.head2head import compare_batch_runs


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_a", help="Run name of our method, a folder in the artifacts directory")
    parser.add_argument("run_b", help="Run name of the other method")
    parser.add_argument("--env-file", type=Path, default=None, help="Optional path to .env file")
    parser.add_argument(
        "--output", type=Path, default=None, help="Default: <run_b>/comparison.json"
    )
    args = parser.parse_args(argv)
    artifacts = resolve_paths(env_file=args.env_file).artifacts_dir
    result = compare_batch_runs(artifacts / args.run_a, artifacts / args.run_b)
    output = args.output or artifacts / args.run_b / "comparison.json"
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    for row in result["conditions"]:
        rates = [row[m]["success_rates"]["25"] for m in ("method_a", "method_b")]
        print(
            f"{row['condition']:16s} within 25 m: {rates[0]:.0%} vs {rates[1]:.0%} "
            f"(McNemar p={row['mcnemar']['p_value_exact']:.3g}, n={row['num_frames']})"
        )
    print(f"Saved {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
