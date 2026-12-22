"""Sync datasets and cached tile features from the shared Google Drive folder set in .env."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from uav_geoloc.config import VALID_SPLITS, resolve_paths
from uav_geoloc.data import DEFAULT_SPLITS, load_split_manifest
from uav_geoloc.datasets.drive_sync import (
    SYNC_DATASETS,
    DriveDownloader,
    GdownDownloader,
    SyncReport,
    SyncSelection,
    map_mounted_drive,
    sync_from_drive,
)
from uav_geoloc.datasets.uav_visloc import DEFAULT_MANIFEST_PATH


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", nargs="+", choices=SYNC_DATASETS, default=SYNC_DATASETS, help="Default: all"
    )
    parser.add_argument(
        "--split", nargs="+", choices=VALID_SPLITS, default=DEFAULT_SPLITS, help="Default: dev val"
    )
    parser.add_argument("--cache-only", action="store_true", help="Only sync cached .npz features")
    parser.add_argument(
        "--allow-test", action="store_true", help="Unlock --split test (final evaluation only)"
    )
    parser.add_argument(
        "--mount-root",
        type=Path,
        default=None,
        help="Link from this mounted Drive folder instead of downloading (e.g. in Colab)",
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--env-file", type=Path, default=None, help="Optional path to .env file")
    parser.add_argument("--dry-run", action="store_true", help="Show the plan, change nothing")
    return parser


def _print_report(report: SyncReport, *, verb: str) -> None:
    for path in report.transferred:
        print(f"{verb}: {path}")
    print(f"{verb} {len(report.transferred)}, already present {len(report.existing)}")
    if report.locked_test:
        print(f"Left out {report.locked_test} held-out test item(s)")
    if report.unrecognized:
        print(f"Skipped {len(report.unrecognized)} unrecognized path(s):")
        for name in report.unrecognized:
            print(f"  {name}")


def main(argv: Sequence[str] | None = None, *, downloader: DriveDownloader | None = None) -> int:
    args = _build_parser().parse_args(argv)
    paths = resolve_paths(env_file=args.env_file)
    try:
        selection = SyncSelection(
            datasets=tuple(args.dataset),
            splits=tuple(args.split),
            cache_only=args.cache_only,
            allow_test=args.allow_test,
        )
        manifest = load_split_manifest(args.manifest)
        if args.mount_root is not None:
            report = map_mounted_drive(
                args.mount_root,
                selection,
                manifest=manifest,
                data_dir=paths.data_dir,
                cache_dir=paths.cache_dir,
                dry_run=args.dry_run,
            )
        else:
            if paths.drive_folder_id is None:
                raise ValueError("Set UAV_GEOLOC_DRIVE_FOLDER_ID in .env, or pass --mount-root")
            report = sync_from_drive(
                downloader if downloader is not None else GdownDownloader(),
                paths.drive_folder_id,
                selection,
                manifest=manifest,
                data_dir=paths.data_dir,
                cache_dir=paths.cache_dir,
                dry_run=args.dry_run,
            )
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.dry_run:
        verb = "Would sync"
    else:
        verb = "Linked" if args.mount_root is not None else "Downloaded"
    _print_report(report, verb=verb)
    if paths.cache_dir is None:
        print("Cached features were not synced: UAV_GEOLOC_CACHE_DIR is not set")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
