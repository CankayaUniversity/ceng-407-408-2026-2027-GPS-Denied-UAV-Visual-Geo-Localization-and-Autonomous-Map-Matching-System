"""Show which UAV-VisLoc regions lack files or usable metadata, without opening any image."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from uav_geoloc.config import resolve_paths
from uav_geoloc.data import DEFAULT_SPLITS, VALID_SPLITS, check_region, load_split_manifest
from uav_geoloc.datasets.uav_visloc import DEFAULT_MANIFEST_PATH


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=None, help="Default: UAV_GEOLOC_DATA_DIR")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--split", nargs="+", choices=VALID_SPLITS, default=DEFAULT_SPLITS)
    parser.add_argument(
        "--allow-test", action="store_true", help="Unlock --split test (final evaluation only)"
    )
    args = parser.parse_args(argv)
    data_dir = args.data_dir if args.data_dir is not None else resolve_paths().data_dir
    try:
        manifest = load_split_manifest(args.manifest)
        regions = [
            region
            for split in args.split
            for region in manifest.regions_for_split(split, allow_test=args.allow_test)
        ]
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(f"{'region':<8}{'split':<7}{'frames':>13}{'missing':>9}  map")
    complete = 0
    notes: list[str] = []
    for region in regions:
        check = check_region(data_dir, region)
        complete += check.complete
        if check.metadata_error is not None:
            notes.append(f"region {region.region_id}: metadata not usable: {check.metadata_error}")
        if check.on_ground:
            notes.append(
                f"region {region.region_id}: {len(check.on_ground)} photo(s) taken on the ground "
                f"are not used: {', '.join(check.on_ground)}"
            )
        listed = "no CSV" if check.frames_listed is None else str(check.frames_listed)
        print(
            f"{check.region_id:<8}{check.split:<7}{f'{check.frames_found}/{listed}':>13}"
            f"{len(check.missing):>9}  {'yes' if check.map_present else 'MISSING'}"
        )
    for note in notes:
        print(note)
    print(f"{complete} of {len(regions)} region(s) complete in {data_dir}")
    return 0 if complete == len(regions) else 1


if __name__ == "__main__":
    raise SystemExit(main())
