"""SatLoc loader for the independent generalization evaluation (Zhou et al., 2025).

Published layout (https://github.com/ameth64/SatLoc): a longitude/latitude GeoTIFF map, and one
folder of images per flight named ``Sequence@Frame@Longitude@Latitude``.

The published description has **no heading or altitude**. Both are needed to north-align and scale
queries and to score the pose, so they must be supplied in a CSV per flight (the region's
``metadata_csv``) with columns ``filename, heading_deg, altitude_m`` and optionally ``timestamp_s``.
Heading is clockwise from north and altitude is above ground. A missing CSV or row is an error:
values are never guessed.

SatLoc is only used for the final evaluation, so its regions belong to the ``test`` split.
"""

from __future__ import annotations

import csv
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

import yaml

from uav_geoloc.config import DatasetConfig
from uav_geoloc.data import (
    FlightFrame,
    FlightSequence,
    RegionSplit,
    SplitManifest,
    _check_split_access,
    latlon_to_utm,
    split_manifest_from_dict,
)
from uav_geoloc.datasets.base import DatasetScene
from uav_geoloc.datasets.flight_scene import scene_from_flight

DEFAULT_SATLOC_MANIFEST_PATH = Path(__file__).resolve().parents[3] / "configs" / "satloc_eval.yaml"

_IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".tif", ".tiff"})
_NUMBER = r"-?\d+(?:\.\d+)?"
_FRAME_NAME = re.compile(rf"^(\d+)@(\d+)@({_NUMBER})@({_NUMBER})$")


@dataclass(frozen=True)
class SatLocFrameName:
    """Fields encoded in a SatLoc image name."""

    sequence: int
    frame: int
    lon: float
    lat: float


def parse_satloc_filename(filename: str) -> SatLocFrameName:
    """Parse ``Sequence@Frame@Longitude@Latitude.<ext>``."""
    stem, dot, suffix = filename.rpartition(".")
    match = _FRAME_NAME.match(stem)
    if match is None or (dot + suffix).lower() not in _IMAGE_SUFFIXES:
        raise ValueError(
            f"Invalid SatLoc image name {filename!r}; expected 'Sequence@Frame@Longitude@Latitude'"
        )
    lon, lat = float(match[3]), float(match[4])
    if not (-180.0 <= lon <= 180.0 and -90.0 <= lat <= 90.0):
        raise ValueError(f"Coordinates out of range in SatLoc image name {filename!r}")
    return SatLocFrameName(int(match[1]), int(match[2]), lon, lat)


def _part_bounds(map_path: Path) -> tuple[float, float, float, float]:
    """Return ``(west, south, east, north)`` in degrees for one map file."""
    import rasterio
    from rasterio.warp import transform_bounds

    if not map_path.is_file():
        raise FileNotFoundError(
            f"SatLoc satellite map not found: {map_path}. "
            "Set UAV_GEOLOC_DATA_DIR in your environment or .env file."
        )
    with rasterio.open(map_path) as src:
        if src.crs is None:
            raise ValueError(f"{map_path} has no coordinate reference system")
        west, south, east, north = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
    return west, south, east, north


def _map_bounds(map_paths: Sequence[Path]) -> dict[str, float]:
    """Return the bounds that cover every part of a map."""
    if not map_paths:
        raise ValueError("SatLoc region lists no satellite map files")
    wests, souths, easts, norths = zip(*(_part_bounds(p) for p in map_paths), strict=True)
    west, south, east, north = min(wests), min(souths), max(easts), max(norths)
    return {"west": west, "south": south, "east": east, "north": north}


def load_satloc_manifest(path: Path, data_dir: Path) -> SplitManifest:
    """Load the SatLoc manifest, reading bounds left as ``null`` from each region's map."""
    if not path.is_file():
        raise FileNotFoundError(f"Split manifest not found: {path}")
    raw: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and isinstance(raw.get("regions"), list):
        for entry in raw["regions"]:
            if isinstance(entry, dict) and entry.get("bounds") is None:
                raw_map = entry["satellite_map"]
                parts = raw_map if isinstance(raw_map, list) else [raw_map]
                entry["bounds"] = _map_bounds([data_dir / str(part) for part in parts])
    manifest = split_manifest_from_dict(raw, source=path)
    if manifest.dataset_name != "satloc":
        raise ValueError(f"Expected a 'satloc' manifest, got {manifest.dataset_name!r}: {path}")
    return manifest


def _read_telemetry(csv_path: Path) -> dict[str, dict[str, str]]:
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"SatLoc telemetry not found: {csv_path}. SatLoc image names carry no heading or "
            "altitude, so provide a CSV with columns: filename, heading_deg, altitude_m."
        )
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = {"filename", "heading_deg", "altitude_m"} - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{csv_path} is missing column(s): {', '.join(sorted(missing))}")
        rows: dict[str, dict[str, str]] = {}
        for row in reader:
            if row["filename"] in rows:
                raise ValueError(f"Duplicate telemetry for {row['filename']!r} in {csv_path}")
            rows[row["filename"]] = row
    return rows


class SatLocDataset:
    """Sequential SatLoc flights behind the ``FlightDataset`` protocol."""

    def __init__(self, data_dir: Path, manifest: SplitManifest) -> None:
        self._data_dir = Path(data_dir)
        self._manifest = manifest

    @classmethod
    def from_manifest_path(cls, data_dir: Path, manifest_path: Path) -> SatLocDataset:
        """Create a loader from a YAML manifest on disk."""
        return cls(data_dir, load_satloc_manifest(manifest_path, Path(data_dir)))

    @property
    def manifest(self) -> SplitManifest:
        return self._manifest

    def available_splits(self, *, allow_test: bool = False) -> tuple[str, ...]:
        """Return exposed splits; ``test`` is hidden unless ``allow_test=True``."""
        return self._manifest.available_splits(allow_test=allow_test)

    def list_regions(
        self, split: str = "dev", *, allow_test: bool = False
    ) -> tuple[RegionSplit, ...]:
        """Return regions assigned to ``split``."""
        return self._manifest.regions_for_split(split, allow_test=allow_test)

    def load_flight(self, region: RegionSplit, *, allow_test: bool = False) -> FlightSequence:
        """Load one flight ordered by the sequence and frame numbers in its image names."""
        _check_split_access(region.split, allow_test=allow_test)
        flight_dir = self._data_dir / region.flight_dir
        if not flight_dir.is_dir():
            raise FileNotFoundError(
                f"SatLoc flight folder not found: {flight_dir}. "
                "Set UAV_GEOLOC_DATA_DIR in your environment or .env file."
            )
        images = [p for p in flight_dir.iterdir() if p.suffix.lower() in _IMAGE_SUFFIXES]
        if not images:
            raise ValueError(f"SatLoc flight folder contains no images: {flight_dir}")
        named = sorted(
            ((parse_satloc_filename(p.name), p) for p in images),
            key=lambda item: (item[0].sequence, item[0].frame),
        )
        for (first, a), (second, b) in pairwise(named):
            if (first.sequence, first.frame) == (second.sequence, second.frame):
                raise ValueError(f"Duplicate SatLoc frame number: {a.name!r} and {b.name!r}")

        telemetry = _read_telemetry(self._data_dir / region.metadata_csv)
        flight_id = f"{region.region_id}_flight"
        epsg = region.resolved_epsg
        frames: list[FlightFrame] = []
        for index, (name, path) in enumerate(named):
            row = telemetry.get(path.name)
            if row is None:
                raise ValueError(f"No telemetry row for SatLoc image {path.name!r}")
            if not region.bounds.contains_point(name.lon, name.lat):
                raise ValueError(
                    f"SatLoc image {path.name!r} lies outside region {region.region_id!r}"
                )
            x, y, _ = latlon_to_utm(name.lat, name.lon, epsg=epsg)
            timestamp = row.get("timestamp_s")
            frames.append(
                FlightFrame(
                    frame_id=f"{name.sequence}_{name.frame}",
                    flight_id=flight_id,
                    sequence_index=index,
                    image_path=path,
                    x=x,
                    y=y,
                    epsg=epsg,
                    heading_deg=float(row["heading_deg"]),
                    altitude_m=float(row["altitude_m"]),
                    camera=region.camera,
                    terrain=region.terrain,
                    timestamp_s=float(timestamp) if timestamp else None,
                    split=region.split,
                    region_id=region.region_id,
                )
            )
        return FlightSequence(
            flight_id=flight_id,
            region_id=region.region_id,
            split=region.split,
            terrain=region.terrain,
            epsg=epsg,
            frames=tuple(frames),
            satellite_map_paths=tuple(self._data_dir / part for part in region.satellite_maps),
        )

    def iter_flights(
        self, split: str = "dev", *, allow_test: bool = False
    ) -> Iterator[FlightSequence]:
        """Yield sequential flights for every region in ``split``."""
        for region in self.list_regions(split, allow_test=allow_test):
            yield self.load_flight(region, allow_test=allow_test)

    def iter_frames(self, split: str = "dev", *, allow_test: bool = False) -> Iterator[FlightFrame]:
        """Yield sequential frames across all flights in ``split``."""
        for flight in self.iter_flights(split, allow_test=allow_test):
            yield from flight.frames


class SatLocDatasetAdapter:
    """Loads the first SatLoc region of a split as a ``DatasetScene``, guarding ``test``."""

    def load(
        self,
        cfg: DatasetConfig,
        data_dir: Path,
        seed: int,
        *,
        allow_test: bool = False,
    ) -> DatasetScene:
        del seed  # SatLoc frames are fixed sequential flights
        _check_split_access(cfg.split, allow_test=allow_test)
        manifest_path = DEFAULT_SATLOC_MANIFEST_PATH
        if cfg.map_path is not None:
            raw_path = Path(cfg.map_path)
            manifest_path = raw_path if raw_path.is_absolute() else data_dir / raw_path
        dataset = SatLocDataset.from_manifest_path(data_dir, manifest_path)
        regions = dataset.list_regions(cfg.split, allow_test=allow_test)
        if not regions:
            raise ValueError(f"No SatLoc regions found for split {cfg.split!r}")
        return scene_from_flight(dataset.load_flight(regions[0], allow_test=allow_test), cfg)
