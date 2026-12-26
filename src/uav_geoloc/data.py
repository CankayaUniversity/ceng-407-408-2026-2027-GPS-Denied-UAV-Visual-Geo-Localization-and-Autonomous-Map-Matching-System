"""Unified flight dataset loader and geographically disjoint split management.

Implements WP1 (Issue #13) for daytime nadir RGB UAV-satellite datasets
starting with UAV-VisLoc, with strict geographic disjointness validation
across ``dev``, ``val``, and ``test`` splits and an explicit opt-in guard
(``allow_test=True``) to prevent accidental test-region leakage.
"""

from __future__ import annotations

import csv
import math
import os
import warnings
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from statistics import median
from typing import Any, Protocol

import numpy as np
import yaml

from uav_geoloc.tiling import ground_footprint_m

VALID_SPLITS: tuple[str, ...] = ("dev", "val", "test")
DEFAULT_SPLITS: tuple[str, ...] = ("dev", "val")
ALLOWED_MODALITY = "daytime_nadir_rgb"
VALID_TERRAINS: frozenset[str] = frozenset(
    {"urban", "rural", "agricultural", "forest", "suburban", "water", "mixed"}
)


class TestSplitAccessError(PermissionError):
    """Raised when attempting to access the test split without ``allow_test=True``."""


class SplitOverlapError(ValueError):
    """Raised when regions across splits overlap spatially or duplicate region IDs."""


def normalize_heading_deg(heading_deg: float) -> float:
    """Normalize a clockwise-from-north heading angle into ``[0.0, 360.0)``."""
    if not math.isfinite(heading_deg):
        raise ValueError(f"heading_deg must be finite, got {heading_deg!r}")
    normalized = float(heading_deg) % 360.0
    return 0.0 if normalized == 360.0 else normalized


def utm_epsg_from_lonlat(lon: float, lat: float) -> int:
    """Return the WGS84 UTM EPSG code (326xx north / 327xx south) for ``(lon, lat)``."""
    if not -180.0 <= lon <= 180.0:
        raise ValueError(f"Longitude must be in [-180, 180], got {lon!r}")
    if not -90.0 <= lat <= 90.0:
        raise ValueError(f"Latitude must be in [-90, 90], got {lat!r}")
    zone = min(60, max(1, int((lon + 180.0) // 6) + 1))
    return (32600 if lat >= 0.0 else 32700) + zone


def latlon_to_utm(lat: float, lon: float, epsg: int | None = None) -> tuple[float, float, int]:
    """Project WGS84 ``(lat, lon)`` in degrees into metric UTM ``(easting, northing, epsg)``."""
    from rasterio.warp import transform as warp_transform

    target_epsg = epsg if epsg is not None else utm_epsg_from_lonlat(lon, lat)
    xs, ys = warp_transform("EPSG:4326", f"EPSG:{target_epsg}", [float(lon)], [float(lat)])
    return float(xs[0]), float(ys[0]), target_epsg


def read_rgb_image(path: Path, *, max_side: int | None = None) -> np.ndarray:
    """Read an RGB image file (PNG, JPEG, GeoTIFF) as an ``HxWx3 uint8`` array.

    With ``max_side``, larger images are reduced while reading so their longest side fits.
    """
    if max_side is not None and max_side < 1:
        raise ValueError(f"max_side must be positive, got {max_side!r}")
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.errors import NotGeoreferencedWarning

    if not path.is_file():
        raise FileNotFoundError(
            f"Frame image not found: {path}. "
            "Set UAV_GEOLOC_DATA_DIR in your environment or .env file."
        )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with rasterio.open(path) as src:
            if src.count < 3:
                raise ValueError(f"Expected an RGB image with >=3 bands, got {src.count}: {path}")
            longest = max(src.height, src.width)
            if max_side is not None and longest > max_side:
                height = max(1, round(src.height * max_side / longest))
                width = max(1, round(src.width * max_side / longest))
                data = src.read(
                    [1, 2, 3], out_shape=(3, height, width), resampling=Resampling.average
                )
            else:
                data = src.read([1, 2, 3])
    image = np.moveaxis(data, 0, -1)
    if image.dtype != np.uint8:
        image = np.clip(np.rint(image), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(image)


@dataclass(frozen=True)
class CameraMetadata:
    """Camera intrinsics and acquisition scope metadata for a flight."""

    model: str
    fov_deg: float
    modality: str = ALLOWED_MODALITY
    image_width: int | None = None
    image_height: int | None = None

    def __post_init__(self) -> None:
        if not self.model.strip():
            raise ValueError("Camera model must be a non-empty string")
        if not 0.0 < self.fov_deg < 180.0:
            raise ValueError(f"Camera fov_deg must be within (0, 180), got {self.fov_deg!r}")
        if self.modality != ALLOWED_MODALITY:
            raise ValueError(
                f"Unsupported camera modality {self.modality!r}; "
                f"project scope allows only {ALLOWED_MODALITY!r}"
            )
        if self.image_width is not None and self.image_width <= 0:
            raise ValueError(f"image_width must be positive, got {self.image_width!r}")
        if self.image_height is not None and self.image_height <= 0:
            raise ValueError(f"image_height must be positive, got {self.image_height!r}")


@dataclass(frozen=True)
class GeoBounds:
    """WGS84 geographic bounding box in decimal degrees."""

    west: float
    south: float
    east: float
    north: float

    def __post_init__(self) -> None:
        if not -180.0 <= self.west < self.east <= 180.0:
            raise ValueError(
                f"Invalid longitude bounds: west={self.west!r}, east={self.east!r} "
                "(expected -180 <= west < east <= 180)"
            )
        if not -90.0 <= self.south < self.north <= 90.0:
            raise ValueError(
                f"Invalid latitude bounds: south={self.south!r}, north={self.north!r} "
                "(expected -90 <= south < north <= 90)"
            )

    @property
    def center_lonlat(self) -> tuple[float, float]:
        """Return ``(center_lon, center_lat)`` in decimal degrees."""
        return (self.west + self.east) / 2.0, (self.south + self.north) / 2.0

    def overlaps(self, other: GeoBounds) -> bool:
        """Return True if two geographic boxes intersect or touch on a boundary."""
        return not (
            self.east < other.west
            or other.east < self.west
            or self.north < other.south
            or other.north < self.south
        )

    def contains_point(self, lon: float, lat: float) -> bool:
        """Return True if ``(lon, lat)`` falls inside or on the boundary of this box."""
        return self.west <= lon <= self.east and self.south <= lat <= self.north


@dataclass(frozen=True)
class FlightFrame:
    """Single sequential UAV frame with ground-truth UTM pose and metadata."""

    frame_id: str
    flight_id: str
    sequence_index: int
    image_path: Path
    x: float
    y: float
    epsg: int
    heading_deg: float
    altitude_m: float
    camera: CameraMetadata
    terrain: str
    timestamp_s: float | None = None
    split: str = "dev"
    region_id: str = ""

    def __post_init__(self) -> None:
        if not self.frame_id.strip():
            raise ValueError("frame_id must be a non-empty string")
        if not self.flight_id.strip():
            raise ValueError("flight_id must be a non-empty string")
        if self.sequence_index < 0:
            raise ValueError(f"sequence_index must be >= 0, got {self.sequence_index!r}")
        if not (math.isfinite(self.x) and math.isfinite(self.y)):
            raise ValueError(f"UTM coordinates must be finite, got ({self.x!r}, {self.y!r})")
        if self.epsg <= 0:
            raise ValueError(f"epsg must be positive, got {self.epsg!r}")
        object.__setattr__(self, "heading_deg", normalize_heading_deg(self.heading_deg))
        if not (math.isfinite(self.altitude_m) and self.altitude_m > 0.0):
            raise ValueError(f"altitude_m must be positive, got {self.altitude_m!r}")
        if self.terrain not in VALID_TERRAINS:
            supported = ", ".join(sorted(VALID_TERRAINS))
            raise ValueError(f"Invalid terrain {self.terrain!r}; expected one of: {supported}")
        if self.split not in VALID_SPLITS:
            raise ValueError(f"split must be one of {VALID_SPLITS}, got {self.split!r}")

    @property
    def footprint_m(self) -> float:
        """Ground width in metres seen by the nadir camera at this frame's altitude."""
        return ground_footprint_m(self.altitude_m, self.camera.fov_deg)

    def load_image(self, *, max_side: int | None = None) -> np.ndarray:
        """Read this frame's RGB image (``HxWx3 uint8``), optionally reduced to ``max_side``."""
        return read_rgb_image(self.image_path, max_side=max_side)


@dataclass(frozen=True)
class RegionSplit:
    """Single geographically bounded dataset region assigned to a split."""

    region_id: str
    split: str
    terrain: str
    bounds: GeoBounds
    camera: CameraMetadata
    flight_dir: str
    metadata_csv: str
    satellite_map: str | tuple[str, ...]  # several files if the map comes in parts
    epsg: int | None = None
    description: str = ""
    ground_elevation_m: float = 0.0  # above sea level, like the dataset's ``height``

    def __post_init__(self) -> None:
        if not self.region_id.strip():
            raise ValueError("region_id must be a non-empty string")
        if self.split not in VALID_SPLITS:
            raise ValueError(f"split must be one of {VALID_SPLITS}, got {self.split!r}")
        if self.terrain not in VALID_TERRAINS:
            supported = ", ".join(sorted(VALID_TERRAINS))
            raise ValueError(f"Invalid terrain {self.terrain!r}; expected one of: {supported}")
        if self.epsg is not None and self.epsg <= 0:
            raise ValueError(f"epsg must be positive, got {self.epsg!r}")
        if not math.isfinite(self.ground_elevation_m):
            raise ValueError(f"ground_elevation_m must be finite, got {self.ground_elevation_m!r}")
        if not self.satellite_maps:
            raise ValueError(f"Region {self.region_id!r} has no satellite map")

    @property
    def satellite_maps(self) -> tuple[str, ...]:
        """Return all files of the map."""
        return (self.satellite_map,) if isinstance(self.satellite_map, str) else self.satellite_map

    @property
    def resolved_epsg(self) -> int:
        """Return explicit EPSG or infer UTM EPSG from the region's geographic centre."""
        if self.epsg is not None:
            return self.epsg
        lon, lat = self.bounds.center_lonlat
        return utm_epsg_from_lonlat(lon, lat)


@dataclass(frozen=True)
class FlightSequence:
    """Ordered sequence of nadir UAV frames belonging to one flight/region."""

    flight_id: str
    region_id: str
    split: str
    terrain: str
    epsg: int
    frames: tuple[FlightFrame, ...]
    satellite_map_paths: tuple[Path, ...]
    frames_missing: int = 0  # listed in the metadata, but without an image
    frames_on_ground: int = 0  # photos taken before take-off, which are left out

    def __post_init__(self) -> None:
        if not self.frames:
            raise ValueError(f"Flight {self.flight_id!r} must contain at least one frame")
        if self.split not in VALID_SPLITS:
            raise ValueError(f"split must be one of {VALID_SPLITS}, got {self.split!r}")

        prev_idx = -1
        prev_ts: float | None = None
        for frame in self.frames:
            if frame.flight_id != self.flight_id:
                raise ValueError(
                    f"Frame {frame.frame_id!r} has flight_id {frame.flight_id!r}, "
                    f"expected {self.flight_id!r}"
                )
            if frame.split != self.split:
                raise ValueError(
                    f"Frame {frame.frame_id!r} has split {frame.split!r}, expected {self.split!r}"
                )
            if frame.epsg != self.epsg:
                raise ValueError(
                    f"Frame {frame.frame_id!r} has epsg {frame.epsg}, expected {self.epsg}"
                )
            if frame.sequence_index <= prev_idx:
                raise ValueError(
                    f"Frames in flight {self.flight_id!r} must have strictly increasing "
                    f"sequence_index (got {frame.sequence_index} after {prev_idx})"
                )
            prev_idx = frame.sequence_index
            if frame.timestamp_s is not None:
                if prev_ts is not None and frame.timestamp_s < prev_ts:
                    raise ValueError(
                        f"Frames in flight {self.flight_id!r} must have non-decreasing "
                        f"timestamps (got {frame.timestamp_s} after {prev_ts})"
                    )
                prev_ts = frame.timestamp_s

    def in_epsg(self, epsg: int) -> FlightSequence:
        """Return the flight with positions in another CRS, such as the UTM zone of its map."""
        if epsg == self.epsg:
            return self
        from rasterio.warp import transform as warp_transform

        xs, ys = warp_transform(
            f"EPSG:{self.epsg}",
            f"EPSG:{epsg}",
            [f.x for f in self.frames],
            [f.y for f in self.frames],
        )
        frames = tuple(
            replace(f, x=float(x), y=float(y), epsg=epsg)
            for f, x, y in zip(self.frames, xs, ys, strict=True)
        )
        return replace(self, epsg=epsg, frames=frames)


def validate_disjoint_splits(regions: Sequence[RegionSplit]) -> None:
    """Verify unique region IDs and zero spatial overlap across ``dev``/``val``/``test``."""
    if not regions:
        raise ValueError("Split manifest must contain at least one region")

    seen_ids: set[str] = set()
    for region in regions:
        if region.region_id in seen_ids:
            raise SplitOverlapError(f"Duplicate region_id in split manifest: {region.region_id!r}")
        seen_ids.add(region.region_id)

    for i, first in enumerate(regions):
        for second in regions[i + 1 :]:
            if first.split != second.split and first.bounds.overlaps(second.bounds):
                raise SplitOverlapError(
                    f"Geographic overlap between region {first.region_id!r} ({first.split}) "
                    f"and region {second.region_id!r} ({second.split})"
                )


def _check_frames_in_region(frames: Sequence[FlightFrame], region: RegionSplit) -> None:
    """Refuse a flight that is mostly outside its region: the split would mean nothing.

    Some frames may lie just past the edge of the map, so half of them are enough.
    """
    from rasterio.warp import transform as warp_transform

    lons, lats = warp_transform(
        f"EPSG:{frames[0].epsg}", "EPSG:4326", [f.x for f in frames], [f.y for f in frames]
    )
    inside = sum(region.bounds.contains_point(x, y) for x, y in zip(lons, lats, strict=True))
    if inside < len(frames) / 2:
        raise ValueError(
            f"Only {inside} of {len(frames)} frames of region {region.region_id} lie inside its "
            f"bounds in the split manifest ({region.bounds}). Correct the bounds or the metadata."
        )


def _check_split_access(split: str, *, allow_test: bool) -> None:
    if split not in VALID_SPLITS:
        raise ValueError(f"split must be one of {VALID_SPLITS}, got {split!r}")
    if split == "test" and not allow_test:
        raise TestSplitAccessError(
            "Access to the 'test' split is blocked by default to prevent test-region leakage. "
            "Pass allow_test=True explicitly when running final test evaluation."
        )


@dataclass(frozen=True)
class SplitManifest:
    """Versioned geographic split manifest for a UAV-satellite dataset."""

    dataset_name: str
    version: str
    regions: tuple[RegionSplit, ...]

    def __post_init__(self) -> None:
        if not self.dataset_name.strip():
            raise ValueError("dataset_name must be a non-empty string")
        validate_disjoint_splits(self.regions)

    def available_splits(self, *, allow_test: bool = False) -> tuple[str, ...]:
        """Return splits present in the manifest (hiding ``test`` unless ``allow_test=True``)."""
        present = {r.split for r in self.regions}
        allowed = VALID_SPLITS if allow_test else DEFAULT_SPLITS
        return tuple(s for s in allowed if s in present)

    def regions_for_split(self, split: str, *, allow_test: bool = False) -> tuple[RegionSplit, ...]:
        """Return all regions belonging to ``split``, guarding ``test`` access by default."""
        _check_split_access(split, allow_test=allow_test)
        return tuple(r for r in self.regions if r.split == split)


def load_split_manifest(path: Path) -> SplitManifest:
    """Load and validate a geographically disjoint split manifest from YAML."""
    if not path.is_file():
        raise FileNotFoundError(f"Split manifest not found: {path}")

    return split_manifest_from_dict(yaml.safe_load(path.read_text(encoding="utf-8")), source=path)


def split_manifest_from_dict(raw: Any, *, source: Path) -> SplitManifest:
    """Validate parsed manifest content; ``source`` is only used in error messages."""
    if not isinstance(raw, dict):
        raise ValueError(f"Split manifest must be a YAML mapping: {source}")

    dataset_name = str(raw.get("dataset", "")).strip()
    version = str(raw.get("version", "1")).strip()
    raw_regions = raw.get("regions")
    if not isinstance(raw_regions, list) or not raw_regions:
        raise ValueError(f"Split manifest must define a non-empty 'regions' list: {source}")

    regions: list[RegionSplit] = []
    for entry in raw_regions:
        if not isinstance(entry, dict):
            raise ValueError("Each region entry in split manifest must be a mapping")
        bounds_raw = entry.get("bounds")
        camera_raw = entry.get("camera")
        if not isinstance(bounds_raw, dict):
            raise ValueError(f"Region {entry.get('id')!r} is missing a 'bounds' mapping")
        if not isinstance(camera_raw, dict):
            raise ValueError(f"Region {entry.get('id')!r} is missing a 'camera' mapping")

        bounds = GeoBounds(
            west=float(bounds_raw["west"]),
            south=float(bounds_raw["south"]),
            east=float(bounds_raw["east"]),
            north=float(bounds_raw["north"]),
        )
        camera = CameraMetadata(
            model=str(camera_raw["model"]),
            fov_deg=float(camera_raw["fov_deg"]),
            modality=str(camera_raw.get("modality", ALLOWED_MODALITY)),
            image_width=(
                int(camera_raw["image_width"])
                if camera_raw.get("image_width") is not None
                else None
            ),
            image_height=(
                int(camera_raw["image_height"])
                if camera_raw.get("image_height") is not None
                else None
            ),
        )
        map_raw = entry["satellite_map"]
        regions.append(
            RegionSplit(
                region_id=str(entry["id"]),
                split=str(entry["split"]),
                terrain=str(entry["terrain"]),
                bounds=bounds,
                camera=camera,
                flight_dir=str(entry["flight_dir"]),
                metadata_csv=str(entry["metadata_csv"]),
                satellite_map=(
                    tuple(str(part) for part in map_raw)
                    if isinstance(map_raw, list)
                    else str(map_raw)
                ),
                epsg=int(entry["epsg"]) if entry.get("epsg") is not None else None,
                description=str(entry.get("description", "")),
                ground_elevation_m=float(entry.get("ground_elevation_m", 0.0)),
            )
        )

    return SplitManifest(dataset_name=dataset_name, version=version, regions=tuple(regions))


_ALTITUDE_COLUMNS = ("altitude_m", "height", "rel_alt", "altitude")
_FILENAME_COLUMNS = ("filename", "image", "image_name")
# A photo lower than this share of the flight's median height was taken on the ground.
_GROUND_PHOTO_SHARE = 0.25


def _first_present(row: dict[str, str], candidates: tuple[str, ...]) -> str | None:
    for key in candidates:
        value = row.get(key)
        if value is not None and value.strip() != "":
            return value.strip()
    return None


def _height_above_sea_m(row: dict[str, str]) -> float | None:
    """Return the ``height`` of the official metadata, unless the height above ground is given."""
    raw = _first_present(row, ("height",))
    return None if raw is None or _first_present(row, ("altitude_m",)) else float(raw)


def _altitude_above_ground_m(row: dict[str, str], ground_elevation_m: float) -> float | None:
    height = _height_above_sea_m(row)
    if height is not None:
        return height - ground_elevation_m
    raw = _first_present(row, _ALTITUDE_COLUMNS)
    return None if raw is None else float(raw)


def _ground_photo_rows(rows: Sequence[dict[str, str]], ground_elevation_m: float) -> set[int]:
    """Return the rows of an official flight whose photos were taken on the ground."""
    found = ((i, _height_above_sea_m(row)) for i, row in enumerate(rows))
    altitudes = {i: height - ground_elevation_m for i, height in found if height is not None}
    limit = _GROUND_PHOTO_SHARE * median(altitudes.values()) if altitudes else 0.0
    # Without a positive limit the ground elevation is wrong. Those frames are refused later.
    return {i for i, altitude in altitudes.items() if limit > 0 and altitude < limit}


def _read_metadata_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"Empty metadata CSV with no header: {csv_path}")
        return [{k.strip(): (v or "") for k, v in row.items() if k is not None} for row in reader]


def _parse_timestamp_s(raw_value: str | None) -> float | None:
    if raw_value is None:
        return None
    try:
        return float(raw_value)
    except ValueError:
        pass
    normalized = raw_value.replace("Z", "+00:00")
    try:
        return datetime.fromisoformat(normalized).timestamp()
    except ValueError:
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S", "%Y%m%d_%H%M%S"):
            try:
                return datetime.strptime(raw_value, fmt).timestamp()
            except ValueError:
                continue
    raise ValueError(f"Unable to parse timestamp value {raw_value!r}")


def parse_uav_visloc_csv(
    csv_path: Path,
    region: RegionSplit,
    dataset_root: Path,
    *,
    verify_files: bool = True,
) -> list[FlightFrame]:
    """Parse a UAV-VisLoc flight metadata CSV into sequential ``FlightFrame`` objects.

    Supports both official UAV-VisLoc columns (``filename, date, lat, lon, height, Phi1``)
    and canonical UTM columns (``filename, timestamp_s, x/easting, y/northing, altitude_m,
    heading_deg``).

    The official ``height`` is above sea level, so the region's ground elevation is subtracted.
    Photos taken on the ground are left out, and a flight listed out of order is sorted by time.
    """
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"UAV-VisLoc metadata CSV not found: {csv_path}. "
            "Set UAV_GEOLOC_DATA_DIR in your environment or .env file."
        )

    flight_id = f"{region.region_id}_flight"
    region_epsg = region.resolved_epsg
    frames: list[FlightFrame] = []

    rows = _read_metadata_rows(csv_path)
    on_ground = _ground_photo_rows(rows, region.ground_elevation_m)
    numbered = False
    for row_num, row in enumerate(rows):
        if row_num in on_ground:
            continue
        filename = _first_present(row, _FILENAME_COLUMNS)
        if filename is None:
            raise ValueError(f"Row {row_num} in {csv_path} is missing a 'filename' column")

        frame_id = _first_present(row, ("frame_id",)) or Path(filename).stem
        seq_raw = _first_present(row, ("sequence_index", "seq_idx", "index"))
        numbered = numbered or seq_raw is not None
        sequence_index = int(seq_raw) if seq_raw is not None else row_num

        altitude_m = _altitude_above_ground_m(row, region.ground_elevation_m)
        if altitude_m is None:
            raise ValueError(f"Row {row_num} in {csv_path} is missing altitude/height")

        heading_raw = _first_present(row, ("heading_deg", "yaw", "Phi1", "phi1", "heading"))
        if heading_raw is None:
            raise ValueError(f"Row {row_num} in {csv_path} is missing heading/Phi1")
        heading_deg = float(heading_raw)

        x_raw = _first_present(row, ("x", "easting", "utm_x"))
        y_raw = _first_present(row, ("y", "northing", "utm_y"))
        if x_raw is not None and y_raw is not None:
            x, y = float(x_raw), float(y_raw)
            epsg_raw = _first_present(row, ("epsg",))
            epsg = int(epsg_raw) if epsg_raw is not None else region_epsg
        else:
            lat_raw = _first_present(row, ("lat", "latitude"))
            lon_raw = _first_present(row, ("lon", "longitude", "lng"))
            if lat_raw is None or lon_raw is None:
                raise ValueError(
                    f"Row {row_num} in {csv_path} must provide either (x, y) or (lat, lon)"
                )
            x, y, epsg = latlon_to_utm(float(lat_raw), float(lon_raw), epsg=region_epsg)

        timestamp_raw = _first_present(row, ("timestamp_s", "timestamp", "date"))
        timestamp_s = _parse_timestamp_s(timestamp_raw)
        image_path = dataset_root / region.flight_dir / filename
        if verify_files and not image_path.is_file():
            raise FileNotFoundError(
                f"UAV-VisLoc frame image not found: {image_path}. "
                "Set UAV_GEOLOC_DATA_DIR in your environment or .env file."
            )

        frames.append(
            FlightFrame(
                frame_id=frame_id,
                flight_id=flight_id,
                sequence_index=sequence_index,
                image_path=image_path,
                x=x,
                y=y,
                epsg=epsg,
                heading_deg=heading_deg,
                altitude_m=altitude_m,
                camera=region.camera,
                terrain=region.terrain,
                timestamp_s=timestamp_s,
                split=region.split,
                region_id=region.region_id,
            )
        )

    if not frames:
        raise ValueError(f"Metadata CSV contains no frame rows: {csv_path}")
    return frames if numbered else _in_time_order(frames)


def _in_time_order(frames: list[FlightFrame]) -> list[FlightFrame]:
    """Sort and renumber a flight whose photos are not listed in the order they were taken."""
    times = [f.timestamp_s for f in frames if f.timestamp_s is not None]
    if len(times) < len(frames) or times == sorted(times):
        return frames
    ordered = sorted(frames, key=lambda f: f.timestamp_s or 0.0)
    return [replace(f, sequence_index=i) for i, f in enumerate(ordered)]


def mean_flight_altitude_m(
    csv_path: Path, frame_dir: Path, ground_elevation_m: float = 0.0
) -> float | None:
    """Return the mean height above ground of a flight, or ``None`` if there is none.

    Only frames with an image count, or all of them if no image is there. Photos taken on the
    ground never count.

    Unlike ``parse_uav_visloc_csv`` this also works for flights without headings.
    """
    if not csv_path.is_file():
        return None
    rows = _read_metadata_rows(csv_path)
    on_ground = _ground_photo_rows(rows, ground_elevation_m)
    rows = [row for i, row in enumerate(rows) if i not in on_ground]
    present = set(os.listdir(frame_dir)) if frame_dir.is_dir() else set()
    rows = [row for row in rows if _first_present(row, _FILENAME_COLUMNS) in present] or rows
    found = [_altitude_above_ground_m(row, ground_elevation_m) for row in rows]
    values = [value for value in found if value is not None]
    return math.fsum(values) / len(values) if values else None


class IncompleteRegionError(FileNotFoundError):
    """Raised when frame images of a region are missing and that was not allowed."""


@dataclass(frozen=True)
class RegionCheck:
    """Which files of a region are present, and whether its metadata can be loaded.

    ``frames_listed`` is ``None`` without a CSV. ``metadata_error`` is the loader's first complaint.
    Photos ``on_ground`` count as listed, but the loader leaves them out.
    """

    region_id: str
    split: str
    frames_listed: int | None
    missing: tuple[str, ...]
    map_present: bool
    metadata_error: str | None = None
    on_ground: tuple[str, ...] = ()

    @property
    def frames_found(self) -> int:
        return (self.frames_listed or 0) - len(self.missing)

    @property
    def complete(self) -> bool:
        return (
            bool(self.frames_listed)
            and not self.missing
            and self.map_present
            and self.metadata_error is None
        )


def check_region(data_dir: Path, region: RegionSplit) -> RegionCheck:
    """Compare a region's CSV with its files. No image is opened, and folders are listed once."""
    csv_path = data_dir / region.metadata_csv
    names: list[str] | None = None
    metadata_error: str | None = None
    on_ground: tuple[str, ...] = ()
    if csv_path.is_file():
        names = []
        try:
            rows = _read_metadata_rows(csv_path)
            found = [_first_present(row, _FILENAME_COLUMNS) for row in rows]
            names = [name for name in found if name is not None]
            skipped = _ground_photo_rows(rows, region.ground_elevation_m)
            on_ground = tuple(name for i in sorted(skipped) if (name := found[i]) is not None)
            parse_uav_visloc_csv(csv_path, region, data_dir, verify_files=False)
        except ValueError as exc:
            metadata_error = str(exc)
    frame_dir = data_dir / region.flight_dir
    present = set(os.listdir(frame_dir)) if frame_dir.is_dir() else set()
    return RegionCheck(
        region_id=region.region_id,
        split=region.split,
        frames_listed=len(names) if names is not None else None,
        missing=tuple(name for name in names or () if name not in present),
        map_present=all((data_dir / part).is_file() for part in region.satellite_maps),
        metadata_error=metadata_error,
        on_ground=on_ground,
    )


class FlightDataset(Protocol):
    """Common interface for sequential flight datasets (UAV-VisLoc, SatLoc, etc.)."""

    @property
    def manifest(self) -> SplitManifest: ...

    def available_splits(self, *, allow_test: bool = False) -> tuple[str, ...]: ...

    def iter_flights(
        self, split: str = "dev", *, allow_test: bool = False
    ) -> Iterator[FlightSequence]: ...

    def iter_frames(
        self, split: str = "dev", *, allow_test: bool = False
    ) -> Iterator[FlightFrame]: ...


class UAVVisLocDataset:
    """Sequential flight dataset loader for UAV-VisLoc with disjoint split guards."""

    def __init__(
        self,
        data_dir: Path,
        manifest: SplitManifest,
        *,
        verify_files: bool = True,
        allow_missing_frames: bool = False,
    ) -> None:
        self._allow_missing_frames = allow_missing_frames
        self._data_dir = Path(data_dir)
        self._manifest = manifest
        self._verify_files = verify_files

    @classmethod
    def from_manifest_path(
        cls,
        data_dir: Path,
        manifest_path: Path,
        *,
        verify_files: bool = True,
        allow_missing_frames: bool = False,
    ) -> UAVVisLocDataset:
        """Create a loader from a YAML split manifest on disk."""
        return cls(
            data_dir=data_dir,
            manifest=load_split_manifest(manifest_path),
            verify_files=verify_files,
            allow_missing_frames=allow_missing_frames,
        )

    @property
    def data_dir(self) -> Path:
        return self._data_dir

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
        """Load one region's sequential flight metadata and validate ordering.

        If files are verified, missing images are an error, or with ``allow_missing_frames``
        their frames are left out.
        """
        _check_split_access(region.split, allow_test=allow_test)
        csv_path = self._data_dir / region.metadata_csv
        missing: tuple[str, ...] = ()
        on_ground: tuple[str, ...] = ()
        if self._verify_files:
            check = check_region(self._data_dir, region)
            on_ground = check.on_ground
            missing = check.missing
            # With no image at all, the path is probably wrong, so that is never accepted.
            if missing and (check.frames_found == 0 or not self._allow_missing_frames):
                raise IncompleteRegionError(
                    f"UAV-VisLoc region {region.region_id} is incomplete: {len(missing)} of "
                    f"{check.frames_listed} frame images not found in "
                    f"{self._data_dir / region.flight_dir}. Complete the data (see "
                    "scripts/check_dataset.py) or set dataset.allow_missing_frames in the config."
                )
        frames = parse_uav_visloc_csv(csv_path, region, self._data_dir, verify_files=False)
        absent = {self._data_dir / region.flight_dir / name for name in missing}
        frames = [f for f in frames if f.image_path not in absent]
        _check_frames_in_region(frames, region)
        return FlightSequence(
            flight_id=frames[0].flight_id,
            region_id=region.region_id,
            split=region.split,
            terrain=region.terrain,
            epsg=frames[0].epsg,
            frames=tuple(frames),
            satellite_map_paths=tuple(self._data_dir / part for part in region.satellite_maps),
            frames_missing=len(missing),
            frames_on_ground=len(on_ground),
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


def summarize_manifest(manifest: SplitManifest, *, allow_test: bool = False) -> dict[str, Any]:
    """Return a JSON-serializable summary of region counts and terrains per exposed split."""
    summary: dict[str, Any] = {
        "dataset": manifest.dataset_name,
        "version": manifest.version,
        "splits": {},
    }
    for split in manifest.available_splits(allow_test=allow_test):
        regions = manifest.regions_for_split(split, allow_test=allow_test)
        summary["splits"][split] = {
            "num_regions": len(regions),
            "region_ids": [r.region_id for r in regions],
            "terrains": sorted({r.terrain for r in regions}),
        }
    return summary


__all__ = [
    "ALLOWED_MODALITY",
    "DEFAULT_SPLITS",
    "VALID_SPLITS",
    "VALID_TERRAINS",
    "CameraMetadata",
    "FlightDataset",
    "FlightFrame",
    "FlightSequence",
    "GeoBounds",
    "IncompleteRegionError",
    "RegionCheck",
    "RegionSplit",
    "SplitManifest",
    "SplitOverlapError",
    "TestSplitAccessError",
    "UAVVisLocDataset",
    "check_region",
    "latlon_to_utm",
    "load_split_manifest",
    "mean_flight_altitude_m",
    "normalize_heading_deg",
    "parse_uav_visloc_csv",
    "read_rgb_image",
    "split_manifest_from_dict",
    "summarize_manifest",
    "utm_epsg_from_lonlat",
    "validate_disjoint_splits",
]
