"""Pluggable data sources and test-split-protected scene loading for the GCS web UI.

To add a dataset, write a ``DataSourceAdapter`` and add it to ``default_adapters``.
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from uav_geoloc.config import parse_area
from uav_geoloc.data import (
    FlightFrame,
    RegionSplit,
    TestSplitAccessError,
    UAVVisLocDataset,
    mean_flight_altitude_m,
)
from uav_geoloc.datasets.swissimage_fetch import (
    fetch_map_and_queries,
    load_areas,
    resolve_area,
)
from uav_geoloc.datasets.uav_visloc import DEFAULT_MANIFEST_PATH
from uav_geoloc.gcs_ui.engine import (
    ExtractorFn,
    GCSSceneEngine,
    TileFeatureCache,
    make_offline_stub_extractor,
)

DEFAULT_ALLOWED_SPLITS: tuple[str, ...] = ("dev", "val")
QUERY_FRAME_MODES: tuple[str, ...] = ("map_crops", "real")
_ALL_SPLITS: tuple[str, ...] = ("dev", "val", "test")


@dataclass(frozen=True)
class SourceContext:
    """Local paths shared by all data sources."""

    data_dir: Path
    artifacts_dir: Path | None = None
    cache_dir: Path | None = None
    map_cache_dir: Path | None = None
    manifest_path: Path = DEFAULT_MANIFEST_PATH

    def resolve(self, raw: str | Path) -> Path:
        """Resolve a path relative to the data directory."""
        path = Path(raw)
        return path if path.is_absolute() else self.data_dir / path


@dataclass(frozen=True)
class SceneRequest:
    """A validated request to load a scene. ``extractor=None`` means the real DINOv2 model."""

    params: dict[str, Any]
    split: str = "dev"
    descriptors: Sequence[str] | None = None
    extractor: ExtractorFn | None = None
    vlad_model_path: Path | None = None
    allow_test: bool = False


class DataSourceAdapter(Protocol):
    """One dataset selectable in the GUI."""

    @property
    def source_id(self) -> str: ...

    def probe(self, ctx: SourceContext) -> dict[str, Any]:
        """Describe the source and whether its files are present, for ``/api/sources``."""
        ...

    def load(self, ctx: SourceContext, request: SceneRequest) -> GCSSceneEngine:
        """Load a scene. The registry has already checked access to the split."""
        ...


def _discover_geotiffs(data_dir: Path) -> list[Path]:
    if not data_dir.is_dir():
        return []
    found: list[Path] = []
    # swissimage/test is left out on purpose: held-out maps must not be offered as defaults.
    for folder in ("", "swissimage/", "swissimage/dev/", "swissimage/val/"):
        for pattern in ("*.tif", "*.tiff"):
            found.extend(sorted(data_dir.glob(folder + pattern)))
    seen: set[Path] = set()
    unique: list[Path] = []
    for path in found:
        resolved = path.resolve()
        if resolved not in seen and path.is_file():
            seen.add(resolved)
            unique.append(path)
    return unique


def _load_geotiff_scene(
    ctx: SourceContext,
    request: SceneRequest,
    source_id: str,
    map_path: Path,
    *,
    altitude_m: float,
    fov_deg: float,
    frames: Sequence[FlightFrame] = (),
    query_map_path: Path | None = None,
    more_map_parts: Sequence[Path] = (),
) -> GCSSceneEngine:
    """Load a map, reusing cached DINOv2 tile features when a cache directory is set."""
    tile_overlap = float(request.params.get("tile_overlap", 0.5))
    feature_cache: TileFeatureCache | None = None
    if ctx.cache_dir is not None and request.extractor is None:
        names = [
            (path.relative_to(ctx.data_dir) if path.is_relative_to(ctx.data_dir) else path)
            for path in (map_path, *more_map_parts)
        ]
        feature_cache = TileFeatureCache(
            cache_dir=ctx.cache_dir,
            dataset=source_id,
            split=request.split,
            map_path=";".join(name.as_posix() for name in names),
            tile_overlap=tile_overlap,
            altitude_m=altitude_m,
            fov_deg=fov_deg,
            local_dir=ctx.map_cache_dir / "features" if ctx.map_cache_dir is not None else None,
        )
    return GCSSceneEngine.from_geotiff(
        map_path,
        altitude_m=altitude_m,
        fov_deg=fov_deg,
        tile_overlap=tile_overlap,
        descriptors=request.descriptors,
        extractor=request.extractor,
        seed=int(request.params.get("seed", 0)),
        vlad_model_path=request.vlad_model_path,
        artifacts_dir=ctx.artifacts_dir,
        split=request.split,
        source_id=source_id,
        feature_cache=feature_cache,
        frames=frames,
        query_map_path=query_map_path,
        more_map_parts=more_map_parts,
        map_cache_dir=ctx.map_cache_dir,
    )


def _load_map_file(
    ctx: SourceContext, request: SceneRequest, source_id: str, raw_map_path: str | None
) -> GCSSceneEngine:
    """Load a user-selected map, with tile features from ``features_path`` if that file exists."""
    if not raw_map_path:
        raise ValueError(f"{source_id} requires 'map_path' in params")
    map_path = ctx.resolve(raw_map_path)
    if not map_path.is_file():
        raise FileNotFoundError(
            f"Map file not found: {map_path}. "
            "Set UAV_GEOLOC_DATA_DIR in your environment or .env file."
        )
    params = request.params
    fov_deg = float(params.get("fov_deg", 70.0))
    raw_features_path = params.get("features_path")
    features_path = ctx.resolve(str(raw_features_path)) if raw_features_path else None
    if features_path is not None and features_path.is_file():
        return GCSSceneEngine.from_geotiff_and_npz(
            map_path,
            features_path,
            fov_deg=fov_deg,
            extractor=request.extractor,
            artifacts_dir=ctx.artifacts_dir,
            split=request.split,
            source_id=source_id,
        )
    return _load_geotiff_scene(
        ctx,
        request,
        source_id,
        map_path,
        altitude_m=float(params.get("altitude_m", 80.0)),
        fov_deg=fov_deg,
    )


class SyntheticSource:
    """Procedural map that needs no files."""

    source_id = "synthetic"

    def probe(self, ctx: SourceContext) -> dict[str, Any]:
        return {
            "id": "synthetic",
            "label": "Synthetic Aerial World",
            "status": "ready",
            "hint": "Offline procedural north-up map (zero files or downloads required).",
            "defaults": {
                "map_size": 1200,
                "resolution_m": 0.5,
                "altitude_m": 80.0,
                "fov_deg": 70.0,
                "seed": 0,
            },
            "splits": list(DEFAULT_ALLOWED_SPLITS),
        }

    def load(self, ctx: SourceContext, request: SceneRequest) -> GCSSceneEngine:
        params = request.params
        return GCSSceneEngine.from_synthetic(
            map_size=int(params.get("map_size", 1200)),
            resolution_m=float(params.get("resolution_m", 0.5)),
            altitude_m=float(params.get("altitude_m", 80.0)),
            fov_deg=float(params.get("fov_deg", 70.0)),
            seed=int(params.get("seed", 0)),
            extractor=request.extractor,
            descriptors=request.descriptors,
            vlad_model_path=request.vlad_model_path,
            split=request.split,
            source_id=self.source_id,
            artifacts_dir=ctx.artifacts_dir,
        )


class SwissImageSource:
    """SWISSIMAGE pulled by position, or a local orthophoto."""

    source_id = "swissimage"

    def probe(self, ctx: SourceContext) -> dict[str, Any]:
        areas = [
            {
                "id": a.area_id,
                "split": a.split,
                "terrain": a.terrain,
                "map_year": a.map_year,
                "query_year": a.query_year,
            }
            for a in load_areas()
            if a.split in DEFAULT_ALLOWED_SPLITS
        ]
        return {**self._probe_files(ctx), "areas": areas}

    def _probe_files(self, ctx: SourceContext) -> dict[str, Any]:
        default_map = ctx.data_dir / "ornek_harita.tif"
        default_features = ctx.data_dir / "karolar.npz"
        candidates = _discover_geotiffs(ctx.data_dir)
        map_file = default_map if default_map.is_file() else (candidates[0] if candidates else None)
        if map_file is not None:
            feat_path = default_features if default_features.is_file() else None
            rel_map = (
                str(map_file.relative_to(ctx.data_dir))
                if map_file.is_relative_to(ctx.data_dir)
                else str(map_file)
            )
            rel_feat = (
                str(feat_path.relative_to(ctx.data_dir))
                if feat_path is not None and feat_path.is_relative_to(ctx.data_dir)
                else (str(feat_path) if feat_path is not None else None)
            )
            return {
                "id": "swissimage",
                "label": "SWISSIMAGE / Local Orthophoto",
                "status": "ready",
                "local_file": True,
                "hint": f"Found GeoTIFF {rel_map} under {ctx.data_dir}.",
                "defaults": {
                    "map_path": rel_map,
                    "features_path": rel_feat,
                    "altitude_m": 80.0,
                    "fov_deg": 70.0,
                },
                "splits": list(DEFAULT_ALLOWED_SPLITS),
            }
        return {
            "id": "swissimage",
            "label": "SWISSIMAGE / Local Orthophoto",
            "status": "ready",
            "local_file": False,
            "hint": "Areas are downloaded from swisstopo when they are loaded.",
            "defaults": {
                "map_path": "ornek_harita.tif",
                "features_path": "karolar.npz",
                "altitude_m": 80.0,
                "fov_deg": 70.0,
            },
            "splits": list(DEFAULT_ALLOWED_SPLITS),
        }

    def load(self, ctx: SourceContext, request: SceneRequest) -> GCSSceneEngine:
        params = request.params
        wanted = parse_area(params.get("area"))
        if wanted is not None:
            area = resolve_area(wanted, request.split, allow_test=request.allow_test)
            fetched = fetch_map_and_queries(
                area, float(params.get("resolution_m", 0.25)), ctx.data_dir
            )
            return _load_geotiff_scene(
                ctx,
                request,
                self.source_id,
                fetched.map_path,
                altitude_m=float(params.get("altitude_m", 100.0)),
                fov_deg=float(params.get("fov_deg", 70.0)),
                query_map_path=fetched.query_path,
            )
        raw_map_path = params.get("map_path")
        if not raw_map_path:
            default_map = ctx.data_dir / "ornek_harita.tif"
            candidates = _discover_geotiffs(ctx.data_dir)
            if default_map.is_file():
                raw_map_path = default_map
            elif candidates:
                raw_map_path = candidates[0]
        return _load_map_file(
            ctx, request, self.source_id, str(raw_map_path) if raw_map_path else None
        )


def _has_map(ctx: SourceContext, region: RegionSplit) -> bool:
    return all(ctx.resolve(part).is_file() for part in region.satellite_maps)


def _same_region_id(first: str, second: str) -> bool:
    """Compare region ids, where ``2`` and ``02`` are the same."""
    return first.lstrip("0") == second.lstrip("0")


class UAVVisLocSource:
    """UAV-VisLoc regions, queried with map crops or with the real UAV photos."""

    source_id = "uav_visloc"

    def __init__(self) -> None:
        # Metadata problems by CSV path, modification time and size, as Drive is slow to read.
        self._metadata_problems: dict[tuple[str, int, int], str | None] = {}

    def _photo_problem(
        self, ctx: SourceContext, dataset: UAVVisLocDataset, region: RegionSplit
    ) -> str | None:
        """Return why the real photos of a dev or val region cannot be used, or ``None``."""
        csv_path = ctx.resolve(region.metadata_csv)
        if not csv_path.is_file():
            return "metadata missing"
        if not ctx.resolve(region.flight_dir).is_dir():
            return "photos missing"
        info = csv_path.stat()
        key = (str(csv_path), info.st_mtime_ns, info.st_size)
        if key not in self._metadata_problems:
            try:
                dataset.load_flight(region)
                problem = None
            except (OSError, ValueError, IndexError) as exc:
                text = str(exc).replace(str(csv_path), csv_path.name)
                problem = text or type(exc).__name__
            self._metadata_problems[key] = problem
        return self._metadata_problems[key]

    def _describe_regions(
        self, ctx: SourceContext, dataset: UAVVisLocDataset
    ) -> list[dict[str, Any]]:
        def describe(region: RegionSplit) -> dict[str, Any]:
            return {
                "id": region.region_id,
                "split": region.split,
                "problem": None if _has_map(ctx, region) else "map missing",
                "photo_problem": self._photo_problem(ctx, dataset, region),
            }

        regions = [r for split in DEFAULT_ALLOWED_SPLITS for r in dataset.list_regions(split)]
        with ThreadPoolExecutor(max_workers=8) as pool:
            return list(pool.map(describe, regions))

    def probe(self, ctx: SourceContext) -> dict[str, Any]:
        regions: list[dict[str, Any]] = []
        ready_region: str | None = None
        ready_split: str = "dev"
        if ctx.manifest_path.is_file():
            try:
                dataset = UAVVisLocDataset.from_manifest_path(
                    data_dir=ctx.data_dir,
                    manifest_path=ctx.manifest_path,
                    verify_files=False,
                )
                regions = self._describe_regions(ctx, dataset)
                ready = next((r for r in regions if r["problem"] is None), None)
                if ready is not None:
                    ready_region, ready_split = ready["id"], ready["split"]
            except (OSError, ValueError):
                ready_region = None

        if ready_region is not None:
            return {
                "id": "uav_visloc",
                "label": "UAV-VisLoc (dev / val)",
                "status": "ready",
                "hint": f"Region {ready_region} ({ready_split}) ready under {ctx.data_dir}.",
                "regions": regions,
                "defaults": {
                    "split": ready_split,
                    "region_id": ready_region,
                    "num_frames": 40,
                },
                "splits": list(DEFAULT_ALLOWED_SPLITS),
            }
        return {
            "id": "uav_visloc",
            "label": "UAV-VisLoc (dev / val)",
            "status": "missing_files",
            "hint": (
                "Download UAV-VisLoc regions into UAV_GEOLOC_DATA_DIR/uav_visloc/<id>/ "
                "(only dev and val splits are exposed; test split is locked)."
            ),
            "regions": regions,
            "defaults": {
                "split": "dev",
                "region_id": "01",
                "num_frames": 40,
            },
            "splits": list(DEFAULT_ALLOWED_SPLITS),
        }

    def load(self, ctx: SourceContext, request: SceneRequest) -> GCSSceneEngine:
        params = request.params
        mode = str(params.get("query_frames", "map_crops"))
        if mode not in QUERY_FRAME_MODES:
            raise ValueError(f"query_frames must be one of {QUERY_FRAME_MODES}, got {mode!r}")
        manifest_raw = params.get("manifest_path")
        dataset = UAVVisLocDataset.from_manifest_path(
            data_dir=ctx.data_dir,
            manifest_path=ctx.resolve(str(manifest_raw)) if manifest_raw else ctx.manifest_path,
            verify_files=False,
        )
        region = self._select_region(ctx, request, dataset, real_photos=mode == "real")
        map_path, *more_parts = (ctx.resolve(part) for part in region.satellite_maps)
        absent = [path for path in (map_path, *more_parts) if not path.is_file()]
        if absent:
            raise FileNotFoundError(
                f"UAV-VisLoc satellite map not found: {absent[0]}. "
                "Set UAV_GEOLOC_DATA_DIR in your environment or .env file."
            )
        if mode == "map_crops":
            altitude_m = params.get("altitude_m")
            if altitude_m is None:
                # The same tiles as with real photos, so cached features are shared too.
                recorded = mean_flight_altitude_m(
                    ctx.resolve(region.metadata_csv),
                    ctx.resolve(region.flight_dir),
                    region.ground_elevation_m,
                )
                altitude_m = recorded if recorded is not None else 80.0
            return _load_geotiff_scene(
                ctx,
                request,
                self.source_id,
                map_path,
                altitude_m=float(altitude_m),
                fov_deg=float(params.get("fov_deg", region.camera.fov_deg)),
                more_map_parts=more_parts,
            )

        flight = dataset.load_flight(region, allow_test=request.allow_test)
        frame_dir = ctx.resolve(region.flight_dir)
        present = set(os.listdir(frame_dir)) if frame_dir.is_dir() else set()
        frames = [f for f in flight.frames if f.image_path.name in present]
        if not frames:
            raise FileNotFoundError(f"No UAV-VisLoc frames found in {frame_dir}")
        # Tiles are sized to the mean footprint of the flight.
        return _load_geotiff_scene(
            ctx,
            request,
            self.source_id,
            map_path,
            altitude_m=math.fsum(f.altitude_m for f in frames) / len(frames),
            fov_deg=region.camera.fov_deg,
            frames=frames,
            more_map_parts=more_parts,
        )

    def _select_region(
        self,
        ctx: SourceContext,
        request: SceneRequest,
        dataset: UAVVisLocDataset,
        *,
        real_photos: bool,
    ) -> RegionSplit:
        """Return the requested region, or the first one of the split that can be loaded."""
        split = request.split
        regions = dataset.list_regions(split, allow_test=request.allow_test)
        if not regions:
            raise ValueError(f"No UAV-VisLoc regions found for split {split!r}")
        requested_id = request.params.get("region_id")
        if requested_id is None:
            present = [r for r in regions if _has_map(ctx, r)]
            if real_photos and split in DEFAULT_ALLOWED_SPLITS:
                usable = (r for r in present if self._photo_problem(ctx, dataset, r) is None)
                present = [*usable, *present]
            return present[0] if present else regions[0]
        for region in regions:
            if _same_region_id(region.region_id, str(requested_id).strip()):
                return region
        raise ValueError(
            f"UAV-VisLoc region {requested_id!r} not found in split {split!r}. "
            f"Its regions are: {', '.join(r.region_id for r in regions)}"
        )


class CustomGeoTiffSource:
    """Any UTM GeoTIFF chosen by path."""

    source_id = "custom_geotiff"

    def probe(self, ctx: SourceContext) -> dict[str, Any]:
        candidates = _discover_geotiffs(ctx.data_dir)
        if candidates:
            sample_path = candidates[0]
            rel_map = (
                str(sample_path.relative_to(ctx.data_dir))
                if sample_path.is_relative_to(ctx.data_dir)
                else str(sample_path)
            )
            return {
                "id": "custom_geotiff",
                "label": "Custom UTM GeoTIFF",
                "status": "ready",
                "hint": f"Pass any UTM GeoTIFF path (detected {rel_map}).",
                "defaults": {
                    "map_path": rel_map,
                    "features_path": None,
                    "altitude_m": 80.0,
                    "fov_deg": 70.0,
                },
                "splits": list(DEFAULT_ALLOWED_SPLITS),
            }
        return {
            "id": "custom_geotiff",
            "label": "Custom UTM GeoTIFF",
            "status": "missing_files",
            "hint": (
                "Provide map_path (UTM GeoTIFF) and optional features_path (.npz) "
                "under UAV_GEOLOC_DATA_DIR or via an absolute path."
            ),
            "defaults": {
                "map_path": "",
                "features_path": None,
                "altitude_m": 80.0,
                "fov_deg": 70.0,
            },
            "splits": list(DEFAULT_ALLOWED_SPLITS),
        }

    def load(self, ctx: SourceContext, request: SceneRequest) -> GCSSceneEngine:
        raw_map_path = request.params.get("map_path")
        return _load_map_file(
            ctx, request, self.source_id, str(raw_map_path) if raw_map_path else None
        )


def default_adapters() -> tuple[DataSourceAdapter, ...]:
    """Return the built-in data sources in GUI order."""
    return (SyntheticSource(), SwissImageSource(), UAVVisLocSource(), CustomGeoTiffSource())


class DataSourceRegistry:
    """Lists data sources and loads scenes through their adapters."""

    def __init__(
        self,
        *,
        data_dir: Path = Path("data"),
        artifacts_dir: Path | None = None,
        manifest_path: Path = DEFAULT_MANIFEST_PATH,
        cache_dir: Path | None = None,
        map_cache_dir: Path | None = None,
        adapters: Sequence[DataSourceAdapter] | None = None,
    ) -> None:
        self.context = SourceContext(
            data_dir=Path(data_dir),
            artifacts_dir=Path(artifacts_dir) if artifacts_dir is not None else None,
            cache_dir=Path(cache_dir) if cache_dir is not None else None,
            map_cache_dir=Path(map_cache_dir) if map_cache_dir is not None else None,
            manifest_path=Path(manifest_path),
        )
        self._adapters: dict[str, DataSourceAdapter] = {}
        for adapter in adapters if adapters is not None else default_adapters():
            if adapter.source_id in self._adapters:
                raise ValueError(f"Duplicate data source {adapter.source_id!r}")
            self._adapters[adapter.source_id] = adapter

    def _adapter(self, source_id: str) -> DataSourceAdapter:
        if source_id not in self._adapters:
            raise ValueError(
                f"Unknown data source {source_id!r}; expected one of {tuple(self._adapters)}"
            )
        return self._adapters[source_id]

    def list_sources(self) -> list[dict[str, Any]]:
        """Report readiness, setup hints, defaults, and allowed splits for all sources."""
        return [adapter.probe(self.context) for adapter in self._adapters.values()]

    def get_source_info(self, source_id: str) -> dict[str, Any]:
        """Return metadata entry for a single registered data source."""
        return self._adapter(source_id).probe(self.context)

    def load_scene(
        self,
        source: str,
        *,
        params: dict[str, Any] | None = None,
        descriptors: Sequence[str] | None = None,
        use_stub: bool = True,
        allow_test: bool = False,
        extractor: ExtractorFn | None = None,
    ) -> GCSSceneEngine:
        """Load a ``GCSSceneEngine`` for ``source`` with strict test-split protection."""
        adapter = self._adapter(source)
        cfg = dict(params) if params is not None else {}
        split = str(cfg.get("split", "dev"))
        if split not in _ALL_SPLITS:
            raise ValueError(f"split must be one of {_ALL_SPLITS}, got {split!r}")
        if split == "test" and not allow_test:
            raise TestSplitAccessError(
                "Access to held-out 'test' split is locked by default. "
                "Use 'dev' or 'val', or pass allow_test=True explicitly."
            )
        if extractor is None and use_stub:
            extractor = make_offline_stub_extractor()
        vlad_model_raw = cfg.get("vlad_model_path")
        request = SceneRequest(
            params=cfg,
            split=split,
            descriptors=descriptors,
            extractor=extractor,
            vlad_model_path=self.context.resolve(str(vlad_model_raw)) if vlad_model_raw else None,
            allow_test=allow_test,
        )
        return adapter.load(self.context, request)
