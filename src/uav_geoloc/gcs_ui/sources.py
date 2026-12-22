"""Data source discovery and test-split-protected scene loading for the GCS web UI."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from uav_geoloc.data import TestSplitAccessError, UAVVisLocDataset
from uav_geoloc.datasets.uav_visloc import DEFAULT_MANIFEST_PATH
from uav_geoloc.gcs_ui.engine import (
    ExtractorFn,
    GCSSceneEngine,
    make_offline_stub_extractor,
)

DEFAULT_ALLOWED_SPLITS: tuple[str, ...] = ("dev", "val")
VALID_SOURCE_IDS: tuple[str, ...] = ("synthetic", "swissimage", "uav_visloc", "custom_geotiff")
_ALL_SPLITS: tuple[str, ...] = ("dev", "val", "test")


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


class DataSourceRegistry:
    """Discovers available local map sources and loads ``GCSSceneEngine`` instances."""

    def __init__(
        self,
        *,
        data_dir: Path = Path("data"),
        artifacts_dir: Path | None = None,
        manifest_path: Path = DEFAULT_MANIFEST_PATH,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.artifacts_dir = Path(artifacts_dir) if artifacts_dir is not None else None
        self.manifest_path = Path(manifest_path)

    def _resolve_path(self, raw: str | Path) -> Path:
        path = Path(raw)
        return path if path.is_absolute() else self.data_dir / path

    def _probe_swissimage(self) -> dict[str, Any]:
        default_map = self.data_dir / "ornek_harita.tif"
        default_features = self.data_dir / "karolar.npz"
        candidates = _discover_geotiffs(self.data_dir)
        map_file = default_map if default_map.is_file() else (candidates[0] if candidates else None)
        if map_file is not None:
            feat_path = default_features if default_features.is_file() else None
            rel_map = (
                str(map_file.relative_to(self.data_dir))
                if map_file.is_relative_to(self.data_dir)
                else str(map_file)
            )
            rel_feat = (
                str(feat_path.relative_to(self.data_dir))
                if feat_path is not None and feat_path.is_relative_to(self.data_dir)
                else (str(feat_path) if feat_path is not None else None)
            )
            return {
                "id": "swissimage",
                "label": "SWISSIMAGE / Local Orthophoto",
                "status": "ready",
                "hint": f"Found GeoTIFF {rel_map} under {self.data_dir}.",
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
            "status": "missing_files",
            "hint": (
                "Place a UTM GeoTIFF (e.g. ornek_harita.tif) and optional karolar.npz under "
                "UAV_GEOLOC_DATA_DIR (or swissimage/)."
            ),
            "defaults": {
                "map_path": "ornek_harita.tif",
                "features_path": "karolar.npz",
                "altitude_m": 80.0,
                "fov_deg": 70.0,
            },
            "splits": list(DEFAULT_ALLOWED_SPLITS),
        }

    def _probe_uav_visloc(self) -> dict[str, Any]:
        ready_region: str | None = None
        ready_split: str = "dev"
        if self.manifest_path.is_file():
            try:
                dataset = UAVVisLocDataset.from_manifest_path(
                    data_dir=self.data_dir,
                    manifest_path=self.manifest_path,
                    verify_files=False,
                )
                for split in DEFAULT_ALLOWED_SPLITS:
                    for region in dataset.list_regions(split, allow_test=False):
                        if self._resolve_path(region.satellite_map).is_file():
                            ready_region = region.region_id
                            ready_split = split
                            break
                    if ready_region is not None:
                        break
            except (OSError, ValueError):
                ready_region = None

        if ready_region is not None:
            return {
                "id": "uav_visloc",
                "label": "UAV-VisLoc (dev / val)",
                "status": "ready",
                "hint": f"Region {ready_region} ({ready_split}) ready under {self.data_dir}.",
                "defaults": {
                    "split": ready_split,
                    "region_id": ready_region,
                    "num_frames": 40,
                    "fov_deg": 73.7,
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
            "defaults": {
                "split": "dev",
                "region_id": "01",
                "num_frames": 40,
                "fov_deg": 73.7,
            },
            "splits": list(DEFAULT_ALLOWED_SPLITS),
        }

    def _probe_custom_geotiff(self) -> dict[str, Any]:
        candidates = _discover_geotiffs(self.data_dir)
        if candidates:
            sample_path = candidates[0]
            rel_map = (
                str(sample_path.relative_to(self.data_dir))
                if sample_path.is_relative_to(self.data_dir)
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

    def list_sources(self) -> list[dict[str, Any]]:
        """Report readiness, setup hints, defaults, and allowed splits for all sources."""
        synthetic_entry: dict[str, Any] = {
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
        return [
            synthetic_entry,
            self._probe_swissimage(),
            self._probe_uav_visloc(),
            self._probe_custom_geotiff(),
        ]

    def get_source_info(self, source_id: str) -> dict[str, Any]:
        """Return metadata entry for a single registered data source."""
        for item in self.list_sources():
            if item["id"] == source_id:
                return item
        raise ValueError(f"Unknown data source {source_id!r}; expected one of {VALID_SOURCE_IDS}")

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
        if source not in VALID_SOURCE_IDS:
            raise ValueError(f"Unknown data source {source!r}; expected one of {VALID_SOURCE_IDS}")

        cfg = dict(params) if params is not None else {}
        split = str(cfg.get("split", "dev"))
        if split not in _ALL_SPLITS:
            raise ValueError(f"split must be one of {_ALL_SPLITS}, got {split!r}")
        if split == "test" and not allow_test:
            raise TestSplitAccessError(
                "Access to held-out 'test' split is locked by default. "
                "Use 'dev' or 'val', or pass allow_test=True explicitly."
            )

        active_ext: ExtractorFn | None = (
            extractor
            if extractor is not None
            else (make_offline_stub_extractor() if use_stub else None)
        )
        vlad_model_raw = cfg.get("vlad_model_path")
        vlad_model_path = self._resolve_path(str(vlad_model_raw)) if vlad_model_raw else None

        if source == "synthetic":
            return GCSSceneEngine.from_synthetic(
                map_size=int(cfg.get("map_size", 1200)),
                resolution_m=float(cfg.get("resolution_m", 0.5)),
                altitude_m=float(cfg.get("altitude_m", 80.0)),
                fov_deg=float(cfg.get("fov_deg", 70.0)),
                seed=int(cfg.get("seed", 0)),
                extractor=active_ext,
                descriptors=descriptors,
                vlad_model_path=vlad_model_path,
                split=split,
                source_id="synthetic",
                artifacts_dir=self.artifacts_dir,
            )

        if source == "uav_visloc":
            manifest_raw = cfg.get("manifest_path")
            manifest = self._resolve_path(str(manifest_raw)) if manifest_raw else self.manifest_path
            dataset = UAVVisLocDataset.from_manifest_path(
                data_dir=self.data_dir,
                manifest_path=manifest,
                verify_files=False,
            )
            regions = dataset.list_regions(split, allow_test=allow_test)
            if not regions:
                raise ValueError(f"No UAV-VisLoc regions found for split {split!r}")
            requested_id = cfg.get("region_id")
            if requested_id is not None:
                region = next((r for r in regions if r.region_id == str(requested_id)), None)
                if region is None:
                    raise ValueError(
                        f"UAV-VisLoc region {requested_id!r} not found in split {split!r}"
                    )
            else:
                region = regions[0]
            sat_map_path = self._resolve_path(region.satellite_map)
            if not sat_map_path.is_file():
                raise FileNotFoundError(
                    f"UAV-VisLoc satellite map not found: {sat_map_path}. "
                    "Set UAV_GEOLOC_DATA_DIR in your environment or .env file."
                )
            return GCSSceneEngine.from_geotiff(
                sat_map_path,
                altitude_m=float(cfg.get("altitude_m", 80.0)),
                fov_deg=float(cfg.get("fov_deg", region.camera.fov_deg)),
                tile_overlap=float(cfg.get("tile_overlap", 0.5)),
                descriptors=descriptors,
                extractor=active_ext,
                seed=int(cfg.get("seed", 0)),
                vlad_model_path=vlad_model_path,
                artifacts_dir=self.artifacts_dir,
                split=split,
                source_id="uav_visloc",
            )

        # swissimage or custom_geotiff
        raw_map_path = cfg.get("map_path")
        if source == "swissimage" and not raw_map_path:
            default_map = self.data_dir / "ornek_harita.tif"
            candidates = _discover_geotiffs(self.data_dir)
            if default_map.is_file():
                raw_map_path = str(default_map)
            elif candidates:
                raw_map_path = str(candidates[0])
        if not raw_map_path:
            raise ValueError(f"{source} requires 'map_path' in params")

        map_path = self._resolve_path(str(raw_map_path))
        if not map_path.is_file():
            raise FileNotFoundError(
                f"Map file not found: {map_path}. "
                "Set UAV_GEOLOC_DATA_DIR in your environment or .env file."
            )

        raw_features_path = cfg.get("features_path")
        features_path: Path | None = (
            self._resolve_path(str(raw_features_path)) if raw_features_path else None
        )
        if features_path is not None and features_path.is_file():
            return GCSSceneEngine.from_geotiff_and_npz(
                map_path,
                features_path,
                fov_deg=float(cfg.get("fov_deg", 70.0)),
                extractor=active_ext,
                artifacts_dir=self.artifacts_dir,
                split=split,
                source_id=source,
            )

        return GCSSceneEngine.from_geotiff(
            map_path,
            altitude_m=float(cfg.get("altitude_m", 80.0)),
            fov_deg=float(cfg.get("fov_deg", 70.0)),
            tile_overlap=float(cfg.get("tile_overlap", 0.5)),
            descriptors=descriptors,
            extractor=active_ext,
            seed=int(cfg.get("seed", 0)),
            vlad_model_path=vlad_model_path,
            artifacts_dir=self.artifacts_dir,
            split=split,
            source_id=source,
        )
