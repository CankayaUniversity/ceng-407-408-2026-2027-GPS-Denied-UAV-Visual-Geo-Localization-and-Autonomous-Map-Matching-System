"""UAV-VisLoc dataset adapter bridging UAVVisLocDataset to DatasetScene."""

from __future__ import annotations

from pathlib import Path

from uav_geoloc.config import DatasetConfig
from uav_geoloc.data import UAVVisLocDataset
from uav_geoloc.datasets.base import DatasetScene
from uav_geoloc.datasets.flight_scene import scene_from_flight

DEFAULT_MANIFEST_PATH = Path(__file__).resolve().parents[3] / "configs" / "uav_visloc_splits.yaml"


class UAVVisLocDatasetAdapter:
    """Loads a UAV-VisLoc split region as a ``DatasetScene`` with test-split protection."""

    def load(
        self,
        cfg: DatasetConfig,
        data_dir: Path,
        seed: int,
        *,
        allow_test: bool = False,
    ) -> DatasetScene:
        del seed  # UAV-VisLoc frames are deterministic sequential flights
        if cfg.map_path is None:
            manifest_path = DEFAULT_MANIFEST_PATH
        else:
            raw_path = Path(cfg.map_path)
            manifest_path = raw_path if raw_path.is_absolute() else data_dir / raw_path
        dataset = UAVVisLocDataset.from_manifest_path(
            data_dir=data_dir,
            manifest_path=manifest_path,
            verify_files=True,
            allow_missing_frames=cfg.allow_missing_frames,
        )
        regions = dataset.list_regions(cfg.split, allow_test=allow_test)
        if not regions:
            raise ValueError(f"No UAV-VisLoc regions found for split {cfg.split!r}")

        return scene_from_flight(dataset.load_flight(regions[0], allow_test=allow_test), cfg)
