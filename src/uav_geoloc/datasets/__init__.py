"""Dataset adapter registry."""

from __future__ import annotations

from pathlib import Path

from uav_geoloc.config import DatasetConfig
from uav_geoloc.datasets.base import DatasetAdapter, DatasetScene, QueryFrame
from uav_geoloc.datasets.satloc import SatLocDatasetAdapter
from uav_geoloc.datasets.swissimage import SwissImageDatasetAdapter
from uav_geoloc.datasets.synthetic import SyntheticDatasetAdapter
from uav_geoloc.datasets.uav_visloc import UAVVisLocDatasetAdapter

ADAPTERS: dict[str, DatasetAdapter] = {
    "synthetic": SyntheticDatasetAdapter(),
    "swissimage": SwissImageDatasetAdapter(),
    "uav_visloc": UAVVisLocDatasetAdapter(),
    "satloc": SatLocDatasetAdapter(),
}


def load_dataset(
    cfg: DatasetConfig, data_dir: Path, seed: int, *, allow_test: bool = False
) -> DatasetScene:
    """Load a dataset scene by ``cfg.name``. Held-out data needs ``allow_test=True``."""
    adapter = ADAPTERS.get(cfg.name)
    if adapter is None:
        supported = ", ".join(sorted(ADAPTERS))
        raise ValueError(f"Unknown dataset {cfg.name!r}; supported datasets: {supported}")
    return adapter.load(cfg, data_dir=data_dir, seed=seed, allow_test=allow_test)


__all__ = [
    "ADAPTERS",
    "DatasetAdapter",
    "DatasetScene",
    "QueryFrame",
    "SatLocDatasetAdapter",
    "SwissImageDatasetAdapter",
    "SyntheticDatasetAdapter",
    "UAVVisLocDatasetAdapter",
    "load_dataset",
]
