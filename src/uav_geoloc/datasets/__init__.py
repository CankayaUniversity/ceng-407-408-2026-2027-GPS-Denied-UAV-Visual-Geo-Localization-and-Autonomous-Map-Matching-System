"""Dataset adapter registry."""

from __future__ import annotations

from pathlib import Path

from uav_geoloc.config import DatasetConfig
from uav_geoloc.datasets.base import DatasetAdapter, DatasetScene, QueryFrame
from uav_geoloc.datasets.swissimage import SwissImageDatasetAdapter
from uav_geoloc.datasets.synthetic import SyntheticDatasetAdapter

ADAPTERS: dict[str, DatasetAdapter] = {
    "synthetic": SyntheticDatasetAdapter(),
    "swissimage": SwissImageDatasetAdapter(),
}


def load_dataset(cfg: DatasetConfig, data_dir: Path, seed: int) -> DatasetScene:
    """Resolve and load a dataset scene by ``cfg.name``."""
    adapter = ADAPTERS.get(cfg.name)
    if adapter is None:
        supported = ", ".join(sorted(ADAPTERS))
        raise ValueError(f"Unknown dataset {cfg.name!r}; supported datasets: {supported}")
    return adapter.load(cfg, data_dir=data_dir, seed=seed)


__all__ = [
    "ADAPTERS",
    "DatasetAdapter",
    "DatasetScene",
    "QueryFrame",
    "SwissImageDatasetAdapter",
    "SyntheticDatasetAdapter",
    "load_dataset",
]
