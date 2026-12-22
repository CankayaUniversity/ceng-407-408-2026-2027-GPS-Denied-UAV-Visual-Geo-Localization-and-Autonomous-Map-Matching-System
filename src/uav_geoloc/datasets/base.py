"""Common dataset interfaces for map-based UAV retrieval experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from uav_geoloc.config import DatasetConfig
from uav_geoloc.tiling import Tile


@dataclass(frozen=True)
class QueryFrame:
    """Single nadir UAV query frame with ground-truth pose in metric coordinates."""

    image: np.ndarray
    x: float
    y: float
    heading_deg: float
    altitude_m: float
    footprint_m: float


@dataclass(frozen=True)
class DatasetScene:
    """Reference map, its metric tiles, and query frames for a single evaluation scene."""

    name: str
    split: str
    map_image: np.ndarray
    transform: tuple[float, ...]
    epsg: int | None
    tiles: list[Tile]
    queries: list[QueryFrame]
    footprint_m: float
    metadata: dict[str, Any] = field(default_factory=dict)  # recorded in results.json


class DatasetAdapter(Protocol):
    """Protocol implemented by all dataset adapters (synthetic, SWISSIMAGE, etc.)."""

    def load(
        self, cfg: DatasetConfig, data_dir: Path, seed: int, *, allow_test: bool = False
    ) -> DatasetScene:
        """Load the reference map, build tiles, and return query frames with ground truth."""
        ...
