"""Shared contract for localization baselines.

Every method gets the same frozen :class:`BaselineQuery` and returns a
:class:`BaselinePrediction`. Ground truth is never part of the query; it is only added when a
prediction is turned into a ``FrameEvaluationRecord`` for scoring.
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from typing import Literal, Protocol, get_args

import numpy as np

from uav_geoloc.evaluation import FrameEvaluationRecord
from uav_geoloc.tiling import Tile, tiles_touching_circle

BaselineFamily = Literal["coarse_to_fine", "direct_heatmap", "retrieval_only", "classical"]
ExecutionTier = Literal["local", "colab_heavy"]
PredictionStatus = Literal["accepted", "rejected"]

FAMILIES: tuple[str, ...] = get_args(BaselineFamily)
EXECUTION_TIERS: tuple[str, ...] = get_args(ExecutionTier)


def _read_only_rgb(image: np.ndarray, name: str) -> np.ndarray:
    """Return a view of ``image`` that adapters cannot write through."""
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError(f"{name} must be HxWx3 uint8, got {image.shape} {image.dtype}")
    view = image.view()
    view.setflags(write=False)
    return view


@dataclass(frozen=True)
class BaselineSpec:
    """Catalog metadata of one method.

    ``optional_packages`` are import names. ``required_dir_env`` names an environment variable
    that must point to a separately licensed code checkout.
    """

    id: str
    name: str
    citation: str
    family: BaselineFamily
    execution_tier: ExecutionTier
    optional_packages: tuple[str, ...] = ()
    required_dir_env: str | None = None
    estimates_heading: bool = True
    estimates_altitude: bool = True
    estimates_error_radius: bool = False

    def __post_init__(self) -> None:
        if not self.id or not self.id.replace("_", "").isalnum() or self.id != self.id.lower():
            raise ValueError(f"id must be lowercase snake_case, got {self.id!r}")
        if not self.name.strip() or not self.citation.strip():
            raise ValueError(f"Baseline {self.id!r} needs a name and a citation")
        if self.family not in FAMILIES:
            raise ValueError(f"family must be one of {FAMILIES}, got {self.family!r}")
        if self.execution_tier not in EXECUTION_TIERS:
            raise ValueError(
                f"execution_tier must be one of {EXECUTION_TIERS}, got {self.execution_tier!r}"
            )

    def missing_packages(self) -> tuple[str, ...]:
        """Return optional packages that are not installed, without importing them."""
        return tuple(name for name in self.optional_packages if find_spec(name) is None)

    def has_required_dir(self) -> bool:
        """Return whether the checkout named by ``required_dir_env``, if any, exists."""
        if self.required_dir_env is None:
            return True
        raw = os.environ.get(self.required_dir_env)
        return bool(raw) and Path(str(raw)).is_dir()


@dataclass(frozen=True, eq=False)
class BaselineMap:
    """Reference map shared by all queries. Adapters may cache features per instance."""

    image: np.ndarray
    transform: tuple[float, ...]
    tiles: tuple[Tile, ...]
    epsg: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "image", _read_only_rgb(self.image, "map image"))
        object.__setattr__(self, "tiles", tuple(self.tiles))
        if len(self.transform) != 6:
            raise ValueError("transform must be a 6-element affine tuple (a, b, c, d, e, f)")
        if not self.tiles:
            raise ValueError("tiles must be non-empty")

    @property
    def resolution_m(self) -> float:
        """Ground size of one map pixel in metres."""
        return math.hypot(self.transform[0], self.transform[3])

    def crop(self, tile: Tile) -> np.ndarray:
        """Return the read-only map crop of ``tile``."""
        return self.image[tile.row : tile.row + tile.size, tile.col : tile.col + tile.size]


@dataclass(frozen=True, eq=False)
class BaselineQuery:
    """One (already perturbed) UAV frame with the telemetry every method is allowed to use."""

    image: np.ndarray
    heading_deg: float
    altitude_m: float
    fov_deg: float
    map: BaselineMap
    prior_xy: tuple[float, float] | None = None
    search_radius_m: float | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "image", _read_only_rgb(self.image.copy(), "query image"))
        if not math.isfinite(self.heading_deg):
            raise ValueError(f"heading_deg must be finite, got {self.heading_deg!r}")
        if not (math.isfinite(self.altitude_m) and self.altitude_m > 0.0):
            raise ValueError(f"altitude_m must be positive, got {self.altitude_m!r}")
        if not 0.0 < self.fov_deg < 180.0:
            raise ValueError(f"fov_deg must be within (0, 180), got {self.fov_deg!r}")
        if self.search_radius_m is not None:
            if self.prior_xy is None:
                raise ValueError("search_radius_m needs prior_xy")
            if not (math.isfinite(self.search_radius_m) and self.search_radius_m > 0.0):
                raise ValueError(f"search_radius_m must be positive, got {self.search_radius_m!r}")

    def candidate_tiles(self) -> tuple[Tile, ...]:
        """Return map tiles that touch the search circle (all tiles without one)."""
        if self.prior_xy is None or self.search_radius_m is None:
            return self.map.tiles
        tiles = self.map.tiles
        touching = tiles_touching_circle(
            np.array([(t.x, t.y) for t in tiles], dtype=np.float64),
            np.array([t.side_m for t in tiles], dtype=np.float64),
            self.prior_xy,
            self.search_radius_m,
        )
        return tuple(t for t, chosen in zip(tiles, touching, strict=True) if chosen)


@dataclass(frozen=True)
class BaselinePrediction:
    """Uniform output. Values a method cannot estimate are ``None``, never copied telemetry.

    ``elapsed_s`` covers one query and excludes reference features that can be computed offline.
    """

    baseline_id: str
    status: PredictionStatus
    elapsed_s: float
    x: float | None = None
    y: float | None = None
    heading_deg: float | None = None
    altitude_m: float | None = None
    confidence: float | None = None
    error_radius_m: float | None = None
    match_count: int | None = None
    inlier_count: int | None = None
    message: str = ""

    def __post_init__(self) -> None:
        if not (math.isfinite(self.elapsed_s) and self.elapsed_s >= 0.0):
            raise ValueError(f"elapsed_s must be finite and >= 0, got {self.elapsed_s!r}")
        pose = (self.x, self.y, self.heading_deg, self.altitude_m)
        if any(value is not None and not math.isfinite(value) for value in pose):
            raise ValueError(f"Pose values must be finite, got {pose}")
        if self.status == "accepted":
            if self.x is None or self.y is None:
                raise ValueError("An accepted prediction needs x and y")
        elif self.status == "rejected":
            if any(value is not None for value in (*pose, self.error_radius_m)):
                raise ValueError("A rejected prediction must not carry a pose or error radius")
        else:
            raise ValueError(f"Unknown prediction status {self.status!r}")

    @property
    def accepted(self) -> bool:
        return self.status == "accepted"

    def to_record(
        self,
        *,
        frame_id: str,
        flight_id: str,
        truth_x: float,
        truth_y: float,
        truth_heading_deg: float,
        truth_altitude_m: float,
        terrain: str | None = None,
        condition: str | None = None,
        search_radius_m: float | None = None,
    ) -> FrameEvaluationRecord:
        """Attach ground truth for scoring with ``uav_geoloc.evaluation``."""
        return FrameEvaluationRecord(
            frame_id=frame_id,
            flight_id=flight_id,
            truth_x=truth_x,
            truth_y=truth_y,
            truth_heading_deg=truth_heading_deg,
            truth_altitude_m=truth_altitude_m,
            pred_x=self.x,
            pred_y=self.y,
            pred_heading_deg=self.heading_deg,
            pred_altitude_m=self.altitude_m,
            confidence=self.confidence,
            error_radius_m=self.error_radius_m,
            runtime_s=self.elapsed_s,
            terrain=terrain,
            condition=condition,
            search_radius_m=search_radius_m,
        )


class BaselineAdapter(Protocol):
    """Interface implemented by every runnable baseline."""

    @property
    def spec(self) -> BaselineSpec: ...

    def localize(self, query: BaselineQuery) -> BaselinePrediction:
        """Localize one frame. Must not keep state that changes later predictions."""
        ...


def tile_images(reference: BaselineMap, tiles: Sequence[Tile]) -> list[np.ndarray]:
    """Return map crops for ``tiles``."""
    return [reference.crop(tile) for tile in tiles]
