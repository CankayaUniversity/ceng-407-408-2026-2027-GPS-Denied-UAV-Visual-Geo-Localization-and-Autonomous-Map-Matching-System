"""AnyLoc-style retrieval-only baseline: DINOv2 + VLAD, answering with the best tile centre."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from uav_geoloc.baselines.base import (
    BaselineMap,
    BaselinePrediction,
    BaselineQuery,
    BaselineSpec,
    tile_images,
)
from uav_geoloc.retrieval import FaissTileIndex, preprocess_query

ANYLOC_SPEC = BaselineSpec(
    id="anyloc_vlad",
    name="AnyLoc (DINOv2 + VLAD)",
    citation="Keetha et al., 2023",
    family="retrieval_only",
    execution_tier="local",
    optional_packages=("torch",),
    estimates_heading=False,
    estimates_altitude=False,
)

ExtractorFn = Callable[[list[np.ndarray]], dict[str, np.ndarray]]


class AnyLocVladBaseline:
    """Retrieves the most similar tile by VLAD descriptor.

    Pass either an ``extractor`` returning a ``"vlad"`` entry, or ``vlad_model_path``: a VLAD model
    fitted on the ``dev`` split. The DINOv2 weights are only loaded on the first query.
    """

    spec = ANYLOC_SPEC

    def __init__(
        self,
        *,
        extractor: ExtractorFn | None = None,
        vlad_model_path: Path | None = None,
        batch_size: int = 16,
    ) -> None:
        if (extractor is None) == (vlad_model_path is None):
            raise ValueError("Pass exactly one of extractor or vlad_model_path")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size!r}")
        self._extractor = extractor
        self._vlad_model_path = vlad_model_path
        self._batch_size = batch_size
        self._cached: tuple[BaselineMap, FaissTileIndex] | None = None

    def _describe(self, images: list[np.ndarray]) -> np.ndarray:
        if self._extractor is None:
            from uav_geoloc.features import DinoV2Extractor

            self._extractor = DinoV2Extractor(vlad=self._vlad_model_path)
        parts = [
            self._extractor(images[i : i + self._batch_size])["vlad"]
            for i in range(0, len(images), self._batch_size)
        ]
        return np.concatenate(parts, axis=0)

    def _index(self, reference: BaselineMap) -> FaissTileIndex:
        if self._cached is None or self._cached[0] is not reference:
            descriptors = self._describe(tile_images(reference, reference.tiles))
            index = FaissTileIndex.build(descriptors, reference.tiles, descriptor_name="vlad")
            self._cached = (reference, index)
        return self._cached[1]

    def localize(self, query: BaselineQuery) -> BaselinePrediction:
        index = self._index(query.map)
        start = time.perf_counter()
        aligned = preprocess_query(
            query.image,
            query.heading_deg,
            altitude_m=query.altitude_m,
            fov_deg=query.fov_deg,
            tile_resolution_m=query.map.resolution_m,
            output_size=query.map.tiles[0].size,
        )
        matches = index.search(
            self._describe([aligned]),
            k=1,
            prior_xy=query.prior_xy,
            search_radius_m=query.search_radius_m,
        )
        elapsed_s = time.perf_counter() - start
        if not matches:
            return BaselinePrediction(
                self.spec.id, "rejected", elapsed_s, message="no map tile in search radius"
            )
        best = matches[0]
        return BaselinePrediction(
            self.spec.id,
            "accepted",
            elapsed_s,
            x=best.tile.x,
            y=best.tile.y,
            confidence=min(1.0, max(0.0, best.score)),
            message="ok",
        )
