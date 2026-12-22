"""Deterministic baseline for fast tests of code that runs baselines. Not a real method."""

from __future__ import annotations

import zlib

from uav_geoloc.baselines.base import BaselinePrediction, BaselineQuery, BaselineSpec

STUB_SPEC = BaselineSpec(
    id="stub_baseline",
    name="Stub (tests only)",
    citation="No publication; deterministic test stub",
    family="retrieval_only",
    execution_tier="local",
    estimates_heading=False,
    estimates_altitude=False,
)


class StubBaseline:
    """Picks a candidate tile from a checksum of the frame and seed."""

    spec = STUB_SPEC

    def localize(self, query: BaselineQuery) -> BaselinePrediction:
        tiles = query.candidate_tiles()
        if not tiles:
            return BaselinePrediction(
                self.spec.id, "rejected", 0.0, message="no map tile in search radius"
            )
        tile = tiles[(zlib.crc32(query.image.tobytes()) + query.seed) % len(tiles)]
        return BaselinePrediction(
            self.spec.id, "accepted", 0.0, x=tile.x, y=tile.y, confidence=0.5, message="ok"
        )
