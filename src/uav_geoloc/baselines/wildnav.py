"""WildNav baseline (Gurgu et al., 2022, arXiv:2210.09727).

Re-implements the procedure of the reference code, https://github.com/TIERS/wildnav (BSD-3-Clause):

1. match the drone image against every reference image, resized to a longest side of 800 px;
2. with at least 4 matches, fit a homography with RANSAC (5 px threshold);
3. choose the reference image with the most matches, counted before RANSAC;
4. report the centroid of the projected image outline, unless it falls outside that reference image.

There is no confidence threshold: a wrong match is still reported. ``confidence`` holds the inlier
ratio for analysis only.

Reference matcher settings: SuperPoint (keypoint threshold 0.01, NMS radius 4, no keypoint limit)
and SuperGlue (outdoor weights, 20 Sinkhorn iterations, match threshold 0.5).

Differences from the reference, to state with any result:

- SuperGlue is replaced by LightGlue (optional ``lightglue`` package), with this project's
  settings, so numbers are not directly comparable with the paper. Any ``LocalMatcher`` can be used.
- Frames are north-aligned with telemetry; the reference code expects them already rotated.
- Heading and altitude are derived from the same homography; the reference reports position only.
- The centroid must lie inside the reference image on all sides; the reference checks two of them.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from uav_geoloc.baselines.base import BaselinePrediction, BaselineQuery, BaselineSpec
from uav_geoloc.baselines.homography import (
    pixels_to_utm,
    pose_from_homography,
    project_points,
)
from uav_geoloc.matching import LocalMatcher, LocalMatchResult, SuperPointLightGlueMatcher
from uav_geoloc.retrieval import preprocess_query
from uav_geoloc.tiling import Tile

WILDNAV_SPEC = BaselineSpec(
    id="wildnav",
    name="WildNav",
    citation="Gurgu et al., 2022",
    family="coarse_to_fine",
    execution_tier="colab_heavy",
    optional_packages=("cv2", "torch", "lightglue"),
)
# Same procedure without learned features. A fallback for CPU runs, not a stand-in for WildNav.
WILDNAV_SIFT_SPEC = BaselineSpec(
    id="wildnav_sift",
    name="WildNav procedure with SIFT",
    citation="After Gurgu et al., 2022",
    family="classical",
    execution_tier="local",
    optional_packages=("cv2",),
)


@dataclass(frozen=True)
class WildNavConfig:
    """Defaults are the values of the reference code."""

    resize_max_px: int | None = 800
    min_matches: int = 4
    ransac_threshold_px: float = 5.0

    def __post_init__(self) -> None:
        if self.resize_max_px is not None and self.resize_max_px < 1:
            raise ValueError(f"resize_max_px must be positive, got {self.resize_max_px!r}")
        if self.min_matches < 4:
            raise ValueError("A homography needs min_matches >= 4")
        if self.ransac_threshold_px <= 0.0:
            raise ValueError("ransac_threshold_px must be positive")


class SiftMatcher:
    """OpenCV SIFT with a ratio test behind the ``LocalMatcher`` protocol."""

    def __init__(self, *, max_features: int = 2000, ratio: float = 0.75) -> None:
        if max_features < 1 or not 0.0 < ratio < 1.0:
            raise ValueError("max_features must be positive and ratio within (0, 1)")
        self._max_features = max_features
        self._ratio = ratio

    def match(self, query_rgb: np.ndarray, tile_rgb: np.ndarray) -> LocalMatchResult:
        import cv2

        cv: Any = cv2  # the type stubs miss the detector constructors
        sift = cv.SIFT_create(nfeatures=self._max_features)
        query_kp, query_desc = sift.detectAndCompute(
            cv.cvtColor(query_rgb, cv.COLOR_RGB2GRAY), None
        )
        tile_kp, tile_desc = sift.detectAndCompute(cv.cvtColor(tile_rgb, cv.COLOR_RGB2GRAY), None)
        good = []
        if query_desc is not None and tile_desc is not None and len(tile_desc) >= 2:
            pairs = cv.BFMatcher(cv.NORM_L2).knnMatch(query_desc, tile_desc, k=2)
            good = [m for m, n in pairs if m.distance < self._ratio * n.distance]
        return LocalMatchResult(
            np.array([query_kp[m.queryIdx].pt for m in good], dtype=np.float64).reshape(-1, 2),
            np.array([tile_kp[m.trainIdx].pt for m in good], dtype=np.float64).reshape(-1, 2),
        )


@dataclass(frozen=True)
class _TileMatch:
    tile: Tile
    match_count: int
    inlier_count: int
    homography: np.ndarray
    centroid: np.ndarray  # tile pixels


def _outline_centroid(corners: np.ndarray) -> np.ndarray | None:
    """Area centroid of a polygon, or ``None`` when it has no area."""
    following = np.roll(corners, -1, axis=0)
    cross = corners[:, 0] * following[:, 1] - following[:, 0] * corners[:, 1]
    area2 = float(cross.sum())
    if abs(area2) < 1e-6:
        return None
    return ((corners + following) * cross[:, None]).sum(axis=0) / (3.0 * area2)


class WildNavBaseline:
    """WildNav's match-every-tile procedure with a pluggable local matcher."""

    def __init__(
        self,
        matcher: LocalMatcher | None = None,
        *,
        config: WildNavConfig | None = None,
        spec: BaselineSpec = WILDNAV_SPEC,
    ) -> None:
        self.spec = spec
        self.config = config if config is not None else WildNavConfig()
        self._matcher = matcher if matcher is not None else SuperPointLightGlueMatcher()

    def _resize(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Resize to the configured longest side; also return the (x, y) scale applied."""
        import cv2

        height, width = image.shape[:2]
        limit = self.config.resize_max_px
        if limit is None or max(height, width) == limit:
            return np.ascontiguousarray(image), np.ones(2)
        factor = limit / max(height, width)
        new_w, new_h = max(1, round(width * factor)), max(1, round(height * factor))
        resized = cv2.resize(np.ascontiguousarray(image), (new_w, new_h))
        return np.asarray(resized), np.array([new_w / width, new_h / height])

    def _match_tile(
        self, query: BaselineQuery, frame: np.ndarray, frame_scale: np.ndarray, tile: Tile
    ) -> _TileMatch | None:
        import cv2

        crop, crop_scale = self._resize(query.map.crop(tile))
        matched = self._matcher.match(frame, crop)
        if matched.num_matches < self.config.min_matches:
            return None
        cv2.setRNGSeed(query.seed)
        resized_h, mask = cv2.findHomography(
            matched.query_pts, matched.tile_pts, cv2.RANSAC, self.config.ransac_threshold_px
        )
        if resized_h is None or mask is None:
            return None

        # Undo the resizing, keeping (0, 0) at the centre of the first pixel.
        def resizing(scale: np.ndarray) -> np.ndarray:
            shift = scale / 2.0 - 0.5
            return np.array([[scale[0], 0.0, shift[0]], [0.0, scale[1], shift[1]], [0.0, 0.0, 1.0]])

        homography = np.linalg.inv(resizing(crop_scale)) @ resized_h @ resizing(frame_scale)
        height, width = query.image.shape[:2]
        corners = np.array(
            [[0, 0], [0, height - 1], [width - 1, height - 1], [width - 1, 0]], dtype=np.float64
        )
        outline = project_points(homography, corners)
        centroid = _outline_centroid(outline) if outline is not None else None
        if centroid is None:
            return None
        return _TileMatch(tile, matched.num_matches, int(mask.sum()), homography, centroid)

    def localize(self, query: BaselineQuery) -> BaselinePrediction:
        start = time.perf_counter()
        aligned = preprocess_query(query.image, query.heading_deg)
        frame, frame_scale = self._resize(aligned)
        best: _TileMatch | None = None
        for tile in query.candidate_tiles():
            result = self._match_tile(query, frame, frame_scale, tile)
            if result is not None and (best is None or result.match_count > best.match_count):
                best = result

        def rejected(message: str) -> BaselinePrediction:
            return BaselinePrediction(
                self.spec.id,
                "rejected",
                time.perf_counter() - start,
                match_count=best.match_count if best is not None else 0,
                inlier_count=best.inlier_count if best is not None else 0,
                message=message,
            )

        if best is None:
            return rejected("not matched")
        if not np.all((best.centroid >= -0.5) & (best.centroid <= best.tile.size - 0.5)):
            return rejected("centre outside the matched reference image")

        offset = (float(best.tile.col), float(best.tile.row))
        x, y = pixels_to_utm(best.centroid[None] + np.array(offset), query.map.transform)[0]
        pose = pose_from_homography(
            best.homography, aligned.shape[:2], query.map.transform, offset_px=offset
        )
        heading_deg: float | None = None
        altitude_m: float | None = None
        if pose is not None and not pose.mirrored:
            heading_deg = (query.heading_deg + pose.residual_heading_deg) % 360.0
            footprint_m = pose.metres_per_pixel * aligned.shape[1]
            altitude_m = footprint_m / (2.0 * math.tan(math.radians(query.fov_deg) / 2.0))
        return BaselinePrediction(
            self.spec.id,
            "accepted",
            time.perf_counter() - start,
            x=float(x),
            y=float(y),
            heading_deg=heading_deg,
            altitude_m=altitude_m,
            confidence=best.inlier_count / best.match_count,
            match_count=best.match_count,
            inlier_count=best.inlier_count,
            message="ok",
        )


def create_wildnav(**config: Any) -> WildNavBaseline:
    """Registry factory: WildNav with SuperPoint + LightGlue."""
    return WildNavBaseline(config=WildNavConfig(**config))


def create_wildnav_sift(**config: Any) -> WildNavBaseline:
    """Registry factory: the WildNav procedure with SIFT features."""
    return WildNavBaseline(SiftMatcher(), config=WildNavConfig(**config), spec=WILDNAV_SIFT_SPEC)
