"""WildNav baseline (Gurgu et al., 2022, arXiv:2210.09727).

Reproduces the procedure of the authors' code, https://github.com/TIERS/wildnav (BSD-3-Clause):

1. north-align the drone photo with its recorded yaw (section V of the paper);
2. convert to grayscale, rounding as their PNG reading does, and resize to a longest side of
   800 px, as for every reference image;
3. match against every reference image with SuperPoint and SuperGlue (settings and set-up in
   ``uav_geoloc.baselines.superglue``);
4. with at least 4 matches, fit a homography with RANSAC (5 px threshold);
5. choose the reference image with the most matches, counted before RANSAC;
6. report the centroid of the projected photo outline.

Behaviour of the authors' code that is kept on purpose, because it affects the results:

- the centroid is truncated to whole pixels of the resized reference image;
- a centroid beyond the right or bottom edge is "not matched", while one beyond the left or top
  edge is mirrored back inside (their ``abs()``);
- there is no confidence threshold, so wrong matches are reported. ``confidence`` holds the inlier
  ratio for analysis only.

Additions: heading and altitude come from the same homography (the paper has position only), and
OpenCV's RANSAC is seeded. The 15 degree yaw correction in the paper fixes a fault of the authors'
own compass and is not applied.

The paper counts a photo as localized when its error is below 50 m, and its mean error covers only
those photos: 77 localized with a mean error of 15.82 m on dataset 1.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from uav_geoloc.baselines.base import BaselinePrediction, BaselineQuery, BaselineSpec
from uav_geoloc.baselines.homography import pose_from_homography
from uav_geoloc.baselines.superglue import SUPERGLUE_DIR_ENV, SuperPointSuperGlueMatcher
from uav_geoloc.matching import LocalMatcher, LocalMatchResult
from uav_geoloc.retrieval import preprocess_query
from uav_geoloc.tiling import Tile

WILDNAV_SPEC = BaselineSpec(
    id="wildnav",
    name="WildNav",
    citation="Gurgu et al., 2022",
    family="coarse_to_fine",
    execution_tier="colab_heavy",
    optional_packages=("cv2", "torch"),
    required_dir_env=SUPERGLUE_DIR_ENV,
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


def _gray_as_read_from_png(image: np.ndarray) -> np.ndarray:
    """Convert to grayscale exactly as the authors' code does, by reading a PNG as grayscale.

    That path rounds down where ``cvtColor`` rounds to nearest, which changes SuperGlue's matches.
    """
    import cv2

    bgr = np.ascontiguousarray(image[..., ::-1])
    ok, encoded = cv2.imencode(".png", bgr, [cv2.IMWRITE_PNG_COMPRESSION, 0])
    if not ok:
        raise ValueError("Could not encode the image as PNG")
    return np.asarray(cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE))


@dataclass(frozen=True)
class _TileMatch:
    tile: Tile
    match_count: int
    inlier_count: int
    homography: np.ndarray  # frame pixels to tile pixels
    centre_ratio: tuple[float, float]  # position within the tile, as in the authors' code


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
        self._matcher = matcher if matcher is not None else SuperPointSuperGlueMatcher()

    def _prepare(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Grayscale, then resize to the configured longest side; also return the (x, y) scale."""
        import cv2

        gray = _gray_as_read_from_png(image)
        height, width = gray.shape
        limit = self.config.resize_max_px
        new_w, new_h = width, height
        if limit is not None:
            factor = limit / max(height, width)
            new_w, new_h = max(1, round(width * factor)), max(1, round(height * factor))
            gray = np.asarray(cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_AREA))
        return np.dstack([gray] * 3), np.array([new_w / width, new_h / height])

    def _match_tile(
        self, query: BaselineQuery, frame: np.ndarray, frame_scale: np.ndarray, tile: Tile
    ) -> _TileMatch | None:
        import cv2

        crop, crop_scale = self._prepare(query.map.crop(tile))
        matched = self._matcher.match(frame, crop)
        if matched.num_matches < self.config.min_matches:
            return None
        cv2.setRNGSeed(query.seed)
        resized_h, mask = cv2.findHomography(
            matched.query_pts, matched.tile_pts, cv2.RANSAC, self.config.ransac_threshold_px
        )
        if resized_h is None or mask is None:
            return None

        height, width = frame.shape[:2]
        corners = np.array(
            [[0, 0], [0, height - 1], [width - 1, height - 1], [width - 1, 0]], dtype=np.float32
        )
        outline = cv2.perspectiveTransform(corners.reshape(-1, 1, 2), resized_h)
        moments = cv2.moments(outline)
        if moments["m00"] == 0.0:
            return None
        centre = (int(moments["m10"] / moments["m00"]), int(moments["m01"] / moments["m00"]))

        # For heading and altitude, undo the resizing with (0, 0) at the first pixel's centre.
        def resizing(scale: np.ndarray) -> np.ndarray:
            shift = scale / 2.0 - 0.5
            return np.array([[scale[0], 0.0, shift[0]], [0.0, scale[1], shift[1]], [0.0, 0.0, 1.0]])

        return _TileMatch(
            tile,
            matched.num_matches,
            int(mask.sum()),
            np.linalg.inv(resizing(crop_scale)) @ resized_h @ resizing(frame_scale),
            (centre[0] / crop.shape[1], centre[1] / crop.shape[0]),
        )

    def localize(self, query: BaselineQuery) -> BaselinePrediction:
        start = time.perf_counter()
        aligned = preprocess_query(query.image, query.heading_deg)
        frame, frame_scale = self._prepare(aligned)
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
        ratio_x, ratio_y = best.centre_ratio
        if ratio_x >= 1.0 or ratio_y >= 1.0:
            return rejected("centre beyond the matched reference image")

        offset = (float(best.tile.col), float(best.tile.row))
        a, b, c, d, e, f = query.map.transform
        col = best.tile.col + abs(ratio_x) * best.tile.size
        row = best.tile.row + abs(ratio_y) * best.tile.size
        x, y = a * col + b * row + c, d * col + e * row + f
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
            x=x,
            y=y,
            heading_deg=heading_deg,
            altitude_m=altitude_m,
            confidence=best.inlier_count / best.match_count,
            match_count=best.match_count,
            inlier_count=best.inlier_count,
            message="ok",
        )


def create_wildnav(**config: Any) -> WildNavBaseline:
    """Registry factory: WildNav with the official SuperGlue checkout."""
    checkout = config.pop("superglue_dir", None)
    return WildNavBaseline(SuperPointSuperGlueMatcher(checkout), config=WildNavConfig(**config))


def create_wildnav_sift(**config: Any) -> WildNavBaseline:
    """Registry factory: the WildNav procedure with SIFT features."""
    return WildNavBaseline(SiftMatcher(), config=WildNavConfig(**config), spec=WILDNAV_SIFT_SPEC)
