"""Classical SIFT and ORB baselines: keypoint matching and a RANSAC homography (OpenCV).

The query is north-aligned and scaled with telemetry like in our pipeline, then matched against the
map inside the search radius. OpenCV is optional: ``uv sync --extra baselines``.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from uav_geoloc.baselines.base import (
    BaselineMap,
    BaselinePrediction,
    BaselineQuery,
    BaselineSpec,
)
from uav_geoloc.baselines.homography import pose_from_homography
from uav_geoloc.retrieval import preprocess_query
from uav_geoloc.tiling import ground_footprint_m

Method = Literal["sift", "orb"]

# SIFT needs about 180 bytes per pixel, so it reads a large map in blocks. The margin lets features
# near the edge of a block see their surroundings. Both are multiples of 256: a block then starts
# on the pixel grid of each smaller image that SIFT makes, and finds the same features.
SIFT_BLOCK_PX = 2048
SIFT_MARGIN_PX = 256
MATCH_LIMIT = 32_768  # map features per step, to limit the memory

SIFT_SPEC = BaselineSpec(
    id="classical_sift",
    name="SIFT + homography",
    citation="Al-Jarrah et al., 2024",
    family="classical",
    execution_tier="local",
    optional_packages=("cv2",),
)
ORB_SPEC = BaselineSpec(
    id="classical_orb",
    name="ORB + homography",
    citation="Al-Jarrah et al., 2024",
    family="classical",
    execution_tier="local",
    optional_packages=("cv2",),
)


@dataclass(frozen=True)
class ClassicalConfig:
    """Matching and verification settings. Tune on validation regions only."""

    max_query_features: int = 2000
    map_pixels_per_feature: int = 100  # ORB keeps a fixed number, so it must grow with the map
    ratio: float = 0.75
    ransac_threshold_px: float = 3.0
    min_inliers: int = 12
    max_scale_change: float = 2.0  # relative to the telemetry altitude

    def __post_init__(self) -> None:
        if self.max_query_features < 4 or self.map_pixels_per_feature < 1:
            raise ValueError("Feature limits must be positive (at least 4 query features)")
        if not 0.0 < self.ratio < 1.0:
            raise ValueError(f"ratio must be within (0, 1), got {self.ratio!r}")
        if self.ransac_threshold_px <= 0.0 or self.min_inliers < 4 or self.max_scale_change <= 1.0:
            raise ValueError("Need a positive threshold, >= 4 inliers and max_scale_change > 1")


@dataclass(frozen=True)
class _MapFeatures:
    points: np.ndarray  # (N, 2) map pixels, (0, 0) is the centre of the top-left pixel
    descriptors: np.ndarray | None


def _map_window(query: BaselineQuery) -> tuple[int, int, int, int]:
    """Return the (col0, row0, col1, row1) map window that can contain the query footprint."""
    height, width = query.map.image.shape[:2]
    if query.prior_xy is None or query.search_radius_m is None:
        return 0, 0, width, height
    a, b, c, d, e, f = query.map.transform
    col, row = np.linalg.solve(
        np.array([[a, b], [d, e]]), np.array([query.prior_xy[0] - c, query.prior_xy[1] - f])
    )
    reach_m = query.search_radius_m + ground_footprint_m(query.altitude_m, query.fov_deg) / 2.0
    reach = reach_m / query.map.resolution_m
    return (
        max(0, math.floor(col - reach)),
        max(0, math.floor(row - reach)),
        min(width, math.ceil(col + reach)),
        min(height, math.ceil(row + reach)),
    )


def _two_nearest(
    query_desc: np.ndarray, map_desc: np.ndarray, method: Method
) -> tuple[np.ndarray, np.ndarray]:
    """Return the distances of the two nearest map features, and the index of the nearest one."""
    import torch

    if torch.cuda.is_available():
        return _two_nearest_torch(query_desc, map_desc, method, "cuda")
    if method == "orb":  # faster than PyTorch on a CPU, unlike for SIFT
        return _two_nearest_bits(query_desc, map_desc)
    return _two_nearest_torch(query_desc, map_desc, method, "cpu")


def _two_nearest_bits(
    query_desc: np.ndarray, map_desc: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    import cv2

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    nearest: list[list[tuple[float, int]]] = [[] for _ in range(len(query_desc))]
    for start in range(0, len(map_desc), MATCH_LIMIT):
        part = map_desc[start : start + MATCH_LIMIT]
        for best, found in zip(nearest, matcher.knnMatch(query_desc, part, k=2), strict=True):
            best.extend((m.distance, m.trainIdx + start) for m in found)
    pairs = np.array([sorted(best)[:2] for best in nearest])  # (N, 2, distance and index)
    return pairs[:, :, 0], pairs[:, 0, 1].astype(np.int64)


def _two_nearest_torch(
    query_desc: np.ndarray, map_desc: np.ndarray, method: Method, device: str
) -> tuple[np.ndarray, np.ndarray]:
    """Exact, like ``cv2.BFMatcher``: SIFT values are whole numbers up to 255, so every squared
    distance stays below 2**24 and has no rounding error in float32. For ORB, the squared distance
    between bits is the Hamming distance.
    """
    import torch

    def load(descriptors: np.ndarray) -> torch.Tensor:
        values = np.unpackbits(descriptors, axis=1) if method == "orb" else descriptors
        return torch.from_numpy(values).to(device, torch.float32)

    query = load(query_desc)
    query_squares = (query * query).sum(dim=1, keepdim=True)
    distances, indices = [], []
    for start in range(0, len(map_desc), MATCH_LIMIT):
        part = load(map_desc[start : start + MATCH_LIMIT])
        squares = query_squares + (part * part).sum(dim=1) - 2.0 * (query @ part.T)
        found = torch.topk(squares, min(2, len(part)), dim=1, largest=False)
        distances.append(found.values)
        indices.append(found.indices + start)
    best = torch.topk(torch.cat(distances, dim=1), 2, dim=1, largest=False)
    nearest = torch.cat(indices, dim=1).gather(1, best.indices[:, :1])[:, 0]
    values = best.values.cpu().numpy()
    return (values if method == "orb" else np.sqrt(values)), nearest.cpu().numpy()


class ClassicalBaseline:
    """SIFT or ORB matching against the map with a RANSAC homography."""

    def __init__(self, method: Method, *, config: ClassicalConfig | None = None) -> None:
        if method not in ("sift", "orb"):
            raise ValueError(f"method must be 'sift' or 'orb', got {method!r}")
        self.spec = SIFT_SPEC if method == "sift" else ORB_SPEC
        self._method = method
        self._config = config if config is not None else ClassicalConfig()
        self._cached: tuple[BaselineMap, tuple[int, int, int, int], _MapFeatures] | None = None

    def _detect(
        self, image: np.ndarray, max_features: int, mask: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
        """Return the points, descriptors and strengths of features. 0 features: no limit."""
        import cv2

        gray = cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_RGB2GRAY)
        cv: Any = cv2  # the type stubs miss the detector constructors
        detector = (
            cv.SIFT_create(nfeatures=max_features)
            if self._method == "sift"
            else cv.ORB_create(nfeatures=max_features)
        )
        keypoints, descriptors = detector.detectAndCompute(gray, mask)
        points = np.array([k.pt for k in keypoints], dtype=np.float64).reshape(-1, 2)
        return points, descriptors, np.array([k.response for k in keypoints], dtype=np.float64)

    def _detect_map(
        self, image: np.ndarray, max_features: int
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Return the strongest features of a map of any size."""
        height, width = image.shape[:2]
        block, margin = SIFT_BLOCK_PX, SIFT_MARGIN_PX
        if self._method != "sift" or max(height, width) <= block + 2 * margin:
            return self._detect(image, max_features)[:2]
        points = np.empty((0, 2))
        descriptors = np.empty((0, 128), dtype=np.float32)
        strengths = np.empty(0)
        for row in range(0, height, block):
            for col in range(0, width, block):
                top, left = max(0, row - margin), max(0, col - margin)
                part = image[top : row + block + margin, left : col + block + margin]
                found, described, strength = self._detect(part, 0)
                if described is None:
                    continue
                found = found + np.array([left, top])
                # Each feature belongs to the one block that it lies in, without the margin.
                inside = np.all(
                    (found >= (col, row)) & (found < (col + block, row + block)), axis=1
                )
                points = np.concatenate([points, found[inside]])
                descriptors = np.concatenate([descriptors, described[inside]])
                strengths = np.concatenate([strengths, strength[inside]])
                if len(points) > max_features:
                    keep = np.sort(np.argsort(-strengths, kind="stable")[:max_features])
                    points, descriptors = points[keep], descriptors[keep]
                    strengths = strengths[keep]
        return points, descriptors if len(points) else None

    def _map_features(self, query: BaselineQuery) -> _MapFeatures:
        window = _map_window(query)
        if self._cached is not None:
            cached_map, cached_window, features = self._cached
            if cached_map is query.map and cached_window == window:
                return features
        col0, row0, col1, row1 = window
        features = _MapFeatures(np.empty((0, 2)), None)
        if col1 > col0 and row1 > row0:
            area = (col1 - col0) * (row1 - row0)
            limit = max(
                self._config.max_query_features, area // self._config.map_pixels_per_feature
            )
            points, descriptors = self._detect_map(query.map.image[row0:row1, col0:col1], limit)
            features = _MapFeatures(points + np.array([col0, row0]), descriptors)
        self._cached = (query.map, window, features)
        return features

    def _match(
        self, query_desc: np.ndarray | None, map_desc: np.ndarray | None
    ) -> list[tuple[int, int]]:
        if query_desc is None or map_desc is None or len(map_desc) < 2:
            return []
        distances, nearest = _two_nearest(query_desc, map_desc, self._method)
        first, second = distances.astype(np.float64).T
        good = np.flatnonzero(first < self._config.ratio * second)
        return [(int(i), int(nearest[i])) for i in good]

    def localize(self, query: BaselineQuery) -> BaselinePrediction:
        import cv2

        map_features = self._map_features(query)
        start = time.perf_counter()

        def align(image: np.ndarray, fill: float | None) -> np.ndarray:
            return preprocess_query(
                image,
                query.heading_deg,
                altitude_m=query.altitude_m,
                fov_deg=query.fov_deg,
                tile_resolution_m=query.map.resolution_m,
                fill=fill,
            )

        aligned = align(query.image, None)
        # Ignore corners the rotation leaves empty: their edges would give false keypoints.
        seen = align(np.full_like(query.image, 255), 0.0)[..., 0]
        mask = cv2.erode(np.where(seen == 255, 255, 0).astype(np.uint8), np.ones((7, 7), np.uint8))
        points, descriptors, _ = self._detect(aligned, self._config.max_query_features, mask)
        matches = self._match(descriptors, map_features.descriptors)

        def rejected(message: str, inliers: int = 0) -> BaselinePrediction:
            return BaselinePrediction(
                self.spec.id,
                "rejected",
                time.perf_counter() - start,
                match_count=len(matches),
                inlier_count=inliers,
                message=message,
            )

        if len(matches) < self._config.min_inliers:
            return rejected("too few matches")
        src = points[[q for q, _ in matches]]
        dst = map_features.points[[m for _, m in matches]]
        cv2.setRNGSeed(query.seed)
        homography, inlier_mask = cv2.findHomography(
            src, dst, cv2.RANSAC, self._config.ransac_threshold_px
        )
        inliers = int(inlier_mask.sum()) if inlier_mask is not None else 0
        if homography is None or inliers < self._config.min_inliers:
            return rejected("too few inliers", inliers)

        pose = pose_from_homography(homography, aligned.shape[:2], query.map.transform)
        if pose is None:
            return rejected("degenerate homography", inliers)
        scale = pose.metres_per_pixel / query.map.resolution_m
        limit = self._config.max_scale_change
        if pose.mirrored or not 1.0 / limit <= scale <= limit:
            return rejected("implausible homography", inliers)

        return BaselinePrediction(
            self.spec.id,
            "accepted",
            time.perf_counter() - start,
            x=pose.x,
            y=pose.y,
            heading_deg=(query.heading_deg + pose.residual_heading_deg) % 360.0,
            altitude_m=query.altitude_m * scale,
            confidence=inliers / len(matches),
            match_count=len(matches),
            inlier_count=inliers,
            message="ok",
        )
