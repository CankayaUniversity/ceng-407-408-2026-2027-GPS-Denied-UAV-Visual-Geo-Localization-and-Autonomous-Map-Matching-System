"""Live retrieval engine, FAISS caching, full pipeline execution, and artifact loader."""

from __future__ import annotations

import json
import math
import threading
import time
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from uav_geoloc.comms_sim import apply_awgn, simulate_packet_drops
from uav_geoloc.confidence import (
    REJECTION_MESSAGE,
    ConfidenceSignals,
    compute_confidence_score,
)
from uav_geoloc.data import FlightFrame
from uav_geoloc.datasets.swissimage import frame_map_coverage, render_georeferenced_frame
from uav_geoloc.feature_cache import FeatureCacheKey, get_or_compute_tile_features
from uav_geoloc.features import DinoV2Extractor, VladPCA, l2_normalize
from uav_geoloc.gcs_ui import saved_files
from uav_geoloc.gcs_ui.schema import (
    LocalizationPayload,
    LocalizationStatus,
    MapMetadataPayload,
    PerturbationStepPayload,
    TileCandidatePayload,
    encode_jpeg_data_url,
    shrink_map,
)
from uav_geoloc.gcs_ui.steps import report_step
from uav_geoloc.maps import load_utm_map
from uav_geoloc.matching import (
    LocalMatcher,
    LocalMatchResult,
    LoFTRMatcher,
    SuperPointLightGlueMatcher,
    rerank_candidates,
)
from uav_geoloc.perturbations import (
    apply_gaussian_blur,
    apply_motion_blur,
    apply_tilt_perturbation,
    motion_blur_length_px,
    validate_tilt_angle,
)
from uav_geoloc.pose import (
    CandidateTile,
    DenseMatcher,
    DenseMatchResult,
    PoseEstimate,
    RoMaMatcher,
    estimate_pose_from_candidates,
)
from uav_geoloc.retrieval import TileRetriever, expand_radius, preprocess_query
from uav_geoloc.synthetic import make_world
from uav_geoloc.tiling import Tile, ground_footprint_m, make_tiles

ExtractorFn = Callable[[list[np.ndarray]], dict[str, np.ndarray]]

VALID_DESCRIPTORS: tuple[str, ...] = ("cls", "gem", "vlad")
# Real UAV photos are reduced to this longest side before localization.
REAL_FRAME_MAX_SIDE = 800
# Defaults of ``DinoV2Extractor.fit_vlad``, recorded in cache keys.
_VLAD_CLUSTERS = 32
_VLAD_DIM = 256
VALID_STAGE3_MATCHERS: tuple[str, ...] = ("none", "stub", "superpoint_lightglue", "loftr")
VALID_STAGE4_POSES: tuple[str, ...] = ("none", "stub", "roma")


# Loading a matcher takes much longer than using it, so each one is kept for later queries.
_MATCHERS: dict[Callable[[], Any], Any] = {}
_MATCHERS_LOCK = threading.Lock()


def shared_matcher(load: Callable[[], Any]) -> Any:
    """Return the one instance of a matcher that the whole interface uses, and load it once."""
    with _MATCHERS_LOCK:
        if load not in _MATCHERS:
            matcher = load()
            # Some matchers only load their weights when asked to, or at the first match.
            if hasattr(matcher, "load"):
                matcher.load()
            _MATCHERS[load] = matcher
        return _MATCHERS[load]


def load_all_matchers() -> dict[str, str | None]:
    """Load every matcher now, so no later query has to. Returns the error of each, or ``None``."""
    classes: dict[str, Callable[[], Any]] = {
        "superpoint_lightglue": SuperPointLightGlueMatcher,
        "loftr": LoFTRMatcher,
        "roma": RoMaMatcher,
    }
    errors: dict[str, str | None] = {}
    for name, load in classes.items():
        try:
            shared_matcher(load)
            errors[name] = None
        except Exception as exc:  # a missing package or full memory must not stop the others
            errors[name] = f"{type(exc).__name__}: {exc}"
    return errors


def _extract_grid_patches(image: np.ndarray, grid: int = 4) -> np.ndarray:
    """Compute lightweight deterministic ``(grid*grid, 6)`` RGB patch stats for offline stubs."""
    arr = image.astype(np.float64) / 255.0
    h, w = arr.shape[:2]
    gh, gw = max(1, h // grid), max(1, w // grid)
    patches: list[list[float]] = []
    for r in range(grid):
        for c in range(grid):
            patch = arr[r * gh : (r + 1) * gh, c * gw : (c + 1) * gw]
            if patch.size == 0:
                patches.append([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            else:
                means = patch.mean(axis=(0, 1))
                stds = patch.std(axis=(0, 1))
                patches.append(
                    [
                        float(means[0]),
                        float(means[1]),
                        float(means[2]),
                        float(stds[0]),
                        float(stds[1]),
                        float(stds[2]),
                    ]
                )
    return np.asarray(patches, dtype=np.float64)


def make_offline_stub_extractor(
    dim: int = 32,
    *,
    vlad: VladPCA | None = None,
) -> ExtractorFn:
    """Fast deterministic RGB-grid descriptor stub for offline tests and UI demos."""

    def _extract(images: list[np.ndarray]) -> dict[str, np.ndarray]:
        vecs: list[np.ndarray] = []
        patch_list: list[np.ndarray] = []
        for img in images:
            arr = img.astype(np.float64) / 255.0
            h, w = arr.shape[:2]
            gh, gw = max(1, h // 4), max(1, w // 4)
            grid_means: list[float] = []
            for r in range(4):
                for c in range(4):
                    patch = arr[r * gh : (r + 1) * gh, c * gw : (c + 1) * gw]
                    if patch.size == 0:
                        grid_means.extend([0.0, 0.0])
                    else:
                        grid_means.append(float(patch[..., 0].mean() - patch[..., 2].mean()))
                        grid_means.append(float(patch.mean()))
            vec = np.array(grid_means[:dim], dtype=np.float64)
            if len(vec) < dim:
                vec = np.pad(vec, (0, dim - len(vec)))
            vecs.append(vec)
            if vlad is not None:
                patch_list.append(_extract_grid_patches(img, grid=4))
        mat = l2_normalize(np.stack(vecs, axis=0))
        out: dict[str, np.ndarray] = {"cls": mat, "gem": mat}
        if vlad is not None and patch_list:
            out["vlad"] = vlad(np.stack(patch_list, axis=0))
        return out

    return _extract


def _fit_stub_vlad(
    crops: list[np.ndarray],
    *,
    split: str,
    seed: int = 0,
    num_clusters: int = 4,
    out_dim: int = 16,
) -> VladPCA:
    """Fit a deterministic offline ``VladPCA`` model strictly on ``dev`` tile crops."""
    if split != "dev":
        raise ValueError(
            f"VLAD+PCA must be fitted on 'dev' split only to prevent leakage; got split={split!r}"
        )
    patches = np.stack([_extract_grid_patches(img, grid=4) for img in crops], axis=0)
    total_patches = patches.shape[0] * patches.shape[1]
    k = min(num_clusters, max(1, total_patches))
    vlad_dim = k * patches.shape[2]
    proj_dim = min(out_dim, vlad_dim)
    return VladPCA.fit(patches, num_clusters=k, out_dim=proj_dim, seed=seed)


def _describe_batched(
    extractor: ExtractorFn,
    images: list[np.ndarray],
    batch_size: int = 16,
) -> dict[str, np.ndarray]:
    parts = [extractor(images[i : i + batch_size]) for i in range(0, len(images), batch_size)]
    return {key: np.concatenate([p[key] for p in parts], axis=0) for key in parts[0]}


def _resize_nn(image: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    h, w = image.shape[:2]
    row_idx = np.linspace(0, h - 1, out_h).astype(int)
    col_idx = np.linspace(0, w - 1, out_w).astype(int)
    return image[np.ix_(row_idx, col_idx)]


class _OfflineStubLocalMatcher:
    """Deterministic pixel-correlation stub implementing ``LocalMatcher`` for UI demos."""

    def match(self, query_rgb: np.ndarray, tile_rgb: np.ndarray) -> LocalMatchResult:
        h_q, w_q = query_rgb.shape[:2]
        h_t, w_t = tile_rgb.shape[:2]
        tile_resized = _resize_nn(tile_rgb, h_q, w_q).astype(np.float64)
        query_f = query_rgb.astype(np.float64)

        grid = 6
        q_pts: list[list[float]] = []
        t_pts: list[list[float]] = []
        scores: list[float] = []
        step_y = h_q / (grid + 1)
        step_x = w_q / (grid + 1)
        half = max(2, min(h_q, w_q) // 16)

        for r in range(1, grid + 1):
            for c in range(1, grid + 1):
                cy = round(r * step_y)
                cx = round(c * step_x)
                y0, y1 = max(0, cy - half), min(h_q, cy + half)
                x0, x1 = max(0, cx - half), min(w_q, cx + half)
                diff = float(np.mean(np.abs(query_f[y0:y1, x0:x1] - tile_resized[y0:y1, x0:x1])))
                score = float(np.clip(1.0 - diff / 128.0, 0.0, 1.0))
                if score >= 0.35:
                    q_pts.append([float(cx), float(cy)])
                    t_pts.append([cx * (w_t / max(w_q, 1)), cy * (h_t / max(h_q, 1))])
                    scores.append(score)

        if not q_pts:
            return LocalMatchResult(
                query_pts=np.empty((0, 2), dtype=np.float64),
                tile_pts=np.empty((0, 2), dtype=np.float64),
                scores=np.empty((0,), dtype=np.float64),
            )
        return LocalMatchResult(
            query_pts=np.asarray(q_pts, dtype=np.float64),
            tile_pts=np.asarray(t_pts, dtype=np.float64),
            scores=np.asarray(scores, dtype=np.float64),
        )


class _OfflineStubDenseMatcher:
    """Deterministic similarity-grid stub implementing ``DenseMatcher`` for UI demos."""

    def match(self, query_rgb: np.ndarray, tile_rgb: np.ndarray) -> DenseMatchResult:
        h_q, w_q = query_rgb.shape[:2]
        h_t, w_t = tile_rgb.shape[:2]
        tile_resized = _resize_nn(tile_rgb, h_q, w_q).astype(np.float64)
        query_f = query_rgb.astype(np.float64)

        grid = 5
        q_pts: list[list[float]] = []
        t_pts: list[list[float]] = []
        certs: list[float] = []
        step_y = h_q / (grid + 1)
        step_x = w_q / (grid + 1)
        half = max(2, min(h_q, w_q) // 16)

        for r in range(1, grid + 1):
            for c in range(1, grid + 1):
                cy = round(r * step_y)
                cx = round(c * step_x)
                y0, y1 = max(0, cy - half), min(h_q, cy + half)
                x0, x1 = max(0, cx - half), min(w_q, cx + half)
                diff = float(np.mean(np.abs(query_f[y0:y1, x0:x1] - tile_resized[y0:y1, x0:x1])))
                cert = float(np.clip(1.0 - diff / 128.0, 0.05, 0.99))
                q_pts.append([float(cx), float(cy)])
                t_pts.append([cx * (w_t / max(w_q, 1)), cy * (h_t / max(h_q, 1))])
                certs.append(cert)

        return DenseMatchResult(
            query_pts=np.asarray(q_pts, dtype=np.float64),
            tile_pts=np.asarray(t_pts, dtype=np.float64),
            certainties=np.asarray(certs, dtype=np.float64),
        )


def _validate_blur_params(
    *,
    defocus_blur_sigma: float,
    motion_blur_px: float,
    motion_blur_angle_deg: float,
    speed_mps: float,
    exposure_s: float,
) -> None:
    for name, val in (
        ("defocus_blur_sigma", defocus_blur_sigma),
        ("motion_blur_px", motion_blur_px),
        ("speed_mps", speed_mps),
        ("exposure_s", exposure_s),
    ):
        fval = float(val)
        if not math.isfinite(fval) or fval < 0.0:
            raise ValueError(f"{name} must be finite and non-negative, got {val!r}")
    if not math.isfinite(float(motion_blur_angle_deg)):
        raise ValueError(f"motion_blur_angle_deg must be finite, got {motion_blur_angle_deg!r}")
    has_px = motion_blur_px > 0.0
    has_speed = speed_mps > 0.0
    has_exposure = exposure_s > 0.0
    if has_px and (has_speed or has_exposure):
        raise ValueError("Specify either motion_blur_px or (speed_mps, exposure_s), not both")
    if has_speed != has_exposure:
        raise ValueError("Both speed_mps and exposure_s must be positive for physical motion blur")


def load_experiment_artifacts(artifacts_dir: Path | None) -> list[dict[str, Any]]:
    """Discover saved ``results.json`` files produced by ``scripts/run_experiment.py``."""
    if artifacts_dir is None or not artifacts_dir.is_dir():
        return []
    runs: list[dict[str, Any]] = []
    for results_file in sorted(artifacts_dir.glob("*/results.json"), reverse=True):
        try:
            payload = json.loads(results_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(payload, dict) and "metrics" in payload:
            runs.append(
                {
                    "run_dir": results_file.parent.name,
                    "experiment": payload.get("experiment", results_file.parent.name),
                    "dataset": payload.get("dataset", "unknown"),
                    "split": payload.get("split", "unknown"),
                    "commit_hash": str(payload.get("commit_hash", "unknown"))[:8],
                    "timestamp_utc": payload.get("timestamp_utc", ""),
                    "metrics": payload.get("metrics", []),
                }
            )
    return runs


@dataclass(frozen=True)
class TileFeatureCache:
    """Where DINOv2 tile features of a scene are cached, and what identifies the scene.

    The resulting key equals the one ``scripts/run_experiment.py`` uses for the same map, so
    features computed there (for example on Colab) are reused here.
    ``local_dir`` holds copies on the own disk, in case ``cache_dir`` is a synced folder.
    """

    cache_dir: Path
    dataset: str
    split: str
    map_path: str
    tile_overlap: float
    altitude_m: float
    fov_deg: float
    local_dir: Path | None = None

    def fetch(self, name: str) -> Path:
        """Return where to read and write a cache file, after getting an existing one."""
        if self.local_dir is None:
            return self.cache_dir / name
        saved_files.fetch(name, self.cache_dir, self.local_dir)
        return self.local_dir / name

    def publish(self, name: str) -> None:
        """Put a newly written cache file into the shared folder too."""
        if self.local_dir is not None:
            saved_files.publish(name, self.cache_dir, self.local_dir)


@dataclass(frozen=True, eq=False)
class QuerySample:
    """One query image with its ground-truth pose."""

    image: np.ndarray
    x: float
    y: float
    heading_deg: float
    altitude_m: float
    footprint_m: float
    frame_id: str | None = None


def _saved_vocabulary(path: Path | None) -> VladPCA | None:
    """Load a VLAD vocabulary saved by an earlier load, or ``None`` if it is missing or damaged."""
    if path is None or not path.is_file():
        return None
    try:
        return VladPCA.load(path)
    except (OSError, ValueError, KeyError, zipfile.BadZipFile):
        return None


def _prepare_descriptors_and_extractor(
    crops: list[np.ndarray],
    *,
    requested_descriptors: Sequence[str] | None,
    extractor: ExtractorFn | None,
    model_name: str,
    batch_size: int,
    split: str,
    seed: int,
    vlad_model_path: Path | None,
    feature_cache: TileFeatureCache | None = None,
) -> tuple[dict[str, np.ndarray], ExtractorFn, str]:
    req = tuple(requested_descriptors) if requested_descriptors is not None else ("cls", "gem")
    if not req:
        raise ValueError("descriptors must be non-empty")
    for name in req:
        if name not in VALID_DESCRIPTORS:
            raise ValueError(f"Unknown descriptor {name!r}; expected one of {VALID_DESCRIPTORS}")
    wants_vlad = "vlad" in req

    if extractor is None:
        vlad_obj: VladPCA | Path | None = vlad_model_path
        report_step("Loading DINOv2")
        dino = DinoV2Extractor(model_name=model_name, vlad=vlad_obj)
        key: FeatureCacheKey | None = None
        vocabulary: Path | None = None
        if feature_cache is not None:
            key = FeatureCacheKey(
                dataset=feature_cache.dataset,
                split=feature_cache.split,
                map_path=feature_cache.map_path,
                model_name=model_name,
                image_size=dino.image_size,
                tile_overlap=feature_cache.tile_overlap,
                altitude_m=feature_cache.altitude_m,
                fov_deg=feature_cache.fov_deg,
                num_tiles=len(crops),
                descriptors=req,
                precision=dino.precision,
                vlad_clusters=_VLAD_CLUSTERS if wants_vlad else None,
                vlad_dim=_VLAD_DIM if wants_vlad else None,
                seed=seed if wants_vlad and vlad_model_path is None else None,
                vlad_model_path=str(vlad_model_path) if wants_vlad and vlad_model_path else None,
            )
            if wants_vlad:
                vocabulary = feature_cache.fetch(f"{Path(key.filename()).stem}_vlad.npz")
        tokens: tuple[np.ndarray, np.ndarray] | None = None
        if wants_vlad and dino.vlad is None:
            if split != "dev":
                raise ValueError(
                    "VLAD+PCA must be fitted on 'dev' split only to prevent leakage; "
                    f"got split={split!r}"
                )
            dino.vlad = _saved_vocabulary(vocabulary)
            if dino.vlad is None:
                report_step("Computing tile features")
                tokens = dino.forward_all_tokens(crops, batch_size=batch_size)
                report_step("Fitting VLAD")
                fitted = dino.fit_vlad(
                    crops,
                    num_clusters=_VLAD_CLUSTERS,
                    out_dim=_VLAD_DIM,
                    batch_size=batch_size,
                    seed=seed,
                    patches=tokens[1],
                )
                if feature_cache is not None and vocabulary is not None:
                    fitted.save(vocabulary)
                    feature_cache.publish(vocabulary.name)

        def compute() -> dict[str, np.ndarray]:
            if tokens is not None:  # the fit already ran the model on all tiles
                parts = [
                    dino.describe_tokens(
                        tokens[0][i : i + batch_size], tokens[1][i : i + batch_size]
                    )
                    for i in range(0, len(crops), batch_size)
                ]
                return {name: np.concatenate([p[name] for p in parts]) for name in parts[0]}
            report_step("Computing tile features")
            return _describe_batched(dino, crops, batch_size=batch_size)

        if feature_cache is None or key is None:
            raw_desc = compute()
        else:
            features_file = feature_cache.fetch(key.filename())
            raw_desc, hit, _path = get_or_compute_tile_features(
                features_file.parent, key, compute, metadata={"source": "gcs_ui"}
            )
            if not hit:
                feature_cache.publish(features_file.name)
        return (
            {k: raw_desc[k] for k in req if k in raw_desc},
            dino,
            model_name,
        )

    raw_desc = _describe_batched(extractor, crops, batch_size=batch_size)
    if wants_vlad and "vlad" not in raw_desc:
        if vlad_model_path is not None:
            vlad_model = VladPCA.load(vlad_model_path)
        else:
            vlad_model = _fit_stub_vlad(crops, split=split, seed=seed)
        # Re-build stub extractor wired with the fitted VladPCA so queries share it.
        extractor = make_offline_stub_extractor(vlad=vlad_model)
        raw_desc = _describe_batched(extractor, crops, batch_size=batch_size)

    filtered = {k: raw_desc[k] for k in req if k in raw_desc}
    if not filtered:
        filtered = raw_desc
    return filtered, extractor, "stub-offline"


class GCSSceneEngine:
    """In-memory map, FAISS-indexed tile descriptors, and live single-query localization engine."""

    def __init__(
        self,
        *,
        name: str,
        map_image: np.ndarray,
        transform: tuple[float, float, float, float, float, float],
        epsg: int | None,
        tiles: list[Tile],
        tile_descriptors: dict[str, np.ndarray],
        footprint_m: float,
        altitude_m: float,
        fov_deg: float,
        model_name: str,
        extractor: ExtractorFn,
        artifacts_dir: Path | None = None,
        map_preview_max_width: int = 1000,
        split: str = "dev",
        source_id: str = "synthetic",
        retriever: TileRetriever | None = None,
        frames: Sequence[FlightFrame] = (),
        query_image: np.ndarray | None = None,
    ) -> None:
        if not tiles:
            raise ValueError("tiles must be non-empty")
        if not tile_descriptors:
            raise ValueError("tile_descriptors must contain at least one descriptor key")

        self.name = name
        self.source_id = source_id
        self.split = split
        self.map_image = np.ascontiguousarray(map_image, dtype=np.uint8)
        self.transform = transform
        self.epsg = epsg
        self.tiles = tiles
        self.tile_xy = np.array([(t.x, t.y) for t in tiles], dtype=np.float64)
        self.tile_descriptors = {
            k: np.asarray(v, dtype=np.float64) for k, v in tile_descriptors.items()
        }
        self.footprint_m = footprint_m
        self.altitude_m = altitude_m
        self.fov_deg = fov_deg
        self.model_name = model_name
        self.extractor = extractor
        self.artifacts_dir = artifacts_dir
        self._query_counter = 0
        self.frames = tuple(frames)
        # Imagery that query frames are rendered from: the map itself, or another survey of it.
        self.query_image = self.map_image if query_image is None else query_image
        # Colour of the ground outside the map in frames near its edge.
        self.outside_rgb = self.query_image.mean(axis=(0, 1))
        if self.query_image.shape != self.map_image.shape:
            raise ValueError("Query imagery and map must share one pixel grid")
        wrong = {f.epsg for f in self.frames} - {epsg}
        if wrong:
            raise ValueError(f"Frames are in EPSG:{sorted(wrong)} but the map is in EPSG:{epsg}")

        self.retriever: TileRetriever = (
            retriever
            if retriever is not None
            else TileRetriever.from_descriptors(self.tile_descriptors, self.tiles, normalize=True)
        )

        self.map_metadata = MapMetadataPayload(
            name=name,
            width=int(self.map_image.shape[1]),
            height=int(self.map_image.shape[0]),
            transform=transform,
            epsg=epsg,
            footprint_m=footprint_m,
            altitude_m=altitude_m,
            fov_deg=fov_deg,
            num_tiles=len(tiles),
            descriptors=tuple(self.tile_descriptors.keys()),
            model_name=model_name,
            image_data_url=encode_jpeg_data_url(
                shrink_map(self.map_image, max_width=map_preview_max_width)
            ),
            real_photos=bool(self.frames),
        )

    @classmethod
    def from_geotiff_and_npz(
        cls,
        map_path: Path,
        features_path: Path,
        *,
        fov_deg: float = 70.0,
        extractor: ExtractorFn | None = None,
        artifacts_dir: Path | None = None,
        split: str = "dev",
        source_id: str = "swissimage",
    ) -> GCSSceneEngine:
        """Load a real GeoTIFF map and pre-extracted ``.npz`` tile descriptors."""
        image, raw_transform, epsg = load_utm_map(str(map_path))
        transform = (
            float(raw_transform[0]),
            float(raw_transform[1]),
            float(raw_transform[2]),
            float(raw_transform[3]),
            float(raw_transform[4]),
            float(raw_transform[5]),
        )
        with np.load(features_path, allow_pickle=False) as npz:
            xy = np.asarray(npz["xy"], dtype=np.float64)
            windows = np.asarray(npz["pixel_window"], dtype=int)
            tiles = [
                Tile(int(col), int(row), int(size), float(x), float(y), size * abs(transform[0]))
                for (col, row, size), (x, y) in zip(windows, xy, strict=True)
            ]
            descriptors: dict[str, np.ndarray] = {}
            for key in VALID_DESCRIPTORS:
                if key in npz.files:
                    descriptors[key] = np.asarray(npz[key], dtype=np.float64)
            model_name = str(npz["model"].item()) if "model" in npz.files else "dinov2_vits14"
        if not descriptors:
            raise ValueError(f"No descriptor arrays ('cls'/'gem'/'vlad') found in {features_path}")

        metres_per_pixel = abs(transform[0])
        median_tile_px = float(np.median(windows[:, 2]))
        footprint_m = median_tile_px * metres_per_pixel
        altitude_m = footprint_m / (2.0 * math.tan(math.radians(fov_deg) / 2.0))

        ext = extractor if extractor is not None else DinoV2Extractor(model_name=model_name)
        return cls(
            name=map_path.stem,
            map_image=image,
            transform=transform,
            epsg=int(epsg),
            tiles=tiles,
            tile_descriptors=descriptors,
            footprint_m=footprint_m,
            altitude_m=altitude_m,
            fov_deg=fov_deg,
            model_name=model_name,
            extractor=ext,
            artifacts_dir=artifacts_dir,
            split=split,
            source_id=source_id,
        )

    @classmethod
    def from_geotiff(
        cls,
        map_path: Path,
        *,
        altitude_m: float = 80.0,
        fov_deg: float = 70.0,
        tile_overlap: float = 0.5,
        descriptors: Sequence[str] | None = None,
        model_name: str = "dinov2_vits14",
        extractor: ExtractorFn | None = None,
        batch_size: int = 16,
        seed: int = 0,
        vlad_model_path: Path | None = None,
        artifacts_dir: Path | None = None,
        split: str = "dev",
        source_id: str = "custom_geotiff",
        feature_cache: TileFeatureCache | None = None,
        frames: Sequence[FlightFrame] = (),
        query_map_path: Path | None = None,
        more_map_parts: Sequence[Path] = (),
        map_cache_dir: Path | None = None,
    ) -> GCSSceneEngine:
        """Load a UTM GeoTIFF, tile it, and index DINOv2 features, cached or computed now.

        With ``frames``, queries are real UAV photos instead of crops rendered from the map.
        With ``query_map_path``, crops are rendered from that imagery (another survey year).
        ``more_map_parts`` are the other files of a map that comes in parts.
        """
        report_step("Reading the map")
        image, raw_transform, epsg = load_utm_map(
            [map_path, *more_map_parts], cache_dir=map_cache_dir
        )
        transform = (
            float(raw_transform[0]),
            float(raw_transform[1]),
            float(raw_transform[2]),
            float(raw_transform[3]),
            float(raw_transform[4]),
            float(raw_transform[5]),
        )
        query_image: np.ndarray | None = None
        if query_map_path is not None:
            query_image, query_transform, query_epsg = load_utm_map(
                query_map_path, cache_dir=map_cache_dir
            )
            if (query_transform, query_epsg) != (raw_transform, epsg):
                raise ValueError("Query imagery and map must share one pixel grid")
        metres_per_pixel = abs(transform[0])
        footprint_m = ground_footprint_m(altitude_m, fov_deg)
        tile_size = round(footprint_m / metres_per_pixel)
        height, width = image.shape[:2]
        tiles = make_tiles(width, height, tile_size, transform, overlap=tile_overlap)
        crops = [image[t.row : t.row + t.size, t.col : t.col + t.size] for t in tiles]

        desc_map, active_ext, active_model = _prepare_descriptors_and_extractor(
            crops,
            requested_descriptors=descriptors,
            extractor=extractor,
            model_name=model_name,
            batch_size=batch_size,
            split=split,
            seed=seed,
            vlad_model_path=vlad_model_path,
            feature_cache=feature_cache,
        )
        report_step("Preparing the view")
        return cls(
            name=map_path.stem,
            map_image=image,
            transform=transform,
            epsg=int(epsg),
            tiles=tiles,
            tile_descriptors=desc_map,
            footprint_m=footprint_m,
            altitude_m=altitude_m,
            fov_deg=fov_deg,
            model_name=active_model,
            extractor=active_ext,
            artifacts_dir=artifacts_dir,
            split=split,
            source_id=source_id,
            frames=frames,
            query_image=query_image,
        )

    @classmethod
    def from_synthetic(
        cls,
        *,
        map_size: int = 1200,
        resolution_m: float = 0.5,
        altitude_m: float = 80.0,
        fov_deg: float = 70.0,
        seed: int = 0,
        model_name: str = "dinov2_vits14",
        extractor: ExtractorFn | None = None,
        descriptors: Sequence[str] | None = None,
        vlad_model_path: Path | None = None,
        split: str = "dev",
        source_id: str = "synthetic",
        batch_size: int = 16,
        artifacts_dir: Path | None = None,
    ) -> GCSSceneEngine:
        """Build a synthetic north-up map scene and index its tiles with FAISS."""
        world = make_world(map_size, seed=seed)
        transform = (resolution_m, 0.0, 0.0, 0.0, -resolution_m, 0.0)
        footprint_m = ground_footprint_m(altitude_m, fov_deg)
        tile_size = round(footprint_m / resolution_m)
        tiles = make_tiles(map_size, map_size, tile_size, transform, overlap=0.5)
        crops = [world[t.row : t.row + t.size, t.col : t.col + t.size] for t in tiles]

        desc_map, active_ext, active_model = _prepare_descriptors_and_extractor(
            crops,
            requested_descriptors=descriptors,
            extractor=extractor,
            model_name=model_name,
            batch_size=batch_size,
            split=split,
            seed=seed,
            vlad_model_path=vlad_model_path,
        )
        return cls(
            name=f"synthetic_{map_size}px_seed{seed}",
            map_image=world,
            transform=transform,
            epsg=None,
            tiles=tiles,
            tile_descriptors=desc_map,
            footprint_m=footprint_m,
            altitude_m=altitude_m,
            fov_deg=fov_deg,
            model_name=active_model,
            extractor=active_ext,
            artifacts_dir=artifacts_dir,
            split=split,
            source_id=source_id,
        )

    def _safe_bounds_px(self) -> tuple[float, float, float, float]:
        metres_per_pixel = abs(self.transform[0])
        margin_px = (self.footprint_m / metres_per_pixel) * (math.sqrt(2.0) / 2.0)
        h, w = self.map_image.shape[:2]
        min_col = min(margin_px, w * 0.25)
        max_col = max(w - margin_px, w * 0.75)
        min_row = min(margin_px, h * 0.25)
        max_row = max(h - margin_px, h * 0.75)
        return min_col, max_col, min_row, max_row

    def _clamp_to_map(self, map_col: float, map_row: float) -> tuple[float, float]:
        """Keep a point on the map. Near the edge, part of the frame may lie outside it."""
        height, width = self.map_image.shape[:2]
        return float(np.clip(map_col, 0.0, width)), float(np.clip(map_row, 0.0, height))

    def _map_coverage(self, east: float, north: float, heading_deg: float) -> float:
        return frame_map_coverage(
            self.query_image.shape, self.transform, east, north, heading_deg, self.footprint_m
        )

    def _click_offset(
        self, map_col: float | None, map_row: float | None, east: float, north: float
    ) -> tuple[tuple[float, float] | None, float | None]:
        """Return the clicked map position and its distance to the frame used instead."""
        if map_col is None or map_row is None:
            return None, None
        a, _b, c, _d, e, f = self.transform
        x, y = a * map_col + c, e * map_row + f
        return (x, y), math.hypot(east - x, north - y)

    def load_frame(self, frame: FlightFrame) -> QuerySample:
        """Load a real UAV photo with its recorded pose."""
        return QuerySample(
            image=frame.load_image(max_side=REAL_FRAME_MAX_SIDE),
            x=frame.x,
            y=frame.y,
            heading_deg=frame.heading_deg,
            altitude_m=frame.altitude_m,
            footprint_m=frame.footprint_m,
            frame_id=frame.frame_id,
        )

    def _pick_frame(
        self, map_col: float | None, map_row: float | None, rng: np.random.Generator
    ) -> FlightFrame:
        """Return the frame nearest to a map pixel, or a random one."""
        if map_col is None or map_row is None:
            return self.frames[int(rng.integers(len(self.frames)))]
        a, _b, c, _d, e, f = self.transform
        x, y = a * map_col + c, e * map_row + f
        return min(self.frames, key=lambda frame: math.hypot(frame.x - x, frame.y - y))

    def localize_at(
        self,
        *,
        map_col: float | None = None,
        map_row: float | None = None,
        heading_deg: float | None = None,
        heading_error_deg: float = 0.0,
        descriptor: str = "gem",
        search_radius_m: float | None = None,
        noise_sigma: float = 0.0,
        brightness_gain: float = 1.0,
        top_k: int = 3,
        confidence_threshold: float = 0.0,
        seed: int | None = None,
        pitch_deg: float = 0.0,
        roll_deg: float = 0.0,
        defocus_blur_sigma: float = 0.0,
        motion_blur_px: float = 0.0,
        motion_blur_angle_deg: float = 0.0,
        speed_mps: float = 0.0,
        exposure_s: float = 0.0,
        snr_db: float | None = None,
        packet_loss_prob: float = 0.0,
        frames_since_fix: int = 0,
        transmission_interval_s: float = 0.0,
        max_speed_mps: float = 0.0,
        altitude_error_m: float = 0.0,
        stage3_matcher: str = "none",
        stage4_pose: str = "none",
        include_perturbation_strip: bool = False,
        local_matcher: LocalMatcher | None = None,
        dense_matcher: DenseMatcher | None = None,
    ) -> LocalizationPayload:
        """Run Stages 1-5 on a frame rendered from the map, or on a real UAV photo.

        In scenes with real frames, the photo nearest to ``map_col``/``map_row`` (or a random
        one) is used with its recorded heading, and ``heading_deg`` is ignored.
        """
        if descriptor not in self.tile_descriptors:
            available = ", ".join(self.tile_descriptors)
            raise ValueError(f"Unknown descriptor {descriptor!r}; available: {available}")
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        if stage3_matcher not in VALID_STAGE3_MATCHERS:
            raise ValueError(
                f"Invalid stage3_matcher {stage3_matcher!r}; expected one of "
                f"{VALID_STAGE3_MATCHERS}"
            )
        if stage4_pose not in VALID_STAGE4_POSES:
            raise ValueError(
                f"Invalid stage4_pose {stage4_pose!r}; expected one of {VALID_STAGE4_POSES}"
            )
        validate_tilt_angle(pitch_deg, "pitch_deg")
        validate_tilt_angle(roll_deg, "roll_deg")
        _validate_blur_params(
            defocus_blur_sigma=defocus_blur_sigma,
            motion_blur_px=motion_blur_px,
            motion_blur_angle_deg=motion_blur_angle_deg,
            speed_mps=speed_mps,
            exposure_s=exposure_s,
        )
        if not (math.isfinite(packet_loss_prob) and 0.0 <= packet_loss_prob <= 1.0):
            raise ValueError(f"packet_loss_prob must be within [0, 1], got {packet_loss_prob!r}")
        if snr_db is not None and not math.isfinite(float(snr_db)):
            raise ValueError(f"snr_db must be finite, got {snr_db!r}")
        if not math.isfinite(float(altitude_error_m)):
            raise ValueError(f"altitude_error_m must be finite, got {altitude_error_m!r}")

        effective_search_radius_m: float | None = None
        if search_radius_m is not None and search_radius_m > 0:
            effective_search_radius_m = expand_radius(
                search_radius_m,
                frames_since_fix,
                transmission_interval_s,
                max_speed_mps,
            )

        self._query_counter += 1
        rng = np.random.default_rng(self._query_counter if seed is None else seed)
        frame: FlightFrame | None = None
        if self.frames:
            frame = self._pick_frame(map_col, map_row, rng)
            east, north, true_heading = frame.x, frame.y, frame.heading_deg
            true_altitude_m, frame_footprint_m = frame.altitude_m, frame.footprint_m
        else:
            if map_col is None or map_row is None:
                min_col, max_col, min_row, max_row = self._safe_bounds_px()
                col = float(rng.uniform(min_col, max_col))
                row = float(rng.uniform(min_row, max_row))
            else:
                col, row = self._clamp_to_map(map_col, map_row)
            true_heading = (
                float(rng.uniform(0.0, 360.0))
                if heading_deg is None
                else float(heading_deg) % 360.0
            )
            a, _b, c, _d, e, f = self.transform
            east = a * col + c
            north = e * row + f
            true_altitude_m, frame_footprint_m = self.altitude_m, self.footprint_m
        frame_id = frame.frame_id if frame is not None else None
        requested_xy, moved_m = self._click_offset(map_col, map_row, east, north)
        map_coverage = None if frame is not None else self._map_coverage(east, north, true_heading)

        t0 = time.perf_counter()

        # Simulated RF packet loss before query reaches the GCS.
        dropped = bool(simulate_packet_drops(1, packet_loss_prob, rng=rng)[0])
        if dropped:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return LocalizationPayload(
                query="",
                north_aligned="",
                top_k_tiles=(),
                predicted_xy=None,
                ground_truth_xy=(east, north),
                prior_xy=None,
                search_radius_m=search_radius_m,
                effective_search_radius_m=effective_search_radius_m,
                heading_deg=None,
                ground_truth_heading_deg=true_heading,
                altitude_m=None,
                confidence=0.0,
                error_radius_m=None,
                horizontal_error_m=None,
                elapsed_ms=elapsed_ms,
                descriptor=descriptor,
                status="no reliable position found",
                packet_dropped=True,
                frame_id=frame_id,
                requested_xy=requested_xy,
                moved_m=moved_m,
                map_coverage=map_coverage,
                perturbation_strip=None,
                stage3=None,
                stage4=None,
                stage5={
                    "accepted": False,
                    "confidence_score": 0.0,
                    "error_radius_m": None,
                    "message": REJECTION_MESSAGE,
                    "packet_dropped": True,
                },
            )

        raw_frame = (
            self.load_frame(frame).image
            if frame is not None
            else render_georeferenced_frame(
                self.query_image,
                self.transform,
                east,
                north,
                true_heading,
                self.footprint_m,
                size=224,
                fill=self.outside_rgb,
            )
        )

        # Geometric tilt and optical blur perturbations (before noise and north-alignment).
        tilt_blur_u8 = apply_tilt_perturbation(
            raw_frame,
            pitch_deg=pitch_deg,
            roll_deg=roll_deg,
            fov_deg=self.fov_deg,
        )
        resolved_blur_px = (
            float(motion_blur_px)
            if motion_blur_px > 0.0
            else (
                motion_blur_length_px(
                    speed_mps,
                    exposure_s,
                    frame_footprint_m / raw_frame.shape[1],
                )
                if speed_mps > 0.0
                else 0.0
            )
        )
        if resolved_blur_px > 0.0:
            tilt_blur_u8 = apply_motion_blur(
                tilt_blur_u8,
                resolved_blur_px,
                angle_deg=motion_blur_angle_deg,
            )
        if defocus_blur_sigma > 0.0:
            tilt_blur_u8 = apply_gaussian_blur(tilt_blur_u8, defocus_blur_sigma)

        # Brightness gain, pixel noise, and RF-link AWGN.
        degraded = tilt_blur_u8.astype(np.float64) * brightness_gain
        if noise_sigma > 0:
            degraded = degraded + rng.normal(0.0, noise_sigma, size=raw_frame.shape)
        query_u8 = np.clip(np.rint(degraded), 0, 255).astype(np.uint8)
        if snr_db is not None:
            query_u8 = apply_awgn(query_u8, float(snr_db), rng=rng)

        # North-alignment and optional barometric altitude rescaling.
        sign = float(rng.choice([-1.0, 1.0])) if heading_error_deg != 0 else 1.0
        telemetry_heading = (true_heading + sign * abs(heading_error_deg)) % 360.0
        telemetry_alt = true_altitude_m
        # Stages 3 and 4 always use this image: Stage 4 derives the altitude from its scale.
        match_u8 = preprocess_query(query_u8, telemetry_heading)
        aligned_u8 = match_u8
        if altitude_error_m != 0.0:
            telemetry_alt = max(1.0, true_altitude_m + altitude_error_m)
            # At the true resolution of the query, the zoom is telemetry / true altitude.
            query_mpp = ground_footprint_m(true_altitude_m, self.fov_deg) / query_u8.shape[1]
            aligned_u8 = preprocess_query(
                query_u8,
                telemetry_heading,
                altitude_m=telemetry_alt,
                fov_deg=self.fov_deg,
                tile_resolution_m=query_mpp,
                output_size=(query_u8.shape[0], query_u8.shape[1]),
            )

        # Stage 2: FAISS IndexFlatIP retrieval with optional expanding search radius R.
        feats = self.extractor([aligned_u8])
        query_vec = np.asarray(feats[descriptor][0], dtype=np.float64)

        prior_xy: tuple[float, float] | None = None
        if (
            search_radius_m is not None
            and search_radius_m > 0
            and effective_search_radius_m is not None
        ):
            angle = float(rng.uniform(0.0, 2.0 * math.pi))
            offset = (search_radius_m / 2.0) * math.sqrt(float(rng.random()))
            px = east + offset * math.cos(angle)
            py = north + offset * math.sin(angle)
            prior_xy = (px, py)

        k = min(top_k, len(self.tiles))
        matches = self.retriever.search(
            descriptor,
            query_vec,
            k=k,
            prior_xy=prior_xy,
            search_radius_m=effective_search_radius_m,
        )

        # Build candidate tiles and crops once for optional Stages 3 and 4.
        cand_tiles: list[CandidateTile] = []
        cand_crops: dict[int, np.ndarray] = {}
        for m in matches:
            crop = self.map_image[
                m.tile.row : m.tile.row + m.tile.size, m.tile.col : m.tile.col + m.tile.size
            ]
            cand_crops[m.tile_index] = crop
            cand_tiles.append(
                CandidateTile(
                    tile=m.tile,
                    image=crop,
                    retrieval_score=float(m.score),
                )
            )

        # Stage 3: optional local-matcher RANSAC re-ranking.
        stage3_summary: dict[str, Any] | None = None
        ranked_entries: list[tuple[int, float, int | None]] = [
            (m.tile_index, float(m.score), None) for m in matches
        ]
        stage4_candidates: list[CandidateTile] = cand_tiles
        tile_index_by_obj = {
            id(ct.tile): m.tile_index for ct, m in zip(cand_tiles, matches, strict=True)
        }

        if stage3_matcher != "none" and cand_tiles:
            active_local = (
                local_matcher
                if local_matcher is not None
                else (
                    _OfflineStubLocalMatcher()
                    if stage3_matcher == "stub"
                    else shared_matcher(
                        SuperPointLightGlueMatcher
                        if stage3_matcher == "superpoint_lightglue"
                        else LoFTRMatcher
                    )
                )
            )
            reranked = rerank_candidates(
                match_u8,
                cand_tiles,
                active_local,
                top_k=len(cand_tiles),
                seed=0 if seed is None else seed,
            )
            ranked_entries = [
                (
                    tile_index_by_obj[id(res.candidate.tile)],
                    float(res.candidate.retrieval_score),
                    int(res.inlier_count),
                )
                for res in reranked.ranked
            ]
            stage4_candidates = reranked.to_stage4_candidates(top_k=min(3, len(reranked.ranked)))
            stage3_summary = {
                "matcher": stage3_matcher,
                "top2_inlier_margin": int(reranked.top2_inlier_margin),
                "elapsed_ms": reranked.elapsed_s * 1000.0,
                "candidates": [
                    {
                        "tile_index": tile_index_by_obj[id(res.candidate.tile)],
                        "match_count": int(res.match_count),
                        "inlier_count": int(res.inlier_count),
                        "inlier_ratio": float(res.inlier_ratio),
                        "mean_inlier_error_px": res.mean_inlier_error_px,
                    }
                    for res in reranked.ranked
                ],
            }

        # Stage 4: optional dense matching + 4-DoF similarity pose estimation.
        stage4_summary: dict[str, Any] | None = None
        pose_estimate: PoseEstimate | None = None
        if stage4_pose != "none" and stage4_candidates:
            active_dense = (
                dense_matcher
                if dense_matcher is not None
                else (
                    _OfflineStubDenseMatcher()
                    if stage4_pose == "stub"
                    else shared_matcher(RoMaMatcher)
                )
            )
            pose_estimate = estimate_pose_from_candidates(
                match_u8,
                stage4_candidates,
                self.transform,
                self.fov_deg,
                active_dense,
                top_k=min(3, len(stage4_candidates)),
                prior_heading_deg=telemetry_heading,
                seed=0 if seed is None else seed,
            )
            if pose_estimate is None:
                stage4_summary = {"matcher": stage4_pose, "pose_found": False}
            else:
                stage4_summary = {
                    "matcher": stage4_pose,
                    "pose_found": True,
                    "x": float(pose_estimate.x),
                    "y": float(pose_estimate.y),
                    "heading_deg": float(pose_estimate.heading_deg),
                    "altitude_m": float(pose_estimate.altitude_m),
                    "footprint_m": float(pose_estimate.footprint_m),
                    "match_count": int(pose_estimate.match_count),
                    "inlier_count": int(pose_estimate.inlier_count),
                    "inlier_ratio": float(pose_estimate.inlier_ratio),
                    "top2_margin": int(pose_estimate.top2_margin),
                    "mean_inlier_error_px": float(pose_estimate.mean_inlier_error_px),
                    "elapsed_ms": pose_estimate.elapsed_s * 1000.0,
                }

        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        top_tiles: list[TileCandidatePayload] = []
        for rank_idx, (tile_idx, score_val, inliers) in enumerate(ranked_entries, start=1):
            t = self.tiles[tile_idx]
            crop = cand_crops[tile_idx]
            top_tiles.append(
                TileCandidatePayload(
                    tile_index=tile_idx,
                    rank=rank_idx,
                    col=t.col,
                    row=t.row,
                    size=t.size,
                    x=t.x,
                    y=t.y,
                    similarity=score_val,
                    inlier_count=inliers,
                    image_data_url=encode_jpeg_data_url(crop, max_side=192),
                )
            )

        query_url = encode_jpeg_data_url(query_u8, max_side=224)
        aligned_url = encode_jpeg_data_url(aligned_u8, max_side=224)
        strip: tuple[PerturbationStepPayload, ...] | None = None
        if include_perturbation_strip:
            strip = (
                PerturbationStepPayload(
                    label="Raw",
                    image_data_url=encode_jpeg_data_url(raw_frame, max_side=224),
                ),
                PerturbationStepPayload(
                    label="Tilt/Blur",
                    image_data_url=encode_jpeg_data_url(tilt_blur_u8, max_side=224),
                ),
                PerturbationStepPayload(label="Noise/AWGN", image_data_url=query_url),
                PerturbationStepPayload(
                    label="North-Aligned & Scaled",
                    image_data_url=aligned_url,
                ),
                PerturbationStepPayload(
                    label="Top-1 Tile",
                    image_data_url=top_tiles[0].image_data_url if top_tiles else "",
                ),
            )

        if not top_tiles:
            status: LocalizationStatus = "no reliable position found"
            return LocalizationPayload(
                query=query_url,
                north_aligned=aligned_url,
                top_k_tiles=(),
                predicted_xy=None,
                ground_truth_xy=(east, north),
                prior_xy=prior_xy,
                search_radius_m=search_radius_m,
                effective_search_radius_m=effective_search_radius_m,
                heading_deg=None,
                ground_truth_heading_deg=true_heading,
                altitude_m=telemetry_alt,
                confidence=0.0,
                error_radius_m=None,
                horizontal_error_m=None,
                elapsed_ms=elapsed_ms,
                descriptor=descriptor,
                status=status,
                packet_dropped=False,
                frame_id=frame_id,
                requested_xy=requested_xy,
                moved_m=moved_m,
                map_coverage=map_coverage,
                perturbation_strip=strip,
                stage3=stage3_summary,
                stage4=stage4_summary,
                stage5={
                    "accepted": False,
                    "confidence_score": 0.0,
                    "error_radius_m": None,
                    "message": REJECTION_MESSAGE,
                    "match_count": 0,
                    "inlier_ratio": 0.0,
                    "top2_margin": 0.0,
                },
            )

        top1 = top_tiles[0]
        # As in ``LocalizationPipeline``: the best tile does not replace a pose that was not found.
        pose_missing = stage4_summary is not None and pose_estimate is None
        if pose_estimate is not None:
            signals = ConfidenceSignals.from_pose_estimate(pose_estimate)
            confidence = compute_confidence_score(signals)
            match_count_sig = signals.match_count
            inlier_ratio_sig = signals.inlier_ratio
            top2_margin_sig = float(signals.top2_margin)
        elif pose_missing:
            confidence, match_count_sig, inlier_ratio_sig, top2_margin_sig = 0.0, 0, 0.0, 0.0
        else:
            margin = (
                (top1.similarity - top_tiles[1].similarity)
                if len(top_tiles) > 1
                else top1.similarity
            )
            # Retrieval-only bounded [0, 1] confidence proxy when Stage 4 is disabled.
            confidence = float(
                np.clip(0.75 * max(top1.similarity, 0.0) + 0.25 * max(margin, 0.0), 0.0, 1.0)
            )
            match_count_sig = 0
            inlier_ratio_sig = 0.0
            top2_margin_sig = float(max(margin, 0.0))

        if pose_missing or confidence < confidence_threshold:
            status = "no reliable position found"
            predicted_xy: tuple[float, float] | None = None
            horizontal_error_m: float | None = None
            error_radius_m: float | None = None
            est_heading: float | None = None
            est_altitude_m: float | None = telemetry_alt
        else:
            status = "ok"
            if pose_estimate is not None:
                predicted_xy = (float(pose_estimate.x), float(pose_estimate.y))
                est_heading = float(pose_estimate.heading_deg)
                est_altitude_m = float(pose_estimate.altitude_m)
            else:
                predicted_xy = (top1.x, top1.y)
                est_heading = telemetry_heading
                est_altitude_m = telemetry_alt
            horizontal_error_m = float(math.hypot(predicted_xy[0] - east, predicted_xy[1] - north))
            # Placeholder without a coverage guarantee: ``error_radius_calibrated`` stays False.
            error_radius_m = float(self.footprint_m * (0.35 + 0.65 * (1.0 - confidence)))

        stage5_summary: dict[str, Any] = {
            "accepted": status == "ok",
            "confidence_score": confidence,
            "error_radius_m": error_radius_m,
            "message": "ok" if status == "ok" else REJECTION_MESSAGE,
            "match_count": match_count_sig,
            "inlier_ratio": inlier_ratio_sig,
            "top2_margin": top2_margin_sig,
        }

        return LocalizationPayload(
            query=query_url,
            north_aligned=aligned_url,
            top_k_tiles=tuple(top_tiles),
            predicted_xy=predicted_xy,
            ground_truth_xy=(east, north),
            prior_xy=prior_xy,
            search_radius_m=search_radius_m,
            effective_search_radius_m=effective_search_radius_m,
            heading_deg=est_heading,
            ground_truth_heading_deg=true_heading,
            altitude_m=est_altitude_m,
            confidence=confidence,
            error_radius_m=error_radius_m,
            horizontal_error_m=horizontal_error_m,
            elapsed_ms=elapsed_ms,
            descriptor=descriptor,
            status=status,
            packet_dropped=False,
            frame_id=frame_id,
            requested_xy=requested_xy,
            moved_m=moved_m,
            map_coverage=map_coverage,
            perturbation_strip=strip,
            stage3=stage3_summary,
            stage4=stage4_summary,
            stage5=stage5_summary,
        )

    def list_artifacts(self) -> list[dict[str, Any]]:
        """Return saved experiment runs from ``artifacts_dir``."""
        return load_experiment_artifacts(self.artifacts_dir)
