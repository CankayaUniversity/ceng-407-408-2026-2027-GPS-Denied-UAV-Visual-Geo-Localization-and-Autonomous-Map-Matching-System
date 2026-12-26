"""Stage 1-2 retrieval ablation runner, stratification, paired McNemar stats, and SVG plotting."""

from __future__ import annotations

import math
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from uav_geoloc.data import UAVVisLocDataset
from uav_geoloc.evaluation import (
    FrameEvaluationRecord,
    flight_bootstrap_ci,
    holm_bonferroni,
    mcnemar_test,
    wilson_confidence_interval,
)
from uav_geoloc.features import DinoV2Extractor, VladPCA, gem_pool, l2_normalize
from uav_geoloc.maps import load_utm_map
from uav_geoloc.retrieval import TileRetriever, preprocess_query
from uav_geoloc.synthetic import make_world, render_frame
from uav_geoloc.tiling import Tile, ground_footprint_m, make_tiles

TokenExtractorFn = Callable[[list[np.ndarray]], tuple[np.ndarray, np.ndarray]]

PAIRWISE_COMPARISONS: tuple[tuple[str, str], ...] = (
    ("vlad512", "cls"),
    ("vlad512", "gem"),
    ("vlad256", "cls"),
    ("vlad256", "gem"),
    ("vlad512", "vlad256"),
    ("gem", "cls"),
)


@dataclass(frozen=True)
class AblationDatasetConfig:
    """Dataset settings for multi-region retrieval ablation."""

    name: str
    fit_split: str = "dev"
    eval_splits: tuple[str, ...] = ("dev", "val")
    manifest_path: str | None = None
    map_size: int = 1600
    resolution_m: float = 0.5
    fov_deg: float = 70.0
    tile_overlap: float = 0.5
    max_frames_per_region: int = 40
    frame_stride: int = 1
    frame_size: int = 224
    synthetic_altitudes_m: tuple[float, ...] = (60.0, 100.0, 160.0)


@dataclass(frozen=True)
class AblationRetrievalConfig:
    """Backbone and aggregation settings for retrieval ablation."""

    model_name: str = "dinov2_vits14"
    image_size: int = 224
    batch_size: int = 16
    vlad_clusters: int = 32
    vlad_dims: tuple[int, ...] = (256, 512)
    descriptors: tuple[str, ...] = ("cls", "gem", "vlad256", "vlad512")


@dataclass(frozen=True)
class AblationEvalConfig:
    """Controlled factor levels and fixed statistical settings."""

    radii_m: tuple[float | None, ...] = (100.0, 250.0, 500.0, None)
    heading_errors_deg: tuple[float, ...] = (0.0, 10.0, 30.0)
    ks: tuple[int, ...] = (1, 5, 10)
    altitude_bins_m: tuple[float, ...] = (0.0, 80.0, 140.0, 300.0)
    alpha: float = 0.05
    confidence: float = 0.95
    n_boot: int = 500


@dataclass(frozen=True)
class RetrievalAblationConfig:
    """Top-level configuration for Issue #31 retrieval ablation."""

    name: str
    seed: int
    dataset: AblationDatasetConfig
    retrieval: AblationRetrievalConfig
    evaluation: AblationEvalConfig


@dataclass(frozen=True)
class AblationQuery:
    """Single nadir query frame with pose and stratification metadata."""

    query_id: str
    flight_id: str
    region_id: str
    split: str
    terrain: str
    image: np.ndarray
    x: float
    y: float
    heading_deg: float
    altitude_m: float
    footprint_m: float


@dataclass(frozen=True)
class AblationRegionScene:
    """Reference map, UTM tiles, and queries for one geographically disjoint region."""

    region_id: str
    flight_id: str
    split: str
    terrain: str
    map_image: np.ndarray
    tiles: tuple[Tile, ...]
    queries: tuple[AblationQuery, ...]
    footprint_m: float


@dataclass(frozen=True)
class QueryRecallOutcome:
    """Per-query retrieval outcome for one (descriptor, radius, heading_error) trial."""

    query_id: str
    flight_id: str
    region_id: str
    split: str
    terrain: str
    altitude_m: float
    descriptor: str
    search_radius_m: float | None
    heading_error_deg: float
    hits_at_k: dict[int, bool]
    latency_ms: float


def load_retrieval_ablation_config(path: Path) -> RetrievalAblationConfig:
    """Load and strictly validate a RetrievalAblationConfig YAML file.

    Enforces ``fit_split == 'dev'`` and rejects ``'test'`` in ``eval_splits`` so
    ablation and descriptor selection never leak held-out test data.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Ablation config not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Ablation config must be a YAML mapping: {path}")

    ds_raw = raw.get("dataset")
    if not isinstance(ds_raw, dict) or "name" not in ds_raw:
        raise ValueError("Config must include a 'dataset' mapping with 'name'")

    fit_split = str(ds_raw.get("fit_split", "dev"))
    if fit_split != "dev":
        raise ValueError(f"VLAD+PCA fitting is only allowed on fit_split='dev', got {fit_split!r}")

    eval_splits = tuple(str(s) for s in ds_raw.get("eval_splits", ("dev", "val")))
    if not eval_splits:
        raise ValueError("dataset.eval_splits must be non-empty")
    for split in eval_splits:
        if split == "test":
            raise ValueError(
                "Retrieval ablation must never touch split='test'; use 'dev' and 'val' only"
            )
        if split not in ("dev", "val"):
            raise ValueError(f"Unsupported split {split!r}; expected 'dev' or 'val'")

    alt_list = tuple(float(a) for a in ds_raw.get("synthetic_altitudes_m", (60.0, 100.0, 160.0)))
    manifest_raw = ds_raw.get("manifest_path")
    dataset = AblationDatasetConfig(
        name=str(ds_raw["name"]),
        fit_split=fit_split,
        eval_splits=eval_splits,
        manifest_path=str(manifest_raw) if manifest_raw is not None else None,
        map_size=int(ds_raw.get("map_size", 1600)),
        resolution_m=float(ds_raw.get("resolution_m", 0.5)),
        fov_deg=float(ds_raw.get("fov_deg", 70.0)),
        tile_overlap=float(ds_raw.get("tile_overlap", 0.5)),
        max_frames_per_region=int(ds_raw.get("max_frames_per_region", 40)),
        frame_stride=max(1, int(ds_raw.get("frame_stride", 1))),
        frame_size=int(ds_raw.get("frame_size", 224)),
        synthetic_altitudes_m=alt_list,
    )

    ret_raw = raw.get("retrieval", {})
    if not isinstance(ret_raw, dict):
        raise ValueError("Config 'retrieval' must be a mapping")
    vlad_dims = tuple(int(d) for d in ret_raw.get("vlad_dims", (256, 512)))
    if not vlad_dims or any(d < 1 for d in vlad_dims):
        raise ValueError("retrieval.vlad_dims must contain positive integers")
    descriptors = tuple(
        str(d) for d in ret_raw.get("descriptors", ("cls", "gem", *(f"vlad{d}" for d in vlad_dims)))
    )
    retrieval = AblationRetrievalConfig(
        model_name=str(ret_raw.get("model_name", "dinov2_vits14")),
        image_size=int(ret_raw.get("image_size", 224)),
        batch_size=int(ret_raw.get("batch_size", 16)),
        vlad_clusters=int(ret_raw.get("vlad_clusters", 32)),
        vlad_dims=vlad_dims,
        descriptors=descriptors,
    )

    ev_raw = raw.get("evaluation", {})
    if not isinstance(ev_raw, dict):
        raise ValueError("Config 'evaluation' must be a mapping")
    radii = tuple(
        float(r) if r is not None else None
        for r in ev_raw.get("radii_m", (100.0, 250.0, 500.0, None))
    )
    headings = tuple(float(h) for h in ev_raw.get("heading_errors_deg", (0.0, 10.0, 30.0)))
    ks = tuple(sorted({int(k) for k in ev_raw.get("ks", (1, 5, 10))}))
    alt_bins = tuple(float(b) for b in ev_raw.get("altitude_bins_m", (0.0, 80.0, 140.0, 300.0)))
    if len(alt_bins) < 2 or any(alt_bins[i] >= alt_bins[i + 1] for i in range(len(alt_bins) - 1)):
        raise ValueError("evaluation.altitude_bins_m must be strictly increasing with >= 2 edges")

    evaluation = AblationEvalConfig(
        radii_m=radii,
        heading_errors_deg=headings,
        ks=ks,
        altitude_bins_m=alt_bins,
        alpha=float(ev_raw.get("alpha", 0.05)),
        confidence=float(ev_raw.get("confidence", 0.95)),
        n_boot=int(ev_raw.get("n_boot", 500)),
    )

    return RetrievalAblationConfig(
        name=str(raw.get("name", path.stem)),
        seed=int(raw.get("seed", 0)),
        dataset=dataset,
        retrieval=retrieval,
        evaluation=evaluation,
    )


def build_synthetic_ablation_scenes(
    cfg: AblationDatasetConfig,
    seed: int,
) -> dict[str, list[AblationRegionScene]]:
    """Build disjoint synthetic dev/val scenes across 4 terrains and multiple altitudes."""
    region_specs = (
        ("syn_dev_01", "dev", "urban", seed + 10),
        ("syn_dev_02", "dev", "agricultural", seed + 20),
        ("syn_val_01", "val", "rural", seed + 30),
        ("syn_val_02", "val", "forest", seed + 40),
    )
    by_split: dict[str, list[AblationRegionScene]] = {"dev": [], "val": []}
    ref_alt = float(np.median(cfg.synthetic_altitudes_m))
    ref_footprint = ground_footprint_m(ref_alt, cfg.fov_deg)
    transform = (cfg.resolution_m, 0.0, 0.0, 0.0, -cfg.resolution_m, 0.0)
    tile_size = round(ref_footprint / cfg.resolution_m)
    extent = cfg.map_size * cfg.resolution_m

    for region_id, split, terrain, region_seed in region_specs:
        if split != cfg.fit_split and split not in cfg.eval_splits:
            continue
        world = make_world(cfg.map_size, seed=region_seed)
        tiles = tuple(
            make_tiles(cfg.map_size, cfg.map_size, tile_size, transform, overlap=cfg.tile_overlap)
        )
        rng = np.random.default_rng(region_seed + 1000)
        max_footprint = ground_footprint_m(max(cfg.synthetic_altitudes_m), cfg.fov_deg)
        margin = min(max_footprint * 0.75, extent * 0.25)
        truth = rng.uniform(margin, extent - margin, (cfg.max_frames_per_region, 2)) * (1.0, -1.0)
        headings = rng.uniform(0.0, 360.0, cfg.max_frames_per_region)

        queries: list[AblationQuery] = []
        for idx, ((east, north), heading) in enumerate(zip(truth, headings, strict=True)):
            alt = float(cfg.synthetic_altitudes_m[idx % len(cfg.synthetic_altitudes_m)])
            # Keep frame footprint matched to reference tile scale while recording altitude strata.
            q_img = render_frame(
                world,
                cfg.resolution_m,
                float(east),
                float(north),
                float(heading),
                ref_footprint,
                size=cfg.frame_size,
            )
            queries.append(
                AblationQuery(
                    query_id=f"{region_id}_f{idx:04d}",
                    flight_id=f"flight_{region_id}",
                    region_id=region_id,
                    split=split,
                    terrain=terrain,
                    image=q_img,
                    x=float(east),
                    y=float(north),
                    heading_deg=float(heading),
                    altitude_m=alt,
                    footprint_m=ref_footprint,
                )
            )

        by_split[split].append(
            AblationRegionScene(
                region_id=region_id,
                flight_id=f"flight_{region_id}",
                split=split,
                terrain=terrain,
                map_image=world,
                tiles=tiles,
                queries=tuple(queries),
                footprint_m=ref_footprint,
            )
        )

    return by_split


def load_uav_visloc_ablation_scenes(
    cfg: AblationDatasetConfig,
    data_dir: Path,
    repo_root: Path,
) -> dict[str, list[AblationRegionScene]]:
    """Load geographically disjoint dev and val regions from UAV-VisLoc (never touches test)."""
    manifest_path = (
        Path(cfg.manifest_path)
        if cfg.manifest_path and Path(cfg.manifest_path).is_absolute()
        else repo_root / (cfg.manifest_path or "configs/uav_visloc_splits.yaml")
    )
    dataset = UAVVisLocDataset.from_manifest_path(
        data_dir=data_dir,
        manifest_path=manifest_path,
        verify_files=True,
    )
    splits_needed = sorted({cfg.fit_split, *cfg.eval_splits})
    by_split: dict[str, list[AblationRegionScene]] = {s: [] for s in splits_needed}

    for split in splits_needed:
        for flight in dataset.iter_flights(split, allow_test=False):
            absent = [path for path in flight.satellite_map_paths if not path.is_file()]
            if absent:
                raise FileNotFoundError(
                    f"UAV-VisLoc satellite map not found: {absent[0]}. "
                    "Set UAV_GEOLOC_DATA_DIR in your environment or .env file."
                )
            map_image, transform, epsg = load_utm_map(flight.satellite_map_paths)
            flight = flight.in_epsg(epsg)
            metres_per_pixel = abs(transform[0])
            subsampled = flight.frames[:: cfg.frame_stride]
            if cfg.max_frames_per_region > 0:
                subsampled = subsampled[: cfg.max_frames_per_region]
            footprint_m = float(np.mean([f.footprint_m for f in subsampled]))
            tile_size = round(footprint_m / metres_per_pixel)
            tiles = tuple(
                make_tiles(
                    map_image.shape[1],
                    map_image.shape[0],
                    tile_size,
                    transform,
                    overlap=cfg.tile_overlap,
                )
            )
            queries = tuple(
                AblationQuery(
                    query_id=f"{flight.region_id}_{f.frame_id}",
                    flight_id=flight.flight_id,
                    region_id=flight.region_id,
                    split=split,
                    terrain=flight.terrain,
                    # preprocess_query() crops to frame_size, so the photo must already fit.
                    image=f.load_image(max_side=cfg.frame_size),
                    x=f.x,
                    y=f.y,
                    heading_deg=f.heading_deg,
                    altitude_m=f.altitude_m,
                    footprint_m=f.footprint_m,
                )
                for f in subsampled
            )
            by_split[split].append(
                AblationRegionScene(
                    region_id=flight.region_id,
                    flight_id=flight.flight_id,
                    split=split,
                    terrain=flight.terrain,
                    map_image=map_image,
                    tiles=tiles,
                    queries=queries,
                    footprint_m=footprint_m,
                )
            )
    return by_split


def _extract_tokens_batched(
    token_extractor: TokenExtractorFn,
    images: list[np.ndarray],
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    cls_parts: list[np.ndarray] = []
    patch_parts: list[np.ndarray] = []
    for start in range(0, len(images), batch_size):
        cls_b, patch_b = token_extractor(images[start : start + batch_size])
        cls_parts.append(cls_b)
        patch_parts.append(patch_b)
    return np.concatenate(cls_parts, axis=0), np.concatenate(patch_parts, axis=0)


def _descriptors_from_tokens(
    cls_tokens: np.ndarray,
    patch_tokens: np.ndarray,
    vlad_models: Mapping[str, VladPCA],
    descriptors: Sequence[str],
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Compute requested descriptors and per-descriptor aggregation latency (seconds)."""
    out: dict[str, np.ndarray] = {}
    agg_times_s: dict[str, float] = {}
    for key in descriptors:
        t0 = time.perf_counter()
        if key == "cls":
            out[key] = l2_normalize(cls_tokens)
        elif key == "gem":
            out[key] = l2_normalize(gem_pool(patch_tokens))
        elif key in vlad_models:
            out[key] = vlad_models[key](patch_tokens)
        else:
            raise ValueError(f"Unsupported descriptor {key!r}")
        agg_times_s[key] = time.perf_counter() - t0
    return out, agg_times_s


def fit_and_persist_dev_vlad_models(
    dev_scenes: Sequence[AblationRegionScene],
    token_extractor: TokenExtractorFn,
    *,
    num_clusters: int,
    vlad_dims: Sequence[int],
    batch_size: int,
    seed: int,
    save_dir: Path | None = None,
) -> tuple[dict[str, VladPCA], dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Fit VladPCA strictly on ``dev`` reference tiles, optionally save/reload, and cache tokens."""
    if not dev_scenes:
        raise ValueError("dev_scenes must be non-empty to fit VLAD+PCA")
    for scene in dev_scenes:
        if scene.split != "dev":
            raise ValueError(
                f"Refusing to fit VLAD+PCA on non-dev region {scene.region_id!r} "
                f"(split={scene.split!r})"
            )

    cached_tile_tokens: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    patch_collections: list[np.ndarray] = []
    for scene in dev_scenes:
        crops = [
            scene.map_image[t.row : t.row + t.size, t.col : t.col + t.size] for t in scene.tiles
        ]
        cls_t, patch_t = _extract_tokens_batched(token_extractor, crops, batch_size=batch_size)
        cached_tile_tokens[scene.region_id] = (cls_t, patch_t)
        patch_collections.append(patch_t)

    all_dev_patches = np.concatenate(patch_collections, axis=0)
    max_dim = max(vlad_dims)
    base_model = VladPCA.fit(
        all_dev_patches,
        num_clusters=num_clusters,
        out_dim=max_dim,
        seed=seed,
    )

    models: dict[str, VladPCA] = {}
    for dim in vlad_dims:
        key = f"vlad{dim}"
        sub = base_model if dim == max_dim else base_model.with_out_dim(dim)
        if save_dir is not None:
            saved_path = sub.save(save_dir / f"vlad_pca_{dim}.npz")
            sub = VladPCA.load(saved_path)
        models[key] = sub

    return models, cached_tile_tokens


def _altitude_bin_label(altitude_m: float, edges: Sequence[float]) -> str:
    n_bins = len(edges) - 1
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        in_bin = lo <= altitude_m <= hi if i == n_bins - 1 else lo <= altitude_m < hi
        if in_bin:
            lo_s = str(int(lo)) if float(lo).is_integer() else f"{lo:g}"
            hi_s = str(int(hi)) if float(hi).is_integer() else f"{hi:g}"
            bracket = "]" if i == n_bins - 1 else ")"
            return f"[{lo_s}, {hi_s}{bracket}"
    return "out_of_range"


def _radius_label(radius_m: float | None) -> str:
    if radius_m is None:
        return "full"
    return f"{int(radius_m)}m" if float(radius_m).is_integer() else f"{radius_m:g}m"


def _radius_order(radius_m: float | None) -> float:
    """Sort key of a search radius: the full map comes last."""
    return math.inf if radius_m is None else radius_m


def _summarize_outcome_group(
    outcomes: Sequence[QueryRecallOutcome],
    *,
    ks: Sequence[int],
    confidence: float,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    n = len(outcomes)
    row: dict[str, Any] = {
        "n_queries": n,
        "mean_latency_ms": float(np.mean([o.latency_ms for o in outcomes])),
    }
    for k in ks:
        hits = sum(1 for o in outcomes if o.hits_at_k[k])
        ci = wilson_confidence_interval(hits, n, confidence=confidence)
        row[f"r_at_{k}"] = ci.estimate
        row[f"r_at_{k}_ci_low"] = ci.lower
        row[f"r_at_{k}_ci_high"] = ci.upper

    # Flight-level cluster bootstrap CI for R@1 when multiple flights exist.
    flight_ids = {o.flight_id for o in outcomes}
    if len(flight_ids) >= 2 and 1 in ks:
        records = [
            FrameEvaluationRecord(
                frame_id=o.query_id,
                flight_id=o.flight_id,
                truth_x=0.0,
                truth_y=0.0,
                truth_heading_deg=0.0,
                truth_altitude_m=o.altitude_m,
                retrieved_hit=o.hits_at_k[1],
            )
            for o in outcomes
        ]
        boot = flight_bootstrap_ci(
            records,
            lambda recs: float(np.mean([1.0 if r.retrieved_hit else 0.0 for r in recs])),
            n_boot=n_boot,
            confidence=confidence,
            seed=seed,
        )
        row["r_at_1_boot_low"] = boot.lower
        row["r_at_1_boot_high"] = boot.upper
    return row


def compute_paired_mcnemar_holm(
    outcomes: Sequence[QueryRecallOutcome],
    *,
    k: int = 1,
    alpha: float = 0.05,
    pairs: Sequence[tuple[str, str]] = PAIRWISE_COMPARISONS,
) -> list[dict[str, Any]]:
    """Run paired McNemar tests per (radius, heading error) for every descriptor pair.

    Results of one photo under several conditions are not independent, so each test uses a photo
    once. Holm-Bonferroni correction covers all returned rows.
    """
    by_condition: dict[tuple[float, float], dict[str, dict[str, bool]]] = {}
    for o in outcomes:
        condition = (_radius_order(o.search_radius_m), o.heading_error_deg)
        by_desc = by_condition.setdefault(condition, defaultdict(dict))
        by_desc[o.descriptor][o.query_id] = o.hits_at_k[k]

    raw_rows: list[dict[str, Any]] = []
    raw_pvals: list[float] = []
    labels: list[str] = []

    for (radius, heading), (desc_a, desc_b) in product(sorted(by_condition), pairs):
        by_desc = by_condition[radius, heading]
        if desc_a not in by_desc or desc_b not in by_desc:
            continue
        common_keys = sorted(set(by_desc[desc_a]) & set(by_desc[desc_b]))
        if not common_keys:
            continue
        arr_a = [by_desc[desc_a][query_id] for query_id in common_keys]
        arr_b = [by_desc[desc_b][query_id] for query_id in common_keys]
        res = mcnemar_test(arr_a, arr_b, alpha=alpha)
        label = f"{desc_a} vs {desc_b}"
        radius_label = _radius_label(radius if math.isfinite(radius) else None)
        labels.append(f"{label} ({radius_label}, {heading:g} deg)")
        raw_pvals.append(res.p_value_exact)
        raw_rows.append(
            {
                "comparison": label,
                "radius": radius_label,
                "heading_error_deg": heading,
                "k": k,
                "n_paired": len(common_keys),
                "rate_a": float(np.mean(arr_a)),
                "rate_b": float(np.mean(arr_b)),
                "diff_pp": float((np.mean(arr_a) - np.mean(arr_b)) * 100.0),
                "n10": res.n10,
                "n01": res.n01,
                "p_exact": res.p_value_exact,
                "p_chi2_cc": res.p_value_chi2_cc,
            }
        )

    if not raw_rows:
        return []

    holm = holm_bonferroni(raw_pvals, alpha=alpha, labels=labels)
    for row, adj_p, rej in zip(raw_rows, holm.adjusted_p_values, holm.rejected, strict=True):
        row["p_holm"] = adj_p
        row["significant_holm"] = rej
    return raw_rows


def summarize_ablation_outcomes(
    outcomes: Sequence[QueryRecallOutcome],
    index_memory_mb: Mapping[str, float],
    *,
    ks: Sequence[int] = (1, 5, 10),
    altitude_bins_m: Sequence[float] = (0.0, 80.0, 140.0, 300.0),
    alpha: float = 0.05,
    confidence: float = 0.95,
    n_boot: int = 500,
    seed: int = 0,
) -> dict[str, Any]:
    """Build condition-level, radius-level, stratified, and paired-significance summaries.

    Every row counts a photo once: strata are split by condition, ``by_radius`` uses the smallest
    heading error, and ``by_heading`` the widest search.
    """
    if not outcomes:
        raise ValueError("outcomes must be non-empty")

    by_condition: dict[tuple[str, str, str, float], list[QueryRecallOutcome]] = defaultdict(list)
    by_terrain: dict[tuple[str, str, str, float, str], list[QueryRecallOutcome]] = defaultdict(list)
    by_altitude: dict[tuple[str, str, str, float, str], list[QueryRecallOutcome]] = defaultdict(
        list
    )
    by_split: dict[str, list[QueryRecallOutcome]] = defaultdict(list)

    for o in outcomes:
        r_lbl = _radius_label(o.search_radius_m)
        alt_lbl = _altitude_bin_label(o.altitude_m, altitude_bins_m)
        condition = (o.split, o.descriptor, r_lbl, o.heading_error_deg)
        by_condition[condition].append(o)
        by_terrain[(*condition, o.terrain)].append(o)
        by_altitude[(*condition, alt_lbl)].append(o)
        by_split[o.split].append(o)

    def _pack(
        groups: Mapping[tuple[Any, ...], list[QueryRecallOutcome]],
        key_names: tuple[str, ...],
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for keys, grp in sorted(groups.items()):
            entry = dict(zip(key_names, keys, strict=True))
            entry.update(
                _summarize_outcome_group(
                    grp, ks=ks, confidence=confidence, n_boot=n_boot, seed=seed
                )
            )
            rows.append(entry)
        return rows

    mcnemar_by_split: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for split, split_outcomes in sorted(by_split.items()):
        mcnemar_by_split[split] = {
            f"r_at_{k}": compute_paired_mcnemar_holm(split_outcomes, k=k, alpha=alpha)
            for k in ks
            if k in (1, 5)
        }

    efficiency: list[dict[str, Any]] = []
    desc_groups: dict[str, list[QueryRecallOutcome]] = defaultdict(list)
    for o in outcomes:
        desc_groups[o.descriptor].append(o)
    for desc, grp in sorted(desc_groups.items()):
        efficiency.append(
            {
                "descriptor": desc,
                "mean_latency_ms": float(np.mean([o.latency_ms for o in grp])),
                "index_memory_mb": float(index_memory_mb.get(desc, 0.0)),
            }
        )

    condition_keys = ("split", "descriptor", "radius", "heading_error_deg")
    condition_rows = _pack(by_condition, condition_keys)
    smallest_heading = min(o.heading_error_deg for o in outcomes)
    widest_radius = _radius_label(max((o.search_radius_m for o in outcomes), key=_radius_order))

    return {
        "by_condition": condition_rows,
        "by_radius": [r for r in condition_rows if r["heading_error_deg"] == smallest_heading],
        "by_heading": [r for r in condition_rows if r["radius"] == widest_radius],
        "by_terrain": _pack(by_terrain, (*condition_keys, "terrain")),
        "by_altitude": _pack(by_altitude, (*condition_keys, "altitude_bin")),
        "efficiency": efficiency,
        "paired_mcnemar_holm": mcnemar_by_split,
    }


def run_retrieval_ablation(
    cfg: RetrievalAblationConfig,
    scenes_by_split: Mapping[str, Sequence[AblationRegionScene]],
    token_extractor: TokenExtractorFn,
    *,
    vlad_save_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute the full Stage 1-2 retrieval ablation using FAISS IndexFlatIP."""
    dev_scenes = list(scenes_by_split.get("dev", ()))
    vlad_models, cached_tile_tokens = fit_and_persist_dev_vlad_models(
        dev_scenes,
        token_extractor,
        num_clusters=cfg.retrieval.vlad_clusters,
        vlad_dims=cfg.retrieval.vlad_dims,
        batch_size=cfg.retrieval.batch_size,
        seed=cfg.seed,
        save_dir=vlad_save_dir,
    )

    descriptors = cfg.retrieval.descriptors
    max_k = max(cfg.evaluation.ks)
    outcomes: list[QueryRecallOutcome] = []
    total_index_bytes: dict[str, int] = defaultdict(int)

    for split in cfg.dataset.eval_splits:
        for scene in scenes_by_split.get(split, ()):
            if scene.region_id in cached_tile_tokens:
                tile_cls, tile_patches = cached_tile_tokens[scene.region_id]
            else:
                crops = [
                    scene.map_image[t.row : t.row + t.size, t.col : t.col + t.size]
                    for t in scene.tiles
                ]
                tile_cls, tile_patches = _extract_tokens_batched(
                    token_extractor, crops, batch_size=cfg.retrieval.batch_size
                )

            tile_descs, _ = _descriptors_from_tokens(
                tile_cls, tile_patches, vlad_models, descriptors
            )
            retriever = TileRetriever.from_descriptors(tile_descs, scene.tiles)
            for desc in descriptors:
                idx = retriever.get_index(desc)
                total_index_bytes[desc] += idx.ntotal * idx.dim * 4

            truth_xy = np.array([(q.x, q.y) for q in scene.queries], dtype=np.float64)
            hit_radius = scene.footprint_m / 2.0

            for h_idx, heading_err in enumerate(cfg.evaluation.heading_errors_deg):
                # Deterministic paired heading perturbations shared across all radii & descriptors.
                h_rng = np.random.default_rng(cfg.seed + 100 + h_idx)
                aligned_imgs: list[np.ndarray] = []
                for q in scene.queries:
                    sign = float(h_rng.choice([-1.0, 1.0])) if heading_err != 0.0 else 1.0
                    aligned_imgs.append(
                        preprocess_query(
                            q.image,
                            q.heading_deg + sign * abs(heading_err),
                            output_size=cfg.dataset.frame_size,
                        )
                    )

                t_backbone_start = time.perf_counter()
                q_cls, q_patches = _extract_tokens_batched(
                    token_extractor, aligned_imgs, batch_size=cfg.retrieval.batch_size
                )
                backbone_per_query_ms = (
                    (time.perf_counter() - t_backbone_start) * 1000.0 / len(scene.queries)
                )
                q_descs, agg_times_s = _descriptors_from_tokens(
                    q_cls, q_patches, vlad_models, descriptors
                )

                for r_idx, radius in enumerate(cfg.evaluation.radii_m):
                    p_rng = np.random.default_rng(cfg.seed + 200 + r_idx)
                    priors: list[tuple[float, float] | None] = []
                    for q in scene.queries:
                        if radius is None:
                            priors.append(None)
                        else:
                            angle = float(p_rng.uniform(0.0, 2.0 * math.pi))
                            offset = (radius / 2.0) * math.sqrt(float(p_rng.random()))
                            priors.append(
                                (q.x + offset * math.cos(angle), q.y + offset * math.sin(angle))
                            )

                    for desc in descriptors:
                        agg_ms = agg_times_s[desc] * 1000.0 / len(scene.queries)
                        t_search = time.perf_counter()
                        batch_matches = retriever.search_batch(
                            desc,
                            q_descs[desc],
                            k=max_k,
                            priors_xy=priors,
                            search_radii_m=radius,
                        )
                        search_ms = (time.perf_counter() - t_search) * 1000.0 / len(scene.queries)
                        total_ms = backbone_per_query_ms + agg_ms + search_ms

                        for q_idx, (q, matches) in enumerate(
                            zip(scene.queries, batch_matches, strict=True)
                        ):
                            tx, ty = float(truth_xy[q_idx, 0]), float(truth_xy[q_idx, 1])
                            hits_k = {
                                k: any(
                                    math.hypot(m.tile.x - tx, m.tile.y - ty) <= hit_radius
                                    for m in matches[:k]
                                )
                                for k in cfg.evaluation.ks
                            }
                            outcomes.append(
                                QueryRecallOutcome(
                                    query_id=q.query_id,
                                    flight_id=q.flight_id,
                                    region_id=q.region_id,
                                    split=split,
                                    terrain=q.terrain,
                                    altitude_m=q.altitude_m,
                                    descriptor=desc,
                                    search_radius_m=radius,
                                    heading_error_deg=heading_err,
                                    hits_at_k=hits_k,
                                    latency_ms=total_ms,
                                )
                            )

    index_memory_mb = {desc: nb / (1024.0 * 1024.0) for desc, nb in total_index_bytes.items()}
    summary = summarize_ablation_outcomes(
        outcomes,
        index_memory_mb,
        ks=cfg.evaluation.ks,
        altitude_bins_m=cfg.evaluation.altitude_bins_m,
        alpha=cfg.evaluation.alpha,
        confidence=cfg.evaluation.confidence,
        n_boot=cfg.evaluation.n_boot,
        seed=cfg.seed,
    )
    summary["config"] = asdict(cfg)
    return summary


def render_recall_vs_radius_svg(
    summary: Mapping[str, Any],
    *,
    split: str = "val",
    metric: str = "r_at_1",
    title: str | None = None,
) -> str:
    """Render a self-contained SVG recall-vs-radius plot with Wilson 95% CI error bars."""
    rows = [r for r in summary["by_radius"] if r["split"] == split]
    if not rows:
        rows = list(summary["by_radius"])
    radius_order = ["100m", "250m", "500m", "full"]
    present_radii = [r for r in radius_order if any(row["radius"] == r for row in rows)]
    for row in rows:
        if row["radius"] not in present_radii:
            present_radii.append(row["radius"])

    descriptors = sorted({row["descriptor"] for row in rows})
    palette = {
        "cls": "#64748b",
        "gem": "#0284c7",
        "vlad256": "#16a34a",
        "vlad512": "#9333ea",
    }
    fallback_colors = ("#ea580c", "#dc2626", "#0d9488", "#4f46e5")

    width, height = 720, 400
    pad_l, pad_r, pad_t, pad_b = 70, 150, 50, 60
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    def x_pos(idx: int) -> float:
        if len(present_radii) == 1:
            return pad_l + plot_w / 2.0
        return pad_l + (idx / (len(present_radii) - 1)) * plot_w

    def y_pos(val: float) -> float:
        clamped = max(0.0, min(1.0, val))
        return pad_t + (1.0 - clamped) * plot_h

    heading_title = title or f"Retrieval {metric.upper()} vs. Search Radius ({split} split)"
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{pad_l + plot_w / 2:.1f}" y="28" text-anchor="middle" '
        f'font-family="sans-serif" font-size="15" font-weight="bold" fill="#0f172a">'
        f"{heading_title}</text>",
    ]

    # Horizontal grid + y-axis ticks (0%..100%)
    for pct in (0, 20, 40, 60, 80, 100):
        y = y_pos(pct / 100.0)
        lines.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{pad_l + plot_w}" y2="{y:.1f}" '
            f'stroke="#e2e8f0" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="{pad_l - 10}" y="{y + 4:.1f}" text-anchor="end" '
            f'font-family="sans-serif" font-size="11" fill="#475569">{pct}%</text>'
        )

    # Axes
    lines.append(
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" '
        f'stroke="#334155" stroke-width="1.5"/>'
    )
    lines.append(
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{pad_l + plot_w}" '
        f'y2="{pad_t + plot_h}" stroke="#334155" stroke-width="1.5"/>'
    )

    for idx, r_lbl in enumerate(present_radii):
        x = x_pos(idx)
        lines.append(
            f'<text x="{x:.1f}" y="{pad_t + plot_h + 22}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="12" fill="#334155">{r_lbl}</text>'
        )

    lookup = {(row["descriptor"], row["radius"]): row for row in rows}
    for d_idx, desc in enumerate(descriptors):
        color = palette.get(desc, fallback_colors[d_idx % len(fallback_colors)])
        pts: list[str] = []
        offset_x = (d_idx - (len(descriptors) - 1) / 2.0) * 6.0
        for r_idx, r_lbl in enumerate(present_radii):
            row = lookup.get((desc, r_lbl))
            if row is None:
                continue
            x = x_pos(r_idx) + offset_x
            y = y_pos(float(row[metric]))
            pts.append(f"{x:.1f},{y:.1f}")

            ci_lo = row.get(f"{metric}_ci_low")
            ci_hi = row.get(f"{metric}_ci_high")
            if ci_lo is not None and ci_hi is not None:
                y_lo = y_pos(float(ci_lo))
                y_hi = y_pos(float(ci_hi))
                lines.append(
                    f'<line x1="{x:.1f}" y1="{y_lo:.1f}" x2="{x:.1f}" y2="{y_hi:.1f}" '
                    f'stroke="{color}" stroke-width="1.2" opacity="0.6"/>'
                )
            lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{color}"/>')

        if len(pts) >= 2:
            lines.append(
                f'<polyline fill="none" stroke="{color}" stroke-width="2.2" '
                f'points="{" ".join(pts)}"/>'
            )

        leg_y = pad_t + 20 + d_idx * 24
        leg_x = pad_l + plot_w + 18
        lines.append(
            f'<line x1="{leg_x}" y1="{leg_y}" x2="{leg_x + 20}" y2="{leg_y}" '
            f'stroke="{color}" stroke-width="2.5"/>'
        )
        lines.append(
            f'<text x="{leg_x + 26}" y="{leg_y + 4}" font-family="sans-serif" '
            f'font-size="12" fill="#0f172a">{desc}</text>'
        )

    lines.append("</svg>")
    return "\n".join(lines)


def format_markdown_report(summary: Mapping[str, Any], *, split: str = "val") -> str:
    """Format retrieval ablation summary into PR-ready Markdown tables."""
    lines = [f"### Retrieval Ablation Summary (`{split}` split)", ""]
    heading = summary["by_radius"][0]["heading_error_deg"]
    radius = summary["by_heading"][0]["radius"]
    lines.append(
        f"#### Recall by Search Radius (heading error ±{heading:.0f}°, with 95% Wilson CIs)"
    )
    lines.append(
        "| Descriptor | Radius | `R@1` (95% CI) | `R@5` (95% CI) | `R@10` | Latency (ms) |"
    )
    lines.append("| --- | :---: | :---: | :---: | :---: | :---: |")
    for row in summary["by_radius"]:
        if row["split"] != split:
            continue
        r1 = f"{row['r_at_1']:.1%} [{row['r_at_1_ci_low']:.1%}, {row['r_at_1_ci_high']:.1%}]"
        r5 = f"{row['r_at_5']:.1%} [{row['r_at_5_ci_low']:.1%}, {row['r_at_5_ci_high']:.1%}]"
        r10 = f"{row.get('r_at_10', 0.0):.1%}"
        lines.append(
            f"| `{row['descriptor']}` | `{row['radius']}` | {r1} | {r5} | {r10} | "
            f"{row['mean_latency_ms']:.1f} |"
        )

    lines.extend(["", f"#### Recall by Heading Error (search radius `{radius}`)"])
    lines.append("| Descriptor | Heading Error | `R@1` | `R@5` | `R@10` |")
    lines.append("| --- | :---: | :---: | :---: | :---: |")
    for row in summary["by_heading"]:
        if row["split"] != split:
            continue
        lines.append(
            f"| `{row['descriptor']}` | `±{row['heading_error_deg']:.0f}°` | "
            f"{row['r_at_1']:.1%} | {row['r_at_5']:.1%} | {row.get('r_at_10', 0.0):.1%} |"
        )

    lines.extend(["", "#### Paired McNemar Tests with Holm-Bonferroni Correction (`R@1`)"])
    lines.append(
        "| Comparison | Radius | Heading Error | Rate A | Rate B | Diff (pp) | `p` (exact) "
        "| `p` (Holm) | Sig. |"
    )
    lines.append("| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    mcnemar_rows = summary["paired_mcnemar_holm"].get(split, {}).get("r_at_1", [])
    for row in mcnemar_rows:
        sig = "Yes" if row["significant_holm"] else "No"
        lines.append(
            f"| `{row['comparison']}` | `{row['radius']}` | `±{row['heading_error_deg']:.0f}°` | "
            f"{row['rate_a']:.1%} | {row['rate_b']:.1%} | "
            f"{row['diff_pp']:+.1f} | {row['p_exact']:.4f} | {row['p_holm']:.4f} | {sig} |"
        )

    lines.extend(["", "#### Efficiency (FAISS Index Memory & Latency)"])
    lines.append("| Descriptor | Mean Latency (ms/frame) | FAISS Index Memory (MB) |")
    lines.append("| --- | :---: | :---: |")
    for row in summary["efficiency"]:
        lines.append(
            f"| `{row['descriptor']}` | {row['mean_latency_ms']:.1f} | "
            f"{row['index_memory_mb']:.3f} |"
        )
    return "\n".join(lines)


def make_dinov2_token_extractor(model_name: str, image_size: int) -> TokenExtractorFn:
    """Create a token extractor backed by ``DinoV2Extractor.forward_tokens``."""
    extractor = DinoV2Extractor(model_name=model_name, image_size=image_size)
    return extractor.forward_tokens
