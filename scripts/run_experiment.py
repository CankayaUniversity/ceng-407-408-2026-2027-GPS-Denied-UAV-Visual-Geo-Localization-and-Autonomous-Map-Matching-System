"""Run a reproducible retrieval experiment from a YAML config file."""

from __future__ import annotations

import argparse
import json
import subprocess
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from uav_geoloc.config import (
    ConditionConfig,
    ExperimentConfig,
    config_to_dict,
    load_experiment_config,
    resolve_paths,
)
from uav_geoloc.datasets import DatasetScene, load_dataset
from uav_geoloc.feature_cache import (
    FeatureCacheKey,
    get_or_compute_tile_features,
    guard_experiment_split,
)
from uav_geoloc.features import DinoV2Extractor, VladPCA
from uav_geoloc.query_conditions import iter_perturbed_queries
from uav_geoloc.retrieval import TileRetriever, compute_retrieval_recall, preprocess_query

ExtractorFn = Callable[[list[np.ndarray]], dict[str, np.ndarray]]


def _git_commit_hash() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _describe_batched(
    extractor: ExtractorFn,
    images: list[np.ndarray],
    batch_size: int,
) -> dict[str, np.ndarray]:
    parts = [extractor(images[i : i + batch_size]) for i in range(0, len(images), batch_size)]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def evaluate_scene(
    scene: DatasetScene,
    extractor: ExtractorFn,
    conditions: tuple[ConditionConfig, ...],
    descriptors: tuple[str, ...],
    batch_size: int,
    seed: int,
    tile_index: dict[str, np.ndarray] | None = None,
) -> list[dict[str, Any]]:
    """Evaluate tile retrieval recall (R@1, R@5, R@10) across all configured conditions."""
    truth = np.array([(q.x, q.y) for q in scene.queries], dtype=np.float64)
    if tile_index is not None:
        index = tile_index
    else:
        tile_crops = [
            scene.map_image[t.row : t.row + t.size, t.col : t.col + t.size] for t in scene.tiles
        ]
        index = _describe_batched(extractor, tile_crops, batch_size)
    retriever = TileRetriever.from_descriptors(index, scene.tiles)

    rows: list[dict[str, Any]] = []
    for cond in conditions:
        queries: list[np.ndarray] = []
        priors: list[tuple[float, float] | None] = []
        for item in iter_perturbed_queries(scene, cond, seed):
            queries.append(preprocess_query(item.image, item.heading_deg))
            priors.append(item.prior_xy)

        found = _describe_batched(extractor, queries, batch_size)
        for key in descriptors:
            matches = retriever.search_batch(
                key,
                found[key],
                k=10,
                priors_xy=priors,
                search_radii_m=cond.search_radius_m,
            )
            recall = compute_retrieval_recall(
                matches, truth, hit_radius_m=scene.footprint_m / 2, ks=(1, 5, 10)
            )
            rows.append(
                {
                    "condition": cond.name,
                    "descriptor": key,
                    "r_at_1": float(recall[1]),
                    "r_at_5": float(recall[5]),
                    "r_at_10": float(recall[10]),
                    "num_queries": len(scene.queries),
                    "num_tiles": len(scene.tiles),
                }
            )
    return rows


def run_experiment(
    cfg: ExperimentConfig,
    data_dir: Path,
    artifacts_dir: Path,
    extractor: ExtractorFn | None = None,
    run_name: str | None = None,
    feature_cache_dir: Path | None = None,
    allow_test_split: bool = False,
) -> Path:
    """Load dataset, run retrieval evaluation, and write results.json to artifacts_dir."""
    guard_experiment_split(cfg.dataset.split, allow_test_split=allow_test_split)

    needs_vlad = "vlad" in cfg.retrieval.descriptors
    if (
        needs_vlad
        and extractor is None
        and cfg.retrieval.vlad_model_path is None
        and cfg.dataset.split != "dev"
    ):
        raise ValueError(
            f"Cannot fit a fresh VLAD vocabulary on split={cfg.dataset.split!r}; "
            "fit on 'dev' first and set retrieval.vlad_model_path"
        )

    scene = load_dataset(cfg.dataset, data_dir=data_dir, seed=cfg.seed, allow_test=allow_test_split)
    commit_hash = _git_commit_hash()
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_dir = artifacts_dir / (run_name or f"{cfg.name}_{timestamp}")
    out_dir.mkdir(parents=True, exist_ok=True)

    if extractor is not None:
        ext: ExtractorFn = extractor
    else:
        vlad_model: VladPCA | None = None
        if needs_vlad and cfg.retrieval.vlad_model_path is not None:
            vlad_model = VladPCA.load(Path(cfg.retrieval.vlad_model_path))
        dino = DinoV2Extractor(
            model_name=cfg.retrieval.model_name,
            image_size=cfg.retrieval.image_size,
            vlad=vlad_model,
            precision=cfg.retrieval.precision,
        )
        if needs_vlad and dino.vlad is None:
            tile_crops = [
                scene.map_image[t.row : t.row + t.size, t.col : t.col + t.size] for t in scene.tiles
            ]
            fitted = dino.fit_vlad(
                tile_crops,
                num_clusters=cfg.retrieval.vlad_clusters,
                out_dim=cfg.retrieval.vlad_dim,
                batch_size=cfg.retrieval.batch_size,
                seed=cfg.seed,
            )
            fitted.save(out_dir / "vlad_pca.npz")
        ext = dino

    is_synthetic = cfg.dataset.name == "synthetic"
    fits_fresh_vlad = needs_vlad and cfg.retrieval.vlad_model_path is None
    region_id = scene.metadata.get("region_id")  # only set by datasets of recorded flights
    cache_key = FeatureCacheKey(
        dataset=scene.name,
        split=scene.split,
        map_path=scene.metadata.get("map_path", cfg.dataset.map_path),
        model_name=cfg.retrieval.model_name,
        image_size=cfg.retrieval.image_size,
        tile_overlap=cfg.dataset.tile_overlap,
        altitude_m=cfg.dataset.altitude_m,
        fov_deg=cfg.dataset.fov_deg,
        num_tiles=len(scene.tiles),
        descriptors=cfg.retrieval.descriptors,
        precision=cfg.retrieval.precision,
        vlad_clusters=cfg.retrieval.vlad_clusters if needs_vlad else None,
        vlad_dim=cfg.retrieval.vlad_dim if needs_vlad else None,
        map_size=cfg.dataset.map_size if is_synthetic else None,
        resolution_m=cfg.dataset.resolution_m if is_synthetic else None,
        seed=cfg.seed if is_synthetic or fits_fresh_vlad else None,
        vlad_model_path=cfg.retrieval.vlad_model_path if needs_vlad else None,
        region_id=region_id,
        tile_size_px=scene.tiles[0].size if region_id is not None else None,
    )
    cache_metadata = {
        "commit_hash": commit_hash,
        "dataset": scene.name,
        "split": scene.split,
        "epsg": scene.epsg,
        "model_name": cfg.retrieval.model_name,
        "image_size": cfg.retrieval.image_size,
        "tile_overlap": cfg.dataset.tile_overlap,
        "precision": cfg.retrieval.precision,
        "num_tiles": len(scene.tiles),
    }

    def _compute_tile_index() -> dict[str, np.ndarray]:
        tile_crops = [
            scene.map_image[t.row : t.row + t.size, t.col : t.col + t.size] for t in scene.tiles
        ]
        return _describe_batched(ext, tile_crops, cfg.retrieval.batch_size)

    tile_index, cache_hit, cache_path = get_or_compute_tile_features(
        cache_dir=feature_cache_dir,
        key=cache_key,
        compute_fn=_compute_tile_index,
        metadata=cache_metadata,
    )

    metrics = evaluate_scene(
        scene=scene,
        extractor=ext,
        conditions=cfg.conditions,
        descriptors=cfg.retrieval.descriptors,
        batch_size=cfg.retrieval.batch_size,
        seed=cfg.seed,
        tile_index=tile_index,
    )

    results_path = out_dir / "results.json"

    payload = {
        "experiment": cfg.name,
        "commit_hash": commit_hash,
        "timestamp_utc": timestamp,
        "dataset": scene.name,
        "split": scene.split,
        "epsg": scene.epsg,
        "scene": scene.metadata,
        "seed": cfg.seed,
        "feature_cache": {
            "enabled": feature_cache_dir is not None,
            "hit": cache_hit,
            "path": str(cache_path) if cache_path is not None else None,
        },
        "config": config_to_dict(cfg),
        "metrics": metrics,
    }
    results_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return results_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML experiment config")
    parser.add_argument("--env-file", type=Path, default=None, help="Optional path to .env file")
    parser.add_argument("--run-name", type=str, default=None, help="Optional output folder name")
    parser.add_argument(
        "--feature-cache-dir",
        type=Path,
        default=None,
        help=(
            "Optional directory for cached reference-map .npz tile features "
            "(defaults to UAV_GEOLOC_CACHE_DIR)"
        ),
    )
    parser.add_argument(
        "--allow-test-split",
        action="store_true",
        help="Explicit opt-in required when running a config targeting dataset.split='test'",
    )
    args = parser.parse_args()

    paths = resolve_paths(env_file=args.env_file)
    cache_dir = args.feature_cache_dir if args.feature_cache_dir is not None else paths.cache_dir
    cfg = load_experiment_config(args.config)
    results_path = run_experiment(
        cfg,
        data_dir=paths.data_dir,
        artifacts_dir=paths.artifacts_dir,
        run_name=args.run_name,
        feature_cache_dir=cache_dir,
        allow_test_split=args.allow_test_split,
    )

    payload = json.loads(results_path.read_text(encoding="utf-8"))
    print(f"Experiment: {cfg.name} (commit {payload['commit_hash'][:8]})")
    print(f"{'condition':20s}{'desc':6s}{'R@1':>7s}{'R@5':>7s}{'R@10':>7s}")
    for row in payload["metrics"]:
        print(
            f"{row['condition']:20s}{row['descriptor']:6s}"
            f"{row['r_at_1']:7.1%}{row['r_at_5']:7.1%}{row['r_at_10']:7.1%}"
        )
    print(f"Saved results to {results_path}")


if __name__ == "__main__":
    main()
