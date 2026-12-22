"""Run a baseline over a dataset scene and log per-frame records for paired statistics."""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from uav_geoloc.baselines.base import BaselineAdapter, BaselineMap, BaselineQuery
from uav_geoloc.baselines.catalog import default_registry
from uav_geoloc.config import (
    ConditionConfig,
    config_to_dict,
    load_experiment_config,
)
from uav_geoloc.data import FlightFrame
from uav_geoloc.datasets import DatasetScene, load_dataset
from uav_geoloc.evaluation import FrameEvaluationRecord, evaluate_records
from uav_geoloc.feature_cache import guard_experiment_split
from uav_geoloc.query_conditions import iter_perturbed_queries, query_fov_deg


def query_from_flight_frame(
    frame: FlightFrame, reference: BaselineMap, *, seed: int = 0
) -> BaselineQuery:
    """Build a full-map query from a ``FlightFrame``; its heading and altitude act as telemetry."""
    if reference.epsg is not None and reference.epsg != frame.epsg:
        raise ValueError(f"Frame is in EPSG:{frame.epsg} but the map is in EPSG:{reference.epsg}")
    return BaselineQuery(
        image=frame.load_image(),
        heading_deg=frame.heading_deg,
        altitude_m=frame.altitude_m,
        fov_deg=frame.camera.fov_deg,
        map=reference,
        seed=seed,
    )


def evaluate_baseline(
    adapter: BaselineAdapter,
    scene: DatasetScene,
    conditions: tuple[ConditionConfig, ...],
    seed: int,
) -> list[FrameEvaluationRecord]:
    """Localize every frame under every condition.

    Frames depend only on scene, condition and seed, so records of two baselines pair up by
    ``(condition, frame_id)``. Telemetry altitude is the scene's altitude.
    """
    reference = BaselineMap(scene.map_image, scene.transform, tuple(scene.tiles), scene.epsg)
    records: list[FrameEvaluationRecord] = []
    for cond in conditions:
        for index, item in enumerate(iter_perturbed_queries(scene, cond, seed)):
            prediction = adapter.localize(
                BaselineQuery(
                    image=item.image,
                    heading_deg=item.heading_deg,
                    altitude_m=item.truth.altitude_m,
                    fov_deg=query_fov_deg(item.truth),
                    map=reference,
                    prior_xy=item.prior_xy,
                    search_radius_m=cond.search_radius_m,
                    seed=seed,
                )
            )
            records.append(
                prediction.to_record(
                    frame_id=f"{index:05d}",
                    flight_id=f"{scene.name}_{scene.split}",
                    truth_x=item.truth.x,
                    truth_y=item.truth.y,
                    truth_heading_deg=item.truth.heading_deg,
                    truth_altitude_m=item.truth.altitude_m,
                    condition=cond.name,
                    search_radius_m=cond.search_radius_m,
                )
            )
    return records


def _git_commit_hash() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        )
        return out.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run_baseline_experiment(
    config_path: Path,
    *,
    data_dir: Path,
    artifacts_dir: Path,
    run_name: str | None = None,
    allow_test_split: bool = False,
) -> Path:
    """Run the config's ``baseline`` section (``id`` and ``options``) and write results.json."""
    cfg = load_experiment_config(config_path)
    guard_experiment_split(cfg.dataset.split, allow_test_split=allow_test_split)
    section = yaml.safe_load(config_path.read_text(encoding="utf-8")).get("baseline")
    if not isinstance(section, dict) or "id" not in section:
        raise ValueError(f"Config needs a 'baseline' mapping with an 'id': {config_path}")
    baseline_id = str(section["id"])
    options: dict[str, Any] = section.get("options") or {}
    adapter = default_registry().create(baseline_id, **options)

    scene = load_dataset(cfg.dataset, data_dir=data_dir, seed=cfg.seed)
    records = evaluate_baseline(adapter, scene, cfg.conditions, cfg.seed)
    metrics = [
        {
            "condition": cond.name,
            **asdict(evaluate_records([r for r in records if r.condition == cond.name])),
        }
        for cond in cfg.conditions
    ]
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_dir = artifacts_dir / (run_name or f"{cfg.name}_{timestamp}")
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.json"
    config = config_to_dict(cfg)
    del config["retrieval"]  # not used by baselines
    payload = {
        "experiment": cfg.name,
        "commit_hash": _git_commit_hash(),
        "timestamp_utc": timestamp,
        "dataset": scene.name,
        "split": scene.split,
        "epsg": scene.epsg,
        "scene": scene.metadata,
        "seed": cfg.seed,
        "baseline": {"spec": asdict(adapter.spec), "options": options},
        "config": config,
        "metrics": metrics,
        "records": [
            {**asdict(r), "accepted": r.has_prediction, "position_error_m": r.position_error_m}
            for r in records
        ],
    }
    results_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return results_path
