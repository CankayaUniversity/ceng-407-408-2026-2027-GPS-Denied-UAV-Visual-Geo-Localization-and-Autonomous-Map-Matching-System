"""Run a baseline over a dataset scene and log per-frame records for paired statistics.

Each finished frame is saved at once, so an interrupted run (e.g. a disconnected Colab session)
continues where it stopped when it is started again with the same ``run_name``.
"""

from __future__ import annotations

import json
import platform
import subprocess
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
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

FrameKey = tuple[str | None, str]  # (condition name, frame id)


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
    *,
    reference: BaselineMap | None = None,
    finished: Mapping[FrameKey, FrameEvaluationRecord] | None = None,
    on_record: Callable[[FrameEvaluationRecord], None] | None = None,
) -> list[FrameEvaluationRecord]:
    """Localize every frame under every condition.

    Frames depend only on scene, condition and seed, so records of two baselines pair up by
    ``(condition, frame_id)``. Telemetry altitude is the scene's altitude. Frames in ``finished``
    are not localized again; ``on_record`` receives each new record as soon as it exists.
    """
    if reference is None:
        reference = BaselineMap(scene.map_image, scene.transform, tuple(scene.tiles), scene.epsg)
    records: list[FrameEvaluationRecord] = []
    region = scene.metadata.get("region_id")
    flight_id = f"{scene.name}_{scene.split}" + (f"_{region}" if region else "")
    for cond in conditions:
        for index, item in enumerate(iter_perturbed_queries(scene, cond, seed)):
            frame_id = f"{index:05d}"
            if finished is not None and (cond.name, frame_id) in finished:
                done = finished[cond.name, frame_id]
                if (done.truth_x, done.truth_y) != (item.truth.x, item.truth.y):
                    raise ValueError(
                        f"Finished frame {frame_id} is no longer the same frame: the dataset has "
                        "changed since the run started. Use another --run-name."
                    )
                records.append(done)
                continue
            seed_torch(seed, index)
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
            record = prediction.to_record(
                frame_id=frame_id,
                flight_id=flight_id,
                truth_x=item.truth.x,
                truth_y=item.truth.y,
                truth_heading_deg=item.truth.heading_deg,
                truth_altitude_m=item.truth.altitude_m,
                terrain=scene.metadata.get("terrain"),
                condition=cond.name,
                search_radius_m=cond.search_radius_m,
            )
            records.append(record)
            if on_record is not None:
                on_record(record)
    return records


def seed_torch(seed: int, index: int) -> None:
    """Seed PyTorch per frame, so results do not depend on where a run started.

    Dense matchers such as RoMa sample their matches with its global generator.
    """
    import torch

    torch.manual_seed(seed * 1_000_003 + index)


def _git_commit_hash() -> str:
    """Return the commit of this code, with ``-dirty`` appended if tracked files were changed."""
    try:
        out = subprocess.check_output(
            ["git", "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"],
            cwd=Path(__file__).parent,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def runtime_environment() -> dict[str, Any]:
    """Describe the hardware and PyTorch build that the time per frame depends on."""
    import torch

    return {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch_version": str(torch.__version__),
        "python_version": platform.python_version(),
    }


@dataclass(frozen=True)
class RunProgress:
    """Finished frames of one run, stored next to its results.

    ``run_state.json`` identifies the run and ``records.jsonl`` holds one line per frame together
    with the environment it ran in, because a resumed Colab session may get another GPU.
    """

    out_dir: Path

    @property
    def state_path(self) -> Path:
        return self.out_dir / "run_state.json"

    @property
    def records_path(self) -> Path:
        return self.out_dir / "records.jsonl"

    def open(self, identity: dict[str, Any]) -> list[dict[str, Any]]:
        """Start a run, or return its finished lines if ``identity`` matches the saved run.

        A run that failed before its first frame, e.g. on missing data, starts anew.
        """
        self.out_dir.mkdir(parents=True, exist_ok=True)
        if not self.state_path.is_file() or not self._finished_lines():
            self.records_path.unlink(missing_ok=True)
            _write_text_atomic(self.state_path, json.dumps(identity, indent=2))
            return []
        saved = json.loads(self.state_path.read_text(encoding="utf-8"))
        # Compare as JSON, which turns tuples into lists.
        current = json.loads(json.dumps(identity))
        changed = sorted(k for k in current.keys() | saved.keys() if current.get(k) != saved.get(k))
        if changed:
            raise ValueError(
                f"Cannot resume {self.out_dir}: {' and '.join(changed)} differ from the saved "
                "run. Use another --run-name."
            )
        if identity["commit_hash"] == "unknown":
            raise ValueError(f"Cannot resume {self.out_dir}: the code version is unknown")
        return self._finished_lines()

    def _finished_lines(self) -> list[dict[str, Any]]:
        if not self.records_path.is_file():
            return []
        text = self.records_path.read_text(encoding="utf-8")
        complete, _, partial = text.rpartition("\n")
        if partial:  # the last write was interrupted
            _write_text_atomic(self.records_path, complete + "\n" if complete else "")
        return [json.loads(line) for line in complete.splitlines()]

    def append(self, record: FrameEvaluationRecord, environment: dict[str, Any]) -> None:
        """Save one frame. The file is closed every time, so a mounted Drive uploads it."""
        line = json.dumps({"record": asdict(record), "environment": environment})
        with self.records_path.open("a", encoding="utf-8", newline="\n") as file:
            file.write(line + "\n")


def _write_text_atomic(path: Path, text: str) -> None:
    partial = path.with_name(path.name + ".partial")
    partial.write_text(text, encoding="utf-8", newline="\n")
    partial.replace(path)


def run_baseline_experiment(
    config_path: Path,
    *,
    data_dir: Path,
    artifacts_dir: Path,
    run_name: str | None = None,
    allow_test_split: bool = False,
) -> Path:
    """Run the config's ``baseline`` section (``id`` and ``options``) and write results.json.

    An interrupted run continues when it is started again with the same ``run_name``. That is
    refused if the config or the code version has changed.
    """
    cfg = load_experiment_config(config_path)
    guard_experiment_split(cfg.dataset.split, allow_test_split=allow_test_split)
    section = yaml.safe_load(config_path.read_text(encoding="utf-8")).get("baseline")
    if not isinstance(section, dict) or "id" not in section:
        raise ValueError(f"Config needs a 'baseline' mapping with an 'id': {config_path}")
    baseline_id = str(section["id"])
    options: dict[str, Any] = section.get("options") or {}
    adapter = default_registry().create(baseline_id, **options)

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_dir = artifacts_dir / (run_name or f"{cfg.name}_{timestamp}")
    config = config_to_dict(cfg)
    del config["retrieval"]  # not used by baselines
    commit_hash = _git_commit_hash()
    progress = RunProgress(out_dir)
    lines = progress.open(
        {
            "commit_hash": commit_hash,
            "config": {**config, "baseline": {"id": baseline_id, "options": options}},
        }
    )

    scene = load_dataset(cfg.dataset, data_dir=data_dir, seed=cfg.seed, allow_test=allow_test_split)
    environment = runtime_environment()
    finished = [FrameEvaluationRecord(**line["record"]) for line in lines]
    environments = Counter(json.dumps(line["environment"], sort_keys=True) for line in lines)
    if finished:
        print(f"Resuming {out_dir}: {len(finished)} frames already done")

    def save(record: FrameEvaluationRecord) -> None:
        progress.append(record, environment)
        environments[json.dumps(environment, sort_keys=True)] += 1

    records = evaluate_baseline(
        adapter,
        scene,
        cfg.conditions,
        cfg.seed,
        finished={(r.condition, r.frame_id): r for r in finished},
        on_record=save,
    )
    metrics = [
        {
            "condition": cond.name,
            **asdict(evaluate_records([r for r in records if r.condition == cond.name])),
        }
        for cond in cfg.conditions
    ]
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
        "baseline": {"spec": asdict(adapter.spec), "options": options},
        "config": config,
        # Time per frame is only comparable between runs with a single, equal environment.
        "environments": [
            {**json.loads(key), "num_frames": count} for key, count in environments.items()
        ],
        "metrics": metrics,
        "records": [
            {**asdict(r), "accepted": r.has_prediction, "position_error_m": r.position_error_m}
            for r in records
        ],
    }
    _write_text_atomic(results_path, json.dumps(payload, indent=2))
    return results_path
