"""Offline tests for resumable batch runs and our pipeline built from a YAML config."""

import json
import subprocess
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import yaml

from uav_geoloc.baselines import (
    BaselineMap,
    BaselinePrediction,
    BaselineQuery,
    BaselineRegistry,
    default_registry,
    ours,
    runner,
)
from uav_geoloc.baselines.stub import STUB_SPEC
from uav_geoloc.confidence import ConfidenceCalibrationArtifact
from uav_geoloc.config import DatasetConfig, load_experiment_config
from uav_geoloc.data import TestSplitAccessError
from uav_geoloc.datasets import load_dataset
from uav_geoloc.matching import LocalMatchResult
from uav_geoloc.pose import DenseMatchResult
from uav_geoloc.synthetic import make_world
from uav_geoloc.tiling import make_tiles

REPO_ROOT = Path(__file__).resolve().parents[1]


class RandomBaseline:
    """Uses the global generator, like RoMa's sampling, and can stop like a lost session."""

    spec = STUB_SPEC

    def __init__(self, stop_after: int | None = None) -> None:
        self.calls = 0
        self.stop_after = stop_after

    def localize(self, query: BaselineQuery) -> BaselinePrediction:
        if self.calls == self.stop_after:
            raise KeyboardInterrupt
        self.calls += 1
        x, y = torch.rand(2).tolist()
        return BaselinePrediction(STUB_SPEC.id, "accepted", 0.01 * self.calls, x=x, y=y)


@pytest.fixture
def run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., dict[str, Any]]:
    monkeypatch.setattr(runner, "_git_commit_hash", lambda: "abc123")

    def _run(adapter: RandomBaseline, name: str = "run", **config: Any) -> dict[str, Any]:
        registry = BaselineRegistry()
        registry.register(STUB_SPEC, lambda **options: adapter)
        monkeypatch.setattr(runner, "default_registry", lambda: registry)
        path = tmp_path / "config.yaml"
        raw = {
            "name": "tiny",
            "seed": 0,
            "dataset": {"name": "synthetic", "map_size": 500, "num_frames": 3},
            "baseline": {"id": "stub_baseline"},
            "conditions": [{"name": "ideal"}, {"name": "hard", "noise_sigma": 5.0}],
        }
        path.write_text(yaml.safe_dump({**raw, **config}), encoding="utf-8")
        results = runner.run_baseline_experiment(
            path, data_dir=tmp_path, artifacts_dir=tmp_path / "out", run_name=name
        )
        payload: dict[str, Any] = json.loads(results.read_text(encoding="utf-8"))
        return payload

    return _run


def _without_runtime(payload: dict[str, Any]) -> list[dict[str, Any]]:
    return [{k: v for k, v in r.items() if k != "runtime_s"} for r in payload["records"]]


# ---------- saving and resuming ----------


@pytest.mark.parametrize("stop_after", [0, 2, 3, 5])
def test_resumed_run_equals_uninterrupted_run(
    run: Callable[..., dict[str, Any]], tmp_path: Path, stop_after: int
) -> None:
    whole = run(RandomBaseline(), name="whole")
    with pytest.raises(KeyboardInterrupt):
        run(RandomBaseline(stop_after))
    out = tmp_path / "out" / "run"
    assert not (out / "results.json").exists()

    second = RandomBaseline()
    resumed = run(second)
    assert second.calls == 6 - stop_after
    assert _without_runtime(resumed) == _without_runtime(whole)
    assert len({r["pred_x"] for r in whole["records"]}) == 3  # paired across conditions

    # Starting a finished run again repeats nothing and keeps its timings.
    third = RandomBaseline()
    again = run(third)
    assert third.calls == 0
    assert again["records"] == resumed["records"]


def test_interrupted_write_is_dropped(run: Callable[..., dict[str, Any]], tmp_path: Path) -> None:
    whole = run(RandomBaseline(), name="whole")
    with pytest.raises(KeyboardInterrupt):
        run(RandomBaseline(2))
    records = tmp_path / "out" / "run" / "records.jsonl"
    records.write_text(records.read_text(encoding="utf-8")[:-20], encoding="utf-8")
    adapter = RandomBaseline()
    assert _without_runtime(run(adapter)) == _without_runtime(whole)
    assert adapter.calls == 5


def test_resume_is_refused_after_changes(
    run: Callable[..., dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    before = run(RandomBaseline())
    with pytest.raises(ValueError, match=r"config differ.*--run-name"):
        run(RandomBaseline(), seed=1)
    with pytest.raises(ValueError, match="config differ"):
        run(RandomBaseline(), baseline={"id": "stub_baseline", "options": {"x": 1}})
    monkeypatch.setattr(runner, "_git_commit_hash", lambda: "def456")
    with pytest.raises(ValueError, match="commit_hash differ"):
        run(RandomBaseline())
    monkeypatch.setattr(runner, "_git_commit_hash", lambda: "abc123")
    assert run(RandomBaseline())["records"] == before["records"]


def test_resume_needs_a_known_code_version(
    run: Callable[..., dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner, "_git_commit_hash", lambda: "unknown")
    run(RandomBaseline())
    with pytest.raises(ValueError, match="code version is unknown"):
        run(RandomBaseline())


def test_resume_is_refused_if_the_frames_changed(
    run: Callable[..., dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(KeyboardInterrupt):
        run(RandomBaseline(2))
    load = runner.load_dataset

    def more_frames(*args: Any, **kwargs: Any) -> Any:
        scene = load(*args, **kwargs)
        return replace(scene, queries=scene.queries[1:] + scene.queries[:1])

    monkeypatch.setattr(runner, "load_dataset", more_frames)
    with pytest.raises(ValueError, match="dataset has changed"):
        run(RandomBaseline())


def test_run_that_failed_before_its_first_frame_can_be_changed(
    run: Callable[..., dict[str, Any]],
) -> None:
    with pytest.raises(KeyboardInterrupt):
        run(RandomBaseline(0))
    assert run(RandomBaseline(), seed=1)["seed"] == 1


def test_environments_are_recorded_per_frame(
    run: Callable[..., dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    def use(gpu: str) -> None:
        monkeypatch.setattr(runner, "runtime_environment", lambda: {"gpu": gpu})

    use("Tesla T4")
    with pytest.raises(KeyboardInterrupt):
        run(RandomBaseline(2))
    use("L4")
    assert run(RandomBaseline())["environments"] == [
        {"gpu": "Tesla T4", "num_frames": 2},
        {"gpu": "L4", "num_frames": 4},
    ]


def test_runtime_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: f"GPU {index}")
    assert runner.runtime_environment()["gpu"] == "GPU 0"
    assert runner.runtime_environment()["torch_version"] == torch.__version__
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert runner.runtime_environment()["gpu"] is None


def test_commit_hash_belongs_to_this_repository(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    expected = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
    ).strip()
    monkeypatch.chdir(tmp_path)  # not a repository
    assert runner._git_commit_hash().removesuffix("-dirty") == expected


# ---------- held-out split ----------


def test_test_split_needs_the_explicit_flag(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    raw = {
        "name": "final",
        "dataset": {"name": "synthetic", "split": "test", "map_size": 500, "num_frames": 1},
        "baseline": {"id": "stub_baseline"},
    }
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="--allow-test-split"):
        runner.run_baseline_experiment(path, data_dir=tmp_path, artifacts_dir=tmp_path)
    assert [p.name for p in tmp_path.iterdir()] == ["config.yaml"]
    results = runner.run_baseline_experiment(
        path, data_dir=tmp_path, artifacts_dir=tmp_path, allow_test_split=True
    )
    assert json.loads(results.read_text(encoding="utf-8"))["split"] == "test"


def test_load_dataset_passes_the_flag_to_real_datasets(tmp_path: Path) -> None:
    cfg = DatasetConfig(name="uav_visloc", split="test")
    with pytest.raises(TestSplitAccessError):
        load_dataset(cfg, tmp_path, seed=0)
    with pytest.raises(FileNotFoundError):  # unlocked, but not on this machine
        load_dataset(cfg, tmp_path, seed=0, allow_test=True)


# ---------- our pipeline from options ----------


def _descriptor(images: list[np.ndarray]) -> dict[str, np.ndarray]:
    """Mean colours of a 4x4 grid."""
    rows = []
    for image in images:
        h, w = image.shape[0] // 4, image.shape[1] // 4
        cells = [
            image[r * h : (r + 1) * h, c * w : (c + 1) * w].mean((0, 1))
            for r in range(4)
            for c in range(4)
        ]
        vec = np.concatenate(cells)
        rows.append(vec - vec.mean())
    return {"gem": np.stack(rows)}


def _grid_points(size: int) -> np.ndarray:
    axis = np.linspace(8.0, size - 8.0, 8)
    return np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)


class FakeMatcher:
    """Matches points one to one, scaled by the image sizes."""

    created: list[dict[str, Any]] = []  # noqa: RUF012

    def __init__(self, **options: Any) -> None:
        self.created.append(options)

    def _pairs(self, query: np.ndarray, tile: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        points = _grid_points(tile.shape[0])
        return points * query.shape[0] / tile.shape[0], points


class FakeLocal(FakeMatcher):
    def match(self, query_rgb: np.ndarray, tile_rgb: np.ndarray) -> LocalMatchResult:
        return LocalMatchResult(*self._pairs(query_rgb, tile_rgb))


class FakeDense(FakeMatcher):
    def match(self, query_rgb: np.ndarray, tile_rgb: np.ndarray) -> DenseMatchResult:
        query, tile = self._pairs(query_rgb, tile_rgb)
        return DenseMatchResult(query, tile, np.ones(len(tile)))


OPTIONS: dict[str, Any] = {
    "descriptor": "gem",
    "local_matcher": "loftr",
    "dense_matcher": "roma",
    "calibration_path": None,
    "extractor": {"model_name": "dinov2_vits14"},
    "dense_matcher_options": {"num_samples": 500},
    "pipeline": {"retrieval_top_k": 1, "stage4_top_k": 1},
}


@pytest.fixture
def fake_models(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Replace the learned models; the list holds the batch sizes given to the extractor."""
    batches: list[int] = []

    def make_extractor(**options: Any) -> Callable[[list[np.ndarray]], dict[str, np.ndarray]]:
        FakeMatcher.created.append(options)

        def extract(images: list[np.ndarray]) -> dict[str, np.ndarray]:
            batches.append(len(images))
            return _descriptor(images)

        return extract

    monkeypatch.setattr(FakeMatcher, "created", [])
    monkeypatch.setattr(ours, "DinoV2Extractor", make_extractor)
    monkeypatch.setitem(ours.LOCAL_MATCHERS, "loftr", FakeLocal)
    monkeypatch.setitem(ours.DENSE_MATCHERS, "roma", FakeDense)
    return batches


@pytest.fixture(scope="module")
def reference() -> BaselineMap:
    transform = (0.5, 0.0, 500_000.0, 0.0, -0.5, 4_400_000.0)
    return BaselineMap(make_world(500, 0), transform, tuple(make_tiles(500, 500, 200, transform)))


def _tile_query(reference: BaselineMap, tile_index: int, **changes: Any) -> BaselineQuery:
    values = {"heading_deg": 0.0, "altitude_m": 50.0, "fov_deg": 90.0, **changes}
    return BaselineQuery(image=reference.crop(reference.tiles[tile_index]), map=reference, **values)


def test_ours_from_options(fake_models: list[int], reference: BaselineMap, tmp_path: Path) -> None:
    adapter = default_registry().create("ours_cascaded", batch_size=4, **OPTIONS)
    assert FakeMatcher.created == []  # models are loaded on first use
    tile = reference.tiles[3]
    result = adapter.localize(_tile_query(reference, 3))
    assert result.accepted
    assert (result.x, result.y) == pytest.approx((tile.x, tile.y), abs=1e-6)
    assert result.altitude_m == pytest.approx(50.0, abs=1e-6)
    assert result.error_radius_m is None  # not calibrated
    assert FakeMatcher.created == [{"model_name": "dinov2_vits14"}, {}, {"num_samples": 500}]

    # Another radius reuses the models and the tile features.
    seen = len(fake_models)
    adapter.localize(_tile_query(reference, 3, prior_xy=(tile.x, tile.y), search_radius_m=60.0))
    assert fake_models[seen:] == [1]
    assert len(FakeMatcher.created) == 3

    calibration = tmp_path / "calibration.json"
    ConfidenceCalibrationArtifact(conformal_quantile=6.0, confidence_threshold=0.2).save(
        calibration
    )
    calibrated = default_registry().create(
        "ours_cascaded", **{**OPTIONS, "calibration_path": str(calibration)}
    )
    radius = calibrated.localize(_tile_query(reference, 3)).error_radius_m
    assert radius is not None
    assert radius > 0.0


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"dense_matcher": None}, "dense_matcher must be one of"),
        ({"local_matcher": "sift"}, "local_matcher must be one of"),
        ({"descriptor": "vlad"}, "fitted on dev"),
        ({"pipeline": {"mode": "dense_all"}}, "Unknown pipeline settings"),
        ({"pipeline": {"base_search_radius_m": 5.0}}, "Unknown pipeline settings"),
        ({"pipeline": {"stage4_top_k": 9}}, "stage4_top_k"),
        ({"matcher": "loftr"}, "Unknown ours_cascaded options"),
        ({"pipeline_factory": lambda m, r: None}, "not both"),
    ],
)
def test_ours_rejects_wrong_options(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        default_registry().create("ours_cascaded", **{**OPTIONS, **changes})


def test_dense_all_matches_every_retrieved_tile(
    fake_models: list[int], reference: BaselineMap, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []
    match = FakeDense.match

    def counted(self: FakeDense, query: np.ndarray, tile: np.ndarray) -> DenseMatchResult:
        calls.append(1)
        return match(self, query, tile)

    monkeypatch.setattr(FakeDense, "match", counted)
    options = {**OPTIONS, "pipeline": {"retrieval_top_k": 4, "stage4_top_k": 1}}
    default_registry().create("ours_cascaded", **options).localize(_tile_query(reference, 4))
    assert len(calls) == 1
    calls.clear()
    dense = default_registry().create(
        "ours_cascaded", **{**options, "mode": "dense_all", "local_matcher": None}
    )
    prediction = dense.localize(_tile_query(reference, 4))
    assert len(calls) == 4
    assert prediction.baseline_id == dense.spec.id == "ours_dense_all"
    for wrong, message in (
        ({"mode": "dense_all"}, "must be null"),
        ({"mode": "fast"}, "mode must be"),
        ({"local_matcher": None}, "local_matcher must be one of"),
    ):
        with pytest.raises(ValueError, match=message):
            default_registry().create("ours_cascaded", **{**options, **wrong})


def test_ours_never_guesses_what_is_compared(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"needs options.*calibration_path.*local_matcher"):
        default_registry().create("ours_cascaded")
    with pytest.raises(FileNotFoundError):
        default_registry().create(
            "ours_cascaded", **{**OPTIONS, "calibration_path": str(tmp_path / "missing.json")}
        )


def test_cross_year_configs_are_paired() -> None:
    names = ["ours_swissimage_cross_year_dev.yaml", "wildnav_swissimage_cross_year_dev.yaml"]
    mine, wildnav = (load_experiment_config(REPO_ROOT / "configs" / n) for n in names)
    assert (mine.dataset, mine.conditions, mine.seed) == (
        wildnav.dataset,
        wildnav.conditions,
        wildnav.seed,
    )
    raw = yaml.safe_load((REPO_ROOT / "configs" / names[0]).read_text(encoding="utf-8"))
    default_registry().create("ours_cascaded", **raw["baseline"]["options"])
