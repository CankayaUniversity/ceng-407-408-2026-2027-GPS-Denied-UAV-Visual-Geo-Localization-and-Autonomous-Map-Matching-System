"""The GCS engine loads the heavy matcher models once per process."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from typing import Any

import pytest

from uav_geoloc.gcs_ui import GCSSceneEngine, make_offline_stub_extractor
from uav_geoloc.gcs_ui import engine as engine_module

LOADED: list[str] = []


class FakeLocal(engine_module._OfflineStubLocalMatcher):
    def __init__(self) -> None:
        LOADED.append("local")


class FakeDense(engine_module._OfflineStubDenseMatcher):
    def __init__(self) -> None:
        LOADED.append("dense")
        time.sleep(0.05)  # long enough for a second query to arrive


@pytest.fixture(autouse=True)
def fakes(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    LOADED.clear()
    monkeypatch.setattr(engine_module, "SuperPointLightGlueMatcher", FakeLocal)
    monkeypatch.setattr(engine_module, "RoMaMatcher", FakeDense)
    yield
    for cls in (FakeLocal, FakeDense):
        getattr(engine_module, "_MATCHERS", {}).pop(cls, None)


def _engine(seed: int) -> GCSSceneEngine:
    return GCSSceneEngine.from_synthetic(
        map_size=300,
        altitude_m=40.0,
        fov_deg=70.0,
        seed=seed,
        extractor=make_offline_stub_extractor(),
    )


def _localize(engine: GCSSceneEngine) -> Any:
    return engine.localize_at(
        map_col=150.0,
        map_row=150.0,
        stage3_matcher="superpoint_lightglue",
        stage4_pose="roma",
    )


def test_matchers_are_loaded_once_for_all_queries_and_scenes() -> None:
    """Regression: every query loaded the weights of RoMa and LightGlue again."""
    first, second = _engine(0), _engine(1)
    for engine in (first, first, second):
        _localize(engine)
    assert LOADED == ["local", "dense"]


def test_queries_at_the_same_time_share_one_load() -> None:
    engine = _engine(0)
    threads = [threading.Thread(target=_localize, args=(engine,)) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
    assert sorted(LOADED) == ["dense", "local"]


def test_failed_load_is_tried_again(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(self: FakeDense) -> None:
        raise ImportError("no romatch")

    engine = _engine(0)
    with monkeypatch.context() as patch:
        patch.setattr(FakeDense, "__init__", fail)
        with pytest.raises(ImportError, match="no romatch"):
            _localize(engine)
    _localize(engine)
    assert LOADED == ["local", "dense"]
