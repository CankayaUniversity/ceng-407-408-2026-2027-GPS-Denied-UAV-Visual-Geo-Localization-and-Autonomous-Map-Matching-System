"""The GCS engine loads the heavy matcher models once per process."""

from __future__ import annotations

import json
import sys
import threading
import time
import types
from collections.abc import Iterator
from typing import Any

import pytest

from uav_geoloc.gcs_ui import (
    GCSSceneEngine,
    LocalBackend,
    RemoteHTTPBackend,
    dispatch_request,
    head2head,
    load_index_html,
    make_offline_stub_extractor,
)
from uav_geoloc.gcs_ui import engine as engine_module
from uav_geoloc.gcs_ui.head2head import HybridBaselineRouter
from uav_geoloc.gcs_ui.jobs import SweepJobManager
from uav_geoloc.matching import LoFTRMatcher, SuperPointLightGlueMatcher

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


def _post(backend: Any, manager: SweepJobManager) -> tuple[int, Any]:
    status, _, body = dispatch_request(
        None, "POST", "/api/models/load", body=b"{}", backend=backend, job_manager=manager
    )
    return status, json.loads(body)


def test_all_models_can_be_loaded_before_the_first_query(monkeypatch: pytest.MonkeyPatch) -> None:
    class NoLoFTR:
        def __init__(self) -> None:
            raise ImportError("no kornia")

    monkeypatch.setattr(engine_module, "LoFTRMatcher", NoLoFTR)
    engine, manager = _engine(0), SweepJobManager()
    status, job = _post(LocalBackend(engine), manager)
    assert status == 202
    done = manager.wait(job["job_id"], timeout=30)
    assert done is not None
    assert done["result"]["models"] == {
        "superpoint_lightglue": None,
        "loftr": "ImportError: no kornia",  # does not stop the others
        "roma": None,
    }
    _localize(engine)
    assert LOADED == ["local", "dense"]


def test_colab_loads_its_own_models(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[Any] = []

    def forward(self: Any, method: str, path: str, payload: Any) -> dict[str, Any]:
        sent.append((method, path))
        return {"job_id": "abc", "status": "queued"}

    monkeypatch.setattr(RemoteHTTPBackend, "forward", forward)
    remote = RemoteHTTPBackend("https://example.com", token="t")
    assert _post(remote, SweepJobManager()) == (202, {"job_id": "abc", "status": "queued"})
    assert sent == [("POST", "/api/models/load")]
    assert LOADED == []


def test_page_has_the_load_button() -> None:
    html = load_index_html().decode("utf-8")
    assert 'id="btn-load-models"' in html
    assert 'id="models-status"' in html


def test_preloading_loads_the_weights_and_not_only_the_wrappers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: LightGlue and LoFTR were reported as ready before anything was loaded."""
    weights: list[str] = []

    class Net:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            weights.append(type(self).__name__)

        def eval(self) -> Any:
            return self

        def to(self, device: str) -> Any:
            return self

    package = types.ModuleType("lightglue")
    for name in ("SuperPoint", "LightGlue"):
        setattr(package, name, type(name, (Net,), {}))
    monkeypatch.setitem(sys.modules, "lightglue", package)
    monkeypatch.setitem(sys.modules, "kornia", None)  # not installed
    monkeypatch.setattr(engine_module, "SuperPointLightGlueMatcher", SuperPointLightGlueMatcher)
    monkeypatch.setattr(engine_module, "LoFTRMatcher", LoFTRMatcher)
    monkeypatch.setattr(engine_module, "_MATCHERS", {})

    errors = engine_module.load_all_matchers()
    assert weights == ["SuperPoint", "LightGlue"]
    assert errors["superpoint_lightglue"] is None
    assert "kornia" in str(errors["loftr"])
    assert errors["roma"] is None
    engine_module.load_all_matchers()
    assert weights == ["SuperPoint", "LightGlue"]


def test_head_to_head_uses_the_matchers_of_the_inspector(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression: a comparison loaded a second RoMa next to the one of the inspector."""
    loaded: list[str] = []

    class Local:
        def __init__(self) -> None:
            loaded.append("local")

    class Dense:
        def __init__(self) -> None:
            loaded.append("dense")

    monkeypatch.setattr(engine_module, "_MATCHERS", {})
    monkeypatch.setitem(head2head.LOCAL_MATCHERS, "superpoint_lightglue", Local)  # type: ignore[arg-type]
    monkeypatch.setitem(head2head.DENSE_MATCHERS, "roma", Dense)  # type: ignore[arg-type]
    engine_module.shared_matcher(Dense)  # as the inspector does
    engine = GCSSceneEngine.from_synthetic(map_size=300, extractor=make_offline_stub_extractor())
    for descriptor in ("cls", "gem"):  # each choice of options builds a new pipeline
        ours = head2head._ours_for_scene(engine, descriptor, "superpoint_lightglue", "roma", None)
        # Loading can take minutes, so the request that starts a comparison must not wait for it.
        assert loaded == (["dense"] if descriptor == "cls" else ["dense", "local"])
        ours._pipeline(HybridBaselineRouter().reference(engine), None)
    assert loaded == ["dense", "local"]
