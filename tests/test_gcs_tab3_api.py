"""Offline tests for the Tab 3 comparison API and the Colab baseline worker."""

import json
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from uav_geoloc.baselines import BaselineMap, BaselinePrediction, BaselineQuery, default_registry
from uav_geoloc.baselines import worker as worker_module
from uav_geoloc.baselines.base import BaselineSpec
from uav_geoloc.baselines.runner import run_baseline_experiment
from uav_geoloc.baselines.stub import StubBaseline
from uav_geoloc.baselines.worker import (
    BaselineWorker,
    BaselineWorkerServer,
    map_checksum,
    pack_map,
    unpack_map,
)
from uav_geoloc.confidence import ConfidenceCalibrationArtifact
from uav_geoloc.config import load_experiment_config
from uav_geoloc.gcs_ui import (
    GCSSceneEngine,
    RemoteHTTPBackend,
    SweepJobManager,
    dispatch_request,
    encode_jpeg_data_url,
    head2head,
    make_offline_stub_extractor,
)
from uav_geoloc.gcs_ui.head2head import (
    Head2HeadService,
    HybridBaselineRouter,
    compare_batch_runs,
    compare_records,
    make_shared_query,
)
from uav_geoloc.http_auth import is_authorized, validate_token

TOKEN = "test-token-0123456789"
REMOTE_SPEC = BaselineSpec(
    id="gpu_method",
    name="GPU method",
    citation="Test",
    family="coarse_to_fine",
    execution_tier="colab_heavy",
)


@pytest.fixture(scope="module")
def engine() -> GCSSceneEngine:
    return GCSSceneEngine.from_synthetic(map_size=600, extractor=make_offline_stub_extractor())


@pytest.fixture
def api(engine: GCSSceneEngine) -> Callable[..., tuple[int, dict[str, Any]]]:
    service, manager = Head2HeadService(), SweepJobManager()

    def call(
        method: str, path: str, payload: Any = None, wait: bool = False
    ) -> tuple[int, dict[str, Any]]:
        body = json.dumps(payload).encode() if payload is not None else b""
        status, _, raw = dispatch_request(
            engine, method, path, body, job_manager=manager, head2head=service
        )
        parsed = json.loads(raw)
        if wait:
            assert status == 202, parsed
            manager.wait(parsed["job_id"], timeout=60)
            return call("GET", f"/api/jobs/{parsed['job_id']}")
        return status, parsed

    call.service = service  # type: ignore[attr-defined]
    return call


class RecordingBaseline(StubBaseline):
    """Remembers its queries, to check what a method really received."""

    spec = REMOTE_SPEC  # type: ignore[assignment]

    def __init__(self, queries: list[BaselineQuery]) -> None:
        self.queries = queries

    def localize(self, query: BaselineQuery) -> BaselinePrediction:
        self.queries.append(query)
        tile = query.candidate_tiles()[0]
        return BaselinePrediction(REMOTE_SPEC.id, "accepted", 0.5, x=tile.x, y=tile.y)


@pytest.fixture
def remote() -> Iterator[tuple[str, BaselineWorker, list[BaselineQuery]]]:
    """A real worker on localhost that alone can run ``gpu_method``."""
    queries: list[BaselineQuery] = []
    registry = default_registry()
    registry.register(REMOTE_SPEC, lambda: RecordingBaseline(queries))
    worker = BaselineWorker(registry)
    server = BaselineWorkerServer(("127.0.0.1", 0), worker, TOKEN)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}", worker, queries
    server.shutdown()
    server.server_close()


def _with_catalog_entry(api: Callable[..., Any]) -> None:
    """Let the local side know ``gpu_method`` without being able to run it."""
    api.service.router.registry.register(REMOTE_SPEC)  # type: ignore[attr-defined]


def _entry(catalog: dict[str, Any], baseline_id: str) -> dict[str, Any]:
    entries = [b for f in catalog["families"] for b in f["baselines"]]
    return next(b for b in entries if b["id"] == baseline_id)


# ---------- shared query ----------


@pytest.mark.parametrize(
    "extra",
    [
        {},
        {"map_col": 300, "map_row": 280, "heading_deg": 40.0},
        {
            "pitch_deg": 5.0,
            "motion_blur_px": 4.0,
            "defocus_blur_sigma": 1.0,
            "brightness_gain": 0.8,
            "noise_sigma": 8.0,
            "snr_db": 15.0,
            "heading_error_deg": 10.0,
            "search_radius_m": 80.0,
            "frames_since_fix": 2,
            "transmission_interval_s": 1.0,
            "max_speed_mps": 10.0,
        },
        {"speed_mps": 20.0, "exposure_s": 0.05},
    ],
)
def test_shared_query_is_the_frame_tab_1_shows(
    engine: GCSSceneEngine, extra: dict[str, Any]
) -> None:
    shared = make_shared_query(engine, {"seed": 5, "frame_size": 224, **extra})
    tab1 = engine.localize_at(seed=5, descriptor="gem", **extra)
    assert encode_jpeg_data_url(shared.image, max_side=224) == tab1.query
    assert (shared.sample.x, shared.sample.y) == tab1.ground_truth_xy
    assert shared.sample.heading_deg == tab1.ground_truth_heading_deg
    assert shared.prior_xy == tab1.prior_xy
    assert shared.search_radius_m == tab1.effective_search_radius_m


def test_shared_query_validation(engine: GCSSceneEngine) -> None:
    for bad in ({"frame_size": 10}, {"packet_loss_prob": 2}, {"noise_sigma": float("nan")}):
        with pytest.raises(ValueError, match=next(iter(bad))):
            make_shared_query(engine, bad)


# ---------- catalog ----------


def test_catalog_groups_methods_with_readiness(api: Callable[..., Any]) -> None:
    status, catalog = api("GET", "/api/tab3/baselines")
    assert status == 200
    assert {f["family"] for f in catalog["families"]} == {
        "coarse_to_fine",
        "direct_heatmap",
        "retrieval_only",
        "classical",
    }
    assert catalog["colab"] == {
        "connected": False,
        "url": None,
        "environment": None,
        "error": None,
    }
    ours = _entry(catalog, "ours_cascaded")
    assert (ours["status"], ours["uses_stub"]) == ("local_ready", True)
    assert _entry(catalog, "stub_baseline")["status"] == "local_ready"
    game4loc = _entry(catalog, "game4loc")
    assert (game4loc["status"], game4loc["has_adapter"]) == ("colab_only", False)
    assert "is not implemented yet" in game4loc["hint"]
    assert "attach_factory" not in game4loc["hint"]
    assert not game4loc["hint"].endswith(".")  # the page adds it


# ---------- compare ----------


def test_compare_runs_both_methods_on_one_frame(api: Callable[..., Any]) -> None:
    request = {"method_b": "stub_baseline", "seed": 3, "heading_error_deg": 10, "noise_sigma": 5}
    status, result = api("POST", "/api/tab3/compare", request)
    assert status == 200, result
    assert set(result) == {
        "query_meta",
        "original_image",
        "manipulated_image",
        "method_a",
        "method_b",
        "delta",
    }
    assert result["original_image"] != result["manipulated_image"]
    a, b = result["method_a"], result["method_b"]
    assert (a["id"], b["id"]) == ("ours_cascaded", "stub_baseline")
    assert a["executed_on"] == b["executed_on"] == "local"
    assert a["uses_stub"]
    assert a["error_radius_m"] is None  # not calibrated
    truth = result["query_meta"]["ground_truth_xy"]
    for method in (a, b):
        assert method["horizontal_error_m"] == pytest.approx(
            np.hypot(*np.subtract(method["predicted_xy"], truth))
        )
    delta = result["delta"]
    assert delta["horizontal_error_m"] == pytest.approx(
        b["horizontal_error_m"] - a["horizontal_error_m"]
    )
    assert b["heading_deg"] is None
    assert delta["heading_error_deg"] is None  # the stub estimates no heading

    again = api("POST", "/api/tab3/compare", request)[1]
    assert again["manipulated_image"] == result["manipulated_image"]
    assert again["method_a"]["predicted_xy"] == a["predicted_xy"]


def test_lost_frame_is_given_to_no_method(api: Callable[..., Any]) -> None:
    result = api(
        "POST", "/api/tab3/compare", {"method_b": "stub_baseline", "packet_loss_prob": 1.0}
    )[1]
    assert result["query_meta"]["packet_dropped"]
    for key in ("method_a", "method_b"):
        assert result[key]["status"] == "no reliable position found"
        assert result[key]["predicted_xy"] is None
    assert result["delta"]["speedup"] is None


def test_calibration_gives_an_error_radius(tmp_path: Path) -> None:
    engine = GCSSceneEngine.from_synthetic(
        map_size=600, extractor=make_offline_stub_extractor(), artifacts_dir=tmp_path / "artifacts"
    )
    artifact = ConfidenceCalibrationArtifact(conformal_quantile=5.0, confidence_threshold=0.0)
    artifact.save(tmp_path / "artifacts" / "cal.json")
    artifact.save(tmp_path / "outside.json")
    service = Head2HeadService()
    request: dict[str, Any] = {
        "method_b": "stub_baseline",
        "options_a": {"calibration": "cal.json"},
    }
    assert service.compare(request, engine)["method_a"]["error_radius_m"] > 0.0
    request["options_a"]["calibration"] = "../outside.json"
    with pytest.raises(ValueError, match="inside the artifacts folder"):
        service.compare(request, engine)


@pytest.mark.parametrize(
    ("payload", "status", "message"),
    [
        ({}, 400, "'method_b' is required"),
        ({"method_b": "nope"}, 400, "Unknown baseline"),
        ({"method_b": "game4loc"}, 409, "without an adapter"),
        ({"method_b": "anyloc_vlad"}, 409, "VLAD"),
        ({"method_b": "stub_baseline", "options_a": {"x": 1}}, 400, "Unknown options"),
        ({"method_b": "stub_baseline", "options_a": {"local_matcher": "x"}}, 400, "matcher"),
        ({"method_b": "stub_baseline", "options_a": {"descriptor": "vlad"}}, 400, "vlad"),
        ({"method_b": "stub_baseline", "seed": "abc"}, 400, "abc"),
        ([1], 400, "must be an object"),
    ],
)
def test_compare_errors(api: Callable[..., Any], payload: Any, status: int, message: str) -> None:
    got, body = api("POST", "/api/tab3/compare", payload)
    assert (got, message in body["error"]) == (status, True), body
    # An error must not leave the service marked as busy.
    assert api("POST", "/api/tab3/compare", {"method_b": "stub_baseline"})[0] == 200


def test_ours_needs_installed_matchers(
    api: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(head2head, "missing_matcher_packages", lambda *names: ("romatch",))
    monkeypatch.setattr(head2head, "_is_stub_scene", lambda engine: False)
    status, body = api("POST", "/api/tab3/compare", {"method_b": "stub_baseline"})
    assert status == 409
    assert "romatch" in body["error"]


def test_unknown_routes_and_methods(api: Callable[..., Any]) -> None:
    assert api("GET", "/api/tab3/nothing")[0] == 404
    assert api("GET", "/api/tab3/compare")[0] == 405
    assert api("POST", "/api/tab3/baselines", {})[0] == 405


# ---------- paired benchmark ----------


def test_sweep_reports_paired_statistics(api: Callable[..., Any]) -> None:
    status, job = api(
        "POST",
        "/api/tab3/sweep",
        {"method_b": "stub_baseline", "num_frames": 4, "conditions": ["ideal", "noise_10"]},
        wait=True,
    )
    assert (status, job["status"]) == (200, "completed"), job
    result = job["result"]
    assert result["schema"] == "head2head_comparison/1"
    assert [r["condition"] for r in result["conditions"]] == ["ideal", "noise_10"]
    for row in result["conditions"]:
        assert row["num_frames"] == 4
        for method in ("method_a", "method_b"):
            assert set(row[method]["success_rates"]) == {"5", "10", "25", "50"}
            assert set(row[method]["wilson_95"]) == {"5", "10", "25", "50"}
        assert {"mcnemar", "wilcoxon", "tost"} <= set(row)
    assert len(result["holm"]["labels"]) == 6
    # The next job can start.
    assert api("POST", "/api/tab3/compare", {"method_b": "stub_baseline"})[0] == 200


def test_only_one_comparison_runs_at_a_time(api: Callable[..., Any]) -> None:
    service = api.service  # type: ignore[attr-defined]
    with service._busy:
        for route in ("compare", "sweep"):
            status, body = api("POST", f"/api/tab3/{route}", {"method_b": "stub_baseline"})
            assert status == 409
            assert "still running" in body["error"]
    assert api("POST", "/api/tab3/sweep", {"method_b": "stub_baseline", "num_frames": 0})[0] == 400
    assert api("POST", "/api/tab3/sweep", {"method_b": "nope"})[0] == 400
    assert not service._busy.locked()


def test_paired_statistics_exact_values(engine: GCSSceneEngine) -> None:
    def records(errors: list[float | None], condition: str = "ideal") -> list[Any]:
        return [
            BaselinePrediction(
                "m", "rejected" if e is None else "accepted", 0.1, x=e, y=None if e is None else 0.0
            ).to_record(
                frame_id=str(i),
                flight_id="f",
                truth_x=0.0,
                truth_y=0.0,
                truth_heading_deg=0.0,
                truth_altitude_m=50.0,
                condition=condition,
            )
            for i, e in enumerate(errors)
        ]

    a = records([1.0, 2.0, 3.0, 4.0, 5.0, 60.0])
    b = records([30.0, 40.0, 50.0, None, 60.0, 1.0])
    result = compare_records(a, list(reversed(b)))  # order must not matter
    row = result["conditions"][0]
    assert row["method_a"]["success_rates"]["25"] == pytest.approx(5 / 6)
    assert row["method_b"]["success_rates"]["25"] == pytest.approx(1 / 6)
    assert row["num_both_localized"] == 5
    # 5 frames only A solves, 1 only B: exact two-sided binomial p = 2 * (1 + 6) / 64.
    assert row["mcnemar"]["p_value_exact"] == pytest.approx(14 / 64)
    with pytest.raises(ValueError, match="same frames"):
        compare_records(a, b[:-1])
    nothing = compare_records(records([None, None]), records([None, 1.0]))["conditions"][0]
    assert nothing["wilcoxon"] is None


# ---------- Colab worker ----------


def test_worker_receives_exactly_the_local_query(
    api: Callable[..., Any],
    engine: GCSSceneEngine,
    remote: tuple[str, BaselineWorker, list[BaselineQuery]],
) -> None:
    url, worker, queries = remote
    _with_catalog_entry(api)
    request = {
        "method_b": "gpu_method",
        "seed": 9,
        "noise_sigma": 6.0,
        "heading_error_deg": 10.0,
        "search_radius_m": 90.0,
    }
    status, body = api("POST", "/api/tab3/compare", request)
    assert status == 409  # no worker yet

    status, catalog = api("POST", "/api/tab3/colab", {"url": url + "/", "token": TOKEN})
    assert status == 200, catalog
    assert catalog["colab"]["connected"]
    assert TOKEN not in json.dumps(catalog)
    assert _entry(catalog, "gpu_method")["status"] == "colab_connected"
    assert _entry(catalog, "stub_baseline")["status"] == "local_ready"

    status, body = api("POST", "/api/tab3/compare", request)
    assert status == 200, body
    assert body["method_b"]["executed_on"] == "colab"
    assert body["method_b"]["elapsed_ms"] == 500.0  # the method's own time, without the network
    shared = make_shared_query(engine, request)
    received = queries[0]
    assert np.array_equal(received.image, shared.image)
    assert (received.heading_deg, received.altitude_m) == (
        shared.telemetry_heading_deg,
        shared.telemetry_altitude_m,
    )
    assert (received.prior_xy, received.search_radius_m) == (
        shared.prior_xy,
        shared.search_radius_m,
    )
    assert np.array_equal(received.map.image, engine.map_image)
    assert received.map.tiles == tuple(engine.tiles)
    assert received.map.transform == engine.transform

    # The map is uploaded once, and again after the worker lost it.
    api("POST", "/api/tab3/compare", request)
    assert queries[1].map is received.map
    worker._maps.clear()
    assert api("POST", "/api/tab3/compare", request)[0] == 200
    assert queries[2].map is not received.map

    status, job = api(
        "POST", "/api/tab3/sweep", {"method_b": "gpu_method", "num_frames": 2}, wait=True
    )
    assert job["status"] == "completed", job
    assert job["result"]["method_b"]["executed_on"] == "colab"

    assert not api("POST", "/api/tab3/colab", {"url": ""})[1]["colab"]["connected"]
    assert api("POST", "/api/tab3/compare", request)[0] == 409


def test_worker_connection_errors(
    api: Callable[..., Any], remote: tuple[str, BaselineWorker, list[BaselineQuery]]
) -> None:
    url, _, _ = remote
    status, body = api("POST", "/api/tab3/colab", {"url": url, "token": "wrong-token-0123456"})
    assert status == 401
    assert "bearer token" in body["error"]
    assert api("POST", "/api/tab3/colab", {"url": url})[0] == 401
    assert api("POST", "/api/tab3/colab", {"url": "ftp://x"})[0] == 400
    assert not api("GET", "/api/tab3/baselines")[1]["colab"]["connected"]


def test_lost_worker_is_reported(
    api: Callable[..., Any],
    remote: tuple[str, BaselineWorker, list[BaselineQuery]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _with_catalog_entry(api)
    api("POST", "/api/tab3/colab", {"url": remote[0], "token": TOKEN})

    def offline(*args: Any, **kwargs: Any) -> Any:
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(urllib.request, "urlopen", offline)
    assert api("POST", "/api/tab3/compare", {"method_b": "gpu_method"})[0] == 502
    catalog = api("GET", "/api/tab3/baselines")[1]
    assert not catalog["colab"]["connected"]
    assert "connection refused" in catalog["colab"]["error"]
    assert _entry(catalog, "gpu_method")["status"] == "colab_only"


def test_large_maps_are_not_uploaded(
    api: Callable[..., Any],
    remote: tuple[str, BaselineWorker, list[BaselineQuery]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _with_catalog_entry(api)
    api("POST", "/api/tab3/colab", {"url": remote[0], "token": TOKEN})
    monkeypatch.setattr(head2head, "MAX_BODY_BYTES", 1000)
    status, body = api("POST", "/api/tab3/compare", {"method_b": "gpu_method"})
    assert status == 413
    assert "attach the whole GUI" in body["error"]


def _send(url: str, body: bytes | None = None, token: str | None = TOKEN) -> tuple[int, Any]:
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    request = urllib.request.Request(url, data=body, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def test_worker_protocol_errors(
    remote: tuple[str, BaselineWorker, list[BaselineQuery]],
    engine: GCSSceneEngine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    url, worker, _ = remote
    for path in ("/worker/health", "/worker/localize", "/anything"):
        assert _send(url + path, token=None)[0] == 401
    assert _send(url + "/anything")[0] == 404
    assert _send(url + "/worker/localize", b"garbage")[0] == 400
    reference = HybridBaselineRouter().reference(engine)
    status, body = _send(f"{url}/worker/maps/{'0' * 64}", pack_map(reference))
    assert (status, body["error"]) == (400, "Map upload is damaged")
    monkeypatch.setattr(worker_module, "MAX_BODY_BYTES", 5)
    assert _send(url + "/worker/localize", b"too large")[0] == 413
    monkeypatch.undo()

    health = worker.health()
    hints = {b["id"]: b["hint"] for b in health["baselines"]}
    assert "without an adapter" in hints["game4loc"]
    assert "UAV_GEOLOC_SUPERGLUE_DIR" in hints["wildnav"]


def test_worker_reports_crashes(engine: GCSSceneEngine) -> None:
    class Broken(StubBaseline):
        def localize(self, query: BaselineQuery) -> BaselinePrediction:
            raise RuntimeError("CUDA out of memory")

    registry = default_registry()
    registry.register(REMOTE_SPEC, Broken)
    worker = BaselineWorker(registry)
    reference = HybridBaselineRouter().reference(engine)
    map_id = map_checksum(reference)
    worker.store_map(map_id, pack_map(reference))
    query = BaselineQuery(np.zeros((64, 64, 3), np.uint8), 0.0, 50.0, 70.0, reference)
    body = worker_module.pack_query(REMOTE_SPEC.id, {}, query, map_id)
    status, payload = worker.handle("POST", "/worker/localize", body)
    assert (int(status), payload["error"]) == (500, "RuntimeError: CUDA out of memory")
    status, payload = worker.handle(
        "POST", "/worker/localize", worker_module.pack_query("game4loc", {}, query, map_id)
    )
    assert int(status) == 409


def test_worker_keeps_few_maps(engine: GCSSceneEngine) -> None:
    worker = BaselineWorker(max_maps=1)
    first = HybridBaselineRouter().reference(engine)
    second = BaselineMap(first.image, first.transform, first.tiles[:2], first.epsg)
    for reference in (first, second):
        copy = unpack_map(pack_map(reference))
        assert map_checksum(copy) == map_checksum(reference)
        worker.store_map(map_checksum(reference), pack_map(reference))
    assert list(worker._maps) == [map_checksum(second)]


def test_tokens() -> None:
    assert validate_token(f" {TOKEN}\n") == TOKEN
    for bad in (None, "", "short", "has spaces in the token", "ünicode-token-0123456"):
        with pytest.raises(ValueError, match="UAV_GEOLOC_COLAB_TOKEN"):
            validate_token(bad)
    assert is_authorized(f"Bearer {TOKEN}", TOKEN)
    for header in (None, "", TOKEN, f"Basic {TOKEN}", f"Bearer {TOKEN}x", "Bearer ü"):
        assert not is_authorized(header, TOKEN)


# ---------- whole scene on a remote backend ----------


def test_routes_are_forwarded_to_a_remote_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[str, str, Any]] = []

    def fake(self: Any, method: str, path: str, payload: Any = None) -> dict[str, Any]:
        seen.append((method, path, payload))
        return {"job_id": "abc"}

    monkeypatch.setattr(RemoteHTTPBackend, "_request_json", fake)
    backend = RemoteHTTPBackend("https://example.trycloudflare.com", token=TOKEN)
    calls = [
        ("GET", "/api/tab3/baselines", None, 200),
        ("POST", "/api/tab3/sweep", {"method_b": "x"}, 202),
        ("GET", "/api/jobs/abc", None, 200),
    ]
    for method, path, payload, expected in calls:
        body = json.dumps(payload).encode() if payload else b""
        assert dispatch_request(None, method, path, body, backend=backend)[0] == expected
    assert seen == [c[:3] for c in calls]


# ---------- export ----------


def test_export_can_be_run_and_compared(api: Callable[..., Any], tmp_path: Path) -> None:
    request = {
        "name": "Bern test",
        "source": "synthetic",
        "map_size": 500,
        "num_frames": 2,
        "method_a": "stub_baseline",
        "method_b": "stub_baseline",
        "conditions": ["ideal", "heading_10"],
    }
    status, exported = api("POST", "/api/tab3/export-colab", request)
    assert status == 200, exported
    assert len(exported["commands"]) == 3
    assert exported["commands"][-1].startswith("python scripts/compare_baselines.py")
    for name, config in zip(("a", "b"), exported["configs"], strict=True):
        path = tmp_path / f"{name}.yaml"
        path.write_text(config["yaml"], encoding="utf-8")
        run_baseline_experiment(path, data_dir=tmp_path, artifacts_dir=tmp_path, run_name=name)
    result = compare_batch_runs(tmp_path / "a", tmp_path / "b")
    assert result["schema"] == "head2head_comparison/1"
    assert result["conditions"][0]["mcnemar"]["p_value_exact"] == 1.0

    other = json.loads((tmp_path / "b" / "results.json").read_text(encoding="utf-8"))
    other["seed"] = 5
    (tmp_path / "b" / "results.json").write_text(json.dumps(other), encoding="utf-8")
    with pytest.raises(ValueError, match="'seed'"):
        compare_batch_runs(tmp_path / "a", tmp_path / "b")


def test_export_uses_real_models_and_lists_open_points(
    api: Callable[..., Any], tmp_path: Path
) -> None:
    area = {"id": "bern_city", "size_m": 1000}
    request = {
        "source": "swissimage",
        "area": area,
        "method_b": "wildnav",
        "options_a": {"local_matcher": "stub", "dense_matcher": "stub"},
        "region_id": "03",
    }
    exported = api("POST", "/api/tab3/export-colab", request)[1]
    ours, wildnav = exported["configs"]
    options = yaml.safe_load(ours["yaml"])["baseline"]["options"]
    assert (options["local_matcher"], options["dense_matcher"]) == ("superpoint_lightglue", "roma")
    default_registry().create("ours_cascaded", **options)
    assert exported["commands"][0].endswith("--with-lightglue --with-roma")
    assert exported["commands"][1].endswith("--with-baselines")
    assert any("UAV_GEOLOC_SUPERGLUE_DIR" in n for n in exported["notes"])
    assert yaml.safe_load(ours["yaml"])["dataset"]["region_id"] == "03"
    path = tmp_path / "wildnav.yaml"
    path.write_text(wildnav["yaml"], encoding="utf-8")
    cfg = load_experiment_config(path)
    assert cfg.dataset.area is not None
    assert cfg.dataset.frame_size == 800

    unavailable = api("POST", "/api/tab3/export-colab", {"method_b": "sample4geo"})[1]
    assert any("without an adapter" in n for n in unavailable["notes"])
    assert api("POST", "/api/tab3/export-colab", {})[0] == 400


def test_a_comparison_can_run_as_a_job(
    api: Callable[..., Any], engine: GCSSceneEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: a slow method on Colab ended the request, and its result was lost."""
    request = {"method_a": "stub_baseline", "method_b": "stub_baseline", "seed": 3}
    expected = api("POST", "/api/tab3/compare", request)[1]
    started, go_on = threading.Event(), threading.Event()
    localize = StubBaseline.localize

    def slow(self: StubBaseline, query: BaselineQuery) -> BaselinePrediction:
        started.set()
        assert go_on.wait(30)
        return localize(self, query)

    monkeypatch.setattr(StubBaseline, "localize", slow)
    status, queued = api("POST", "/api/tab3/compare", {**request, "async": True})
    assert status == 202
    assert started.wait(30)
    job = api("GET", f"/api/jobs/{queued['job_id']}")[1]
    assert (job["status"], job["step"]) == ("running", "Running Stub (tests only) (1 of 2)")
    assert api("POST", "/api/tab3/compare", request)[0] == 409  # one at a time
    go_on.set()
    for _ in range(300):
        job = api("GET", f"/api/jobs/{queued['job_id']}")[1]
        if job["status"] != "running":
            break
        time.sleep(0.05)
    assert job["status"] == "completed", job
    for method in ("method_a", "method_b"):
        assert expected[method]["predicted_xy"] is not None
        assert job["result"][method]["predicted_xy"] == expected[method]["predicted_xy"]
    assert job["result"]["query_meta"] == expected["query_meta"]
    assert not api.service._busy.locked()  # type: ignore[attr-defined]


def test_a_failed_comparison_job_leaves_the_service_free(
    api: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    request = {"method_a": "stub_baseline", "method_b": "stub_baseline", "async": True}
    # Wrong settings are answered at once.
    assert api("POST", "/api/tab3/compare", {**request, "method_b": "nope"})[0] == 400

    def fail(*_: Any) -> Any:
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(StubBaseline, "localize", fail)
    _, job = api("POST", "/api/tab3/compare", request, wait=True)
    assert (job["status"], job["error"]) == ("failed", "CUDA out of memory")
    assert not api.service._busy.locked()  # type: ignore[attr-defined]


def test_a_remote_comparison_job_is_passed_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(RemoteHTTPBackend, "_request_json", lambda *_, **__: {"job_id": "abc"})
    backend = RemoteHTTPBackend("https://example.trycloudflare.com", token=TOKEN)
    body = json.dumps({"method_b": "x", "async": True}).encode()
    assert dispatch_request(None, "POST", "/api/tab3/compare", body, backend=backend)[0] == 202
