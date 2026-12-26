"""Offline unit tests for ExecutionBackend, DataSourceRegistry, and upgraded GCS pipeline."""

from __future__ import annotations

import io
import json
import urllib.error
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from uav_geoloc.data import TestSplitAccessError
from uav_geoloc.gcs_ui import (
    BackendError,
    DataSourceRegistry,
    ExecutionBackend,
    GCSSceneEngine,
    LocalBackend,
    LocalizationPayload,
    PerturbationStepPayload,
    RemoteHTTPBackend,
    create_gcs_server,
    dispatch_request,
    make_offline_stub_extractor,
)
from uav_geoloc.matching import LocalMatchResult
from uav_geoloc.pose import DenseMatchResult


def _write_tiny_utm_geotiff(path: Path, size: int = 256, res_m: float = 0.5) -> Path:
    rng = np.random.default_rng(42)
    arr = rng.integers(30, 220, size=(3, size, size), dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=size,
        width=size,
        count=3,
        dtype="uint8",
        crs="EPSG:32632",
        transform=from_origin(500000.0, 4400000.0, res_m, res_m),
    ) as dst:
        dst.write(arr)
    return path


def _make_stub_engine(
    *,
    map_size: int = 300,
    altitude_m: float = 40.0,
    descriptors: tuple[str, ...] | None = None,
    split: str = "dev",
) -> GCSSceneEngine:
    return GCSSceneEngine.from_synthetic(
        map_size=map_size,
        altitude_m=altitude_m,
        fov_deg=70.0,
        seed=0,
        descriptors=descriptors,
        split=split,
        extractor=make_offline_stub_extractor(),
    )


class _StubLocalMatcher:
    def match(self, query_rgb: np.ndarray, tile_rgb: np.ndarray) -> LocalMatchResult:
        del query_rgb, tile_rgb
        pts = np.array(
            [
                [20.0, 20.0],
                [80.0, 20.0],
                [20.0, 80.0],
                [80.0, 80.0],
                [50.0, 50.0],
                [60.0, 30.0],
            ],
            dtype=np.float64,
        )
        return LocalMatchResult(
            query_pts=pts,
            tile_pts=pts + np.array([1.0, 0.5]),
            scores=np.full(len(pts), 0.9, dtype=np.float64),
        )


class _StubDenseMatcher:
    def match(self, query_rgb: np.ndarray, tile_rgb: np.ndarray) -> DenseMatchResult:
        h_q, w_q = query_rgb.shape[:2]
        h_t, w_t = tile_rgb.shape[:2]
        q_pts = np.array(
            [
                [w_q * 0.2, h_q * 0.2],
                [w_q * 0.8, h_q * 0.2],
                [w_q * 0.2, h_q * 0.8],
                [w_q * 0.8, h_q * 0.8],
                [w_q * 0.5, h_q * 0.5],
                [w_q * 0.65, h_q * 0.35],
            ],
            dtype=np.float64,
        )
        scale_x = w_t / max(w_q, 1)
        scale_y = h_t / max(h_q, 1)
        t_pts = q_pts * np.array([scale_x, scale_y])
        return DenseMatchResult(
            query_pts=q_pts,
            tile_pts=t_pts,
            certainties=np.full(len(q_pts), 0.95, dtype=np.float64),
        )


class _FakeHTTPResponse:
    def __init__(self, payload: Any, status: int = 200) -> None:
        self._raw = json.dumps(payload).encode("utf-8")
        self.status = status

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *args: Any) -> None:
        return None


def test_data_source_registry_readiness_and_hints(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()

    registry = DataSourceRegistry(data_dir=data_dir)
    sources = {item["id"]: item for item in registry.list_sources()}
    assert set(sources) == {"synthetic", "swissimage", "uav_visloc", "custom_geotiff"}
    assert sources["synthetic"]["status"] == "ready"
    # Its areas are downloaded on demand, so it needs no local files.
    assert (sources["swissimage"]["status"], sources["swissimage"]["local_file"]) == (
        "ready",
        False,
    )
    assert "download" in sources["swissimage"]["hint"]
    assert sources["swissimage"]["areas"]
    assert sources["uav_visloc"]["status"] == "missing_files"
    assert sources["uav_visloc"]["splits"] == ["dev", "val"]
    assert sources["custom_geotiff"]["status"] == "missing_files"

    # Populate a UTM GeoTIFF and re-check readiness.
    _write_tiny_utm_geotiff(data_dir / "ornek_harita.tif", size=256)
    sources_after = {item["id"]: item for item in registry.list_sources()}
    swiss = sources_after["swissimage"]
    assert (swiss["status"], swiss["local_file"]) == ("ready", True)
    assert sources_after["custom_geotiff"]["status"] == "ready"
    for info in sources_after.values():
        assert "test" not in info["splits"]


def test_data_source_registry_blocks_test_split_by_default(tmp_path: Path) -> None:
    registry = DataSourceRegistry(data_dir=tmp_path / "data")
    with pytest.raises(TestSplitAccessError, match="test"):
        registry.load_scene(
            "uav_visloc",
            params={"split": "test"},
            use_stub=True,
        )
    with pytest.raises(TestSplitAccessError, match="test"):
        registry.load_scene(
            "synthetic",
            params={"split": "test", "map_size": 300},
            use_stub=True,
        )

    # Explicit allow_test=True permits loading synthetic test-tagged scene.
    engine = registry.load_scene(
        "synthetic",
        params={"split": "test", "map_size": 300, "altitude_m": 40.0},
        use_stub=True,
        allow_test=True,
    )
    assert engine.split == "test"


def test_data_source_registry_loads_custom_geotiff_and_guards_vlad_split(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    tif_path = _write_tiny_utm_geotiff(data_dir / "custom.tif", size=300, res_m=0.5)
    registry = DataSourceRegistry(data_dir=data_dir)

    engine = registry.load_scene(
        "custom_geotiff",
        params={"map_path": str(tif_path), "altitude_m": 40.0, "fov_deg": 70.0},
        descriptors=["cls", "gem", "vlad"],
        use_stub=True,
    )
    assert engine.source_id == "custom_geotiff"
    assert "vlad" in engine.tile_descriptors
    assert engine.retriever.get_index("vlad").ntotal == len(engine.tiles)

    # VLAD fitting must be refused on non-dev splits.
    with pytest.raises(ValueError, match="dev"):
        registry.load_scene(
            "synthetic",
            params={"split": "val", "map_size": 300, "altitude_m": 40.0},
            descriptors=["gem", "vlad"],
            use_stub=True,
        )


def test_data_source_registry_missing_source_and_path_errors(tmp_path: Path) -> None:
    registry = DataSourceRegistry(data_dir=tmp_path / "data")
    with pytest.raises(ValueError, match="Unknown data source"):
        registry.load_scene("nonexistent")
    with pytest.raises(ValueError, match="map_path"):
        registry.load_scene("custom_geotiff", params={})
    with pytest.raises(FileNotFoundError):
        registry.load_scene("custom_geotiff", params={"map_path": "does_not_exist.tif"})


def test_local_backend_endpoints_and_scene_load(tmp_path: Path) -> None:
    engine = _make_stub_engine()
    registry = DataSourceRegistry(data_dir=tmp_path / "data", artifacts_dir=tmp_path / "artifacts")
    backend = LocalBackend(engine=engine, registry=registry)
    assert isinstance(backend, ExecutionBackend)

    status, _, raw_backend = dispatch_request(engine, "GET", "/api/backend", backend=backend)
    assert status == 200
    info = json.loads(raw_backend.decode("utf-8"))
    assert info["mode"] == "local"
    assert info["device"] in ("cpu", "cuda")
    assert info["remote_url"] is None
    assert info["capabilities"]["faiss"] is True
    assert info["capabilities"]["perturbation_strip"] is True

    status, _, raw_sources = dispatch_request(engine, "GET", "/api/sources", backend=backend)
    assert status == 200
    sources_payload = json.loads(raw_sources.decode("utf-8"))
    assert len(sources_payload["sources"]) == 4

    load_body = json.dumps(
        {
            "source": "synthetic",
            "params": {"map_size": 320, "altitude_m": 40.0, "seed": 3},
            "descriptors": ["cls", "gem", "vlad"],
            "use_stub": True,
        }
    ).encode("utf-8")
    status, _, raw_load = dispatch_request(
        engine, "POST", "/api/scene/load", body=load_body, backend=backend
    )
    assert status == 200
    loaded = json.loads(raw_load.decode("utf-8"))
    assert loaded["map"]["name"] == "synthetic_320px_seed3"
    assert set(loaded["map"]["descriptors"]) == {"cls", "gem", "vlad"}
    assert loaded["source"]["id"] == "synthetic"
    assert loaded["backend"]["mode"] == "local"

    # Locked test split via HTTP returns 403.
    blocked_body = json.dumps(
        {"source": "uav_visloc", "params": {"split": "test"}, "use_stub": True}
    ).encode("utf-8")
    status, _, raw_err = dispatch_request(
        engine, "POST", "/api/scene/load", body=blocked_body, backend=backend
    )
    assert status == 403
    assert "test" in json.loads(raw_err.decode("utf-8"))["error"].lower()


def test_upgraded_localize_tilt_blur_awgn_expand_strip_and_stages() -> None:
    engine = _make_stub_engine(map_size=360, altitude_m=40.0, descriptors=("cls", "gem", "vlad"))
    loc = engine.localize_at(
        map_col=180.0,
        map_row=180.0,
        heading_deg=30.0,
        heading_error_deg=5.0,
        descriptor="vlad",
        search_radius_m=80.0,
        frames_since_fix=3,
        transmission_interval_s=5.0,
        max_speed_mps=10.0,
        pitch_deg=8.0,
        roll_deg=-5.0,
        defocus_blur_sigma=1.0,
        motion_blur_px=3.0,
        motion_blur_angle_deg=90.0,
        snr_db=15.0,
        altitude_error_m=4.0,
        stage3_matcher="stub",
        stage4_pose="stub",
        include_perturbation_strip=True,
        top_k=3,
        seed=11,
        local_matcher=_StubLocalMatcher(),
        dense_matcher=_StubDenseMatcher(),
    )
    assert loc.status == "ok"
    assert loc.packet_dropped is False
    # R = 80 + 10 * (3 * 5) = 230 m
    assert loc.effective_search_radius_m == pytest.approx(230.0)
    assert loc.perturbation_strip is not None
    assert len(loc.perturbation_strip) == 5
    labels = [step.label for step in loc.perturbation_strip]
    assert labels == ["Raw", "Tilt/Blur", "Noise/AWGN", "North-Aligned & Scaled", "Top-1 Tile"]
    for step in loc.perturbation_strip:
        assert step.image_data_url.startswith("data:image/jpeg;base64,")

    assert loc.stage3 is not None
    assert loc.stage3["matcher"] == "stub"
    assert loc.top_k_tiles[0].inlier_count == 6
    assert loc.stage4 is not None
    assert loc.stage4["matcher"] == "stub"
    assert loc.stage4["inlier_count"] == 6
    assert loc.stage5 is not None
    assert loc.stage5["accepted"] is True
    assert 0.0 <= loc.stage5["confidence_score"] <= 1.0

    # Roundtrip through LocalizationPayload JSON dict preserves all new fields.
    restored = LocalizationPayload.from_dict(loc.to_dict())
    assert restored.effective_search_radius_m == pytest.approx(230.0)
    assert restored.perturbation_strip is not None
    assert restored.perturbation_strip[0] == PerturbationStepPayload(
        label="Raw", image_data_url=loc.perturbation_strip[0].image_data_url
    )
    assert restored.packet_dropped is False


def test_localize_http_packet_loss_and_physical_motion_blur() -> None:
    engine = _make_stub_engine()
    dropped_body = json.dumps(
        {
            "map_col": 150,
            "map_row": 150,
            "search_radius_m": 60.0,
            "frames_since_fix": 2,
            "transmission_interval_s": 5.0,
            "max_speed_mps": 8.0,
            "packet_loss_prob": 1.0,
            "seed": 1,
        }
    ).encode("utf-8")
    status, _, raw_drop = dispatch_request(engine, "POST", "/api/localize", body=dropped_body)
    assert status == 200
    dropped = json.loads(raw_drop.decode("utf-8"))
    assert dropped["packet_dropped"] is True
    assert dropped["status"] == "no reliable position found"
    assert dropped["predicted_xy"] is None
    assert dropped["effective_search_radius_m"] == pytest.approx(60.0 + 8.0 * 10.0)

    # Physical speed_mps + exposure_s blur specification
    blur_body = json.dumps(
        {
            "map_col": 150,
            "map_row": 150,
            "speed_mps": 15.0,
            "exposure_s": 0.02,
            "stage3_matcher": "stub",
            "stage4_pose": "stub",
            "include_perturbation_strip": True,
            "seed": 2,
        }
    ).encode("utf-8")
    status, _, raw_blur = dispatch_request(engine, "POST", "/api/localize", body=blur_body)
    assert status == 200
    blurred = json.loads(raw_blur.decode("utf-8"))
    assert blurred["status"] == "ok"
    assert len(blurred["perturbation_strip"]) == 5

    # Reject ambiguous double-specification of motion blur
    bad_body = json.dumps({"motion_blur_px": 4.0, "speed_mps": 10.0, "exposure_s": 0.01}).encode(
        "utf-8"
    )
    status, _, raw_bad = dispatch_request(engine, "POST", "/api/localize", body=bad_body)
    assert status == 400
    assert "motion_blur_px" in json.loads(raw_bad.decode("utf-8"))["error"]


def test_remote_http_backend_proxy_auth_and_error_handling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_requests: list[tuple[str, str, str | None, dict[str, Any] | None]] = []

    def _fake_urlopen(req: Any, timeout: float = 0.0) -> _FakeHTTPResponse:
        assert timeout == 12.0
        # The remote server describes itself as local.
        own_view = {
            "mode": "local",
            "device": "cuda",
            "remote_url": None,
            "capabilities": {"faiss": True},
        }
        body = json.loads(req.data.decode("utf-8")) if req.data else None
        auth = req.get_header("Authorization")
        seen_requests.append((req.get_method(), req.full_url, auth, body))
        if req.full_url.endswith("/api/backend"):
            return _FakeHTTPResponse(own_view)
        if req.full_url.endswith("/api/sources"):
            return _FakeHTTPResponse({"sources": [{"id": "synthetic", "status": "ready"}]})
        if req.full_url.endswith("/api/scene/load"):
            return _FakeHTTPResponse(
                {"map": {"name": "remote"}, "source": {"id": "synthetic"}, "backend": own_view}
            )
        if req.full_url.endswith("/api/localize"):
            return _FakeHTTPResponse({"status": "ok", "predicted_xy": [10.0, 20.0]})
        if req.full_url.endswith("/api/state"):
            return _FakeHTTPResponse(
                {"map": {"name": "remote"}, "artifacts": [], "backend": own_view}
            )
        if req.full_url.endswith("/api/artifacts"):
            return _FakeHTTPResponse({"artifacts": []})
        raise urllib.error.HTTPError(
            req.full_url,
            404,
            "Not Found",
            hdrs=None,  # type: ignore[arg-type]
            fp=io.BytesIO(b'{"error":"missing"}'),
        )

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)

    remote = RemoteHTTPBackend(
        "https://colab-example.trycloudflare.com/",
        token="secret-token-123",
        timeout_s=12.0,
    )
    assert isinstance(remote, ExecutionBackend)
    assert remote.mode == "remote_colab"

    info = remote.backend_info()
    assert info["mode"] == "remote_colab"
    assert info["device"] == "cuda"
    assert info["remote_url"] == "https://colab-example.trycloudflare.com"
    assert "secret-token-123" not in json.dumps(info)

    assert remote.list_sources()[0]["id"] == "synthetic"
    assert remote.load_scene({"source": "synthetic"})["map"]["name"] == "remote"
    assert remote.localize({"map_col": 100})["status"] == "ok"
    assert remote.state()["map"]["name"] == "remote"
    assert remote.list_artifacts() == []

    # Regression: the page showed "Local CUDA" after a map was loaded on Colab.
    assert remote.load_scene({"source": "synthetic"})["backend"] == info
    assert remote.state()["backend"] == info
    assert remote.forward("GET", "/api/state", None)["backend"] == info

    # Verify Bearer auth header attached to every proxied call.
    assert len(seen_requests) == 9
    assert all(auth == "Bearer secret-token-123" for _, _, auth, _ in seen_requests)

    # Error handling: HTTP error -> BackendError with status code; timeout -> 504 status.
    def _fail_http(req: Any, timeout: float = 0.0) -> Any:
        del timeout
        raise urllib.error.HTTPError(
            req.full_url,
            500,
            "Internal Server Error",
            hdrs=None,  # type: ignore[arg-type]
            fp=io.BytesIO(b'{"error":"gpu oom"}'),
        )

    monkeypatch.setattr("urllib.request.urlopen", _fail_http)
    with pytest.raises(BackendError, match="gpu oom") as exc_info:
        remote.localize({})
    assert exc_info.value.status_code == 500
    assert "secret-token-123" not in str(exc_info.value)

    def _fail_timeout(req: Any, timeout: float = 0.0) -> Any:
        del req, timeout
        raise TimeoutError("timed out")

    monkeypatch.setattr("urllib.request.urlopen", _fail_timeout)
    status, _, raw_err = dispatch_request(None, "POST", "/api/localize", body=b"{}", backend=remote)
    assert status == 504
    assert "timed out" in json.loads(raw_err.decode("utf-8"))["error"].lower()


def test_remote_http_backend_validates_url_and_server_backcompat() -> None:
    with pytest.raises(ValueError, match="http"):
        RemoteHTTPBackend("ftp://invalid.example.com")

    engine = _make_stub_engine()
    server = create_gcs_server(engine, host="127.0.0.1", port=0)
    try:
        assert server.engine is engine
        assert isinstance(server.backend, LocalBackend)
    finally:
        server.server_close()

    with pytest.raises(ValueError, match="engine or backend"):
        create_gcs_server(None, host="127.0.0.1", port=0)
