"""Connecting a running GCS server to a remote backend, over real loopback servers."""

from __future__ import annotations

import json
import socket
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from uav_geoloc.gcs_ui import (
    DataSourceRegistry,
    GCSHTTPServer,
    GCSSceneEngine,
    LocalBackend,
    RemoteHTTPBackend,
    create_gcs_server,
    load_index_html,
    make_offline_stub_extractor,
)
from uav_geoloc.gcs_ui.connection import BackendSwitch

TOKEN = "colab-token-0123456789"
Serve = Callable[..., tuple[str, GCSHTTPServer]]


def _backend(tmp_path: Path, seed: int) -> LocalBackend:
    engine = GCSSceneEngine.from_synthetic(
        map_size=300,
        altitude_m=40.0,
        fov_deg=70.0,
        seed=seed,
        extractor=make_offline_stub_extractor(),
    )
    return LocalBackend(engine, registry=DataSourceRegistry(data_dir=tmp_path), device="cpu")


@pytest.fixture
def serve() -> Iterator[Serve]:
    servers: list[GCSHTTPServer] = []

    def start(backend: Any, token: str | None = None) -> tuple[str, GCSHTTPServer]:
        server = create_gcs_server(None, port=0, backend=backend, auth_token=token)
        servers.append(server)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{server.server_address[1]}", server

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def _call(
    base: str,
    path: str,
    payload: dict[str, Any] | None = None,
    *,
    token: str | None = None,
    content_type: str = "application/json",
) -> tuple[int, dict[str, Any]]:
    headers = {"Content-Type": content_type}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    data = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(base + path, data=data, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as exc:
        return exc.code, json.load(exc)


def _finished_job(base: str, job_id: str) -> dict[str, Any]:
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        _, job = _call(base, f"/api/jobs/{job_id}")
        if job["status"] in ("completed", "failed"):
            return job
        time.sleep(0.02)
    raise AssertionError("job did not finish")


def _map_name(base: str) -> str:
    return str(_call(base, "/api/state")[1]["map"]["name"])


def test_connect_runs_on_the_remote_backend_and_disconnect_returns(
    tmp_path: Path, serve: Serve
) -> None:
    remote, _ = serve(_backend(tmp_path, seed=7), TOKEN)
    local, _ = serve(_backend(tmp_path, seed=1))
    assert _call(local, "/api/connection")[1] == {
        "connected": False,
        "url": None,
        "switchable": True,
        "can_disconnect": False,
    }

    status, info = _call(local, "/api/connection", {"url": remote + "/", "token": TOKEN})
    assert status == 200
    assert info == {"connected": True, "url": remote, "switchable": True, "can_disconnect": True}
    assert _call(local, "/api/connection")[1] == info
    assert _call(local, "/api/backend")[1]["mode"] == "remote_colab"
    assert _map_name(local) == "synthetic_300px_seed7"
    assert _call(local, "/api/localize", {"map_col": 150, "map_row": 150})[0] == 200

    status, info = _call(local, "/api/connection", {"url": ""})
    assert (status, info["connected"]) == (200, False)
    assert _map_name(local) == "synthetic_300px_seed1"


def test_token_is_never_returned(tmp_path: Path, serve: Serve) -> None:
    remote, _ = serve(_backend(tmp_path, seed=7), TOKEN)
    local, _ = serve(_backend(tmp_path, seed=1))
    answers = [_call(local, "/api/connection", {"url": remote, "token": TOKEN})]
    answers += [_call(local, f"/api/{p}") for p in ("connection", "backend", "state", "sources")]
    assert all(status == 200 for status, _ in answers)
    assert TOKEN not in json.dumps(answers)


def test_failed_connection_keeps_the_active_backend(tmp_path: Path, serve: Serve) -> None:
    remote, _ = serve(_backend(tmp_path, seed=7), TOKEN)
    local, _ = serve(_backend(tmp_path, seed=1))
    wrong = {"url": remote, "token": "wrong-token-0123456789"}
    assert _call(local, "/api/connection", wrong)[0] == 401
    assert _call(local, "/api/connection", {"url": "http://127.0.0.1:1", "token": TOKEN})[0] == 502
    assert _call(local, "/api/connection")[1]["connected"] is False
    assert _map_name(local) == "synthetic_300px_seed1"

    # The same holds while another remote backend is active.
    assert _call(local, "/api/connection", {"url": remote, "token": TOKEN})[0] == 200
    assert _call(local, "/api/connection", wrong)[0] == 401
    assert _map_name(local) == "synthetic_300px_seed7"


def test_unsafe_requests_are_refused(
    tmp_path: Path, serve: Serve, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A configured token must not be sent to an address that was entered without one.
    monkeypatch.setenv("UAV_GEOLOC_COLAB_TOKEN", TOKEN)
    remote, _ = serve(_backend(tmp_path, seed=7), TOKEN)
    local, _ = serve(_backend(tmp_path, seed=1))
    status, answer = _call(local, "/api/connection", {"url": remote})
    assert status == 400
    assert "token" in answer["error"]

    status, answer = _call(local, "/api/connection", {"url": "http://example.com", "token": TOKEN})
    assert status == 400
    assert "https" in answer["error"]

    status, answer = _call(local, "/api/connection", {"url": local, "token": TOKEN})
    assert status == 400
    assert "itself" in answer["error"]

    # Another website could send this content type without a CORS check.
    good = {"url": remote, "token": TOKEN}
    assert _call(local, "/api/connection", good, content_type="text/plain")[0] == 415
    assert _call(local, "/api/connection")[1]["connected"] is False


@pytest.mark.parametrize(("token", "status"), [("", b"401"), (TOKEN, b"415")])
def test_refused_requests_are_read_before_the_answer(
    tmp_path: Path, serve: Serve, token: str, status: bytes
) -> None:
    """Regression: closing the connection with an unread body could drop the answer."""
    url, _ = serve(_backend(tmp_path, seed=1), TOKEN)
    body = b"x" * 5000
    head = (
        "POST /api/connection HTTP/1.1\r\nHost: localhost\r\nContent-Type: text/plain\r\n"
        f"Authorization: Bearer {token}\r\nContent-Length: {len(body)}\r\n\r\n"
    )
    with socket.create_connection(("127.0.0.1", int(url.rsplit(":", 1)[1])), timeout=0.5) as conn:
        conn.sendall(head.encode())
        with pytest.raises(TimeoutError):
            conn.recv(1)
        conn.sendall(body)
        conn.settimeout(10)
        assert conn.recv(4096).split()[1] == status


def test_server_with_a_token_refuses_to_be_switched(tmp_path: Path, serve: Serve) -> None:
    other, _ = serve(_backend(tmp_path, seed=7), TOKEN)
    colab, server = serve(_backend(tmp_path, seed=1), TOKEN)
    body = {"url": other, "token": TOKEN}
    assert _call(colab, "/api/connection", body)[0] == 401
    assert _call(colab, "/api/connection", body, token=TOKEN)[0] == 403
    assert _call(colab, "/api/connection", token=TOKEN)[1]["switchable"] is False
    assert isinstance(server.backend, LocalBackend)


def test_lost_session_can_be_left(tmp_path: Path, serve: Serve) -> None:
    remote, remote_server = serve(_backend(tmp_path, seed=7), TOKEN)
    local, _ = serve(_backend(tmp_path, seed=1))
    assert _call(local, "/api/connection", {"url": remote, "token": TOKEN})[0] == 200
    remote_server.shutdown()
    remote_server.server_close()

    assert _call(local, "/api/state")[0] == 502
    status, info = _call(local, "/api/connection")
    assert (status, info["connected"], info["can_disconnect"]) == (200, True, True)
    assert _call(local, "/api/connection", {"url": ""})[0] == 200
    assert _map_name(local) == "synthetic_300px_seed1"


def test_started_remote_has_no_local_scene_to_return_to() -> None:
    switch = BackendSwitch(RemoteHTTPBackend("https://colab.example", token=TOKEN))
    assert switch.describe()["can_disconnect"] is False
    with pytest.raises(RuntimeError, match="UAV_GEOLOC_COLAB_BACKEND_URL"):
        switch.update({"url": ""})


@pytest.mark.parametrize("through_remote", [False, True])
def test_scene_loads_in_the_background(tmp_path: Path, serve: Serve, through_remote: bool) -> None:
    base, _ = serve(_backend(tmp_path, seed=1))
    if through_remote:
        remote, _ = serve(_backend(tmp_path, seed=7), TOKEN)
        assert _call(base, "/api/connection", {"url": remote, "token": TOKEN})[0] == 200

    request = {
        "source": "synthetic",
        "params": {"map_size": 320, "altitude_m": 40.0, "seed": 3},
        "use_stub": True,
        "async": True,
    }
    status, queued = _call(base, "/api/scene/load", request)
    assert status == 202
    job = _finished_job(base, queued["job_id"])
    assert job["status"] == "completed", job["error"]
    assert "image_data_url" not in json.dumps(job)
    assert _map_name(base) == "synthetic_320px_seed3"

    # The test split stays locked, and a failed load keeps the scene.
    request["params"] = {"split": "test", "map_size": 300}
    job = _finished_job(base, _call(base, "/api/scene/load", request)[1]["job_id"])
    assert job["status"] == "failed"
    assert "test" in job["error"].lower()
    assert _map_name(base) == "synthetic_320px_seed3"

    if through_remote:
        assert _call(base, "/api/connection", {"url": ""})[0] == 200
        assert _map_name(base) == "synthetic_300px_seed1"


def test_page_has_the_connection_panel_and_stores_no_token() -> None:
    html = load_index_html().decode("utf-8")
    for element in ("conn-url", "conn-token", "btn-conn-connect", "btn-conn-disconnect"):
        assert f'id="{element}"' in html
    assert '<button class="badge" id="badge-backend"' in html
    assert 'id="conn-token" type="password"' in html
    assert "localStorage" not in html
    assert "sessionStorage" not in html
