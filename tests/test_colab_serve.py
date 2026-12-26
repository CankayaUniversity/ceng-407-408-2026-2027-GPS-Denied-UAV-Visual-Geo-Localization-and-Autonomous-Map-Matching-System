"""Offline tests for the Colab live server launcher and the token check of the GCS server."""

import hashlib
import importlib.util
import io
import json
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from uav_geoloc.gcs_ui import (
    GCSSceneEngine,
    RemoteHTTPBackend,
    create_gcs_server,
    dispatch_request,
    make_offline_stub_extractor,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
TOKEN = "test-token-0123456789"


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look their module up
    spec.loader.exec_module(module)
    return module


serve = _load("colab_serve")


@pytest.fixture
def drive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A mounted Drive with the default project folder; returns the mount point."""
    for name in ("UAV_GEOLOC_COLAB_TOKEN", "UAV_GEOLOC_DRIVE_FOLDER_ID", "TORCH_HOME"):
        monkeypatch.delenv(name, raising=False)
    mount = tmp_path / "drive"
    (mount / "MyDrive" / "uav-geoloc").mkdir(parents=True)
    return mount


# ---------- Drive ----------


def test_drive_root_precedence(drive: Path, tmp_path: Path) -> None:
    default = drive / "MyDrive" / "uav-geoloc"
    assert serve.resolve_drive_root(None, None, drive) == default
    with pytest.raises(FileNotFoundError, match="shortcut"):
        serve.resolve_drive_root(None, "abc_-1", drive)  # never uses another folder instead
    shared = drive / ".shortcut-targets-by-id" / "abc_-1" / "Team folder"
    shared.mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="folder 'data'"):
        serve.resolve_drive_root(None, "abc_-1", drive)  # never write into any other folder
    (shared / "Notes").mkdir()
    (shared / "colab" / "data").mkdir(parents=True)
    assert serve.resolve_drive_root(None, "abc_-1", drive) == shared / "colab"
    (shared / "colab 2" / "data").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="exactly one"):
        serve.resolve_drive_root(None, "abc_-1", drive)
    (shared / "data").mkdir()
    assert serve.resolve_drive_root(None, "abc_-1", drive) == shared
    assert serve.resolve_drive_root(tmp_path, "abc_-1", drive) == tmp_path
    with pytest.raises(FileNotFoundError):
        serve.resolve_drive_root(tmp_path / "missing", None, drive)
    for link in ("https://drive.google.com/drive/folders/abc", "../../x"):
        with pytest.raises(ValueError, match="plain folder ID"):
            serve.resolve_drive_root(None, link, drive)
    with pytest.raises(FileNotFoundError, match="--drive-root"):
        serve.resolve_drive_root(None, None, tmp_path)


def test_unmounted_drive_is_explained(tmp_path: Path, drive: Path) -> None:
    serve.ensure_drive_mounted(drive)
    with pytest.raises(RuntimeError, match=r"drive\.mount"):
        serve.ensure_drive_mounted(tmp_path / "nothing")


@pytest.mark.parametrize("has_data_folder", [True, False])
def test_swissimage_is_kept_on_drive(tmp_path: Path, has_data_folder: bool) -> None:
    root, workspace = tmp_path / "root", tmp_path / "ws"
    base = root / "data" if has_data_folder else root
    base.mkdir(parents=True)
    try:
        serve.link_swissimage(root, workspace)
    except OSError:
        pytest.skip("creating symlinks needs extra rights on this Windows machine")
    serve.link_swissimage(root, workspace)  # repeat runs are fine
    (workspace / "data" / "swissimage" / "dev" / "area.tif").write_text("x")
    assert (base / "swissimage" / "dev" / "area.tif").is_file()
    assert not (workspace / "data" / "swissimage" / "test").exists()
    assert (root / "data").exists() == has_data_folder


def test_other_files_are_never_replaced(tmp_path: Path) -> None:
    existing = tmp_path / "ws" / "data" / "swissimage" / "dev"
    existing.mkdir(parents=True)
    with pytest.raises(FileExistsError):
        serve.link_swissimage(tmp_path / "root", tmp_path / "ws")


# ---------- plan ----------


def _plan(**changes: Any) -> Any:
    values: dict[str, Any] = {"serve": "backend", "port": 8000, "token": TOKEN, "base_env": {}}
    return serve.build_plan(REPO_ROOT, Path("root"), Path("ws"), **{**values, **changes})


def test_plan_binds_drive_and_hides_the_token() -> None:
    base_env = {
        "UAV_GEOLOC_COLAB_BACKEND_URL": "https://old.trycloudflare.com",
        "UAV_GEOLOC_DATA_DIR": "elsewhere",
        "UAV_GEOLOC_SUPERGLUE_DIR": "superglue",
    }
    plan = _plan(base_env=base_env, extras=("roma",))
    assert plan.env["UAV_GEOLOC_DATA_DIR"] == str(Path("ws/data"))
    assert plan.env["UAV_GEOLOC_CACHE_DIR"] == str(Path("root/cache/features"))
    assert plan.env["UAV_GEOLOC_ARTIFACTS_DIR"] == str(Path("root/artifacts"))
    assert plan.env["TORCH_HOME"] == str(Path("root/cache/torch"))
    assert plan.env["UAV_GEOLOC_MAP_CACHE_DIR"] == str(Path("ws/map-copies"))
    assert plan.env["UAV_GEOLOC_SUPERGLUE_DIR"] == "superglue"
    assert plan.env["UAV_GEOLOC_COLAB_BACKEND_URL"] == ""  # never forwards to itself
    assert plan.env["UAV_GEOLOC_COLAB_TOKEN"] == TOKEN
    assert _plan(base_env={"TORCH_HOME": "mine"}).env["TORCH_HOME"] == "mine"

    commands = [*plan.install, plan.link_data, plan.server]
    assert not any(TOKEN in part for command in commands for part in command)
    assert any("romatch" in part for part in plan.install[-1])
    assert "--require-token" in plan.server
    assert "--allow-test" not in plan.server
    assert plan.server[plan.server.index("--host") + 1] == "127.0.0.1"
    assert plan.health_url == "http://127.0.0.1:8000/api/backend"


def test_worker_plan() -> None:
    plan = _plan(serve="worker", port=8100, skip_install=True)
    assert plan.install == []
    assert plan.server[1].endswith("colab_baseline_server.py")
    assert plan.health_url == "http://127.0.0.1:8100/worker/health"


def test_token_choice() -> None:
    assert serve.choose_token({"UAV_GEOLOC_COLAB_TOKEN": TOKEN}) == (TOKEN, False)
    first, is_new = serve.choose_token({})
    assert is_new
    assert len(first) >= 40
    assert first != serve.choose_token({})[0]
    for bad in ("short", "a token with spaces in it"):
        with pytest.raises(ValueError, match="UAV_GEOLOC_COLAB_TOKEN"):
            serve.choose_token({"UAV_GEOLOC_COLAB_TOKEN": bad})


def test_dry_run_changes_nothing_and_shows_no_secrets(
    drive: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(f"UAV_GEOLOC_COLAB_TOKEN={TOKEN}\n", encoding="utf-8")
    monkeypatch.setattr(serve.subprocess, "run", lambda *a, **k: pytest.fail("ran a command"))
    monkeypatch.setattr(serve.subprocess, "Popen", lambda *a, **k: pytest.fail("ran a command"))
    before = sorted(tmp_path.rglob("*"))
    args = ["--dry-run", "--mount-point", str(drive), "--workspace", str(tmp_path / "ws")]
    assert serve.main([*args, "--env-file", str(env_file), "--with-lightglue"]) == 0
    out = capsys.readouterr().out
    for expected in ("launch_gcs_ui.py", "sync_drive_data.py", "lightglue", "tunnel", "from UAV"):
        assert expected in out
    assert TOKEN not in out
    assert sorted(tmp_path.rglob("*")) == before

    env_file.write_text("UAV_GEOLOC_COLAB_TOKEN=short\n", encoding="utf-8")
    assert serve.main([*args, "--env-file", str(env_file)]) == 1
    assert "at least 16" in capsys.readouterr().err


def test_connection_lines_are_ready_to_paste() -> None:
    text = serve.connection_lines("https://a-b.trycloudflare.com", TOKEN, "backend")
    assert "\nUAV_GEOLOC_COLAB_BACKEND_URL=https://a-b.trycloudflare.com\n" in text
    assert text.endswith(f"\nUAV_GEOLOC_COLAB_TOKEN={TOKEN}")
    assert "comparison tab" in serve.connection_lines("https://a", TOKEN, "worker")


# ---------- tunnel and processes ----------


def test_tunnel_program_is_verified(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    content = b"program"
    digest = hashlib.sha256(content).hexdigest()
    monkeypatch.setattr(serve.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(content))
    target = tmp_path / "bin" / "cloudflared"
    with pytest.raises(RuntimeError, match="wrong checksum"):
        serve.download_cloudflared(target, sha256="0" * 64)
    assert not target.exists()
    assert serve.download_cloudflared(target, sha256=digest).read_bytes() == content
    monkeypatch.setattr(serve.urllib.request, "urlopen", lambda *a, **k: pytest.fail("again"))
    serve.download_cloudflared(target, sha256=digest)


def test_tunnel_does_not_use_quic() -> None:
    """Regression: from Colab, QUIC, the default, was about 40 times slower than HTTP/2."""
    command = serve.tunnel_command(Path("cloudflared"), 8000)
    assert command[command.index("--protocol") + 1] == "http2"


def test_tunnel_address_is_found_in_the_log() -> None:
    log = (
        "INF Requesting new quick Tunnel on trycloudflare.com...\n"
        "ERR https://api.trycloudflare.com/tunnel\n"
        "INF |  https://big-red-fox-42.trycloudflare.com  |\n"
    )
    assert serve.read_tunnel_url(io.StringIO(log)) == "https://big-red-fox-42.trycloudflare.com"
    with pytest.raises(RuntimeError, match="no tunnel address"):
        serve.read_tunnel_url(io.StringIO("ERR failed\n"))


_FAKE_SERVER = """
import os, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
class H(BaseHTTPRequestHandler):
    def do_GET(self):
        ok = self.headers["Authorization"] == "Bearer " + os.environ["UAV_GEOLOC_COLAB_TOKEN"]
        self.send_response(200 if ok else 401); self.end_headers()
    def log_message(self, *a): pass
HTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
"""
_FAKE_TUNNEL = """
import os, time
assert not any(k.startswith("UAV_GEOLOC_") for k in os.environ)
print("https://fake-name.trycloudflare.com", flush=True)
time.sleep({seconds})
"""


def _free_port() -> int:
    import socket

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_server_and_tunnel_are_stopped_together(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import os

    started: list[Any] = []
    real_popen = subprocess.Popen

    def popen(*args: Any, **kwargs: Any) -> Any:
        started.append(real_popen(*args, **kwargs))
        return started[-1]

    port = _free_port()
    tunnel = [sys.executable, "-c", _FAKE_TUNNEL.format(seconds=0.5)]
    monkeypatch.setattr(serve.subprocess, "Popen", popen)
    monkeypatch.setattr(serve, "download_cloudflared", lambda target: target)
    monkeypatch.setattr(serve, "tunnel_command", lambda program, port: tunnel)
    plan = serve.ServePlan(
        install=[],
        link_data=[],
        server=[sys.executable, "-c", _FAKE_SERVER, str(port)],
        health_url=f"http://127.0.0.1:{port}/",
        env={**os.environ, "UAV_GEOLOC_COLAB_TOKEN": TOKEN},
    )
    with pytest.raises(RuntimeError, match="The tunnel stopped"):
        serve.serve_plan(plan, tmp_path, serve="backend", port=port, workspace=tmp_path)
    assert len(started) == 2
    assert all(p.poll() is not None for p in started)
    assert "UAV_GEOLOC_COLAB_BACKEND_URL=https://fake-name" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("code", "message"), [(None, "tunnel"), (-9, "memory was full"), (1, "exit code 1")]
)
def test_the_end_of_a_program_is_explained(code: int | None, message: str) -> None:
    assert message in serve.describe_end(code)


def test_failed_server_start_is_reported(tmp_path: Path) -> None:
    process = subprocess.Popen([sys.executable, "-c", "raise SystemExit(3)"], text=True)
    url = f"http://127.0.0.1:{_free_port()}/"
    with pytest.raises(RuntimeError, match="exit code 3"):
        serve.wait_until_ready(process, url, TOKEN, timeout_s=30, interval_s=0.05)


# ---------- token check of the GCS server ----------


@pytest.fixture(scope="module")
def engine() -> GCSSceneEngine:
    return GCSSceneEngine.from_synthetic(map_size=600, extractor=make_offline_stub_extractor())


@pytest.fixture
def protected(engine: GCSSceneEngine) -> Iterator[str]:
    server = create_gcs_server(engine, port=0, auth_token=TOKEN)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def test_protected_server_refuses_everything_without_the_token(protected: str) -> None:
    requests = [("/", None), ("/api/state", None), ("/api/localize", b"{}"), ("/nothing", None)]
    for path, body in requests:
        for headers in ({}, {"Authorization": "Bearer wrong"}):
            request = urllib.request.Request(protected + path, data=body, headers=headers)
            with pytest.raises(urllib.error.HTTPError) as error:
                urllib.request.urlopen(request, timeout=10)
            assert error.value.code == 401


def test_local_gui_works_through_a_protected_server(protected: str) -> None:
    backend = RemoteHTTPBackend(protected, token=TOKEN)
    assert backend.localize({"seed": 1})["status"] == "ok"

    def call(method: str, path: str, payload: Any = None) -> tuple[int, Any]:
        body = json.dumps(payload).encode() if payload is not None else b""
        status, _, raw = dispatch_request(None, method, path, body, backend=backend)
        return status, json.loads(raw)

    status, catalog = call("GET", "/api/tab3/baselines")
    assert status == 200
    assert catalog["families"]
    # Batch sweeps used to need a local scene.
    status, job = call("POST", "/api/sweep", {"num_frames": 2, "conditions": ["ideal"]})
    assert status == 202, job
    for _ in range(200):
        status, job = call("GET", f"/api/jobs/{job['job_id']}")
        if job["status"] in ("completed", "failed"):
            break
        threading.Event().wait(0.05)
    assert job["status"] == "completed", job
    comparison = {"success_a": [1, 1, 0], "success_b": [1, 0, 0]}
    assert call("POST", "/api/compare", comparison)[0] == 200
    assert call("GET", "/api/jobs/unknown")[0] == 404


def test_weak_tokens_are_refused(engine: GCSSceneEngine) -> None:
    for token in ("", "short"):
        with pytest.raises(ValueError, match="UAV_GEOLOC_COLAB_TOKEN"):
            create_gcs_server(engine, port=0, auth_token=token)


# ---------- notebook ----------


def test_notebooks_have_no_outputs() -> None:
    notebooks = sorted((REPO_ROOT / "notebooks").glob("*.ipynb"))
    assert REPO_ROOT / "notebooks" / "colab_runtime.ipynb" in notebooks
    for path in notebooks:
        text = path.read_text(encoding="utf-8")
        cells = [c for c in json.loads(text)["cells"] if c["cell_type"] == "code"]
        assert cells
        assert all(c["outputs"] == [] and c["execution_count"] is None for c in cells), path
        assert "trycloudflare.com" not in text
        assert "drive.google.com" not in text
