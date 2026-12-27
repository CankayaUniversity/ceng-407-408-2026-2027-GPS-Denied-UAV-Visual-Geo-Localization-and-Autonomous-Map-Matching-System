"""Starting and stopping Colab from the GCS server, with a fake Colab CLI."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from uav_geoloc.gcs_ui import (
    BackendError,
    GCSHTTPServer,
    GCSSceneEngine,
    LocalBackend,
    colab_boot,
    colab_runtime,
    create_gcs_server,
    load_index_html,
    make_offline_stub_extractor,
)
from uav_geoloc.gcs_ui.colab_runtime import ColabRuntime, parse_folder_id
from uav_geoloc.gcs_ui.connection import BackendSwitch

TOKEN = "colab-token-0123456789"
APPROVAL = "https://accounts.google.com/o/oauth2/v2/auth?x=1"

# Keeps its state in a folder, and logs each command. "mode" files change what it does.
FAKE_CLI = """
import pathlib, sys, time
home, args = pathlib.Path(sys.argv[1]), sys.argv[2:]
mode = (home / "mode").read_text() if (home / "mode").exists() else ""
session = home / "session"
with (home / "log").open("a") as f:
    f.write(" ".join(args) + "\\n")
def say(text):
    print(text, flush=True)
if args[0] == "sessions":
    if mode == "signed_out":
        say("Enter the authorization code: ")
        sys.exit(1)
    say("[uav-gcs] gpu-t4 | Hardware: T4" if session.exists() else "No active sessions found")
elif args[0] == "status":
    sys.exit(0 if session.exists() else 1)
elif args[0] == "new":
    if mode == "no_gpu":
        say("[colab] Backend returned HTTP 503 while allocating T4")
        sys.exit(1)
    time.sleep(0.3 if mode == "slow_new" else 0)
    session.touch()
elif args[0] == "drivemount":
    say("Please visit:")
    say("APPROVAL")
    say("gio: APPROVAL: Operation not supported")  # it also tries to open a browser
    sys.stdin.readline()
    tries = (home / "log").read_text().count("drivemount")
    if mode == "no_access" or (mode == "early_click" and tries == 1):
        say("[colab] Drive credentials could not be propagated (HTTP 400).")
        say("\\x1b[0;31mValueError\\x1b[0m: mount failed")
        sys.exit(0)
    if mode == "mount_error":
        say("\\x1b[0;31mValueError\\x1b[0m: mount failed")
        sys.exit(0)
    say("Mounted at /content/drive")
elif args[0] == "exec":
    (home / "script").write_text(sys.stdin.read(), encoding="utf-8")
    say("@@step Installing")
    if mode == "crash":
        say("error: token TOKEN is bad")
        sys.exit(0)
    if mode == "died":
        say("Using cache found in /content/drive/.shortcut-targets-by-id/1AbC_dEf-GhIjK/x/cache")
        say("error: The server was killed, probably because the memory was full")
        session.unlink()
        sys.exit(0)
    say("UAV_GEOLOC_COLAB_BACKEND_URL=" + (home / "url").read_text())
    if mode == "idle":
        say("@@idle 60")
        sys.exit(0)
    while session.exists():
        time.sleep(0.02)
elif args[0] == "stop":
    if mode == "stop_fails" or not session.exists():
        sys.exit(1)
    session.unlink()
""".replace("APPROVAL", APPROVAL).replace("TOKEN", TOKEN)


def _server(seed: int, token: str | None = None) -> GCSHTTPServer:
    engine = GCSSceneEngine.from_synthetic(
        map_size=300,
        altitude_m=40.0,
        fov_deg=70.0,
        seed=seed,
        extractor=make_offline_stub_extractor(),
    )
    return create_gcs_server(engine, port=0, auth_token=token)


class Setup:
    """A local backend, a server standing in for Colab, and the fake CLI."""

    def __init__(self, home: Path, remote: GCSHTTPServer, switch: BackendSwitch) -> None:
        self.home = home
        self.switch = switch
        self.url = f"http://127.0.0.1:{remote.server_address[1]}"
        (home / "cli.py").write_text(FAKE_CLI, encoding="utf-8")
        (home / "url").write_text(self.url)
        self.colab = ColabRuntime(switch, [sys.executable, str(home / "cli.py"), str(home)])

    def mode(self, name: str) -> None:
        (self.home / "mode").write_text(name)

    def commands(self) -> list[str]:
        return [line.split()[0] for line in (self.home / "log").read_text().splitlines()]

    def config(self) -> dict[str, Any]:
        call = (self.home / "script").read_text(encoding="utf-8").strip().splitlines()[-1]
        found: list[dict[str, Any]] = []
        exec(call, {"json": json, "main": found.append})  # the line this module itself wrote
        return found[0]

    def wait(self, *states: str) -> dict[str, Any]:
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            info = self.colab.describe()
            if info["state"] in states:
                return info
            time.sleep(0.01)
        raise AssertionError(f"still {self.colab.describe()}")


@pytest.fixture
def setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Setup]:
    for name in ("UAV_GEOLOC_DRIVE_FOLDER_ID", "UAV_GEOLOC_COLAB_REF", "UAV_GEOLOC_ACTIVITY_FILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(colab_runtime.secrets, "token_urlsafe", lambda _: TOKEN)
    remote = _server(7, TOKEN)
    threading.Thread(target=remote.serve_forever, daemon=True).start()
    local = _server(1)
    result = Setup(tmp_path, remote, local.switch)
    yield result
    result.colab.close(20)
    local.server_close()
    remote.shutdown()
    remote.server_close()


def test_start_connects_and_stop_returns_to_the_local_scene(setup: Setup) -> None:
    assert setup.colab.update({"action": "start"})["state"] == "starting"
    info = setup.wait("running", "failed")
    assert info["error"] is None
    assert setup.switch.active.state()["map"]["name"] == "synthetic_300px_seed7"
    assert setup.commands() == ["sessions", "status", "new", "exec"]
    assert "--gpu T4" in (setup.home / "log").read_text()
    config = setup.config()
    assert (config["ref"], config["use_drive"], config["idle_minutes"]) == ("main", False, 60)
    with pytest.raises(BackendError, match="already"):
        setup.colab.update({"action": "start"})

    setup.colab.update({"action": "stop"})
    assert setup.wait("idle", "failed")["error"] is None
    assert isinstance(setup.switch.active, LocalBackend)
    assert setup.commands()[-1] == "stop"
    assert not (setup.home / "session").exists()


def test_drive_waits_for_the_approval(setup: Setup, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("UAV_GEOLOC_DRIVE_FOLDER_ID", "1AbC_dEf-GhIjK")
    setup.colab.update({"action": "start", "use_drive": True, "drive_folder": "other-folder-id"})
    info = setup.wait("approval", "failed")
    assert info["approval_url"] == APPROVAL
    assert "1AbC_dEf-GhIjK" not in json.dumps(info)
    assert "exec" not in setup.commands()

    setup.colab.update({"action": "confirm_drive"})
    info = setup.wait("running", "failed")
    assert (info["state"], info["approval_url"]) == ("running", None)
    assert setup.config()["drive_folder_id"] == "1AbC_dEf-GhIjK"
    assert TOKEN not in json.dumps(info)
    with pytest.raises(BackendError, match="not waiting"):
        setup.colab.update({"action": "confirm_drive"})


def test_start_time_counts_up_and_stays_after_connecting(
    setup: Setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = [100.0]
    monkeypatch.setattr(colab_runtime, "_clock", lambda: now[0])
    assert setup.colab.describe()["start_seconds"] is None
    setup.colab.update({"action": "start", "use_drive": True})
    setup.wait("approval", "failed")
    now[0] = 112.5
    assert setup.colab.describe()["start_seconds"] == 12.5
    setup.colab.update({"action": "confirm_drive"})
    assert setup.wait("running", "failed")["start_seconds"] == 12.5
    now[0] = 500.0
    assert setup.colab.describe()["start_seconds"] == 12.5
    setup.colab.update({"action": "stop"})
    assert setup.wait("idle", "failed")["start_seconds"] is None


def test_approval_can_be_repeated_without_a_new_runtime(setup: Setup) -> None:
    """Regression: pressing the button before access was given ended the whole runtime."""
    setup.mode("early_click")
    setup.colab.update({"action": "start", "use_drive": True})
    assert "did not give access" not in setup.wait("approval", "failed")["step"]
    setup.colab.update({"action": "confirm_drive"})
    info = setup.wait("approval", "failed")
    assert (info["state"], info["approval_url"]) == ("approval", APPROVAL)
    assert "did not give access" in info["step"]
    setup.colab.update({"action": "confirm_drive"})
    assert setup.wait("running", "failed")["state"] == "running"
    assert setup.commands() == ["sessions", "status", "new", "drivemount", "drivemount", "exec"]


@pytest.mark.parametrize(
    ("mode", "tries", "message"),
    [("no_access", 3, "did not give access"), ("mount_error", 1, "ValueError: mount failed")],
)
def test_failed_mount_is_explained(setup: Setup, mode: str, tries: int, message: str) -> None:
    setup.mode(mode)
    setup.colab.update({"action": "start", "use_drive": True})
    for _ in range(tries):
        assert setup.wait("approval", "failed")["state"] == "approval"
        setup.colab.update({"action": "confirm_drive"})
    info = setup.wait("failed")
    assert message in info["error"]
    assert "\x1b" not in info["error"]
    assert setup.commands().count("drivemount") == tries
    assert not (setup.home / "session").exists()


def test_left_over_runtime_is_used_again(setup: Setup) -> None:
    (setup.home / "session").touch()
    setup.colab.update({"action": "start"})
    assert setup.wait("running", "failed")["state"] == "running"
    assert setup.commands() == ["sessions", "status", "restart-kernel", "exec"]


@pytest.mark.parametrize(
    ("mode", "message", "stops"),
    [
        ("signed_out", "not signed in", False),
        ("no_gpu", "HTTP 503", True),
        ("crash", "token <token> is bad", True),
        ("idle", "60 minutes without use", True),
        ("stop_fails", "may still be running", True),
    ],
)
def test_failures_are_explained_and_the_runtime_is_ended(
    setup: Setup, mode: str, message: str, stops: bool
) -> None:
    setup.mode(mode)
    setup.colab.update({"action": "start"})
    if mode == "stop_fails":
        setup.wait("running")
        setup.colab.update({"action": "stop"})
    info = setup.wait("failed")
    assert message in info["error"]
    assert TOKEN not in info["error"]
    assert ("stop" in setup.commands()) is stops
    assert isinstance(setup.switch.active, LocalBackend)


def test_crash_on_colab_is_explained_without_private_paths(setup: Setup) -> None:
    """Regression: the message showed the Drive folder ID, and a runtime that was gone."""
    setup.mode("died")
    setup.colab.update({"action": "start"})
    error = setup.wait("failed")["error"]
    assert error == "Colab stopped: The server was killed, probably because the memory was full"


def test_drive_folder_ids_are_hidden() -> None:
    line = "in /content/drive/.shortcut-targets-by-id/1AbC_dEf-GhIjK/x/cache"
    assert colab_runtime._last_lines([line]) == "in /content/drive/<shared folder>/x/cache"


def test_stop_while_the_runtime_is_being_created_still_ends_it(setup: Setup) -> None:
    setup.mode("slow_new")
    setup.colab.update({"action": "start"})
    while "new" not in (setup.commands() if (setup.home / "log").exists() else []):
        time.sleep(0.01)
    setup.colab.update({"action": "stop"})
    assert setup.wait("idle", "failed")["error"] is None
    assert setup.commands()[-2:] == ["new", "stop"]
    assert not (setup.home / "session").exists()


def test_closing_the_server_ends_the_runtime(setup: Setup) -> None:
    server = _server(2)
    server.colab = ColabRuntime(server.switch, setup.colab._command)
    server.colab.update({"action": "start"})
    while server.colab.describe()["state"] == "starting":
        time.sleep(0.01)
    assert server.colab.describe()["state"] == "running"
    server.server_close()
    assert server.colab.describe()["state"] == "idle"
    assert not (setup.home / "session").exists()


def test_missing_cli_and_locked_server(setup: Setup) -> None:
    missing = ColabRuntime(setup.switch, [str(setup.home / "no-such-program")])
    missing.update({"action": "start"})
    missing._thread.join(10)  # type: ignore[union-attr]
    assert "setup-colab-cli" in missing.describe()["error"]

    locked = ColabRuntime(BackendSwitch(setup.switch.active, locked=True), ["unused"])
    assert locked.describe()["available"] is False
    with pytest.raises(BackendError) as refused:
        locked.update({"action": "start"})
    assert refused.value.status_code == 403


def test_bad_input_is_refused(setup: Setup) -> None:
    for params in ({"action": "start", "gpu": "T4; rm"}, {"action": "other"}):
        with pytest.raises(ValueError, match="must be"):
            setup.colab.update(params)
    assert parse_folder_id(" 1AbC_dEf-GhIjK ") == "1AbC_dEf-GhIjK"
    assert parse_folder_id("") == ""
    link = "https://drive.google.com/drive/u/2/folders/1AbC_dEf-GhIjK?usp=sharing"
    assert parse_folder_id(link) == "1AbC_dEf-GhIjK"
    for value in ("../../x", "https://example.com/abc", "$(id)aaaaaaaaaa"):
        with pytest.raises(ValueError, match="FOLDER_ID"):
            parse_folder_id(value)


def test_cli_runs_in_wsl_on_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("UAV_GEOLOC_WSL_DISTRO", "Debian")
    assert colab_runtime.cli_command()[:4] == ["wsl.exe", "-d", "Debian", "--exec"]
    monkeypatch.setattr(sys, "platform", "linux")
    assert Path(colab_runtime.cli_command()[0]).stem == "colab"


def test_requests_are_recorded_for_the_idle_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import urllib.error
    import urllib.request

    activity = tmp_path / "activity"
    monkeypatch.setenv("UAV_GEOLOC_ACTIVITY_FILE", str(activity))
    server = _server(1, TOKEN)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}/api/backend"
    try:
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(url, timeout=10)
        assert not activity.exists()  # strangers do not keep the runtime alive
        request = urllib.request.Request(url, headers={"Authorization": f"Bearer {TOKEN}"})
        urllib.request.urlopen(request, timeout=10).close()
        assert activity.exists()
    finally:
        server.shutdown()
        server.server_close()
    assert not colab_boot.is_idle(1000.0, 1000.0 + 3599.0, 60)
    assert colab_boot.is_idle(1000.0, 1000.0 + 3600.0, 60)


def test_checkout_updates_an_older_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "source"
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull}

    def git(*args: str) -> None:
        identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
        subprocess.run(["git", "-C", str(source), *identity, *args], check=True, env=env)

    def commit(text: str) -> None:
        (source / "file.txt").write_text(text)
        git("add", ".")
        git("commit", "-q", "-m", text)

    source.mkdir()
    git("init", "-q", "-b", "main")
    commit("first")
    monkeypatch.setattr(colab_boot, "REPO_DIR", tmp_path / "copy")
    for text in ("first", "second"):
        commit(text) if text == "second" else None
        colab_boot.checkout(str(source), "main")
        assert (tmp_path / "copy" / "file.txt").read_text() == text


def test_page_has_the_colab_controls() -> None:
    html = load_index_html().decode("utf-8")
    ids = ("btn-colab-start", "btn-colab-stop", "btn-colab-approved", "colab-drive", "colab-gpu")
    assert 'id="colab-clock"' in html
    for element in ids:
        assert f'id="{element}"' in html
    for gpu in colab_runtime.GPUS:
        assert f'<option value="{gpu}">' in html


def test_timer_text(tmp_path: Path) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is not installed")
    html = load_index_html().decode("utf-8")
    found = re.search(r"^    function colabClockText\(.*?^    }$", html, re.DOTALL | re.MULTILINE)
    assert found is not None
    cases = "[['starting', 0], ['approval', 9.876], ['running', 83.4], ['idle', null]]"
    script = tmp_path / "clock.js"
    script.write_text(
        f"{found.group(0)}\nconsole.log(JSON.stringify({cases}.map((c) => colabClockText(...c))));",
        encoding="utf-8",
    )
    result = subprocess.run([node, str(script)], capture_output=True, text=True, check=True)
    assert json.loads(result.stdout) == ["(0.00s)", "(9.88s)", "Done (in 83.40 seconds)", ""]


def test_a_kernel_restart_is_explained() -> None:
    """Regression: the page showed the border of a log box."""
    lines = [
        "\u2502 327 \u2502",
        "\u2570\u2500\u256f",
        "RuntimeError: Kernel restarting before the code finished.",
    ]
    message = colab_runtime._last_lines(lines)
    assert "memory" in message
    assert "search radius" in message
    assert "\u2502" not in message
