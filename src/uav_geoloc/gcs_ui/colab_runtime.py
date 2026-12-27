"""Starts and stops a Colab runtime with the Colab CLI, for the button in the GCS UI.

Setup of the CLI: ``.claude/skills/setup-colab-cli/SKILL.md``. On Windows it runs in WSL 2.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from uav_geoloc.gcs_ui.backends import BackendError, RemoteHTTPBackend
from uav_geoloc.gcs_ui.connection import BackendSwitch

SESSION = "uav-gcs"
GPUS = ("T4", "L4", "A100")
APPROVAL_TRIES = 3
NO_ACCESS = (
    "Google did not give access to Drive. Finish every step in the browser, with the same account "
    "as the Colab CLI, before you press the button."
)
IDLE_MINUTES = 60
CONNECT_TIMEOUT_S = 90.0  # a new tunnel address takes a moment until it can be reached
REPO_URL = (
    "https://github.com/CankayaUniversity/ceng-407-408-2026-2027-GPS-Denied-UAV-Visual-Geo-"
    "Localization-and-Autonomous-Map-Matching-System.git"
)
SERVE_ARGS = ("--with-lightglue", "--with-roma", "--with-baselines")
SETUP_HINT = "See .claude/skills/setup-colab-cli/SKILL.md."

_BACKEND_URL = re.compile(r"^UAV_GEOLOC_COLAB_BACKEND_URL=(\S+)")
_clock = time.monotonic
_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_APPROVAL_URL = re.compile(r"https://accounts\.google\.com/\S+")
_DRIVE_ID = re.compile(r"\.shortcut-targets-by-id/[\w-]+")
_FOLDER_ID = re.compile(r"[\w-]{10,}")
_ACTIVE = ("starting", "approval", "running", "stopping")


class ColabError(RuntimeError):
    """Something the user has to know about."""


class _Cancelled(Exception):
    pass


def cli_command() -> list[str]:
    """Return the start of every Colab CLI command on this operating system."""
    if sys.platform == "win32":
        # Without a terminal (setsid), the CLI reads its prompts from standard input.
        script = (
            'PATH="$HOME/.local/bin:$PATH"; export PATH; '
            'command -v colab >/dev/null || exit 127; exec setsid -w colab "$@"'
        )
        distro = os.environ.get("UAV_GEOLOC_WSL_DISTRO") or "Ubuntu"
        return ["wsl.exe", "-d", distro, "--exec", "sh", "-c", script, "colab"]
    path = os.pathsep.join([os.environ.get("PATH", ""), str(Path.home() / ".local" / "bin")])
    return [shutil.which("colab", path=path) or "colab"]


def parse_folder_id(value: str) -> str:
    """Return the ID of a Drive folder, given as a link or as the ID itself."""
    text = value.strip()
    link = re.search(r"/folders/([\w-]+)", text)
    folder_id = link.group(1) if link else text
    if folder_id and not _FOLDER_ID.fullmatch(folder_id):
        raise ValueError("UAV_GEOLOC_DRIVE_FOLDER_ID must be a Drive folder ID")
    return folder_id


class ColabRuntime:
    """One Colab runtime. A background thread starts it, watches it and always ends it."""

    def __init__(self, switch: BackendSwitch, command: Sequence[str] | None = None) -> None:
        self._switch = switch
        self._command = list(command) if command is not None else cli_command()
        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self._thread: threading.Thread | None = None
        self._process: subprocess.Popen[bytes] | None = None
        self._state = "idle"
        self._step = ""
        self._error = ""
        self._approval_url = ""
        self._backend_url = ""
        self._started_at = 0.0
        self._start_seconds = 0.0

    # ---------- called by the API ----------

    def describe(self) -> dict[str, Any]:
        """Describe the state, without the token and the Drive folder."""
        with self._lock:
            seconds: float | None = None
            if self._state in ("starting", "approval"):
                seconds = _clock() - self._started_at
            elif self._state == "running":
                seconds = self._start_seconds
            return {
                "available": not self._switch.locked,
                "state": self._state,
                "step": self._step,
                "error": self._error or None,
                "approval_url": self._approval_url or None,
                "start_seconds": seconds,
                "gpus": list(GPUS),
                "idle_minutes": IDLE_MINUTES,
                "drive_folder_configured": bool(os.environ.get("UAV_GEOLOC_DRIVE_FOLDER_ID")),
            }

    def update(self, params: Mapping[str, Any]) -> dict[str, Any]:
        """Run the action ``start``, ``confirm_drive`` or ``stop``."""
        if self._switch.locked:
            raise BackendError("This server cannot start a Colab runtime", status_code=403)
        action = params.get("action")
        if action == "start":
            self._start(params)
        elif action == "confirm_drive":
            self._confirm_drive()
        elif action == "stop":
            self.stop()
        else:
            raise ValueError("action must be 'start', 'confirm_drive' or 'stop'")
        return self.describe()

    def stop(self) -> None:
        """Ask the background thread to end the runtime."""
        with self._lock:
            if self._state not in _ACTIVE:
                return
            self._state, self._step, self._approval_url = "stopping", "Stopping Colab", ""
            self._cancel.set()
            process = self._process
        if process is not None:
            process.kill()

    def close(self, timeout_s: float = 60.0) -> None:
        """End the runtime and wait for it, before the server exits."""
        self.stop()
        if self._thread is not None:
            self._thread.join(timeout_s)

    def _start(self, params: Mapping[str, Any]) -> None:
        gpu = str(params.get("gpu") or GPUS[0])
        if gpu not in GPUS:
            raise ValueError(f"gpu must be one of {', '.join(GPUS)}")
        use_drive = params.get("use_drive") is True
        # Only from the untracked .env file, so the page and the API never handle this private link.
        folder_id = parse_folder_id(os.environ.get("UAV_GEOLOC_DRIVE_FOLDER_ID", ""))
        with self._lock:
            if self._state in _ACTIVE:
                raise BackendError("Colab is already running or starting", status_code=409)
            self._state, self._step = "starting", "Checking the Colab CLI"
            self._started_at = _clock()
            self._error = self._approval_url = self._backend_url = ""
            self._cancel = threading.Event()
            self._thread = threading.Thread(
                target=self._run, args=(gpu, use_drive, folder_id), name="colab", daemon=True
            )
            self._thread.start()

    def _confirm_drive(self) -> None:
        with self._lock:
            process = self._process
            if self._state != "approval" or process is None or process.stdin is None:
                raise BackendError("Colab is not waiting for an approval", status_code=409)
            self._state, self._step, self._approval_url = "starting", "Mounting Google Drive", ""
        with contextlib.suppress(OSError):
            process.stdin.write(b"\n")
            process.stdin.flush()

    # ---------- background thread ----------

    def _run(self, gpu: str, use_drive: bool, folder_id: str) -> None:
        may_exist = False
        error = ""
        try:
            self._check_cli()
            may_exist = True
            if self._cli("status", "-s", SESSION)[0] == 0:
                self._enter("Using the runtime that is already there")
                self._checked("restart-kernel", "-s", SESSION)
            else:
                self._enter(f"Starting a {gpu} GPU")
                # Not interrupted by stop(): a half-created runtime could not be found again.
                self._checked("new", "-s", SESSION, "--gpu", gpu, interruptible=False)
            if use_drive:
                self._mount_drive()
            self._serve(use_drive, folder_id)
        except _Cancelled:
            pass
        except (ColabError, BackendError, OSError, ValueError) as exc:
            error = str(exc)
        finally:
            error = self._clean_up(may_exist, error)
            with self._lock:
                self._state = "failed" if error else "idle"
                self._step, self._error, self._approval_url = "", error, ""

    def _clean_up(self, may_exist: bool, error: str) -> str:
        active = self._switch.active
        if isinstance(active, RemoteHTTPBackend) and active.base_url == self._backend_url:
            with contextlib.suppress(BackendError):  # started without a local scene
                self._switch.update({"url": ""})
        if not may_exist:
            return error
        with self._lock:
            self._state, self._step, self._approval_url = "stopping", "Stopping Colab", ""
        try:
            code, output = self._cli("stop", "-s", SESSION, interruptible=False)
            if code == 0 or "not found" in output:
                return error
            # Colab ends the runtime itself too, and then there is nothing left to stop.
            code, output = self._cli("sessions", interruptible=False)
            if code == 0 and f"[{SESSION}]" not in output:
                return error
        except (ColabError, OSError):
            pass
        warning = (
            f"The Colab runtime may still be running and using compute units. Run "
            f"'colab stop -s {SESSION}', or end it at https://colab.research.google.com."
        )
        return f"{error} {warning}".strip()

    def _enter(self, step: str) -> None:
        with self._lock:
            if self._cancel.is_set():
                raise _Cancelled
            self._state, self._step = "starting", step

    def _open(self, args: Sequence[str], *, interruptible: bool = True) -> subprocess.Popen[bytes]:
        with self._lock:
            if interruptible and self._cancel.is_set():
                raise _Cancelled
            process = subprocess.Popen(
                [*self._command, *args],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                env={**os.environ, "WSL_UTF8": "1", "PYTHONUNBUFFERED": "1"},
                start_new_session=sys.platform != "win32",
            )
            self._process = process if interruptible else None
        return process

    def _cli(self, *args: str, interruptible: bool = True) -> tuple[int, str]:
        """Run a short command to its end; return its exit code and output."""
        process = self._open(args, interruptible=interruptible)
        try:
            output, _ = process.communicate(timeout=300)
        except subprocess.TimeoutExpired as exc:
            process.kill()
            raise ColabError(f"'colab {args[0]}' did not finish") from exc
        if interruptible and self._cancel.is_set():
            raise _Cancelled
        return process.returncode, output.decode("utf-8", "replace")

    def _checked(self, *args: str, interruptible: bool = True) -> None:
        code, output = self._cli(*args, interruptible=interruptible)
        if code != 0:
            raise ColabError(f"'colab {args[0]}' failed: {_last_lines(output.splitlines())}")

    def _check_cli(self) -> None:
        try:
            code, output = self._cli("sessions")
        except FileNotFoundError as exc:
            raise ColabError(f"The Colab CLI is not installed. {SETUP_HINT}") from exc
        if code == 127:
            raise ColabError(f"The Colab CLI is not installed. {SETUP_HINT}")
        if "authorization code" in output:
            raise ColabError(
                "The Colab CLI is not signed in. Run 'colab sessions' in a terminal and follow it. "
                + SETUP_HINT
            )
        if code != 0:
            raise ColabError(f"The Colab CLI does not work: {_last_lines(output.splitlines())}")

    def _lines(self, process: subprocess.Popen[bytes]) -> Iterator[str]:
        assert process.stdout is not None
        for raw in process.stdout:
            yield _ANSI.sub("", raw.decode("utf-8", "replace")).rstrip()
        process.wait()
        if self._cancel.is_set():
            raise _Cancelled

    def _mount_drive(self) -> None:
        """Mount Drive; if Google refuses, ask for the approval again on the same runtime."""
        prompt = "Waiting for access to Google Drive"
        for _ in range(APPROVAL_TRIES):
            log = self._try_mount(prompt)
            if any("ounted at" in line for line in log):
                return
            if not any("could not be propagated" in line for line in log):
                raise ColabError(f"Google Drive was not mounted: {_last_lines(log)}")
            prompt = f"{NO_ACCESS} Open the new link and try again"
        raise ColabError(NO_ACCESS)

    def _try_mount(self, prompt: str) -> list[str]:
        self._enter("Mounting Google Drive")
        process = self._open(["drivemount", "-s", SESSION])
        log: deque[str] = deque(maxlen=40)
        for line in self._lines(process):
            # Only a line of its own: a browser error repeats the link with a ':' after it.
            found = _APPROVAL_URL.fullmatch(line.strip())
            if not found:
                log.append(line)
                continue
            with self._lock:
                if not self._cancel.is_set():
                    self._state, self._step = "approval", prompt
                    self._approval_url = found.group(0)
        return list(log)

    def _serve(self, use_drive: bool, folder_id: str) -> None:
        self._enter("Getting the code")
        token = secrets.token_urlsafe(32)
        config = {
            "repo_url": REPO_URL,
            "ref": os.environ.get("UAV_GEOLOC_COLAB_REF") or "main",
            "serve_args": SERVE_ARGS,
            "token": token,
            "use_drive": use_drive,
            "drive_folder_id": folder_id,
            "idle_minutes": IDLE_MINUTES,
        }
        boot = (Path(__file__).parent / "colab_boot.py").read_text(encoding="utf-8")
        script = f"{boot}\nimport json\nmain(json.loads({json.dumps(config)!r}))\n"
        process = self._open(["exec", "-s", SESSION, "--timeout", "0"])
        assert process.stdin is not None
        with contextlib.suppress(OSError):  # if it ended already, its output says why
            process.stdin.write(script.encode("utf-8"))
            process.stdin.close()

        log: deque[str] = deque(maxlen=40)
        idle = False
        for line in self._lines(process):
            if line.startswith("@@step "):
                self._enter(line.removeprefix("@@step "))
            elif line.startswith("@@idle "):
                idle = True
            elif found := _BACKEND_URL.match(line):
                self._connect(found.group(1), token)
            else:
                log.append(line.replace(token, "<token>"))
        if idle:
            raise ColabError(f"Colab was stopped after {IDLE_MINUTES} minutes without use.")
        raise ColabError(f"Colab stopped: {_last_lines(log)}")

    def _connect(self, url: str, token: str) -> None:
        self._enter("Connecting")
        self._backend_url = url.rstrip("/")
        deadline = time.monotonic() + CONNECT_TIMEOUT_S
        while True:
            try:
                self._switch.update({"url": url, "token": token})
                break
            except BackendError:
                if time.monotonic() > deadline:
                    raise
            if self._cancel.wait(2.0):
                raise _Cancelled
        with self._lock:
            if self._cancel.is_set():
                raise _Cancelled
            self._state, self._step = "running", ""
            self._start_seconds = _clock() - self._started_at


def _last_lines(lines: Sequence[str] | deque[str], count: int = 3) -> str:
    """Return the end of an output, or only its error line, without the private folder ID."""
    found = [_DRIVE_ID.sub("<shared folder>", line.strip()) for line in lines if line.strip()]
    if found and found[-1].startswith("error: "):
        return found[-1].removeprefix("error: ")
    if any("Kernel restarting" in line for line in found[-count:]):
        return (
            "Python on Colab was restarted, probably because the memory was full. Start Colab "
            "again, and use a smaller map or a search radius."
        )
    return " | ".join(found[-count:]) or "no output"
