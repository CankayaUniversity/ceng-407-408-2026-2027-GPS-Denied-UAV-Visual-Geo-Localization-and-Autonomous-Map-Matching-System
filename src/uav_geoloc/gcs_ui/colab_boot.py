"""Runs inside the Colab kernel: starts the GCS backend, and ends the runtime when it is unused.

``colab_runtime.py`` sends the text of this file to Colab, so it uses only the standard library.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

REPO_DIR = Path("/content/uav-geoloc")
LOCAL_ROOT = Path("/content/uav-geoloc-local")  # project folder when Drive is not used
ACTIVITY_FILE = Path("/content/uav-geoloc-activity")
READY_MARK = "UAV_GEOLOC_COLAB_BACKEND_URL="


def is_idle(last_use: float, now: float, idle_minutes: float) -> bool:
    """Say whether the last request is longer ago than allowed."""
    return now - last_use >= idle_minutes * 60


def checkout(repo_url: str, ref: str) -> None:
    """Get the current code; a runtime that is used again already has an older copy."""
    if not (REPO_DIR / ".git").is_dir():
        subprocess.run(["git", "init", "-q", str(REPO_DIR)], check=True)
    git = ["git", "-C", str(REPO_DIR)]
    subprocess.run([*git, "fetch", "-q", "--depth", "1", repo_url, ref], check=True)
    subprocess.run([*git, "checkout", "-q", "--force", "FETCH_HEAD"], check=True)


def _end_when_idle(server: subprocess.Popen[str], idle_minutes: float) -> None:
    while server.poll() is None:
        time.sleep(30)
        if is_idle(ACTIVITY_FILE.stat().st_mtime, time.time(), idle_minutes):
            print(f"@@idle {idle_minutes:g}", flush=True)
            server.terminate()


def main(config: dict[str, Any]) -> None:
    """Start the backend and print its output until it ends."""
    print("@@step Getting the code", flush=True)
    checkout(config["repo_url"], config["ref"])

    command = [sys.executable, "scripts/colab_serve.py", *config["serve_args"]]
    env = {
        **os.environ,
        "UAV_GEOLOC_COLAB_TOKEN": config["token"],
        "UAV_GEOLOC_ACTIVITY_FILE": str(ACTIVITY_FILE),
    }
    if not config["use_drive"]:
        LOCAL_ROOT.mkdir(exist_ok=True)
        command += ["--drive-root", str(LOCAL_ROOT)]
    elif config["drive_folder_id"]:
        env["UAV_GEOLOC_DRIVE_FOLDER_ID"] = config["drive_folder_id"]

    print("@@step Installing packages and starting the backend", flush=True)
    server = subprocess.Popen(
        command,
        cwd=REPO_DIR,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
    )
    assert server.stdout is not None
    for line in server.stdout:
        print(line, end="", flush=True)
        if line.startswith(READY_MARK):
            ACTIVITY_FILE.touch()
            threading.Thread(
                target=_end_when_idle, args=(server, config["idle_minutes"]), daemon=True
            ).start()
    server.wait()

    # The local server ends the runtime too. This covers the case that it is gone.
    from google.colab import runtime  # type: ignore[import-not-found,unused-ignore]

    runtime.unassign()
