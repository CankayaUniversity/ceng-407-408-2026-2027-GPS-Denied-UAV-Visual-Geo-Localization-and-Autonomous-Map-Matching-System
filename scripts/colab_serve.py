"""Run the GCS backend, or the baseline worker, on a Colab GPU behind a token-protected tunnel.

Links the datasets on the mounted Drive into a workspace, installs the project without touching
Colab's CUDA PyTorch, starts the server and prints the two lines to paste into the ``.env`` of the
local machine. The token comes from ``UAV_GEOLOC_COLAB_TOKEN``; a new one is made if it is not set.
Uses only the standard library, because it runs before the project is installed.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import secrets
import shlex
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO

sys.path.insert(0, str(Path(__file__).resolve().parent))

import colab_run

MOUNT_POINT = Path("/content/drive")
WORKSPACE = Path("/content/uav-geoloc-workspace")
DEFAULT_DRIVE_FOLDER = "MyDrive/uav-geoloc"
UNLOCKED_SPLITS = ("dev", "val")  # test data is never linked here
SERVER_START_TIMEOUT_S = 900.0  # the first start downloads model weights

# Pinned release; the checksum is the one GitHub publishes for this file.
CLOUDFLARED_VERSION = "2026.12.2"
CLOUDFLARED_URL = (
    "https://github.com/cloudflare/cloudflared/releases/download/"
    f"{CLOUDFLARED_VERSION}/cloudflared-linux-amd64"
)
CLOUDFLARED_SHA256 = "758796d8fdea3c095a6899865e50a7a80b99d12d63a6e0e881ac14dcb1da51c2"
_TUNNEL_URL = re.compile(r"https://(?!api\.)[a-z0-9-]+\.trycloudflare\.com")

SERVERS: dict[str, tuple[str, str]] = {  # name: (script, path that answers when ready)
    "backend": ("launch_gcs_ui.py", "/api/backend"),
    "worker": ("colab_baseline_server.py", "/worker/health"),
}


# ---------- Drive ----------


def ensure_drive_mounted(mount_point: Path = MOUNT_POINT) -> None:
    """Check that Drive is mounted, and mount it if this runs inside a notebook."""
    if (mount_point / "MyDrive").is_dir():
        return
    try:
        from google.colab import drive  # type: ignore[import-not-found,unused-ignore]

        drive.mount(str(mount_point))
    except Exception as exc:
        raise RuntimeError(
            "Google Drive is not mounted. Run this in a notebook cell first:\n"
            "  from google.colab import drive; drive.mount('/content/drive')"
        ) from exc


def resolve_drive_root(
    explicit: Path | None, folder_id: str | None, mount_point: Path = MOUNT_POINT
) -> Path:
    """Find the project folder on the mounted Drive.

    Order: ``explicit``; the project folder in the shared folder with ``folder_id``, which needs a
    shortcut to it anywhere in "My Drive"; the default folder in "My Drive" if no ID is set.
    """
    if explicit is not None:
        if not explicit.is_dir():
            raise FileNotFoundError(f"Drive folder not found: {explicit}")
        return explicit
    default = mount_point / DEFAULT_DRIVE_FOLDER
    if folder_id:
        if not re.fullmatch(r"[\w-]+", folder_id):
            raise ValueError("UAV_GEOLOC_DRIVE_FOLDER_ID must be the plain folder ID, not a link")
        shared = mount_point / ".shortcut-targets-by-id" / folder_id
        if shared.is_dir():
            return _project_folder(shared)
        # Never fall back to another folder: features and results would be saved there.
        raise FileNotFoundError(
            "The shared Drive folder in UAV_GEOLOC_DRIVE_FOLDER_ID was not found. Add a shortcut "
            "to it to 'My Drive' of the account you approve, or check the ID in .env."
        )
    if default.is_dir():
        return default
    raise FileNotFoundError(
        f"No project folder at {default}. Create it, add a shortcut to the shared folder to "
        "'My Drive', or pass --drive-root."
    )


def _project_folder(shared: Path) -> Path:
    """Find the folder that holds ``data``: the shared folder itself, or one directly inside it.

    Other folders are refused, because results and caches are written to the project folder.
    """
    tops = [p for p in sorted(shared.iterdir()) if p.is_dir()]
    if len(tops) == 1:
        top = tops[0]
        if any((top / name).is_dir() for name in ("data", "uav_visloc", "swissimage")):
            return top
        inside = [p for p in sorted(top.iterdir()) if (p / "data").is_dir()]
        if len(inside) == 1:
            return inside[0]
    raise FileNotFoundError(
        "The shared Drive folder must contain a folder 'data', directly or in exactly one of its "
        "folders. Share the project folder itself, or pass --drive-root."
    )


def drive_environment(drive_root: Path, workspace: Path) -> dict[str, str]:
    """Return the runtime paths: data through the workspace, results and features go to Drive.

    Copies of maps take several GB, so they stay on the runtime's own disk.
    """
    return {
        "UAV_GEOLOC_DATA_DIR": str(workspace / "data"),
        "UAV_GEOLOC_CACHE_DIR": str(drive_root / "cache" / "features"),
        "UAV_GEOLOC_ARTIFACTS_DIR": str(drive_root / "artifacts"),
        "UAV_GEOLOC_MAP_CACHE_DIR": str(workspace / "map-copies"),
    }


def link_swissimage(drive_root: Path, workspace: Path) -> None:
    """Link the unlocked SWISSIMAGE folders, so areas pulled here are kept on Drive."""
    # Datasets may also lie directly in the project folder; creating data/ would hide those.
    base = drive_root / "data" if (drive_root / "data").is_dir() else drive_root
    for split in UNLOCKED_SPLITS:
        source = base / "swissimage" / split
        target = workspace / "data" / "swissimage" / split
        source.mkdir(parents=True, exist_ok=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_symlink() and target.resolve() == source.resolve():
            continue
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"{target} exists and is not a link to {source}")
        target.symlink_to(source, target_is_directory=True)


# ---------- plan ----------


@dataclass(frozen=True)
class ServePlan:
    """Everything that will be run. ``env`` holds the token, so it is never printed whole."""

    install: list[list[str]]
    link_data: list[str]
    server: list[str]
    health_url: str
    env: dict[str, str]


def build_plan(
    repo_root: Path,
    drive_root: Path,
    workspace: Path,
    *,
    serve: str,
    port: int,
    token: str,
    base_env: Mapping[str, str],
    extras: Sequence[str] = (),
    skip_install: bool = False,
    python: str = sys.executable,
) -> ServePlan:
    """Build the commands and environment without running anything."""
    script, health_path = SERVERS[serve]
    scripts = repo_root / "scripts"
    env = {
        "TORCH_HOME": str(drive_root / "cache" / "torch"),
        **base_env,
        **drive_environment(drive_root, workspace),
        "UAV_GEOLOC_COLAB_TOKEN": token,
        # Set but empty: a value from .env would make this server forward to itself.
        "UAV_GEOLOC_COLAB_BACKEND_URL": "",
        "PYTHONUNBUFFERED": "1",
    }
    server = [python, str(scripts / script), "--host", "127.0.0.1", "--port", str(port)]
    if serve == "backend":
        server += ["--synthetic", "--no-browser", "--require-token"]
    return ServePlan(
        install=[] if skip_install else colab_run.build_install_commands(repo_root, python, extras),
        link_data=[python, str(scripts / "sync_drive_data.py"), "--mount-root", str(drive_root)],
        server=server,
        health_url=f"http://127.0.0.1:{port}{health_path}",
        env=env,
    )


def choose_token(env: Mapping[str, str]) -> tuple[str, bool]:
    """Return the configured token, or a new one, and whether it is new."""
    configured = env.get("UAV_GEOLOC_COLAB_TOKEN", "").strip()
    if not configured:
        return secrets.token_urlsafe(32), True
    if len(configured) < 16 or not re.fullmatch(r"[!-~]+", configured):
        raise ValueError(
            "UAV_GEOLOC_COLAB_TOKEN must have at least 16 printable characters without spaces"
        )
    return configured, False


def tunnel_command(cloudflared: Path, port: int) -> list[str]:
    """Return the command of a Cloudflare quick tunnel, which needs no account."""
    # Measured from Colab: about 3,000 kB/s with HTTP/2, but below 120 kB/s with QUIC, the default.
    options = ["--no-autoupdate", "--protocol", "http2"]
    return [str(cloudflared), "tunnel", *options, "--url", f"http://127.0.0.1:{port}"]


def connection_lines(url: str, token: str, serve: str) -> str:
    """Return what to do on the local machine."""
    if serve == "worker":
        return (
            f"In the comparison tab of the local GUI, connect to\n  URL:   {url}\n  Token: {token}"
        )
    return (
        "Paste into the untracked .env on your machine, then run scripts/launch_gcs_ui.py:\n"
        f"UAV_GEOLOC_COLAB_BACKEND_URL={url}\n"
        f"UAV_GEOLOC_COLAB_TOKEN={token}"
    )


# ---------- run ----------


def download_cloudflared(
    target: Path, url: str = CLOUDFLARED_URL, sha256: str = CLOUDFLARED_SHA256
) -> Path:
    """Download the pinned tunnel program, and refuse a file with another checksum."""
    if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == sha256:
        return target
    with urllib.request.urlopen(url, timeout=120) as response:
        content = response.read()
    if hashlib.sha256(content).hexdigest() != sha256:
        raise RuntimeError("The downloaded tunnel program has the wrong checksum")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content)
    target.chmod(0o755)
    return target


def wait_until_ready(
    process: subprocess.Popen[str],
    url: str,
    token: str,
    timeout_s: float = SERVER_START_TIMEOUT_S,
    interval_s: float = 1.0,
) -> None:
    """Wait until the server answers with the token."""
    request = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"The server stopped with exit code {process.returncode}")
        try:
            with urllib.request.urlopen(request, timeout=10):
                return
        except urllib.error.HTTPError as exc:
            raise RuntimeError(
                f"Another program answers on this port (HTTP {exc.code}). Pass another --port."
            ) from exc
        except OSError:
            time.sleep(interval_s)
    raise RuntimeError(f"The server did not start within {timeout_s:.0f} s")


def read_tunnel_url(output: IO[str], timeout_s: float = 60.0) -> str:
    """Return the public address from the tunnel's log, and keep reading so it never blocks."""
    found: list[str] = []
    done = threading.Event()

    def read() -> None:
        for line in output:
            match = _TUNNEL_URL.search(line)
            if match and not found:
                found.append(match.group(0))
                done.set()
        done.set()

    threading.Thread(target=read, daemon=True).start()
    done.wait(timeout_s)
    if not found:
        raise RuntimeError("Cloudflare gave no tunnel address. Try again in a minute.")
    return found[0]


def stop(processes: Sequence[subprocess.Popen[str]]) -> None:
    """Stop the started programs."""
    for process in processes:
        if process.poll() is None:
            process.terminate()
    for process in processes:
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()


def describe_end(server_code: int | None) -> str:
    """Say which program ended; ``None`` means the server still runs, so it was the tunnel."""
    if server_code is None:
        return "The tunnel stopped"
    if server_code == -9:  # SIGKILL, on Linux sent when memory runs out
        return "The server was killed, probably because the memory was full"
    return f"The server stopped with exit code {server_code}"


def serve_plan(plan: ServePlan, repo_root: Path, *, serve: str, port: int, workspace: Path) -> None:
    """Start the server and the tunnel, and block until one of them ends."""
    token = plan.env["UAV_GEOLOC_COLAB_TOKEN"]
    processes = [subprocess.Popen(plan.server, cwd=repo_root, env=plan.env, text=True)]
    try:
        wait_until_ready(processes[0], plan.health_url, token)
        cloudflared = download_cloudflared(workspace / "bin" / "cloudflared")
        # The tunnel program does not need the token or other private settings.
        tunnel_env = {k: v for k, v in plan.env.items() if not k.startswith("UAV_GEOLOC_")}
        tunnel = subprocess.Popen(
            tunnel_command(cloudflared, port),
            env=tunnel_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        processes.append(tunnel)
        assert tunnel.stdout is not None
        url = read_tunnel_url(tunnel.stdout)
        print(
            f"\n{connection_lines(url, token, serve)}\n\nInterrupt this cell to stop.", flush=True
        )
        while all(p.poll() is None for p in processes):
            time.sleep(1.0)
        raise RuntimeError(describe_end(processes[0].poll()))
    finally:
        stop(processes)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--serve",
        choices=tuple(SERVERS),
        default="backend",
        help="backend: whole GUI backend with its scenes; worker: only single heavy baselines",
    )
    parser.add_argument("--drive-root", type=Path, default=None, help="Project folder on Drive")
    parser.add_argument("--mount-point", type=Path, default=MOUNT_POINT)
    parser.add_argument("--workspace", type=Path, default=WORKSPACE)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--env-file", type=Path, default=None, help="Default: .env on Drive")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--skip-install", action="store_true", help="For repeat runs")
    parser.add_argument("--dry-run", action="store_true", help="Show the plan, change nothing")
    colab_run.add_extra_flags(parser)
    args = parser.parse_args(argv)

    try:
        if not args.dry_run:
            colab_run.check_python_version()
            if args.drive_root is None:
                ensure_drive_mounted(args.mount_point)
        env_file = colab_run.resolve_env_file(args.env_file, args.repo_root)
        env = colab_run.build_subprocess_env(env_file)
        token, is_new = choose_token(env)
        drive_root = resolve_drive_root(
            args.drive_root, env.get("UAV_GEOLOC_DRIVE_FOLDER_ID"), args.mount_point
        )
        plan = build_plan(
            args.repo_root,
            drive_root,
            args.workspace,
            serve=args.serve,
            port=args.port,
            token=token,
            base_env=env,
            extras=colab_run.selected_extras(args),
            skip_install=args.skip_install,
        )
        if args.dry_run:
            for key in ("UAV_GEOLOC_DATA_DIR", "UAV_GEOLOC_CACHE_DIR", "UAV_GEOLOC_ARTIFACTS_DIR"):
                print(f"{key}={plan.env[key]}")
            tunnel = tunnel_command(args.workspace / "bin" / "cloudflared", args.port)
            for command in [*plan.install, plan.link_data, plan.server, tunnel]:
                print(shlex.join(command))
            print("Token: " + ("a new one is made" if is_new else "from UAV_GEOLOC_COLAB_TOKEN"))
            return 0

        for command in plan.install:
            subprocess.run(command, cwd=args.repo_root, check=True)
        link_swissimage(drive_root, args.workspace)
        for key in ("UAV_GEOLOC_CACHE_DIR", "UAV_GEOLOC_ARTIFACTS_DIR"):
            Path(plan.env[key]).mkdir(parents=True, exist_ok=True)
        # The cache is used on Drive directly, so there is nothing to link for it.
        link_env = {**plan.env, "UAV_GEOLOC_CACHE_DIR": ""}
        subprocess.run(plan.link_data, cwd=args.repo_root, env=link_env, check=True)
        print(f"Tile features are cached on Drive in {plan.env['UAV_GEOLOC_CACHE_DIR']}")
        serve_plan(plan, args.repo_root, serve=args.serve, port=args.port, workspace=args.workspace)
    except KeyboardInterrupt:
        print("Stopped.")
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
