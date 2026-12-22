"""Thin Google Colab bootstrap runner for reproducible GPU experiments.

Reads non-PyTorch runtime dependencies dynamically from ``pyproject.toml``,
installs them alongside ``pip install --no-deps -e .`` so Google Colab's
pre-installed CUDA PyTorch stack remains untouched, pre-loads ``.env`` variables
(such as ``TORCH_HOME``) into the child process environment, and invokes
``scripts/run_experiment.py`` or ``scripts/run_baseline.py``.
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import subprocess
import sys
import tomllib
from collections.abc import Callable, Collection, Mapping, Sequence
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

# Packages provided by Google Colab's pre-installed CUDA runtime that must not be overwritten.
PRESERVED_COLAB_PACKAGES: frozenset[str] = frozenset(
    {"torch", "torchvision", "torchaudio", "numpy"}
)

RUN_SCRIPTS: tuple[str, ...] = ("run_experiment", "run_baseline", "run_group_a")

# Optional packages. Installed together with pins of the preserved packages, so pip either keeps
# Colab's CUDA PyTorch or fails, and never replaces it.
EXTRA_PACKAGES: dict[str, tuple[str, ...]] = {
    "lightglue": (
        "lightglue @ git+https://github.com/cvg/LightGlue.git"
        "@5a650c444718caffc2669dc0094cde908f42dd73",
    ),
    "loftr": ("kornia>=0.7",),
    "roma": ("romatch>=0.1.2,<0.2",),
    "baselines": ("opencv-python-headless>=4.10",),
}

MIN_PYTHON_VERSION: tuple[int, int] = (3, 12)
DEFAULT_COLAB_ENV_FILE = Path("/content/drive/MyDrive/uav-geoloc/.env")

CommandRunner = Callable[[Sequence[str], Path, Mapping[str, str] | None], None]


def _normalize_package_name(requirement: str) -> str:
    """Extract and normalize the PEP 503 package name from a requirement string."""
    raw = re.split(r"[\s\[<>=!~;@]", requirement.strip(), maxsplit=1)[0]
    return re.sub(r"[-_.]+", "-", raw).lower()


def check_python_version(
    version_info: tuple[int, int] | None = None,
    min_version: tuple[int, int] = MIN_PYTHON_VERSION,
) -> None:
    """Ensure the active Colab/local Python interpreter meets ``requires-python``."""
    current = (
        version_info if version_info is not None else (sys.version_info[0], sys.version_info[1])
    )
    if current < min_version:
        raise RuntimeError(
            f"uav-geoloc requires Python >= {min_version[0]}.{min_version[1]}, "
            f"but found {current[0]}.{current[1]}. "
            "Switch to a Python 3.12+ Colab runtime before running."
        )


def read_lightweight_deps(
    repo_root: Path,
    preserved_packages: Collection[str] = PRESERVED_COLAB_PACKAGES,
) -> tuple[str, ...]:
    """Read runtime dependencies from ``pyproject.toml`` excluding preserved Colab packages."""
    pyproject_path = repo_root / "pyproject.toml"
    if not pyproject_path.is_file():
        raise FileNotFoundError(f"pyproject.toml not found under {repo_root}")

    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    raw_deps = data.get("project", {}).get("dependencies", [])
    if not isinstance(raw_deps, list):
        raise ValueError(f"Invalid [project].dependencies in {pyproject_path}")

    excluded = {_normalize_package_name(pkg) for pkg in preserved_packages}
    filtered = [
        str(dep).strip()
        for dep in raw_deps
        if str(dep).strip() and _normalize_package_name(str(dep)) not in excluded
    ]
    return tuple(filtered)


def parse_dotenv(env_file: Path) -> dict[str, str]:
    """Parse simple ``KEY=VALUE`` pairs from a ``.env`` file using only the stdlib."""
    values: dict[str, str] = {}
    for raw_line in env_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if key:
            values[key] = val
    return values


def build_subprocess_env(
    env_file: Path | None,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Merge ``.env`` variables into the child process env without overriding existing ones.

    Pre-loading ``.env`` into the subprocess environment guarantees variables like
    ``TORCH_HOME`` are visible before ``torch`` is imported inside ``run_experiment.py``.
    """
    merged = dict(os.environ if base_env is None else base_env)
    if env_file is None:
        return merged
    for key, val in parse_dotenv(env_file).items():
        merged.setdefault(key, val)
    return merged


def resolve_env_file(
    env_file: Path | None,
    repo_root: Path,
    colab_env_file: Path = DEFAULT_COLAB_ENV_FILE,
) -> Path | None:
    """Resolve the .env file to pass to ``scripts/run_experiment.py``.

    Precedence:
    1. Explicit ``env_file`` (must exist; raises ``FileNotFoundError`` otherwise).
    2. Private Google Drive ``colab_env_file`` if mounted and present.
    3. Local ``<repo_root>/.env`` if present.
    4. ``None`` (fall back to process environment variables / defaults).
    """
    if env_file is not None:
        if not env_file.is_file():
            raise FileNotFoundError(f"Specified .env file not found: {env_file}")
        return env_file
    if colab_env_file.is_file():
        return colab_env_file
    local_env = repo_root / ".env"
    if local_env.is_file():
        return local_env
    return None


def installed_pins(packages: Collection[str] = PRESERVED_COLAB_PACKAGES) -> list[str]:
    """Return ``name==version`` for each installed package in ``packages``."""
    pins = []
    for name in sorted(packages):
        try:
            pins.append(f"{name}=={version(name)}")
        except PackageNotFoundError:
            continue
    return pins


def build_install_commands(
    repo_root: Path,
    python_executable: str = sys.executable,
    extras: Sequence[str] = (),
) -> list[list[str]]:
    """Build pip commands that preserve Colab's pre-installed CUDA PyTorch."""
    unknown = set(extras) - set(EXTRA_PACKAGES)
    if unknown:
        raise ValueError(f"Unknown extras: {sorted(unknown)}")
    deps = read_lightweight_deps(repo_root)
    commands: list[list[str]] = []
    if deps:
        commands.append([python_executable, "-m", "pip", "install", "--quiet", *deps])
    commands.append(
        [python_executable, "-m", "pip", "install", "--quiet", "--no-deps", "-e", str(repo_root)]
    )
    packages = [pkg for name in EXTRA_PACKAGES if name in extras for pkg in EXTRA_PACKAGES[name]]
    if packages:
        commands.append(
            [python_executable, "-m", "pip", "install", "--quiet", *packages, *installed_pins()]
        )
    return commands


def build_experiment_command(
    config: Path,
    repo_root: Path,
    env_file: Path | None = None,
    run_name: str | None = None,
    python_executable: str = sys.executable,
    script: str = "run_experiment",
    allow_test_split: bool = False,
) -> list[str]:
    """Build the command line of ``script`` (see ``RUN_SCRIPTS``)."""
    if script not in RUN_SCRIPTS:
        raise ValueError(f"script must be one of {RUN_SCRIPTS}, got {script!r}")
    cmd = [
        python_executable,
        str(repo_root / "scripts" / f"{script}.py"),
        "--config",
        str(config),
    ]
    if env_file is not None:
        cmd.extend(["--env-file", str(env_file)])
    if run_name is not None:
        cmd.extend(["--run-name", run_name])
    if allow_test_split:
        cmd.append("--allow-test-split")
    return cmd


def build_plan(
    config: Path,
    repo_root: Path,
    env_file: Path | None = None,
    run_name: str | None = None,
    skip_install: bool = False,
    python_executable: str = sys.executable,
    colab_env_file: Path = DEFAULT_COLAB_ENV_FILE,
    script: str = "run_experiment",
    extras: Sequence[str] = (),
    allow_test_split: bool = False,
) -> tuple[list[list[str]], Path | None]:
    """Return the ordered command plan and resolved ``.env`` path."""
    resolved_config = config if config.is_absolute() else repo_root / config
    if not resolved_config.is_file():
        raise FileNotFoundError(f"Experiment config not found: {resolved_config}")

    resolved_env = resolve_env_file(
        env_file=env_file,
        repo_root=repo_root,
        colab_env_file=colab_env_file,
    )
    commands: list[list[str]] = []
    if not skip_install:
        commands.extend(
            build_install_commands(
                repo_root=repo_root, python_executable=python_executable, extras=extras
            )
        )
    commands.append(
        build_experiment_command(
            config=resolved_config,
            repo_root=repo_root,
            env_file=resolved_env,
            run_name=run_name,
            python_executable=python_executable,
            script=script,
            allow_test_split=allow_test_split,
        )
    )
    return commands, resolved_env


def _default_runner(cmd: Sequence[str], cwd: Path, env: Mapping[str, str] | None) -> None:
    subprocess.run(list(cmd), cwd=cwd, env=dict(env) if env is not None else None, check=True)


def run_colab_experiment(
    config: Path,
    repo_root: Path,
    env_file: Path | None = None,
    run_name: str | None = None,
    skip_install: bool = False,
    dry_run: bool = False,
    python_executable: str = sys.executable,
    colab_env_file: Path = DEFAULT_COLAB_ENV_FILE,
    runner: CommandRunner | None = None,
    script: str = "run_experiment",
    extras: Sequence[str] = (),
    allow_test_split: bool = False,
) -> list[list[str]]:
    """Build and optionally execute the Colab bootstrap + experiment commands."""
    commands, resolved_env = build_plan(
        config=config,
        repo_root=repo_root,
        env_file=env_file,
        run_name=run_name,
        skip_install=skip_install,
        python_executable=python_executable,
        colab_env_file=colab_env_file,
        script=script,
        extras=extras,
        allow_test_split=allow_test_split,
    )
    if dry_run:
        return commands

    check_python_version()
    subprocess_env = build_subprocess_env(resolved_env)
    exec_fn = runner if runner is not None else _default_runner
    for idx, cmd in enumerate(commands):
        is_experiment_step = idx == len(commands) - 1
        exec_fn(cmd, repo_root, subprocess_env if is_experiment_step else None)
    return commands


def add_extra_flags(parser: argparse.ArgumentParser) -> None:
    """Add one ``--with-<name>`` flag per optional package group."""
    for name, packages in EXTRA_PACKAGES.items():
        label = ", ".join(re.split(r"[ >=<@]", pkg, maxsplit=1)[0] for pkg in packages)
        parser.add_argument(f"--with-{name}", action="store_true", help=f"Also install {label}")


def selected_extras(args: argparse.Namespace) -> tuple[str, ...]:
    """Return the package groups chosen with ``--with-<name>`` flags."""
    return tuple(name for name in EXTRA_PACKAGES if getattr(args, f"with_{name}"))


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for running experiments on a Google Colab runtime."""
    default_repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to YAML experiment config (e.g. configs/swissimage_dev.yaml)",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help=(
            "Optional path to .env file. Defaults to /content/drive/MyDrive/uav-geoloc/.env "
            "when mounted, or <repo>/.env if present."
        ),
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help=(
            "Output folder name. With --script run_baseline, starting again with the same name "
            "resumes an interrupted run"
        ),
    )
    parser.add_argument(
        "--script",
        choices=RUN_SCRIPTS,
        default="run_experiment",
        help="run_experiment measures retrieval; run_baseline runs any method end to end; "
        "run_group_a runs and analyses the Group A experiment",
    )
    parser.add_argument(
        "--allow-test-split",
        action="store_true",
        help="Unlock dataset.split='test' (final evaluation only)",
    )
    add_extra_flags(parser)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=default_repo_root,
        help="Repository root directory (defaults to the repo containing this script)",
    )
    parser.add_argument(
        "--skip-install",
        action="store_true",
        help="Skip lightweight pip install steps (use on repeat runs in the same runtime)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned commands without executing them",
    )
    args = parser.parse_args(argv)

    commands = run_colab_experiment(
        config=args.config,
        repo_root=args.repo_root,
        env_file=args.env_file,
        run_name=args.run_name,
        skip_install=args.skip_install,
        dry_run=args.dry_run,
        script=args.script,
        extras=selected_extras(args),
        allow_test_split=args.allow_test_split,
    )
    if args.dry_run:
        for cmd in commands:
            print(shlex.join(cmd))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
