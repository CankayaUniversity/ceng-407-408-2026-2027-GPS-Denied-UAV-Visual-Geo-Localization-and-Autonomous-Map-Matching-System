"""Offline unit tests for Google Colab MCP setup docs, .env.example, and colab_run.py."""

from __future__ import annotations

import importlib.util
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_colab_run_module() -> ModuleType:
    script_path = REPO_ROOT / "scripts" / "colab_run.py"
    spec = importlib.util.spec_from_file_location("colab_run", script_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


colab_run = _load_colab_run_module()


def _write_minimal_pyproject(repo_dir: Path, deps: Sequence[str] | None = None) -> None:
    dep_list = list(
        deps
        if deps is not None
        else [
            "numpy>=2.0",
            "torch>=2.3",
            "torchvision>=0.18",
            "rasterio>=1.4",
            "pyyaml>=6.0.4",
            "python-dotenv>=1.2.4",
            "faiss-cpu>=1.8",
        ]
    )
    formatted = ",\n".join(f'    "{d}"' for d in dep_list)
    (repo_dir / "pyproject.toml").write_text(
        f'[project]\nname = "uav-geoloc"\ndependencies = [\n{formatted},\n]\n',
        encoding="utf-8",
    )


def test_read_lightweight_deps_from_real_pyproject_excludes_torch_and_numpy() -> None:
    deps = colab_run.read_lightweight_deps(REPO_ROOT)
    lowered = [dep.lower() for dep in deps]
    assert not any(dep.startswith(("torch", "numpy")) for dep in lowered)
    assert any(dep.startswith("rasterio") for dep in lowered)
    assert any(dep.startswith("pyyaml") for dep in lowered)
    assert any(dep.startswith("python-dotenv") for dep in lowered)


def test_read_lightweight_deps_picks_up_future_dependencies(tmp_path: Path) -> None:
    _write_minimal_pyproject(tmp_path)
    deps = colab_run.read_lightweight_deps(tmp_path)
    assert deps == ("rasterio>=1.4", "pyyaml>=6.0.4", "python-dotenv>=1.2.4", "faiss-cpu>=1.8")


def test_check_python_version_accepts_312_and_rejects_311() -> None:
    colab_run.check_python_version((3, 12))
    colab_run.check_python_version((3, 13))
    with pytest.raises(RuntimeError, match=r"requires Python >= 3\.12"):
        colab_run.check_python_version((3, 11))


def test_parse_dotenv_and_build_subprocess_env_preserves_existing_vars(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        (
            "# Comment line\n"
            "UAV_GEOLOC_DATA_DIR=/content/drive/MyDrive/uav-geoloc/data\n"
            'export TORCH_HOME="/content/drive/MyDrive/uav-geoloc/cache/torch"\n'
            "UAV_GEOLOC_ARTIFACTS_DIR='/content/drive/MyDrive/uav-geoloc/artifacts'\n"
        ),
        encoding="utf-8",
    )
    parsed = colab_run.parse_dotenv(env_file)
    assert parsed == {
        "UAV_GEOLOC_DATA_DIR": "/content/drive/MyDrive/uav-geoloc/data",
        "TORCH_HOME": "/content/drive/MyDrive/uav-geoloc/cache/torch",
        "UAV_GEOLOC_ARTIFACTS_DIR": "/content/drive/MyDrive/uav-geoloc/artifacts",
    }

    merged = colab_run.build_subprocess_env(
        env_file=env_file,
        base_env={"UAV_GEOLOC_DATA_DIR": "/override/data"},
    )
    # Existing env var takes precedence; TORCH_HOME is populated before torch import
    assert merged["UAV_GEOLOC_DATA_DIR"] == "/override/data"
    assert merged["TORCH_HOME"] == "/content/drive/MyDrive/uav-geoloc/cache/torch"
    assert merged["UAV_GEOLOC_ARTIFACTS_DIR"] == "/content/drive/MyDrive/uav-geoloc/artifacts"


def test_build_install_commands_preserves_colab_torch(tmp_path: Path) -> None:
    _write_minimal_pyproject(tmp_path)
    cmds = colab_run.build_install_commands(repo_root=tmp_path, python_executable="python3")
    assert len(cmds) == 2
    assert cmds[0] == [
        "python3",
        "-m",
        "pip",
        "install",
        "--quiet",
        "rasterio>=1.4",
        "pyyaml>=6.0.4",
        "python-dotenv>=1.2.4",
        "faiss-cpu>=1.8",
    ]
    assert cmds[1] == [
        "python3",
        "-m",
        "pip",
        "install",
        "--quiet",
        "--no-deps",
        "-e",
        str(tmp_path),
    ]


def test_resolve_env_file_precedence(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    local_env = repo / ".env"
    drive_env = tmp_path / "drive.env"
    explicit_env = tmp_path / "explicit.env"

    assert colab_run.resolve_env_file(None, repo, colab_env_file=drive_env) is None

    local_env.write_text("UAV_GEOLOC_DATA_DIR=data\n", encoding="utf-8")
    assert colab_run.resolve_env_file(None, repo, colab_env_file=drive_env) == local_env

    drive_env.write_text("UAV_GEOLOC_DATA_DIR=/content/drive/MyDrive/data\n", encoding="utf-8")
    assert colab_run.resolve_env_file(None, repo, colab_env_file=drive_env) == drive_env

    explicit_env.write_text("UAV_GEOLOC_DATA_DIR=/tmp/data\n", encoding="utf-8")
    assert colab_run.resolve_env_file(explicit_env, repo, colab_env_file=drive_env) == explicit_env


def test_resolve_env_file_missing_explicit_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"Specified \.env file not found"):
        colab_run.resolve_env_file(tmp_path / "missing.env", tmp_path)


def test_build_plan_missing_config_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Experiment config not found"):
        colab_run.build_plan(config=Path("configs/does_not_exist.yaml"), repo_root=tmp_path)


def test_run_colab_experiment_dry_run_skips_execution(tmp_path: Path) -> None:
    _write_minimal_pyproject(tmp_path)
    cfg = tmp_path / "configs" / "exp.yaml"
    cfg.parent.mkdir(parents=True)
    cfg.write_text("name: test\n", encoding="utf-8")
    drive_env = tmp_path / "drive.env"
    drive_env.write_text("UAV_GEOLOC_DATA_DIR=/content/drive/MyDrive/data\n", encoding="utf-8")

    executed: list[list[str]] = []

    def fake_runner(cmd: Sequence[str], cwd: Path, env: Mapping[str, str] | None) -> None:
        executed.append(list(cmd))

    plan = colab_run.run_colab_experiment(
        config=Path("configs/exp.yaml"),
        repo_root=tmp_path,
        run_name="smoke-run",
        dry_run=True,
        python_executable="python3",
        colab_env_file=drive_env,
        runner=fake_runner,
    )

    assert executed == []
    assert len(plan) == 3
    assert plan[-1] == [
        "python3",
        str(tmp_path / "scripts" / "run_experiment.py"),
        "--config",
        str(cfg),
        "--env-file",
        str(drive_env),
        "--run-name",
        "smoke-run",
    ]


def test_run_colab_experiment_skip_install_propagates_torch_home(tmp_path: Path) -> None:
    cfg = tmp_path / "exp.yaml"
    cfg.write_text("name: test\n", encoding="utf-8")
    drive_env = tmp_path / "drive.env"
    drive_env.write_text(
        "TORCH_HOME=/content/drive/MyDrive/uav-geoloc/cache/torch\n",
        encoding="utf-8",
    )

    executed: list[tuple[list[str], Path, Mapping[str, str] | None]] = []

    def fake_runner(cmd: Sequence[str], cwd: Path, env: Mapping[str, str] | None) -> None:
        executed.append((list(cmd), cwd, env))

    plan = colab_run.run_colab_experiment(
        config=cfg,
        repo_root=tmp_path,
        skip_install=True,
        dry_run=False,
        python_executable="python3",
        colab_env_file=drive_env,
        runner=fake_runner,
    )

    assert len(plan) == 1
    assert len(executed) == 1
    cmd, cwd, env = executed[0]
    assert cmd == plan[0]
    assert cwd == tmp_path
    assert env is not None
    assert env["TORCH_HOME"] == "/content/drive/MyDrive/uav-geoloc/cache/torch"


def test_main_dry_run_prints_commands(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = colab_run.main(["--config", "configs/swissimage_dev.yaml", "--dry-run"])
    assert exit_code == 0
    out = capsys.readouterr().out
    assert "--no-deps -e" in out
    assert "run_experiment.py" in out
    assert "swissimage_dev.yaml" in out


def test_env_example_and_colab_docs_cover_required_setup() -> None:
    env_example = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    for var in (
        "UAV_GEOLOC_DATA_DIR",
        "UAV_GEOLOC_ARTIFACTS_DIR",
        "TORCH_HOME",
        "COLAB_QUOTA_PROJECT",
    ):
        assert var in env_example

    doc_path = REPO_ROOT / "docs" / "colab-mcp.md"
    assert doc_path.is_file()
    doc = doc_path.read_text(encoding="utf-8")
    assert "https://colaboratory.googleapis.com/mcp" in doc
    assert "colaboratory.googleapis.com" in doc
    assert "google-colab-cli" in doc
    assert "scripts/colab_run.py" in doc
    assert "/content/drive/MyDrive/uav-geoloc/.env" in doc


# ---------- batch runs of any method ----------


def test_default_plan_is_unchanged(capsys: pytest.CaptureFixture[str]) -> None:
    assert colab_run.main(["--config", "configs/synthetic.yaml", "--dry-run"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 3
    assert "run_experiment.py" in lines[-1]
    assert "--allow-test-split" not in lines[-1]


def test_baseline_plan(capsys: pytest.CaptureFixture[str]) -> None:
    args = ["--config", "configs/wildnav_synthetic.yaml", "--script", "run_baseline"]
    args += ["--run-name", "wn", "--skip-install", "--dry-run"]
    assert colab_run.main(args) == 0
    line = capsys.readouterr().out.strip()
    assert "run_baseline.py" in line
    assert line.endswith("--run-name wn")
    colab_run.main([*args, "--allow-test-split"])
    assert capsys.readouterr().out.strip().endswith("--allow-test-split")
    with pytest.raises(ValueError, match="script must be one of"):
        colab_run.build_experiment_command(Path("c.yaml"), REPO_ROOT, script="other")


def test_extras_keep_the_installed_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_version(name: str) -> str:
        if name == "torchaudio":
            raise colab_run.PackageNotFoundError(name)
        return {"torch": "2.9.0+cu126", "torchvision": "0.24.0+cu126", "numpy": "2.0.2"}[name]

    monkeypatch.setattr(colab_run, "version", fake_version)
    commands = colab_run.build_install_commands(REPO_ROOT, extras=("roma", "lightglue"))
    assert len(commands) == 3
    extra = commands[-1]
    assert extra[-3:] == ["numpy==2.0.2", "torch==2.9.0+cu126", "torchvision==0.24.0+cu126"]
    assert any(pkg.startswith("romatch") for pkg in extra)
    assert any(pkg.startswith("lightglue @ git+https://github.com/cvg/LightGlue") for pkg in extra)
    assert not any("kornia" in pkg for pkg in extra)
    with pytest.raises(ValueError, match="Unknown extras"):
        colab_run.build_install_commands(REPO_ROOT, extras=("tensorflow",))


def test_extras_match_the_project_metadata() -> None:
    import tomllib

    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert (
        list(colab_run.EXTRA_PACKAGES["baselines"]) == project["optional-dependencies"]["baselines"]
    )
