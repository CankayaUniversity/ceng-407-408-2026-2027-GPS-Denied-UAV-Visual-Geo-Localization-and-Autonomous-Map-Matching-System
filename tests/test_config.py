from pathlib import Path

import pytest

from uav_geoloc.config import load_experiment_config, resolve_paths


def test_resolve_paths_defaults(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("UAV_GEOLOC_DATA_DIR", raising=False)
    monkeypatch.delenv("UAV_GEOLOC_ARTIFACTS_DIR", raising=False)
    empty_env = tmp_path / ".env"
    empty_env.write_text("", encoding="utf-8")

    paths = resolve_paths(env_file=empty_env)
    assert paths.data_dir == Path("data")
    assert paths.artifacts_dir == Path("artifacts")


def test_resolve_paths_from_env_file_and_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("UAV_GEOLOC_DATA_DIR", raising=False)
    monkeypatch.setenv("UAV_GEOLOC_ARTIFACTS_DIR", str(tmp_path / "env_artifacts"))

    env_file = tmp_path / "colab.env"
    env_file.write_text(
        f"UAV_GEOLOC_DATA_DIR={tmp_path / 'drive_data'}\n"
        f"UAV_GEOLOC_ARTIFACTS_DIR={tmp_path / 'drive_artifacts'}\n",
        encoding="utf-8",
    )

    paths = resolve_paths(env_file=env_file)
    assert paths.data_dir == tmp_path / "drive_data"
    # Existing environment variable must take precedence over .env file
    assert paths.artifacts_dir == tmp_path / "env_artifacts"


def test_load_synthetic_and_swissimage_configs() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    syn = load_experiment_config(repo_root / "configs" / "synthetic.yaml")
    assert syn.dataset.name == "synthetic"
    assert syn.dataset.split == "dev"
    assert len(syn.conditions) >= 1

    swiss = load_experiment_config(repo_root / "configs" / "swissimage_dev.yaml")
    assert swiss.dataset.name == "swissimage"
    assert swiss.dataset.split == "dev"
    assert swiss.dataset.map_path is not None


def test_load_experiment_config_rejects_invalid_split(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("dataset:\n  name: synthetic\n  split: invalid\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"dataset\.split"):
        load_experiment_config(bad)
