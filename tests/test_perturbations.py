"""Offline exact-value unit tests for small-angle pitch/roll tilt perturbations."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from uav_geoloc.config import (
    ConditionConfig,
    DatasetConfig,
    ExperimentConfig,
    RetrievalConfig,
    load_experiment_config,
)
from uav_geoloc.features import l2_normalize
from uav_geoloc.perturbations import apply_tilt_perturbation, tilt_homography

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_experiment import run_experiment


def _project(h: np.ndarray, u: float, v: float) -> tuple[float, float]:
    vec = h @ np.array([u, v, 1.0], dtype=np.float64)
    return float(vec[0] / vec[2]), float(vec[1] / vec[2])


# ---------- tilt_homography ----------


def test_tilt_homography_identity_at_zero_angles() -> None:
    h = tilt_homography(64, 64, 90.0, pitch_deg=0.0, roll_deg=0.0)
    assert h.shape == (3, 3)
    assert h.dtype == np.float64
    np.testing.assert_allclose(h, np.eye(3), atol=1e-12)


@pytest.mark.parametrize(
    ("pitch_deg", "roll_deg", "dx_sign", "dy_sign"),
    [
        (10.0, 0.0, 0.0, -1.0),
        (-10.0, 0.0, 0.0, 1.0),
        (0.0, 10.0, 1.0, 0.0),
        (0.0, -10.0, -1.0, 0.0),
    ],
)
def test_tilt_homography_exact_centre_shift(
    pitch_deg: float,
    roll_deg: float,
    dx_sign: float,
    dy_sign: float,
) -> None:
    # W=100, H=100, fov=90 => f=50.0, cx=cy=49.5
    h = tilt_homography(100, 100, 90.0, pitch_deg=pitch_deg, roll_deg=roll_deg)
    u_s, v_s = _project(h, 49.5, 49.5)
    angle = abs(pitch_deg if pitch_deg != 0.0 else roll_deg)
    expected_u = 49.5 + dx_sign * 50.0 * math.tan(math.radians(angle))
    expected_v = 49.5 + dy_sign * 50.0 * math.tan(math.radians(angle))
    assert u_s == pytest.approx(expected_u, abs=1e-10)
    assert v_s == pytest.approx(expected_v, abs=1e-10)


@pytest.mark.parametrize("angle_deg", [5.0, 10.0])
def test_tilt_homography_exact_trapezoid_foreshortening_ratio(angle_deg: float) -> None:
    f = 50.0
    cx = cy = 49.5
    theta = math.radians(angle_deg)
    expected_ratio = (math.cos(theta) + (20.0 / f) * math.sin(theta)) / (
        math.cos(theta) - (20.0 / f) * math.sin(theta)
    )

    # Pitch: top row spans a wider ground segment than bottom row.
    hp = tilt_homography(100, 100, 90.0, pitch_deg=angle_deg, roll_deg=0.0)
    top_l = _project(hp, cx - 10.0, cy - 20.0)
    top_r = _project(hp, cx + 10.0, cy - 20.0)
    bot_l = _project(hp, cx - 10.0, cy + 20.0)
    bot_r = _project(hp, cx + 10.0, cy + 20.0)
    pitch_ratio = (top_r[0] - top_l[0]) / (bot_r[0] - bot_l[0])
    assert pitch_ratio == pytest.approx(expected_ratio, rel=1e-12)
    assert pitch_ratio > 1.0

    # Roll: right column spans a taller ground segment than left column.
    hr = tilt_homography(100, 100, 90.0, pitch_deg=0.0, roll_deg=angle_deg)
    right_t = _project(hr, cx + 20.0, cy - 10.0)
    right_b = _project(hr, cx + 20.0, cy + 10.0)
    left_t = _project(hr, cx - 20.0, cy - 10.0)
    left_b = _project(hr, cx - 20.0, cy + 10.0)
    roll_ratio = (right_b[1] - right_t[1]) / (left_b[1] - left_t[1])
    assert roll_ratio == pytest.approx(expected_ratio, rel=1e-12)
    assert roll_ratio > 1.0


# ---------- apply_tilt_perturbation ----------


def test_apply_tilt_identity_returns_copy() -> None:
    rng = np.random.default_rng(3)
    frame = rng.integers(0, 256, size=(32, 48, 3), dtype=np.uint8)
    out = apply_tilt_perturbation(frame, pitch_deg=0.0, roll_deg=0.0, fov_deg=70.0)
    np.testing.assert_array_equal(out, frame)
    out[0, 0] = (0, 0, 0) if tuple(frame[0, 0]) != (0, 0, 0) else (255, 255, 255)
    assert not np.array_equal(out[0, 0], frame[0, 0])


@pytest.mark.parametrize("shape", [(64, 64, 3), (48, 64, 3)])
def test_apply_tilt_preserves_shape_and_dtype(shape: tuple[int, int, int]) -> None:
    rng = np.random.default_rng(11)
    frame = rng.integers(0, 256, size=shape, dtype=np.uint8)
    out = apply_tilt_perturbation(frame, pitch_deg=5.0, roll_deg=-10.0, fov_deg=70.0)
    assert out.shape == shape
    assert out.dtype == np.uint8


def test_apply_tilt_projects_off_centre_marker_to_centre() -> None:
    w, h, fov = 101, 101, 90.0
    f = w / (2.0 * math.tan(math.radians(fov) / 2.0))
    cx = cy = 50.0
    shift = round(f * math.tan(math.radians(10.0)))

    # Pitch +10° brings the forward marker (smaller row) to the centre.
    frame_p = np.zeros((h, w, 3), dtype=np.uint8)
    frame_p[int(cy - shift), int(cx)] = (255, 255, 255)
    warped_p = apply_tilt_perturbation(frame_p, pitch_deg=10.0, fov_deg=fov, fill=0)
    assert warped_p[int(cy), int(cx), 0] > 100
    assert int(np.argmax(warped_p[..., 0]) // w) == int(cy)
    assert int(np.argmax(warped_p[..., 0]) % w) == int(cx)

    # Roll +10° brings the right marker (larger col) to the centre.
    frame_r = np.zeros((h, w, 3), dtype=np.uint8)
    frame_r[int(cy), int(cx + shift)] = (255, 255, 255)
    warped_r = apply_tilt_perturbation(frame_r, roll_deg=10.0, fov_deg=fov, fill=0)
    assert warped_r[int(cy), int(cx), 0] > 100
    assert int(np.argmax(warped_r[..., 0]) // w) == int(cy)
    assert int(np.argmax(warped_r[..., 0]) % w) == int(cx)


@pytest.mark.parametrize(("pitch_deg", "roll_deg"), [(5.0, 0.0), (10.0, 0.0), (0.0, 10.0)])
def test_apply_tilt_constant_image_preserved_and_custom_fill_applied(
    pitch_deg: float,
    roll_deg: float,
) -> None:
    colour = np.array([123, 87, 45], dtype=np.uint8)
    frame = np.broadcast_to(colour, (64, 64, 3)).copy()
    preserved = apply_tilt_perturbation(frame, pitch_deg=pitch_deg, roll_deg=roll_deg, fov_deg=90.0)
    np.testing.assert_array_equal(preserved, frame)

    filled = apply_tilt_perturbation(
        frame, pitch_deg=pitch_deg, roll_deg=roll_deg, fov_deg=90.0, fill=(0, 0, 0)
    )
    edge_px = filled[0, 32] if pitch_deg > 0 else filled[32, 63]
    np.testing.assert_array_equal(edge_px, (0, 0, 0))


@pytest.mark.parametrize(
    ("frame_shape", "kwargs", "match"),
    [
        ((16, 16), {"pitch_deg": 5.0}, "shape"),
        ((16, 16, 4), {"pitch_deg": 5.0}, "shape"),
        ((16, 16, 3), {"fov_deg": 0.0}, "FOV"),
        ((16, 16, 3), {"fov_deg": 180.0}, "FOV"),
        ((16, 16, 3), {"pitch_deg": 35.0}, "pitch_deg"),
        ((16, 16, 3), {"roll_deg": -31.0}, "roll_deg"),
        ((16, 16, 3), {"pitch_deg": float("nan")}, "pitch_deg"),
        ((16, 16, 3), {"roll_deg": float("inf")}, "roll_deg"),
    ],
)
def test_apply_tilt_validation(
    frame_shape: tuple[int, ...],
    kwargs: dict[str, float],
    match: str,
) -> None:
    frame = np.zeros(frame_shape, dtype=np.uint8)
    with pytest.raises(ValueError, match=match):
        apply_tilt_perturbation(frame, **kwargs)


# ---------- ConditionConfig & run_experiment ----------


def test_condition_config_tilt_defaults_parsing_and_bounds(tmp_path: Path) -> None:
    default_cond = ConditionConfig(name="ideal")
    assert default_cond.pitch_deg == 0.0
    assert default_cond.roll_deg == 0.0

    with pytest.raises(ValueError, match="pitch_deg"):
        ConditionConfig(name="oblique", pitch_deg=45.0)
    with pytest.raises(ValueError, match="roll_deg"):
        ConditionConfig(name="oblique_roll", roll_deg=-35.0)

    cfg_path = tmp_path / "tilt.yaml"
    cfg_path.write_text(
        "name: tilt-cfg\n"
        "seed: 0\n"
        "dataset:\n"
        "  name: synthetic\n"
        "  split: dev\n"
        "conditions:\n"
        "  - name: tilted\n"
        "    pitch_deg: 5.0\n"
        "    roll_deg: -10.0\n",
        encoding="utf-8",
    )
    cfg = load_experiment_config(cfg_path)
    assert cfg.conditions[0].pitch_deg == 5.0
    assert cfg.conditions[0].roll_deg == -10.0

    bad_path = tmp_path / "bad_tilt.yaml"
    bad_path.write_text(
        "name: bad\n"
        "dataset:\n"
        "  name: synthetic\n"
        "conditions:\n"
        "  - name: oblique\n"
        "    pitch_deg: 45.0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="pitch_deg"):
        load_experiment_config(bad_path)


def test_run_experiment_runs_tilt_conditions_offline(tmp_path: Path) -> None:
    def stub_extractor(images: list[np.ndarray]) -> dict[str, np.ndarray]:
        means = np.array([img.mean(axis=(0, 1)) for img in images], dtype=np.float32)
        unit = l2_normalize(means)
        return {"cls": unit, "gem": unit}

    exp = ExperimentConfig(
        name="tilt-unit-exp",
        seed=0,
        dataset=DatasetConfig(
            name="synthetic",
            split="dev",
            map_size=300,
            resolution_m=1.0,
            altitude_m=40.0,
            fov_deg=90.0,
            num_frames=3,
            frame_size=32,
        ),
        retrieval=RetrievalConfig(batch_size=2, descriptors=("cls", "gem")),
        conditions=(
            ConditionConfig(name="ideal"),
            ConditionConfig(name="pitch_5", pitch_deg=5.0),
            ConditionConfig(name="pitch_10", pitch_deg=10.0),
            ConditionConfig(name="roll_10", roll_deg=10.0),
        ),
    )

    results_path = run_experiment(
        exp,
        data_dir=tmp_path / "data",
        artifacts_dir=tmp_path / "artifacts",
        extractor=stub_extractor,
        run_name="tilt_run",
    )
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    cond_names = [m["condition"] for m in payload["metrics"]]
    assert cond_names == [
        "ideal",
        "ideal",
        "pitch_5",
        "pitch_5",
        "pitch_10",
        "pitch_10",
        "roll_10",
        "roll_10",
    ]
