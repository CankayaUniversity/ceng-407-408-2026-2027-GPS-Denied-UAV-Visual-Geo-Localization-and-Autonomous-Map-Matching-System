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
from uav_geoloc.datasets import DatasetScene, QueryFrame
from uav_geoloc.features import l2_normalize
from uav_geoloc.perturbations import (
    apply_gaussian_blur,
    apply_motion_blur,
    apply_tilt_perturbation,
    gaussian_kernel_1d,
    motion_blur_kernel,
    motion_blur_length_px,
    tilt_homography,
)
from uav_geoloc.retrieval import preprocess_query
from uav_geoloc.tiling import Tile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_experiment import evaluate_scene, run_experiment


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


# ---------- motion_blur_length_px ----------


@pytest.mark.parametrize(
    ("speed_mps", "exposure_s", "query_mpp", "expected"),
    [
        (0.0, 0.02, 0.5, 0.0),
        (20.0, 0.0, 0.5, 0.0),
        (20.0, 0.05, 0.5, 2.0),
        (35.0, 0.02, 0.2, 3.5),
        (15.0, 0.01, 0.05, 3.0),
    ],
)
def test_motion_blur_length_px_exact(
    speed_mps: float,
    exposure_s: float,
    query_mpp: float,
    expected: float,
) -> None:
    assert motion_blur_length_px(speed_mps, exposure_s, query_mpp) == pytest.approx(
        expected, rel=1e-12
    )


@pytest.mark.parametrize(
    ("speed_mps", "exposure_s", "query_mpp", "match"),
    [
        (-1.0, 0.05, 0.5, "speed_mps"),
        (float("nan"), 0.05, 0.5, "speed_mps"),
        (float("inf"), 0.05, 0.5, "speed_mps"),
        (10.0, -0.01, 0.5, "exposure_s"),
        (10.0, float("nan"), 0.5, "exposure_s"),
        (10.0, 0.05, 0.0, "query_mpp"),
        (10.0, 0.05, -0.5, "query_mpp"),
        (10.0, 0.05, float("inf"), "query_mpp"),
    ],
)
def test_motion_blur_length_px_validation(
    speed_mps: float,
    exposure_s: float,
    query_mpp: float,
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        motion_blur_length_px(speed_mps, exposure_s, query_mpp)


# ---------- gaussian_kernel_1d & apply_gaussian_blur ----------


@pytest.mark.parametrize("sigma", [0.25, 0.5, 1.0, 1.5, 2.0])
def test_gaussian_kernel_1d_analytical_properties(sigma: float) -> None:
    k = gaussian_kernel_1d(sigma)
    radius = max(1, math.ceil(3.0 * sigma))
    assert k.dtype == np.float64
    assert k.shape == (2 * radius + 1,)
    assert k.sum() == pytest.approx(1.0, abs=1e-15)
    np.testing.assert_allclose(k, k[::-1], atol=1e-15)
    for d in range(1, radius + 1):
        assert k[radius + d] / k[radius] == pytest.approx(
            math.exp(-0.5 * (d / sigma) ** 2), rel=1e-12
        )


def test_apply_gaussian_blur_identity_and_constant_preservation() -> None:
    rng = np.random.default_rng(7)
    frame = rng.integers(0, 256, size=(24, 32, 3), dtype=np.uint8)
    out = apply_gaussian_blur(frame, 0.0)
    assert out.dtype == np.uint8
    np.testing.assert_array_equal(out, frame)
    out[0, 0] = (0, 0, 0) if tuple(frame[0, 0]) != (0, 0, 0) else (255, 255, 255)
    assert not np.array_equal(out[0, 0], frame[0, 0])

    for value in ((0, 0, 0), (123, 87, 45), (255, 255, 255)):
        colour = np.array(value, dtype=np.uint8)
        const = np.broadcast_to(colour, (25, 25, 3)).copy()
        for sigma in (0.5, 1.0, 2.0):
            blurred = apply_gaussian_blur(const, sigma)
            assert blurred.dtype == np.uint8
            np.testing.assert_array_equal(blurred, const)


def test_apply_gaussian_blur_isotropic_impulse_response() -> None:
    sigma = 1.0
    frame = np.zeros((21, 21, 3), dtype=np.uint8)
    cy = cx = 10
    frame[cy, cx] = (255, 255, 255)
    out = apply_gaussian_blur(frame, sigma)

    k = gaussian_kernel_1d(sigma)
    r = k.size // 2
    expected = np.zeros((21, 21), dtype=np.uint8)
    patch = np.clip(np.rint(255.0 * np.outer(k, k)), 0, 255).astype(np.uint8)
    expected[cy - r : cy + r + 1, cx - r : cx + r + 1] = patch

    for ch in range(3):
        np.testing.assert_array_equal(out[..., ch], expected)
    # Exact symmetry / isotropy
    np.testing.assert_array_equal(out, out.transpose(1, 0, 2))
    np.testing.assert_array_equal(out, out[::-1, :, :])
    np.testing.assert_array_equal(out, out[:, ::-1, :])


@pytest.mark.parametrize(
    ("frame_shape", "sigma", "match"),
    [
        ((16, 16), 1.0, "shape"),
        ((16, 16, 4), 1.0, "shape"),
        ((0, 16, 3), 1.0, "positive"),
        ((16, 16, 3), -0.1, "sigma"),
        ((16, 16, 3), float("nan"), "sigma"),
        ((16, 16, 3), float("inf"), "sigma"),
    ],
)
def test_gaussian_blur_validation(
    frame_shape: tuple[int, ...],
    sigma: float,
    match: str,
) -> None:
    frame = np.zeros(frame_shape, dtype=np.uint8)
    with pytest.raises(ValueError, match=match):
        apply_gaussian_blur(frame, sigma)
    with pytest.raises(ValueError, match="sigma"):
        gaussian_kernel_1d(0.0)
    with pytest.raises(ValueError, match="sigma"):
        gaussian_kernel_1d(-1.0)
    with pytest.raises(ValueError, match="sigma"):
        gaussian_kernel_1d(float("nan"))


# ---------- motion_blur_kernel & apply_motion_blur ----------


@pytest.mark.parametrize("length", [1, 3, 5, 7])
def test_motion_blur_kernel_exact_odd_axis_aligned(length: int) -> None:
    c = length // 2

    k_fwd = motion_blur_kernel(float(length), angle_deg=0.0)
    assert k_fwd.dtype == np.float64
    assert k_fwd.shape == (length, length)
    assert k_fwd.sum() == pytest.approx(1.0, abs=1e-15)
    expected_fwd = np.zeros((length, length), dtype=np.float64)
    expected_fwd[:, c] = 1.0 / length
    np.testing.assert_allclose(k_fwd, expected_fwd, atol=1e-15)

    k_cross = motion_blur_kernel(float(length), angle_deg=90.0)
    assert k_cross.shape == (length, length)
    assert k_cross.sum() == pytest.approx(1.0, abs=1e-15)
    expected_cross = np.zeros((length, length), dtype=np.float64)
    expected_cross[c, :] = 1.0 / length
    np.testing.assert_allclose(k_cross, expected_cross, atol=1e-15)

    # Opposite direction yields identical symmetric kernel.
    np.testing.assert_allclose(
        motion_blur_kernel(float(length), angle_deg=180.0), expected_fwd, atol=1e-15
    )
    np.testing.assert_allclose(
        motion_blur_kernel(float(length), angle_deg=-90.0), expected_cross, atol=1e-15
    )


def test_motion_blur_kernel_even_and_diagonal() -> None:
    k_even = motion_blur_kernel(4.0, angle_deg=0.0)
    assert k_even.shape == (5, 5)
    assert k_even.sum() == pytest.approx(1.0, abs=1e-15)
    expected_col = np.array([0.125, 0.25, 0.25, 0.25, 0.125], dtype=np.float64)
    expected = np.zeros((5, 5), dtype=np.float64)
    expected[:, 2] = expected_col
    np.testing.assert_allclose(k_even, expected, atol=1e-15)

    # 45° runs from bottom-left to top-right (dx > 0, dy < 0): anti-diagonal.
    k_diag = motion_blur_kernel(5.0, angle_deg=45.0)
    assert k_diag.shape == (5, 5)
    assert k_diag.shape[0] % 2 == 1
    assert k_diag.sum() == pytest.approx(1.0, abs=1e-15)
    assert k_diag[0, 4] > 0.0
    assert k_diag[4, 0] > 0.0
    assert k_diag[0, 0] == 0.0
    assert k_diag[4, 4] == 0.0
    np.testing.assert_allclose(k_diag, k_diag[::-1, ::-1], atol=1e-15)


def test_apply_motion_blur_identity_and_constant_preservation() -> None:
    rng = np.random.default_rng(13)
    frame = rng.integers(0, 256, size=(24, 32, 3), dtype=np.uint8)
    out = apply_motion_blur(frame, 0.0, angle_deg=35.0)
    assert out.dtype == np.uint8
    np.testing.assert_array_equal(out, frame)
    out[0, 0] = (0, 0, 0) if tuple(frame[0, 0]) != (0, 0, 0) else (255, 255, 255)
    assert not np.array_equal(out[0, 0], frame[0, 0])

    for value in ((0, 0, 0), (123, 87, 45), (255, 255, 255)):
        colour = np.array(value, dtype=np.uint8)
        const = np.broadcast_to(colour, (25, 25, 3)).copy()
        for length, angle in ((3.0, 0.0), (5.0, 90.0), (7.0, 30.0)):
            blurred = apply_motion_blur(const, length, angle_deg=angle)
            assert blurred.dtype == np.uint8
            np.testing.assert_array_equal(blurred, const)


def test_apply_motion_blur_directional_impulse_response() -> None:
    frame = np.zeros((21, 21, 3), dtype=np.uint8)
    cy = cx = 10
    frame[cy, cx] = (255, 255, 255)

    # 0° forward -> vertical streak along column cx (5 pixels of value 51)
    out_fwd = apply_motion_blur(frame, 5.0, angle_deg=0.0)
    expected_fwd = np.zeros((21, 21), dtype=np.uint8)
    expected_fwd[cy - 2 : cy + 3, cx] = 51
    for ch in range(3):
        np.testing.assert_array_equal(out_fwd[..., ch], expected_fwd)

    # 90° cross-track -> horizontal streak along row cy (5 pixels of value 51)
    out_cross = apply_motion_blur(frame, 5.0, angle_deg=90.0)
    expected_cross = np.zeros((21, 21), dtype=np.uint8)
    expected_cross[cy, cx - 2 : cx + 3] = 51
    for ch in range(3):
        np.testing.assert_array_equal(out_cross[..., ch], expected_cross)


@pytest.mark.parametrize(
    ("frame_shape", "length_px", "angle_deg", "match"),
    [
        ((16, 16), 3.0, 0.0, "shape"),
        ((16, 16, 4), 3.0, 0.0, "shape"),
        ((16, 0, 3), 3.0, 0.0, "positive"),
        ((16, 16, 3), -1.0, 0.0, "length_px"),
        ((16, 16, 3), float("nan"), 0.0, "length_px"),
        ((16, 16, 3), float("inf"), 0.0, "length_px"),
        ((16, 16, 3), 3.0, float("nan"), "angle_deg"),
        ((16, 16, 3), 3.0, float("inf"), "angle_deg"),
    ],
)
def test_motion_blur_validation(
    frame_shape: tuple[int, ...],
    length_px: float,
    angle_deg: float,
    match: str,
) -> None:
    frame = np.zeros(frame_shape, dtype=np.uint8)
    with pytest.raises(ValueError, match=match):
        apply_motion_blur(frame, length_px, angle_deg=angle_deg)
    with pytest.raises(ValueError, match="length_px"):
        motion_blur_kernel(0.0)
    with pytest.raises(ValueError, match="length_px"):
        motion_blur_kernel(-2.0)
    with pytest.raises(ValueError, match="angle_deg"):
        motion_blur_kernel(3.0, angle_deg=float("nan"))


# ---------- Blur ConditionConfig, YAML & run_experiment integration ----------


def test_condition_config_blur_defaults_parsing_and_validation(tmp_path: Path) -> None:
    default_cond = ConditionConfig(name="ideal")
    assert default_cond.defocus_blur_sigma == 0.0
    assert default_cond.motion_blur_px == 0.0
    assert default_cond.motion_blur_angle_deg == 0.0
    assert default_cond.speed_mps == 0.0
    assert default_cond.exposure_s == 0.0

    # Negative / non-finite validation
    for bad_kwargs, match in (
        ({"defocus_blur_sigma": -0.5}, "defocus_blur_sigma"),
        ({"defocus_blur_sigma": float("nan")}, "defocus_blur_sigma"),
        ({"motion_blur_px": -1.0}, "motion_blur_px"),
        ({"motion_blur_px": float("inf")}, "motion_blur_px"),
        ({"motion_blur_angle_deg": float("nan")}, "motion_blur_angle_deg"),
        ({"speed_mps": -5.0}, "speed_mps"),
        ({"exposure_s": -0.01}, "exposure_s"),
    ):
        with pytest.raises(ValueError, match=match):
            ConditionConfig(name="bad", **bad_kwargs)

    # Double specification rejected
    with pytest.raises(ValueError, match="not both"):
        ConditionConfig(name="double_speed", motion_blur_px=3.0, speed_mps=20.0)
    with pytest.raises(ValueError, match="not both"):
        ConditionConfig(name="double_exp", motion_blur_px=3.0, exposure_s=0.05)
    with pytest.raises(ValueError, match="not both"):
        ConditionConfig(name="double_both", motion_blur_px=3.0, speed_mps=20.0, exposure_s=0.05)

    # Partial physical specification rejected
    with pytest.raises(ValueError, match="Both speed_mps and exposure_s"):
        ConditionConfig(name="only_speed", speed_mps=20.0)
    with pytest.raises(ValueError, match="Both speed_mps and exposure_s"):
        ConditionConfig(name="only_exp", exposure_s=0.05)

    # Repo synthetic.yaml parses and contains example blur conditions
    repo_cfg = load_experiment_config(
        Path(__file__).resolve().parents[1] / "configs" / "synthetic.yaml"
    )
    by_name = {c.name: c for c in repo_cfg.conditions}
    assert by_name["defocus_1"].defocus_blur_sigma == 1.0
    assert by_name["defocus_2"].defocus_blur_sigma == 2.0
    assert by_name["motion_3px"].motion_blur_px == 3.0
    assert by_name["motion_7px"].motion_blur_px == 7.0
    assert by_name["speed_blur_20mps"].speed_mps == 20.0
    assert by_name["speed_blur_20mps"].exposure_s > 0.0

    # Custom YAML round-trip including motion_blur_angle_deg
    cfg_path = tmp_path / "blur.yaml"
    cfg_path.write_text(
        "name: blur-cfg\n"
        "seed: 0\n"
        "dataset:\n"
        "  name: synthetic\n"
        "  split: dev\n"
        "conditions:\n"
        "  - name: cross_motion\n"
        "    motion_blur_px: 5.0\n"
        "    motion_blur_angle_deg: 90.0\n"
        "    defocus_blur_sigma: 1.5\n",
        encoding="utf-8",
    )
    parsed = load_experiment_config(cfg_path)
    assert parsed.conditions[0].motion_blur_px == 5.0
    assert parsed.conditions[0].motion_blur_angle_deg == 90.0
    assert parsed.conditions[0].defocus_blur_sigma == 1.5


def test_evaluate_scene_applies_blur_pre_north_alignment_with_zero_rng_drift() -> None:
    # Single impulse frame flown heading 90° (east). Forward motion blur (0°)
    # must be applied BEFORE preprocess_query(frame, 90.0), so the resulting
    # north-aligned query passed to the extractor equals
    # preprocess_query(apply_motion_blur(frame, 5.0, 0.0), 90.0).
    raw_frame = np.zeros((31, 31, 3), dtype=np.uint8)
    raw_frame[15, 15] = (255, 255, 255)
    map_img = np.zeros((62, 62, 3), dtype=np.uint8)
    tile = Tile(col=0, row=0, size=31, x=15.5, y=15.5)
    query = QueryFrame(
        image=raw_frame,
        x=15.5,
        y=15.5,
        heading_deg=90.0,
        altitude_m=15.5,
        footprint_m=31.0,  # query_mpp = 31.0 / 31 = 1.0 m/px
    )
    scene = DatasetScene(
        name="blur-order-test",
        split="dev",
        map_image=map_img,
        transform=(1.0, 0.0, 0.0, 0.0, -1.0, 62.0),
        epsg=32636,
        tiles=[tile],
        queries=[query],
        footprint_m=31.0,
    )

    seen_queries: list[np.ndarray] = []

    def recording_extractor(images: list[np.ndarray]) -> dict[str, np.ndarray]:
        if len(images) == 1 and images[0].max() > 0:
            seen_queries.append(images[0].copy())
        vecs = np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (len(images), 1))
        return {"cls": vecs}

    conditions = (
        ConditionConfig(name="noise_only", noise_sigma=0.0, search_radius_m=10.0),
        ConditionConfig(
            name="motion_5px_fwd",
            motion_blur_px=5.0,
            motion_blur_angle_deg=0.0,
            search_radius_m=10.0,
        ),
        ConditionConfig(
            name="speed_5px_fwd",
            speed_mps=25.0,
            exposure_s=0.2,  # 25 * 0.2 / 1.0 = 5.0 px
            search_radius_m=10.0,
        ),
        ConditionConfig(
            name="defocus_1",
            defocus_blur_sigma=1.0,
            search_radius_m=10.0,
        ),
    )

    rows = evaluate_scene(
        scene=scene,
        extractor=recording_extractor,
        conditions=conditions,
        descriptors=("cls",),
        batch_size=4,
        seed=42,
    )
    assert [r["condition"] for r in rows] == [
        "noise_only",
        "motion_5px_fwd",
        "speed_5px_fwd",
        "defocus_1",
    ]
    assert len(seen_queries) == 4

    expected_motion = preprocess_query(apply_motion_blur(raw_frame, 5.0, angle_deg=0.0), 90.0)
    expected_defocus = preprocess_query(apply_gaussian_blur(raw_frame, 1.0), 90.0)
    np.testing.assert_array_equal(seen_queries[1], expected_motion)
    np.testing.assert_array_equal(seen_queries[2], expected_motion)
    np.testing.assert_array_equal(seen_queries[3], expected_defocus)

    # Confirm the blur rotated along with heading (horizontal, NOT vertical).
    after_motion = seen_queries[1][..., 0]
    row_span = np.where(after_motion.max(axis=1) > 10)[0]
    col_span = np.where(after_motion.max(axis=0) > 10)[0]
    assert (col_span[-1] - col_span[0]) > (row_span[-1] - row_span[0])


def test_evaluate_scene_blur_consumes_zero_extra_rng_draws() -> None:
    rng = np.random.default_rng(99)
    raw_frame = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
    map_img = np.zeros((64, 64, 3), dtype=np.uint8)
    tile = Tile(col=0, row=0, size=32, x=16.0, y=16.0)
    query = QueryFrame(
        image=raw_frame,
        x=16.0,
        y=16.0,
        heading_deg=0.0,
        altitude_m=16.0,
        footprint_m=32.0,
    )
    scene = DatasetScene(
        name="rng-test",
        split="dev",
        map_image=map_img,
        transform=(1.0, 0.0, 0.0, 0.0, -1.0, 64.0),
        epsg=32636,
        tiles=[tile],
        queries=[query],
        footprint_m=32.0,
    )

    seen_queries: list[np.ndarray] = []

    def recording_extractor(images: list[np.ndarray]) -> dict[str, np.ndarray]:
        if len(images) == 1 and images[0].sum() > 0:
            seen_queries.append(images[0].copy())
        vecs = np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (len(images), 1))
        return {"cls": vecs}

    evaluate_scene(
        scene=scene,
        extractor=recording_extractor,
        conditions=(
            ConditionConfig(name="base", noise_sigma=5.0, heading_error_deg=10.0),
            ConditionConfig(
                name="zero_blur",
                noise_sigma=5.0,
                heading_error_deg=10.0,
                defocus_blur_sigma=0.0,
                motion_blur_px=0.0,
            ),
            ConditionConfig(
                name="blurred_noisy",
                noise_sigma=5.0,
                heading_error_deg=10.0,
                defocus_blur_sigma=1.0,
                motion_blur_px=3.0,
            ),
        ),
        descriptors=("cls",),
        batch_size=4,
        seed=7,
    )
    assert len(seen_queries) == 3
    np.testing.assert_array_equal(seen_queries[0], seen_queries[1])

    # Verify blurred_noisy used the EXACT same noise draw and heading sign as base.
    local = np.random.default_rng(7 + 1)
    blurred_base = apply_gaussian_blur(apply_motion_blur(raw_frame, 3.0, angle_deg=0.0), 1.0)
    expected_noisy = np.clip(
        blurred_base * 1.0 + local.normal(0, 1, raw_frame.shape) * 5.0, 0, 255
    ).astype(np.uint8)
    err = 10.0 * float(local.choice([-1, 1]))
    expected_query = preprocess_query(expected_noisy, err)
    np.testing.assert_array_equal(seen_queries[2], expected_query)


def test_run_experiment_runs_blur_conditions_offline(tmp_path: Path) -> None:
    def stub_extractor(images: list[np.ndarray]) -> dict[str, np.ndarray]:
        means = np.array([img.mean(axis=(0, 1)) for img in images], dtype=np.float32)
        unit = l2_normalize(means)
        return {"cls": unit, "gem": unit}

    exp = ExperimentConfig(
        name="blur-unit-exp",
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
            ConditionConfig(name="defocus_1", defocus_blur_sigma=1.0),
            ConditionConfig(name="motion_3px", motion_blur_px=3.0),
            ConditionConfig(name="speed_blur", speed_mps=20.0, exposure_s=0.05),
        ),
    )

    results_path = run_experiment(
        exp,
        data_dir=tmp_path / "data",
        artifacts_dir=tmp_path / "artifacts",
        extractor=stub_extractor,
        run_name="blur_run",
    )
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    cond_names = [m["condition"] for m in payload["metrics"]]
    assert cond_names == [
        "ideal",
        "ideal",
        "defocus_1",
        "defocus_1",
        "motion_3px",
        "motion_3px",
        "speed_blur",
        "speed_blur",
    ]
