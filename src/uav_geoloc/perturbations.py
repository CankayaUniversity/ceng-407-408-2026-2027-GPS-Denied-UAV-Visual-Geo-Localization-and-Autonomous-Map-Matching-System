"""Query-frame perturbations for robustness evaluation (tilt jitter, defocus and motion blur).

Oblique camera viewpoints remain out of scope; tilt angles are bounded to small
gimbal/attitude perturbations around nadir (``|angle| <= MAX_TILT_DEG``).
"""

from __future__ import annotations

import math

import numpy as np

from uav_geoloc.synthetic import sample

MAX_TILT_DEG: float = 30.0


def validate_tilt_angle(angle_deg: float, name: str) -> float:
    """Validate a finite small-angle nadir gimbal tilt in degrees."""
    value = float(angle_deg)
    if not math.isfinite(value) or abs(value) > MAX_TILT_DEG:
        raise ValueError(
            f"{name} must be finite and within [-{MAX_TILT_DEG}, {MAX_TILT_DEG}] degrees "
            f"(oblique cameras are out of scope), got {angle_deg}"
        )
    return value


def tilt_homography(
    width: int,
    height: int,
    fov_deg: float,
    *,
    pitch_deg: float = 0.0,
    roll_deg: float = 0.0,
) -> np.ndarray:
    """Return the 3x3 projective homography mapping tilted pixels to nadir source pixels.

    Uses right-handed camera coordinates (``+x`` right, ``+y`` down, ``+z`` nadir down)
    with a pinhole focal length derived from the horizontal ``fov_deg``:

    - Positive ``pitch_deg`` tilts the optical axis forward (toward ``-y`` / top of image).
    - Positive ``roll_deg`` tilts the optical axis right (toward ``+x`` / right of image).
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"width and height must be positive, got {(width, height)}")
    if not 0.0 < fov_deg < 180.0:
        raise ValueError(f"FOV must be within (0, 180) degrees, got {fov_deg}")
    pitch = validate_tilt_angle(pitch_deg, "pitch_deg")
    roll = validate_tilt_angle(roll_deg, "roll_deg")

    focal_px = width / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
    cx = (width - 1) / 2.0
    cy = (height - 1) / 2.0

    cp, sp = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
    cr, sr = math.cos(math.radians(roll)), math.sin(math.radians(roll))
    r_pitch = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float64)
    r_roll = np.array([[cr, 0.0, sr], [0.0, 1.0, 0.0], [-sr, 0.0, cr]], dtype=np.float64)
    rot = r_roll @ r_pitch

    k = np.array([[focal_px, 0.0, cx], [0.0, focal_px, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    k_inv = np.array(
        [
            [1.0 / focal_px, 0.0, -cx / focal_px],
            [0.0, 1.0 / focal_px, -cy / focal_px],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return k @ rot @ k_inv


def apply_tilt_perturbation(
    frame: np.ndarray,
    *,
    pitch_deg: float = 0.0,
    roll_deg: float = 0.0,
    fov_deg: float = 70.0,
    fill: np.ndarray | float | None = None,
) -> np.ndarray:
    """Apply a small-angle pitch/roll homography warp to an ``(H, W, 3)`` ``uint8`` frame.

    When both ``pitch_deg`` and ``roll_deg`` are ``0.0``, returns an exact ``uint8`` copy
    of ``frame``. Unseen border pixels are filled with ``fill`` (defaults to frame mean).
    """
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"frame must have shape (H, W, 3), got {frame.shape}")
    height, width = frame.shape[:2]
    if height <= 0 or width <= 0:
        raise ValueError(f"frame dimensions must be positive, got {(height, width)}")
    if not 0.0 < fov_deg < 180.0:
        raise ValueError(f"FOV must be within (0, 180) degrees, got {fov_deg}")
    pitch = validate_tilt_angle(pitch_deg, "pitch_deg")
    roll = validate_tilt_angle(roll_deg, "roll_deg")

    if pitch == 0.0 and roll == 0.0:
        return np.array(frame, dtype=np.uint8, copy=True)

    homography = tilt_homography(width, height, fov_deg, pitch_deg=pitch, roll_deg=roll)
    u, v = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))

    denom = homography[2, 0] * u + homography[2, 1] * v + homography[2, 2]
    behind = denom <= 1e-6
    safe_denom = np.where(behind, 1.0, denom)

    num_u = homography[0, 0] * u + homography[0, 1] * v + homography[0, 2]
    num_v = homography[1, 0] * u + homography[1, 1] * v + homography[1, 2]
    cols = np.where(behind, -1.0, num_u / safe_denom)
    rows = np.where(behind, -1.0, num_v / safe_denom)

    fill_val: np.ndarray | float
    if fill is None:
        fill_val = frame.mean(axis=(0, 1))
    elif isinstance(fill, (int, float)):
        fill_val = float(fill)
    else:
        fill_val = np.asarray(fill, dtype=np.float64)
    return sample(frame, cols, rows, fill=fill_val)


def _validate_rgb_frame(frame: np.ndarray) -> None:
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"frame must have shape (H, W, 3), got {frame.shape}")
    height, width = frame.shape[:2]
    if height <= 0 or width <= 0:
        raise ValueError(f"frame dimensions must be positive, got {(height, width)}")


def _validate_finite(value: float, name: str) -> float:
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value}")
    return out


def _validate_non_negative(value: float, name: str) -> float:
    out = _validate_finite(value, name)
    if out < 0.0:
        raise ValueError(f"{name} must be finite and non-negative, got {value}")
    return out


def _validate_positive(value: float, name: str) -> float:
    out = _validate_finite(value, name)
    if out <= 0.0:
        raise ValueError(f"{name} must be finite and positive, got {value}")
    return out


def motion_blur_length_px(speed_mps: float, exposure_s: float, query_mpp: float) -> float:
    """Compute linear motion-blur streak length in pixels.

    Returns ``speed_mps * exposure_s / query_mpp`` after validating finite
    non-negative ``speed_mps`` and ``exposure_s`` and finite positive ``query_mpp``.
    """
    speed = _validate_non_negative(speed_mps, "speed_mps")
    exposure = _validate_non_negative(exposure_s, "exposure_s")
    mpp = _validate_positive(query_mpp, "query_mpp")
    return speed * exposure / mpp


def gaussian_kernel_1d(sigma: float) -> np.ndarray:
    """Return a normalized 1D isotropic Gaussian kernel with radius ``max(1, ceil(3*sigma))``."""
    s = _validate_positive(sigma, "sigma")
    radius = max(1, math.ceil(3.0 * s))
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    weights = np.exp(-0.5 * (offsets / s) ** 2)
    return weights / weights.sum()


def apply_gaussian_blur(frame: np.ndarray, sigma: float) -> np.ndarray:
    """Apply isotropic Gaussian defocus blur to an ``(H, W, 3)`` ``uint8`` frame.

    Returns an exact ``uint8`` copy when ``sigma == 0.0``. Uses separable 1D
    convolution with edge padding so constant images are preserved bit-for-bit.
    """
    _validate_rgb_frame(frame)
    s = _validate_non_negative(sigma, "sigma")
    if s == 0.0:
        return np.array(frame, dtype=np.uint8, copy=True)

    kernel = gaussian_kernel_1d(s)
    radius = kernel.size // 2
    img = frame.astype(np.float64)

    padded_x = np.pad(img, ((0, 0), (radius, radius), (0, 0)), mode="edge")
    win_x = np.lib.stride_tricks.sliding_window_view(padded_x, kernel.size, axis=1)
    horiz = np.einsum("hwck,k->hwc", win_x, kernel)

    padded_y = np.pad(horiz, ((radius, radius), (0, 0), (0, 0)), mode="edge")
    win_y = np.lib.stride_tricks.sliding_window_view(padded_y, kernel.size, axis=0)
    blurred = np.einsum("hwck,k->hwc", win_y, kernel)
    return np.clip(np.rint(blurred), 0, 255).astype(np.uint8)


def motion_blur_kernel(length_px: float, angle_deg: float = 0.0) -> np.ndarray:
    """Return a normalized odd ``(size, size)`` linear motion-blur kernel.

    Integrates a unit-density line segment ``t in [-length_px / 2, +length_px / 2]``
    analytically against unit pixel cells via Liang-Barsky clipping:

    - ``angle_deg = 0.0`` is camera forward / along-track (vertical ``row`` axis:
      ``dx = sin(angle)``, ``dy = -cos(angle)``).
    - ``angle_deg = 90.0`` is cross-track (horizontal ``col`` axis).
    """
    length = _validate_positive(length_px, "length_px")
    angle = _validate_finite(angle_deg, "angle_deg")

    rad = math.radians(angle)
    dx = math.sin(rad)
    dy = -math.cos(rad)
    if abs(dx) < 1e-15:
        dx = 0.0
    if abs(dy) < 1e-15:
        dy = 0.0

    radius = max(0, math.ceil((length - 1.0) / 2.0))
    coords = np.arange(-radius, radius + 1, dtype=np.float64)
    ox, oy = np.meshgrid(coords, coords)

    t0 = np.full(ox.shape, -0.5 * length, dtype=np.float64)
    t1 = np.full(ox.shape, 0.5 * length, dtype=np.float64)

    if dx == 0.0:
        t1 = np.where(np.abs(ox) <= 0.5, t1, t0)
    else:
        tx_a = (ox - 0.5) / dx
        tx_b = (ox + 0.5) / dx
        t0 = np.maximum(t0, np.minimum(tx_a, tx_b))
        t1 = np.minimum(t1, np.maximum(tx_a, tx_b))

    if dy == 0.0:
        t1 = np.where(np.abs(oy) <= 0.5, t1, t0)
    else:
        ty_a = (oy - 0.5) / dy
        ty_b = (oy + 0.5) / dy
        t0 = np.maximum(t0, np.minimum(ty_a, ty_b))
        t1 = np.minimum(t1, np.maximum(ty_a, ty_b))

    weights = np.maximum(0.0, t1 - t0)
    return weights / weights.sum()


def apply_motion_blur(
    frame: np.ndarray,
    length_px: float,
    *,
    angle_deg: float = 0.0,
) -> np.ndarray:
    """Apply directional linear motion blur to an ``(H, W, 3)`` ``uint8`` frame.

    Returns an exact ``uint8`` copy when ``length_px == 0.0``. Convolves with
    :func:`motion_blur_kernel` using edge padding so constant images are
    preserved bit-for-bit.
    """
    _validate_rgb_frame(frame)
    length = _validate_non_negative(length_px, "length_px")
    angle = _validate_finite(angle_deg, "angle_deg")
    if length == 0.0:
        return np.array(frame, dtype=np.uint8, copy=True)

    kernel = motion_blur_kernel(length, angle_deg=angle)
    pad = kernel.shape[0] // 2
    img = frame.astype(np.float64)
    padded = np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, kernel.shape, axis=(0, 1))
    blurred = np.einsum("hwcij,ij->hwc", windows, kernel)
    return np.clip(np.rint(blurred), 0, 255).astype(np.uint8)
