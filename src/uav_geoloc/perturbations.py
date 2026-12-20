"""Query-frame perturbations for robustness evaluation (small-angle nadir tilt jitter).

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
