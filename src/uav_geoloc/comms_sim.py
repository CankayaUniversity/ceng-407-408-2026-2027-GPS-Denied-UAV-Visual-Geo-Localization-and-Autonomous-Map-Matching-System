"""Group B RF link simulator for interval subsampling, AWGN, packet loss, and outages.

Models UAV-to-GCS communication constraints deterministically using pure NumPy,
PyYAML, and Python stdlib so Group B experiments can sweep transmission
intervals (1 / 5 / 10 s), AWGN SNR levels (20 / 10 / 0 dB), packet-loss rates,
and communication outage windows reproducibly.

Each simulated slot emits a :class:`LinkFrameEvent` carrying
``frames_since_last_rx`` (ready for Stage 2 ``expand_radius``) and
``elapsed_s`` (ready for Stage 5 ``compute_outage_radius``).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import yaml

if TYPE_CHECKING:
    from uav_geoloc.data import FlightSequence

GROUP_B_INTERVALS_S: tuple[float, ...] = (1.0, 5.0, 10.0)
GROUP_B_SNR_DB: tuple[float, ...] = (20.0, 10.0, 0.0)
LinkStatus = Literal["received", "packet_loss", "outage"]

_TIMESTAMP_EPS = 1e-9


def _require_non_negative_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return value


def _require_finite_float(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return fval


def _require_positive_float(name: str, value: object) -> float:
    fval = _require_finite_float(name, value)
    if fval <= 0.0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    return fval


def _require_non_negative_float(name: str, value: object) -> float:
    fval = _require_finite_float(name, value)
    if fval < 0.0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")
    return fval


def _require_probability(name: str, value: object) -> float:
    fval = _require_finite_float(name, value)
    if not 0.0 <= fval <= 1.0:
        raise ValueError(f"{name} must be within [0, 1], got {value!r}")
    return fval


def _resolve_rng(
    rng: np.random.Generator | None = None,
    seed: int | None = None,
) -> np.random.Generator:
    if rng is not None and seed is not None:
        raise ValueError("Specify at most one of 'rng' or 'seed', not both")
    if rng is not None:
        return rng
    if seed is not None:
        _require_non_negative_int("seed", seed)
    return np.random.default_rng(seed)


def _validate_rgb_image(image: np.ndarray) -> None:
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"image must have shape (H, W, 3), got {image.shape}")
    if image.shape[0] <= 0 or image.shape[1] <= 0:
        raise ValueError(f"image dimensions must be positive, got {image.shape[:2]}")


def _validate_timestamps(timestamps_s: Sequence[float]) -> list[float]:
    cleaned: list[float] = []
    prev: float | None = None
    for idx, ts in enumerate(timestamps_s):
        val = _require_finite_float(f"timestamps_s[{idx}]", ts)
        if prev is not None and val < prev:
            raise ValueError(
                f"timestamps_s must be non-decreasing (got {val} after {prev} at index {idx})"
            )
        cleaned.append(val)
        prev = val
    return cleaned


@dataclass(frozen=True)
class OutageConfig:
    """Configuration for injecting random communication outage windows."""

    num_outages: int = 0
    min_duration_s: float = 0.0
    max_duration_s: float = 0.0
    allow_overlap: bool = False

    def __post_init__(self) -> None:
        _require_non_negative_int("num_outages", self.num_outages)
        _require_non_negative_float("min_duration_s", self.min_duration_s)
        _require_non_negative_float("max_duration_s", self.max_duration_s)
        if not isinstance(self.allow_overlap, bool):
            raise ValueError(f"allow_overlap must be a boolean, got {self.allow_overlap!r}")
        if self.max_duration_s < self.min_duration_s:
            raise ValueError(
                f"max_duration_s ({self.max_duration_s}) must be >= "
                f"min_duration_s ({self.min_duration_s})"
            )
        if self.num_outages > 0 and self.max_duration_s <= 0.0:
            raise ValueError("max_duration_s must be > 0 when num_outages > 0")


@dataclass(frozen=True)
class OutageWindow:
    """Half-open communication outage interval ``[start_s, end_s)`` in seconds."""

    start_s: float
    end_s: float

    def __post_init__(self) -> None:
        _require_finite_float("start_s", self.start_s)
        _require_finite_float("end_s", self.end_s)
        if self.end_s <= self.start_s:
            raise ValueError(
                f"OutageWindow end_s ({self.end_s}) must be > start_s ({self.start_s})"
            )

    @property
    def duration_s(self) -> float:
        """Return outage window duration in seconds."""
        return float(self.end_s - self.start_s)

    def contains(self, timestamp_s: float) -> bool:
        """Return True if ``timestamp_s`` lies inside ``[start_s, end_s)``."""
        return self.start_s <= timestamp_s < self.end_s

    def overlaps(self, other: OutageWindow) -> bool:
        """Return True if two half-open outage windows intersect."""
        return self.start_s < other.end_s and other.start_s < self.end_s


@dataclass(frozen=True)
class RFChannelConfig:
    """Parameters defining one deterministic UAV-to-GCS RF link condition."""

    name: str = "default"
    transmission_interval_s: float = 1.0
    snr_db: float | None = 20.0
    packet_loss_rate: float = 0.0
    outage: OutageConfig = field(default_factory=OutageConfig)
    seed: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a non-empty string")
        _require_positive_float("transmission_interval_s", self.transmission_interval_s)
        if self.snr_db is not None:
            _require_finite_float("snr_db", self.snr_db)
        _require_probability("packet_loss_rate", self.packet_loss_rate)
        _require_non_negative_int("seed", self.seed)


@dataclass(frozen=True)
class RFSimSuiteConfig:
    """Top-level Group B RF simulation sweep loaded from YAML."""

    name: str
    seed: int
    intervals_s: tuple[float, ...]
    snr_levels_db: tuple[float | None, ...]
    packet_loss_rates: tuple[float, ...]
    outage_defaults: OutageConfig
    conditions: tuple[RFChannelConfig, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a non-empty string")
        _require_non_negative_int("seed", self.seed)
        if not self.intervals_s:
            raise ValueError("intervals_s must be non-empty")
        for interval in self.intervals_s:
            _require_positive_float("intervals_s entry", interval)
        if not self.snr_levels_db:
            raise ValueError("snr_levels_db must be non-empty")
        for snr in self.snr_levels_db:
            if snr is not None:
                _require_finite_float("snr_levels_db entry", snr)
        if not self.packet_loss_rates:
            raise ValueError("packet_loss_rates must be non-empty")
        for loss_rate in self.packet_loss_rates:
            _require_probability("packet_loss_rates entry", loss_rate)
        if not self.conditions:
            raise ValueError("conditions must be non-empty")


@dataclass(frozen=True)
class LinkFrameEvent:
    """Simulated RF transmission outcome for one subsampled flight frame."""

    tx_index: int
    frame_index: int
    timestamp_s: float
    status: LinkStatus
    received: bool
    in_outage: bool
    packet_dropped: bool
    last_rx_frame_index: int | None
    last_rx_tx_index: int | None
    last_rx_timestamp_s: float | None
    frames_since_last_rx: int | None
    elapsed_s: float | None
    snr_db: float | None
    image: np.ndarray | None = None


@dataclass(frozen=True)
class RFSimulationResult:
    """Full output of simulating an RF link over a sequential flight stream."""

    config: RFChannelConfig
    outage_windows: tuple[OutageWindow, ...]
    events: tuple[LinkFrameEvent, ...]
    num_source_frames: int

    @property
    def num_transmitted(self) -> int:
        """Total number of subsampled transmission slots."""
        return len(self.events)

    @property
    def num_received(self) -> int:
        """Number of frames successfully received at the GCS."""
        return sum(1 for event in self.events if event.received)

    @property
    def num_packet_loss(self) -> int:
        """Number of frames dropped due to random packet loss."""
        return sum(1 for event in self.events if event.status == "packet_loss")

    @property
    def num_outage(self) -> int:
        """Number of frames lost inside scheduled outage windows."""
        return sum(1 for event in self.events if event.status == "outage")

    @property
    def subsampled_indices(self) -> list[int]:
        """Source frame indices selected for transmission."""
        return [event.frame_index for event in self.events]

    @property
    def received_events(self) -> tuple[LinkFrameEvent, ...]:
        """Subset of events successfully received at the GCS."""
        return tuple(event for event in self.events if event.received)

    @property
    def empirical_loss_rate(self) -> float:
        """Fraction of transmitted frames lost to packet loss or outages."""
        if not self.events:
            return 0.0
        return float((self.num_packet_loss + self.num_outage) / len(self.events))

    @property
    def max_elapsed_s(self) -> float:
        """Maximum elapsed time since the last received frame across the stream."""
        elapsed_values = [event.elapsed_s for event in self.events if event.elapsed_s is not None]
        return float(max(elapsed_values)) if elapsed_values else 0.0


def subsample_indices(timestamps_s: Sequence[float], interval_s: float) -> list[int]:
    """Select sequential frame indices separated by at least ``interval_s`` seconds.

    Always retains index ``0`` for non-empty streams, then keeps each subsequent
    frame whose timestamp advances by at least ``interval_s`` (with a small
    floating-point tolerance of ``1e-9`` s) past the previously retained frame.
    """
    interval = _require_positive_float("interval_s", interval_s)
    timestamps = _validate_timestamps(timestamps_s)
    if not timestamps:
        return []

    selected = [0]
    last_ts = timestamps[0]
    for idx in range(1, len(timestamps)):
        if timestamps[idx] - last_ts >= interval - _TIMESTAMP_EPS:
            selected.append(idx)
            last_ts = timestamps[idx]
    return selected


def awgn_noise_sigma(image: np.ndarray, snr_db: float) -> float:
    """Compute analytical AWGN standard deviation ``sigma`` for a target SNR (dB).

    Uses signal power ``P_signal = mean(image**2)`` so that
    ``sigma = sqrt(P_signal / 10**(snr_db / 10))``. Returns ``0.0`` for
    all-zero frames.
    """
    _validate_rgb_image(image)
    target_snr = _require_finite_float("snr_db", snr_db)
    signal_power = float(np.mean(image.astype(np.float64) ** 2))
    if signal_power == 0.0:
        return 0.0
    return float(math.sqrt(signal_power / (10.0 ** (target_snr / 10.0))))


def measure_snr_db(clean: np.ndarray, noisy: np.ndarray) -> float:
    """Measure empirical SNR (dB) between a clean frame and a degraded frame."""
    if clean.shape != noisy.shape:
        raise ValueError(
            f"clean and noisy must have the same shape, got {clean.shape} vs {noisy.shape}"
        )
    clean_f64 = clean.astype(np.float64)
    noise_f64 = noisy.astype(np.float64) - clean_f64
    signal_power = float(np.mean(clean_f64**2))
    noise_power = float(np.mean(noise_f64**2))
    if noise_power == 0.0:
        return math.inf
    if signal_power == 0.0:
        return -math.inf
    return float(10.0 * math.log10(signal_power / noise_power))


def apply_awgn(
    image: np.ndarray,
    snr_db: float | None,
    *,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
    clip: bool = True,
) -> np.ndarray:
    """Add zero-mean AWGN matching ``snr_db`` to an ``HxWx3`` RGB frame.

    When ``snr_db`` is ``None``, returns an unmodified copy. When ``clip=True``
    and the input dtype is ``uint8``, rounds and clips deterministically to
    ``[0, 255]``. Note that heavy clipping at very low SNR (e.g. ``0 dB``)
    truncates Gaussian tails and increases post-clip measured SNR relative to
    the exact pre-clip Gaussian noise variance.
    """
    _validate_rgb_image(image)
    generator = _resolve_rng(rng=rng, seed=seed)
    if snr_db is None:
        return image.copy()

    sigma = awgn_noise_sigma(image, snr_db)
    if sigma == 0.0:
        return image.copy() if clip else image.astype(np.float64, copy=True)

    noise = generator.normal(0.0, sigma, size=image.shape)
    noisy = image.astype(np.float64) + noise
    if not clip:
        return noisy
    if image.dtype == np.uint8:
        return np.clip(np.rint(noisy), 0, 255).astype(np.uint8)
    return np.clip(noisy, 0.0, 255.0).astype(image.dtype)


def simulate_packet_drops(
    count: int,
    packet_loss_rate: float,
    *,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
) -> np.ndarray:
    """Sample a boolean drop mask (``True`` = dropped) of length ``count``."""
    _require_non_negative_int("count", count)
    loss_rate = _require_probability("packet_loss_rate", packet_loss_rate)
    generator = _resolve_rng(rng=rng, seed=seed)
    if count == 0 or loss_rate == 0.0:
        return np.zeros(count, dtype=bool)
    if loss_rate == 1.0:
        return np.ones(count, dtype=bool)
    return np.asarray(generator.random(count) < loss_rate, dtype=bool)


def generate_outage_windows(
    start_s: float,
    end_s: float,
    config: OutageConfig,
    *,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
) -> tuple[OutageWindow, ...]:
    """Generate deterministic outage windows within ``[start_s, end_s]``."""
    start = _require_finite_float("start_s", start_s)
    end = _require_finite_float("end_s", end_s)
    if end < start:
        raise ValueError(f"end_s ({end}) must be >= start_s ({start})")
    generator = _resolve_rng(rng=rng, seed=seed)

    if config.num_outages == 0:
        return ()

    total_duration = end - start
    if total_duration <= 0.0:
        raise ValueError("Outage windows cannot fit inside a zero-duration timeline")
    if (
        not config.allow_overlap
        and config.num_outages * config.min_duration_s > total_duration + _TIMESTAMP_EPS
    ):
        raise ValueError(
            f"Requested {config.num_outages} non-overlapping outages of at least "
            f"{config.min_duration_s} s cannot fit within {total_duration} s"
        )

    windows: list[OutageWindow] = []
    max_attempts = 200
    for _ in range(config.num_outages):
        placed = False
        for _attempt in range(max_attempts):
            duration = float(generator.uniform(config.min_duration_s, config.max_duration_s))
            duration = min(duration, total_duration)
            if duration <= 0.0:
                continue
            max_start = max(start, end - duration)
            win_start = float(generator.uniform(start, max_start))
            candidate = OutageWindow(start_s=win_start, end_s=win_start + duration)
            if config.allow_overlap or not any(
                candidate.overlaps(existing) for existing in windows
            ):
                windows.append(candidate)
                placed = True
                break
        if not placed:
            raise ValueError(
                f"Requested {config.num_outages} non-overlapping outages cannot fit "
                f"within {total_duration} s after {max_attempts} attempts"
            )

    windows.sort(key=lambda w: (w.start_s, w.end_s))
    return tuple(windows)


def simulate_rf_link(
    timestamps_s: Sequence[float],
    config: RFChannelConfig,
    *,
    images: Sequence[np.ndarray] | None = None,
    outage_windows: Sequence[OutageWindow] | None = None,
) -> RFSimulationResult:
    """Simulate interval subsampling, outages, packet loss, and AWGN over a stream."""
    timestamps = _validate_timestamps(timestamps_s)
    if images is not None and len(images) != len(timestamps):
        raise ValueError(
            f"images length ({len(images)}) must match timestamps_s length ({len(timestamps)})"
        )

    tx_source_indices = subsample_indices(timestamps, config.transmission_interval_s)
    # Spawn independent RNG streams so outage schedule, drops, and AWGN do not couple.
    outage_seed, drop_seed, awgn_seed = np.random.SeedSequence(config.seed).spawn(3)
    outage_rng = np.random.default_rng(outage_seed)
    drop_rng = np.random.default_rng(drop_seed)
    awgn_rng = np.random.default_rng(awgn_seed)

    if outage_windows is not None:
        resolved_windows = tuple(sorted(outage_windows, key=lambda w: (w.start_s, w.end_s)))
    elif timestamps and config.outage.num_outages > 0:
        resolved_windows = generate_outage_windows(
            timestamps[0],
            timestamps[-1],
            config.outage,
            rng=outage_rng,
        )
    else:
        resolved_windows = ()

    drops = simulate_packet_drops(len(tx_source_indices), config.packet_loss_rate, rng=drop_rng)

    events: list[LinkFrameEvent] = []
    last_rx_frame_idx: int | None = None
    last_rx_tx_idx: int | None = None
    last_rx_ts: float | None = None

    for tx_idx, frame_idx in enumerate(tx_source_indices):
        ts = timestamps[frame_idx]
        in_outage = any(window.contains(ts) for window in resolved_windows)
        if in_outage:
            status: LinkStatus = "outage"
            packet_dropped = False
            received = False
            out_image: np.ndarray | None = None
        elif bool(drops[tx_idx]):
            status = "packet_loss"
            packet_dropped = True
            received = False
            out_image = None
        else:
            status = "received"
            packet_dropped = False
            received = True
            last_rx_frame_idx = frame_idx
            last_rx_tx_idx = tx_idx
            last_rx_ts = ts
            out_image = (
                apply_awgn(images[frame_idx], config.snr_db, rng=awgn_rng)
                if images is not None
                else None
            )

        if last_rx_tx_idx is None or last_rx_ts is None:
            frames_since: int | None = None
            elapsed_s: float | None = None
        else:
            frames_since = tx_idx - last_rx_tx_idx
            elapsed_s = float(ts - last_rx_ts)

        events.append(
            LinkFrameEvent(
                tx_index=tx_idx,
                frame_index=frame_idx,
                timestamp_s=ts,
                status=status,
                received=received,
                in_outage=in_outage,
                packet_dropped=packet_dropped,
                last_rx_frame_index=last_rx_frame_idx,
                last_rx_tx_index=last_rx_tx_idx,
                last_rx_timestamp_s=last_rx_ts,
                frames_since_last_rx=frames_since,
                elapsed_s=elapsed_s,
                snr_db=config.snr_db,
                image=out_image,
            )
        )

    return RFSimulationResult(
        config=config,
        outage_windows=resolved_windows,
        events=tuple(events),
        num_source_frames=len(timestamps),
    )


def simulate_flight_link(
    flight: FlightSequence,
    config: RFChannelConfig,
    *,
    load_images: bool = False,
    default_dt_s: float = 1.0,
) -> RFSimulationResult:
    """Simulate an RF link over a :class:`~uav_geoloc.data.FlightSequence`.

    Uses each frame's ``timestamp_s`` when available, falling back to
    ``sequence_index * default_dt_s``. When ``load_images=True``, images are
    loaded and degraded with AWGN only for frames that are successfully received.
    """
    dt = _require_positive_float("default_dt_s", default_dt_s)
    timestamps = [
        float(frame.timestamp_s)
        if frame.timestamp_s is not None
        else float(frame.sequence_index * dt)
        for frame in flight.frames
    ]
    result = simulate_rf_link(timestamps, config, images=None)
    if not load_images:
        return result

    _, _, awgn_seed = np.random.SeedSequence(config.seed).spawn(3)
    awgn_rng = np.random.default_rng(awgn_seed)
    enriched_events: list[LinkFrameEvent] = []
    for event in result.events:
        if event.received:
            frame_img = flight.frames[event.frame_index].load_image()
            degraded = apply_awgn(frame_img, config.snr_db, rng=awgn_rng)
            enriched_events.append(
                LinkFrameEvent(
                    tx_index=event.tx_index,
                    frame_index=event.frame_index,
                    timestamp_s=event.timestamp_s,
                    status=event.status,
                    received=event.received,
                    in_outage=event.in_outage,
                    packet_dropped=event.packet_dropped,
                    last_rx_frame_index=event.last_rx_frame_index,
                    last_rx_tx_index=event.last_rx_tx_index,
                    last_rx_timestamp_s=event.last_rx_timestamp_s,
                    frames_since_last_rx=event.frames_since_last_rx,
                    elapsed_s=event.elapsed_s,
                    snr_db=event.snr_db,
                    image=degraded,
                )
            )
        else:
            enriched_events.append(event)

    return RFSimulationResult(
        config=result.config,
        outage_windows=result.outage_windows,
        events=tuple(enriched_events),
        num_source_frames=result.num_source_frames,
    )


class RFLinkSimulator:
    """Reusable deterministic RF link simulator bound to an :class:`RFChannelConfig`."""

    def __init__(self, config: RFChannelConfig) -> None:
        self._config = config

    @property
    def config(self) -> RFChannelConfig:
        """Return the immutable channel configuration."""
        return self._config

    def simulate_timestamps(
        self,
        timestamps_s: Sequence[float],
        *,
        images: Sequence[np.ndarray] | None = None,
        outage_windows: Sequence[OutageWindow] | None = None,
    ) -> RFSimulationResult:
        """Simulate the configured RF link over a sequence of timestamps (and optional images)."""
        return simulate_rf_link(
            timestamps_s,
            self._config,
            images=images,
            outage_windows=outage_windows,
        )

    def simulate_flight(
        self,
        flight: FlightSequence,
        *,
        load_images: bool = False,
        default_dt_s: float = 1.0,
    ) -> RFSimulationResult:
        """Simulate the configured RF link over a sequential flight."""
        return simulate_flight_link(
            flight,
            self._config,
            load_images=load_images,
            default_dt_s=default_dt_s,
        )


def _parse_outage_config(raw: Any, label: str) -> OutageConfig:
    if raw is None:
        return OutageConfig()
    if not isinstance(raw, dict):
        raise ValueError(f"{label} must be a mapping")
    return OutageConfig(
        num_outages=_require_non_negative_int(f"{label}.num_outages", raw.get("num_outages", 0)),
        min_duration_s=_require_non_negative_float(
            f"{label}.min_duration_s", raw.get("min_duration_s", 0.0)
        ),
        max_duration_s=_require_non_negative_float(
            f"{label}.max_duration_s", raw.get("max_duration_s", 0.0)
        ),
        allow_overlap=bool(raw.get("allow_overlap", False))
        if isinstance(raw.get("allow_overlap", False), bool)
        else _raise_invalid_bool(f"{label}.allow_overlap", raw.get("allow_overlap")),
    )


def _raise_invalid_bool(label: str, value: object) -> bool:
    raise ValueError(f"{label} must be a boolean, got {value!r}")


def load_rf_sim_config(path: Path) -> RFSimSuiteConfig:
    """Load and validate a Group B RF simulation YAML configuration file."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"RF simulation config not found: {cfg_path}")

    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"RF simulation config must be a YAML mapping: {cfg_path}")

    name = str(raw.get("name", cfg_path.stem)).strip()
    seed = _require_non_negative_int("seed", raw.get("seed", 0))

    raw_intervals = raw.get("intervals_s", GROUP_B_INTERVALS_S)
    if not isinstance(raw_intervals, list | tuple) or not raw_intervals:
        raise ValueError("Config 'intervals_s' must be a non-empty list")
    intervals_s = tuple(_require_positive_float("intervals_s", v) for v in raw_intervals)

    raw_snrs = raw.get("snr_levels_db", GROUP_B_SNR_DB)
    if not isinstance(raw_snrs, list | tuple) or not raw_snrs:
        raise ValueError("Config 'snr_levels_db' must be a non-empty list")
    snr_levels_db = tuple(
        None if v is None else _require_finite_float("snr_levels_db", v) for v in raw_snrs
    )

    raw_loss = raw.get("packet_loss_rates", (0.0,))
    if not isinstance(raw_loss, list | tuple) or not raw_loss:
        raise ValueError("Config 'packet_loss_rates' must be a non-empty list")
    packet_loss_rates = tuple(_require_probability("packet_loss_rates", v) for v in raw_loss)

    outage_defaults = _parse_outage_config(raw.get("outage_defaults"), "outage_defaults")

    raw_conditions = raw.get("conditions")
    if not isinstance(raw_conditions, list) or not raw_conditions:
        raise ValueError("Config 'conditions' must be a non-empty list")

    conditions: list[RFChannelConfig] = []
    for idx, entry in enumerate(raw_conditions):
        if not isinstance(entry, dict):
            raise ValueError(f"conditions[{idx}] must be a mapping")
        if "name" not in entry or not isinstance(entry["name"], str):
            raise ValueError(f"conditions[{idx}] must define a string 'name'")
        snr_raw = entry.get("snr_db")
        snr_val = (
            None if snr_raw is None else _require_finite_float(f"conditions[{idx}].snr_db", snr_raw)
        )
        cond_seed = (
            seed
            if "seed" not in entry or entry["seed"] is None
            else _require_non_negative_int(f"conditions[{idx}].seed", entry["seed"])
        )
        outage_cfg = _parse_outage_config(entry.get("outage"), f"conditions[{idx}].outage")
        conditions.append(
            RFChannelConfig(
                name=entry["name"],
                transmission_interval_s=_require_positive_float(
                    f"conditions[{idx}].transmission_interval_s",
                    entry.get("transmission_interval_s", 1.0),
                ),
                snr_db=snr_val,
                packet_loss_rate=_require_probability(
                    f"conditions[{idx}].packet_loss_rate",
                    entry.get("packet_loss_rate", 0.0),
                ),
                outage=outage_cfg,
                seed=cond_seed,
            )
        )

    return RFSimSuiteConfig(
        name=name,
        seed=seed,
        intervals_s=intervals_s,
        snr_levels_db=snr_levels_db,
        packet_loss_rates=packet_loss_rates,
        outage_defaults=outage_defaults,
        conditions=tuple(conditions),
    )


__all__ = [
    "GROUP_B_INTERVALS_S",
    "GROUP_B_SNR_DB",
    "LinkFrameEvent",
    "LinkStatus",
    "OutageConfig",
    "OutageWindow",
    "RFChannelConfig",
    "RFLinkSimulator",
    "RFSimSuiteConfig",
    "RFSimulationResult",
    "apply_awgn",
    "awgn_noise_sigma",
    "generate_outage_windows",
    "load_rf_sim_config",
    "measure_snr_db",
    "simulate_flight_link",
    "simulate_packet_drops",
    "simulate_rf_link",
    "subsample_indices",
]
