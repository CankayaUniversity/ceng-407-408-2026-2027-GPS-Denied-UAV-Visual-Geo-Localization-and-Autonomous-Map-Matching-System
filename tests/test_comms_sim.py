"""Exact-value offline unit tests for the Group B RF link simulator."""

from __future__ import annotations

import itertools
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from uav_geoloc.comms_sim import (
    GROUP_B_INTERVALS_S,
    GROUP_B_SNR_DB,
    OutageConfig,
    OutageWindow,
    RFChannelConfig,
    RFLinkSimulator,
    apply_awgn,
    awgn_noise_sigma,
    generate_outage_windows,
    load_rf_sim_config,
    measure_snr_db,
    simulate_flight_link,
    simulate_packet_drops,
    simulate_rf_link,
    subsample_indices,
)
from uav_geoloc.confidence import compute_outage_radius
from uav_geoloc.data import CameraMetadata, FlightFrame, FlightSequence
from uav_geoloc.retrieval import expand_radius

REPO_ROOT = Path(__file__).resolve().parents[1]
GROUP_B_CONFIG_PATH = REPO_ROOT / "configs" / "group_b_rf_sim.yaml"


def _make_flight(
    num_frames: int = 21, dt_s: float = 1.0, *, with_timestamps: bool = True
) -> FlightSequence:
    camera = CameraMetadata(model="test-cam", fov_deg=70.0)
    frames = tuple(
        FlightFrame(
            frame_id=f"f{i:03d}",
            flight_id="test_flight",
            sequence_index=i,
            image_path=Path(f"fake_{i:03d}.png"),
            x=500000.0 + i * 5.0,
            y=4400000.0,
            epsg=32636,
            heading_deg=0.0,
            altitude_m=80.0,
            camera=camera,
            terrain="rural",
            timestamp_s=float(i * dt_s) if with_timestamps else None,
            split="val",
            region_id="reg_a",
        )
        for i in range(num_frames)
    )
    return FlightSequence(
        flight_id="test_flight",
        region_id="reg_a",
        split="val",
        terrain="rural",
        epsg=32636,
        frames=frames,
        satellite_map_paths=(Path("fake_sat.tif"),),
    )


class TestSubsampling:
    @pytest.mark.parametrize(
        ("interval_s", "expected_indices"),
        [
            (1.0, list(range(21))),
            (5.0, [0, 5, 10, 15, 20]),
            (10.0, [0, 10, 20]),
        ],
    )
    def test_group_b_intervals_exact_indices_and_timestamps(
        self, interval_s: float, expected_indices: list[int]
    ) -> None:
        timestamps = [float(i) for i in range(21)]
        indices = subsample_indices(timestamps, interval_s)
        assert indices == expected_indices
        assert [timestamps[i] for i in indices] == [float(i) for i in expected_indices]

    def test_irregular_timestamps_and_float_rounding(self) -> None:
        # 0.1 + 0.2 = 0.30000000000000004 in IEEE 754; test exact 0.2 step tolerance
        timestamps = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
        assert subsample_indices(timestamps, 0.2) == [0, 2, 4, 6]

        irregular = [0.0, 2.0, 4.9, 5.1, 8.0, 10.2]
        assert subsample_indices(irregular, 5.0) == [0, 3, 5]

    def test_empty_and_single_frame(self) -> None:
        assert subsample_indices([], 1.0) == []
        assert subsample_indices([12.5], 5.0) == [0]

    @pytest.mark.parametrize("bad_interval", [0.0, -1.0, math.nan, math.inf, True])
    def test_invalid_interval_rejected(self, bad_interval: float) -> None:
        with pytest.raises(ValueError, match="interval"):
            subsample_indices([0.0, 1.0], bad_interval)

    def test_non_monotonic_or_non_finite_timestamps_rejected(self) -> None:
        with pytest.raises(ValueError, match="non-decreasing"):
            subsample_indices([0.0, 2.0, 1.0], 1.0)
        with pytest.raises(ValueError, match="finite"):
            subsample_indices([0.0, math.nan], 1.0)


class TestAWGN:
    @pytest.mark.parametrize("target_snr_db", GROUP_B_SNR_DB)
    def test_analytical_noise_sigma(self, target_snr_db: float) -> None:
        image = np.full((16, 16, 3), 120, dtype=np.uint8)
        expected_sigma = 120.0 / (10.0 ** (target_snr_db / 20.0))
        assert awgn_noise_sigma(image, target_snr_db) == pytest.approx(expected_sigma, rel=1e-12)

    @pytest.mark.parametrize("target_snr_db", [20.0, 10.0, 0.0])
    def test_unclipped_awgn_hits_target_snr_tightly(self, target_snr_db: float) -> None:
        rng = np.random.default_rng(123)
        clean = np.full((256, 256, 3), 128, dtype=np.uint8)
        noisy = apply_awgn(clean, target_snr_db, rng=rng, clip=False)
        assert noisy.dtype == np.float64
        measured = measure_snr_db(clean, noisy)
        assert measured == pytest.approx(target_snr_db, abs=0.05)

    @pytest.mark.parametrize("target_snr_db", [20.0, 10.0])
    def test_uint8_clipped_awgn_hits_target_snr(self, target_snr_db: float) -> None:
        clean = np.full((256, 256, 3), 128, dtype=np.uint8)
        noisy = apply_awgn(clean, target_snr_db, seed=7, clip=True)
        assert noisy.dtype == np.uint8
        assert noisy.shape == clean.shape
        measured = measure_snr_db(clean, noisy)
        assert measured == pytest.approx(target_snr_db, abs=0.1)

    def test_uint8_0db_clips_deterministically_to_byte_range(self) -> None:
        clean = np.full((256, 256, 3), 128, dtype=np.uint8)
        noisy_a = apply_awgn(clean, 0.0, seed=99, clip=True)
        noisy_b = apply_awgn(clean, 0.0, seed=99, clip=True)
        assert noisy_a.dtype == np.uint8
        np.testing.assert_array_equal(noisy_a, noisy_b)
        assert noisy_a.min() == 0
        assert noisy_a.max() == 255
        # Verify clipping truncates Gaussian tails so post-clip variance < pre-clip variance
        raw = apply_awgn(clean, 0.0, seed=99, clip=False)
        assert measure_snr_db(clean, raw) == pytest.approx(0.0, abs=0.05)
        assert measure_snr_db(clean, noisy_a) > measure_snr_db(clean, raw)

    def test_snr_none_returns_clean_copy(self) -> None:
        clean = np.arange(3 * 4 * 3, dtype=np.uint8).reshape(3, 4, 3)
        out = apply_awgn(clean, None, seed=0)
        np.testing.assert_array_equal(out, clean)
        assert out is not clean
        assert measure_snr_db(clean, out) == math.inf

    def test_all_zero_image_stays_zero_without_nan(self) -> None:
        black = np.zeros((8, 8, 3), dtype=np.uint8)
        assert awgn_noise_sigma(black, 10.0) == 0.0
        out = apply_awgn(black, 0.0, seed=5)
        np.testing.assert_array_equal(out, black)
        assert measure_snr_db(black, np.ones_like(black)) == -math.inf

    def test_awgn_validation(self) -> None:
        with pytest.raises(ValueError, match=r"\(H, W, 3\)"):
            apply_awgn(np.zeros((8, 8), dtype=np.uint8), 10.0)
        with pytest.raises(ValueError, match="snr_db"):
            apply_awgn(np.zeros((8, 8, 3), dtype=np.uint8), math.nan)
        with pytest.raises(ValueError, match="both"):
            apply_awgn(
                np.zeros((4, 4, 3), dtype=np.uint8),
                10.0,
                rng=np.random.default_rng(0),
                seed=0,
            )


class TestPacketLoss:
    def test_zero_and_full_loss_rates(self) -> None:
        assert not simulate_packet_drops(50, 0.0, seed=1).any()
        assert simulate_packet_drops(50, 1.0, seed=1).all()
        assert simulate_packet_drops(0, 0.5, seed=1).shape == (0,)

    def test_fixed_seed_reproducible_and_within_rate_bounds(self) -> None:
        drops_a = simulate_packet_drops(10_000, 0.15, seed=42)
        drops_b = simulate_packet_drops(10_000, 0.15, seed=42)
        np.testing.assert_array_equal(drops_a, drops_b)
        rate = float(drops_a.mean())
        # 5-sigma binomial bound around p=0.15, n=10000: sqrt(0.15*0.85/10000)*5 = 0.01785
        assert abs(rate - 0.15) < 0.02

    @pytest.mark.parametrize("bad_rate", [-0.01, 1.01, math.nan, math.inf, True])
    def test_invalid_loss_rate_rejected(self, bad_rate: float) -> None:
        with pytest.raises(ValueError, match="packet_loss_rate"):
            simulate_packet_drops(10, bad_rate, seed=0)


class TestOutagesAndTracking:
    def test_outage_window_contains_half_open_interval(self) -> None:
        window = OutageWindow(start_s=10.0, end_s=15.0)
        assert window.duration_s == pytest.approx(5.0)
        assert not window.contains(9.999)
        assert window.contains(10.0)
        assert window.contains(14.999)
        assert not window.contains(15.0)

    def test_generate_outage_windows_deterministic_non_overlapping(self) -> None:
        cfg = OutageConfig(num_outages=3, min_duration_s=5.0, max_duration_s=10.0)
        w1 = generate_outage_windows(0.0, 100.0, cfg, seed=11)
        w2 = generate_outage_windows(0.0, 100.0, cfg, seed=11)
        assert w1 == w2
        assert len(w1) == 3
        for window in w1:
            assert 0.0 <= window.start_s < window.end_s <= 100.0
            assert 5.0 - 1e-9 <= window.duration_s <= 10.0 + 1e-9
        # Strictly sorted and non-overlapping
        for prev, curr in itertools.pairwise(w1):
            assert prev.end_s <= curr.start_s

    def test_generate_zero_outages_and_impossible_packing(self) -> None:
        assert generate_outage_windows(0.0, 50.0, OutageConfig(), seed=0) == ()
        impossible = OutageConfig(num_outages=5, min_duration_s=10.0, max_duration_s=10.0)
        with pytest.raises(ValueError, match="cannot fit"):
            generate_outage_windows(0.0, 30.0, impossible, seed=0)

    def test_tracking_normal_drop_outage_and_pipeline_integration(self) -> None:
        timestamps = [float(i) for i in range(10)]
        images = [np.full((8, 8, 3), 100 + i * 5, dtype=np.uint8) for i in range(10)]
        # Outage covers t in [3.0, 6.0) -> frames 3, 4, 5
        windows = (OutageWindow(start_s=3.0, end_s=6.0),)
        cfg = RFChannelConfig(
            name="test",
            transmission_interval_s=1.0,
            snr_db=None,
            packet_loss_rate=0.0,
            seed=0,
        )
        result = simulate_rf_link(timestamps, cfg, images=images, outage_windows=windows)
        assert result.num_source_frames == 10
        assert result.num_transmitted == 10
        assert result.num_outage == 3
        assert result.num_received == 7
        assert result.num_packet_loss == 0
        assert result.subsampled_indices == list(range(10))
        assert result.max_elapsed_s == pytest.approx(3.0)

        # Verify exact per-frame tracking across outage window [3, 6)
        expected_status = [
            "received",
            "received",
            "received",
            "outage",
            "outage",
            "outage",
            "received",
            "received",
            "received",
            "received",
        ]
        expected_frames_since = [0, 0, 0, 1, 2, 3, 0, 0, 0, 0]
        expected_elapsed = [0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 0.0]
        expected_last_rx = [0, 1, 2, 2, 2, 2, 6, 7, 8, 9]

        for event, status, since, elapsed, last_rx in zip(
            result.events,
            expected_status,
            expected_frames_since,
            expected_elapsed,
            expected_last_rx,
            strict=True,
        ):
            assert event.status == status
            assert event.received == (status == "received")
            assert event.frames_since_last_rx == since
            assert event.elapsed_s == pytest.approx(elapsed)
            assert event.last_rx_frame_index == last_rx
            if status == "received":
                assert event.image is not None
            else:
                assert event.image is None

        # Directly plug outage event at t=5.0 into Stage 2 expand_radius and Stage 5 outage radius
        outage_ev = result.events[5]
        assert outage_ev.frames_since_last_rx == 3
        assert outage_ev.elapsed_s == pytest.approx(3.0)
        radius = expand_radius(
            base_radius_m=100.0,
            frames_since_fix=outage_ev.frames_since_last_rx,
            transmission_interval_s=cfg.transmission_interval_s,
            max_speed_mps=12.0,
        )
        assert radius == pytest.approx(136.0)
        outage_radius = compute_outage_radius(
            last_error_radius_m=15.0,
            elapsed_s=outage_ev.elapsed_s,
            k_speed_mps=8.0,
        )
        assert outage_radius == pytest.approx(39.0)

    def test_first_frame_outage_leaves_prior_none_until_recovery(self) -> None:
        timestamps = [0.0, 5.0, 10.0, 15.0]
        cfg = RFChannelConfig(transmission_interval_s=5.0, snr_db=None, seed=0)
        result = simulate_rf_link(
            timestamps,
            cfg,
            outage_windows=(OutageWindow(start_s=0.0, end_s=6.0),),
        )
        assert [e.status for e in result.events] == ["outage", "outage", "received", "received"]
        assert result.events[0].last_rx_frame_index is None
        assert result.events[0].elapsed_s is None
        assert result.events[0].frames_since_last_rx is None
        assert result.events[1].elapsed_s is None
        assert result.events[2].last_rx_frame_index == 2
        assert result.events[2].elapsed_s == pytest.approx(0.0)
        assert result.events[2].frames_since_last_rx == 0

    def test_packet_loss_increments_elapsed_and_resets_on_rx(self) -> None:
        timestamps = [0.0, 10.0, 20.0, 30.0]
        cfg = RFChannelConfig(
            transmission_interval_s=10.0,
            snr_db=None,
            packet_loss_rate=0.5,
            seed=3,
        )
        result = simulate_rf_link(timestamps, cfg)
        assert result.num_transmitted == 4
        assert result.num_outage == 0
        assert result.num_received + result.num_packet_loss == 4
        # Check exact invariant on every event
        last_rx_tx: int | None = None
        last_rx_ts: float | None = None
        for event in result.events:
            if event.received:
                last_rx_tx = event.tx_index
                last_rx_ts = event.timestamp_s
                assert event.frames_since_last_rx == 0
                assert event.elapsed_s == pytest.approx(0.0)
                assert event.packet_dropped is False
            else:
                assert event.status == "packet_loss"
                assert event.packet_dropped is True
                if last_rx_tx is None or last_rx_ts is None:
                    assert event.frames_since_last_rx is None
                    assert event.elapsed_s is None
                else:
                    assert event.frames_since_last_rx == event.tx_index - last_rx_tx
                    assert event.elapsed_s == pytest.approx(event.timestamp_s - last_rx_ts)

    def test_simulate_flight_link_and_simulator_class(self) -> None:
        flight = _make_flight(num_frames=21, dt_s=1.0, with_timestamps=True)
        cfg = RFChannelConfig(
            name="interval5_outage",
            transmission_interval_s=5.0,
            snr_db=20.0,
            packet_loss_rate=0.0,
            outage=OutageConfig(num_outages=1, min_duration_s=5.0, max_duration_s=5.0),
            seed=7,
        )
        sim = RFLinkSimulator(cfg)
        res_a = sim.simulate_flight(flight, load_images=False)
        res_b = simulate_flight_link(flight, cfg, load_images=False)
        assert res_a == res_b
        assert res_a.subsampled_indices == [0, 5, 10, 15, 20]
        assert len(res_a.received_events) == res_a.num_received
        assert res_a.empirical_loss_rate == pytest.approx(
            (res_a.num_packet_loss + res_a.num_outage) / res_a.num_transmitted
        )
        assert sim.simulate_timestamps([0.0, 5.0, 10.0], outage_windows=()).num_received == 3

        # Fallback when frame timestamps are None
        no_ts_flight = _make_flight(num_frames=11, dt_s=1.0, with_timestamps=False)
        res_no_ts = simulate_flight_link(
            no_ts_flight,
            RFChannelConfig(transmission_interval_s=5.0, snr_db=None),
            default_dt_s=1.0,
        )
        assert res_no_ts.subsampled_indices == [0, 5, 10]
        assert [e.timestamp_s for e in res_no_ts.events] == [0.0, 5.0, 10.0]

    def test_simulate_flight_link_load_images(self, monkeypatch: pytest.MonkeyPatch) -> None:
        flight = _make_flight(num_frames=6, dt_s=1.0, with_timestamps=True)
        dummy = np.full((8, 8, 3), 120, dtype=np.uint8)
        monkeypatch.setattr(FlightFrame, "load_image", lambda self: dummy)
        cfg = RFChannelConfig(
            transmission_interval_s=2.0,
            snr_db=20.0,
            packet_loss_rate=0.0,
            outage=OutageConfig(),
            seed=5,
        )
        res = simulate_flight_link(flight, cfg, load_images=True)
        assert res.subsampled_indices == [0, 2, 4]
        assert all(ev.image is not None and ev.image.dtype == np.uint8 for ev in res.events)


class TestConfigLoading:
    def test_repo_group_b_config_loads_cleanly(self) -> None:
        suite = load_rf_sim_config(GROUP_B_CONFIG_PATH)
        assert suite.name == "group-b-rf-sim"
        assert suite.intervals_s == GROUP_B_INTERVALS_S
        assert suite.snr_levels_db == GROUP_B_SNR_DB
        assert len(suite.conditions) >= 8
        condition_names = {c.name for c in suite.conditions}
        assert {"interval_1s_clean", "interval_5s_clean", "interval_10s_clean"} <= condition_names
        assert {"snr_20db", "snr_10db", "snr_0db"} <= condition_names
        assert "outage_nominal" in condition_names

    @pytest.mark.parametrize(
        ("override", "expected_match"),
        [
            ({"seed": -1}, "seed"),
            ({"seed": True}, "seed"),
            ({"intervals_s": [0.0]}, "intervals_s"),
            ({"intervals_s": [1.0, -5.0]}, "intervals_s"),
            ({"snr_levels_db": [float("nan")]}, "snr_levels_db"),
            ({"packet_loss_rates": [1.2]}, "packet_loss_rates"),
            ({"packet_loss_rates": [-0.1]}, "packet_loss_rates"),
            ({"conditions": []}, "conditions"),
            ({"conditions": [{"name": "bad", "transmission_interval_s": 0.0}]}, "interval"),
            ({"conditions": [{"name": "bad", "snr_db": float("inf")}]}, "snr_db"),
            ({"conditions": [{"name": "bad", "packet_loss_rate": 1.5}]}, "packet_loss_rate"),
            ({"conditions": [{"name": "bad", "seed": -3}]}, "seed"),
            (
                {
                    "conditions": [
                        {
                            "name": "bad_outage",
                            "outage": {
                                "num_outages": 1,
                                "min_duration_s": 5.0,
                                "max_duration_s": 2.0,
                            },
                        }
                    ]
                },
                "max_duration_s",
            ),
            (
                {
                    "conditions": [
                        {
                            "name": "zero_dur_outage",
                            "outage": {
                                "num_outages": 1,
                                "min_duration_s": 0.0,
                                "max_duration_s": 0.0,
                            },
                        }
                    ]
                },
                "max_duration_s",
            ),
        ],
    )
    def test_invalid_yaml_config_rejected(
        self, tmp_path: Path, override: dict[str, object], expected_match: str
    ) -> None:
        base: dict[str, object] = {
            "name": "test-suite",
            "seed": 0,
            "intervals_s": [1.0, 5.0, 10.0],
            "snr_levels_db": [20.0, 10.0, 0.0],
            "packet_loss_rates": [0.0, 0.1],
            "conditions": [
                {
                    "name": "nominal",
                    "transmission_interval_s": 1.0,
                    "snr_db": 20.0,
                    "packet_loss_rate": 0.0,
                }
            ],
        }
        base.update(override)
        cfg_path = tmp_path / "bad_rf.yaml"
        cfg_path.write_text(yaml.safe_dump(base), encoding="utf-8")
        with pytest.raises(ValueError, match=expected_match):
            load_rf_sim_config(cfg_path)

    def test_missing_config_raises_file_not_found(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_rf_sim_config(tmp_path / "does_not_exist.yaml")
