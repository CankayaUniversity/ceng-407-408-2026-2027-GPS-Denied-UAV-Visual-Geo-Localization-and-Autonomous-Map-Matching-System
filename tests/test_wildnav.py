"""Offline tests for the WildNav baseline and the baseline runner."""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from uav_geoloc.baselines import BaselineMap, BaselineQuery, default_registry
from uav_geoloc.baselines.homography import pose_from_homography
from uav_geoloc.baselines.runner import (
    evaluate_baseline,
    query_from_flight_frame,
    run_baseline_experiment,
)
from uav_geoloc.baselines.wildnav import WildNavBaseline, WildNavConfig, _outline_centroid
from uav_geoloc.config import ConditionConfig, DatasetConfig
from uav_geoloc.data import CameraMetadata, FlightFrame
from uav_geoloc.datasets import DatasetScene, load_dataset
from uav_geoloc.evaluation import mcnemar_test, wilcoxon_signed_rank_test
from uav_geoloc.matching import LocalMatchResult
from uav_geoloc.query_conditions import iter_perturbed_queries
from uav_geoloc.synthetic import make_world
from uav_geoloc.tiling import make_tiles

REPO_ROOT = Path(__file__).resolve().parents[1]
E0, N0 = 500_000.0, 4_400_000.0
FRAME = 100  # query side in pixels
FOV = 90.0


@pytest.fixture(scope="module")
def reference() -> BaselineMap:
    transform = (1.0, 0.0, E0, 0.0, -1.0, N0)
    return BaselineMap(
        make_world(300, seed=5), transform, tuple(make_tiles(300, 300, 200, transform))
    )


def _query(reference: BaselineMap, **changes: object) -> BaselineQuery:
    image = np.random.default_rng(0).integers(0, 255, (FRAME, FRAME, 3)).astype(np.uint8)
    values: dict[str, object] = {
        "image": image,
        "heading_deg": 0.0,
        "altitude_m": 999.0,  # WildNav must not use telemetry altitude
        "fov_deg": FOV,
        "map": reference,
    }
    return BaselineQuery(**{**values, **changes})  # type: ignore[arg-type]


def _similarity(scale: float, clockwise_deg: float, centre: tuple[float, float]) -> np.ndarray:
    """Homography taking the frame centre to ``centre``, turned clockwise on screen."""
    angle = math.radians(clockwise_deg)
    linear = scale * np.array(
        [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]]
    )
    middle = np.full(2, (FRAME - 1) / 2.0)
    matrix = np.eye(3)
    matrix[:2, :2] = linear
    matrix[:2, 2] = np.array(centre) - linear @ middle
    return matrix


class StubMatcher:
    """Returns scripted correspondences per map tile, recognized by its pixels."""

    def __init__(self, reference: BaselineMap, script: dict[int, LocalMatchResult]) -> None:
        self._script = [(reference.crop(reference.tiles[i]), m) for i, m in script.items()]
        self.calls = 0

    def match(self, query_rgb: np.ndarray, tile_rgb: np.ndarray) -> LocalMatchResult:
        self.calls += 1
        for crop, matches in self._script:
            if np.array_equal(crop, tile_rgb):
                return matches
        return LocalMatchResult(np.empty((0, 2)), np.empty((0, 2)))


def _matches(homography: np.ndarray, count: int, outliers: int = 0) -> LocalMatchResult:
    rng = np.random.default_rng(count)
    src = rng.uniform(0, FRAME - 1, (count + outliers, 2))
    dst = src @ homography[:2, :2].T + homography[:2, 2]
    dst[count:] = rng.uniform(0, 199, (outliers, 2))
    return LocalMatchResult(src, dst)


CONFIG = WildNavConfig(resize_max_px=None)


def test_exact_4dof_pose(reference: BaselineMap) -> None:
    # Tile 3 starts at (100, 100). Frame centre at tile pixel (60, 80), 1.5 map px per frame px.
    tile = reference.tiles[3]
    assert (tile.col, tile.row) == (100, 100)
    matcher = StubMatcher(reference, {3: _matches(_similarity(1.5, 20.0, (60.0, 80.0)), 30)})
    result = WildNavBaseline(matcher, config=CONFIG).localize(_query(reference, heading_deg=350.0))
    assert matcher.calls == len(reference.tiles)
    assert result.accepted
    assert result.x == pytest.approx(E0 + 160.5, abs=1e-3)
    assert result.y == pytest.approx(N0 - 180.5, abs=1e-3)
    assert result.heading_deg == pytest.approx(10.0, abs=1e-3)
    # 100 px * 1.5 m = 150 m footprint, and altitude is half of that at a 90 deg FOV.
    assert result.altitude_m == pytest.approx(75.0, abs=1e-3)
    assert (result.match_count, result.inlier_count) == (30, 30)


def test_picks_most_matches_even_with_fewer_inliers(reference: BaselineMap) -> None:
    clean = _matches(_similarity(1.0, 0.0, (100.0, 100.0)), 30)
    noisy = _matches(_similarity(1.0, 0.0, (100.0, 100.0)), 20, outliers=20)
    matcher = StubMatcher(reference, {0: clean, 3: noisy})
    result = WildNavBaseline(matcher, config=CONFIG).localize(_query(reference))
    assert result.match_count == 40
    assert result.x == pytest.approx(E0 + 200.5, abs=1e-2)
    assert result.accepted  # low inlier ratio is reported, never used to reject
    assert result.confidence == pytest.approx(result.inlier_count / 40)  # type: ignore[operator]


def test_rejections(reference: BaselineMap) -> None:
    def run(matches: LocalMatchResult, **changes: object):
        adapter = WildNavBaseline(StubMatcher(reference, {0: matches}), config=CONFIG)
        return adapter.localize(_query(reference, **changes))

    few = run(_matches(np.eye(3), 3))
    assert (few.accepted, few.message) == (False, "not matched")
    assert few.x is None
    outside = run(_matches(_similarity(1.0, 0.0, (-20.0, 100.0)), 20))
    assert not outside.accepted
    assert "outside" in outside.message
    collinear = LocalMatchResult(np.arange(20.0).reshape(10, 2), np.arange(20.0).reshape(10, 2))
    assert not run(collinear).accepted
    good = _matches(_similarity(1.0, 0.0, (100.0, 100.0)), 20)
    assert not run(good, prior_xy=(0.0, 0.0), search_radius_m=1.0).accepted


def test_resizing_does_not_shift_the_pose(reference: BaselineMap) -> None:
    truth = _similarity(1.0, 0.0, (90.0, 110.0))
    crop = reference.crop(reference.tiles[0])

    class ResizedMatcher:
        """Answers in resized pixels: frame 100 -> 400 px, tile 200 -> 400 px."""

        def match(self, query_rgb: np.ndarray, tile_rgb: np.ndarray) -> LocalMatchResult:
            assert query_rgb.shape == tile_rgb.shape == (400, 400, 3)
            native = _matches(truth, 20)
            if abs(tile_rgb.mean() - crop.mean()) > 0.2:
                return LocalMatchResult(np.empty((0, 2)), np.empty((0, 2)))
            return LocalMatchResult(
                (native.query_pts + 0.5) * 4.0 - 0.5, (native.tile_pts + 0.5) * 2.0 - 0.5
            )

    result = WildNavBaseline(ResizedMatcher(), config=WildNavConfig(resize_max_px=400)).localize(
        _query(reference)
    )
    assert result.x == pytest.approx(E0 + 90.5, abs=1e-3)
    assert result.y == pytest.approx(N0 - 110.5, abs=1e-3)


def test_homography_helpers_exact_values() -> None:
    square = np.array([[0.0, 0.0], [0.0, 2.0], [4.0, 2.0], [4.0, 0.0]])
    centroid = _outline_centroid(square)
    assert centroid is not None
    assert centroid == pytest.approx([2.0, 1.0])
    assert _outline_centroid(np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])) is None

    transform = (0.5, 0.0, 100.0, 0.0, -0.5, 200.0)
    pose = pose_from_homography(np.eye(3), (11, 21), transform, offset_px=(4.0, 6.0))
    assert pose is not None
    # Centre pixel (10, 5) plus the offset and half a pixel, at 0.5 m per pixel.
    assert (pose.x, pose.y) == pytest.approx((100.0 + 14.5 * 0.5, 200.0 - 11.5 * 0.5))
    assert (pose.residual_heading_deg, pose.metres_per_pixel) == pytest.approx((0.0, 0.5))
    assert not pose.mirrored
    flipped = pose_from_homography(np.diag([-1.0, 1.0, 1.0]), (11, 21), transform)
    assert flipped is not None
    assert flipped.mirrored
    assert pose_from_homography(np.diag([1.0, 1.0, -1.0]), (11, 21), transform) is None


@pytest.mark.parametrize(
    "bad", [{"resize_max_px": 0}, {"min_matches": 3}, {"ransac_threshold_px": 0.0}]
)
def test_config_validation(bad: dict[str, float]) -> None:
    with pytest.raises(ValueError, match=r".+"):
        WildNavConfig(**bad)  # type: ignore[arg-type]


def test_registry_creates_wildnav_without_loading_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("uav_geoloc.baselines.base.find_spec", lambda name: object())
    adapter = default_registry().create("wildnav", min_matches=6)
    assert isinstance(adapter, WildNavBaseline)
    assert adapter.config == WildNavConfig(resize_max_px=800, min_matches=6)
    assert "lightglue" not in sys.modules


# ---------- runner ----------


@pytest.fixture(scope="module")
def scene() -> DatasetScene:
    cfg = DatasetConfig(name="synthetic", map_size=500, num_frames=4)
    return load_dataset(cfg, data_dir=Path("unused"), seed=0)


CONDITIONS = (
    ConditionConfig(name="ideal"),
    ConditionConfig(name="hard", heading_error_deg=10.0, noise_sigma=5.0, search_radius_m=100.0),
)


def test_conditions_give_every_method_identical_frames(scene: DatasetScene) -> None:
    first = list(iter_perturbed_queries(scene, CONDITIONS[1], seed=3))
    second = list(iter_perturbed_queries(scene, CONDITIONS[1], seed=3))
    for a, b in zip(first, second, strict=True):
        assert np.array_equal(a.image, b.image)
        assert (a.heading_deg, a.prior_xy) == (b.heading_deg, b.prior_xy)
        assert abs(a.heading_deg - a.truth.heading_deg) == pytest.approx(10.0)


def test_paired_comparison_of_two_baselines(scene: DatasetScene) -> None:
    registry = default_registry()
    wildnav = registry.create("wildnav_sift", resize_max_px=None)
    ours = evaluate_baseline(wildnav, scene, CONDITIONS, seed=0)
    stub = evaluate_baseline(registry.create("stub_baseline"), scene, CONDITIONS, seed=0)
    assert len(ours) == len(stub) == 8
    assert [(r.condition, r.frame_id, r.truth_x) for r in ours] == [
        (r.condition, r.frame_id, r.truth_x) for r in stub
    ]
    errors = [r.position_error_m for r in ours]
    assert all(e is not None and e < 5.0 for e in errors), errors
    assert all(r.heading_error_deg is not None and r.heading_error_deg < 2.0 for r in ours)

    def hits(records: list) -> list[bool]:
        return [r.position_error_m is not None and r.position_error_m <= 5.0 for r in records]

    assert 0.0 <= mcnemar_test(hits(ours), hits(stub)).p_value_chi2_cc <= 1.0
    stub_errors = [r.position_error_m for r in stub]
    assert 0.0 <= wilcoxon_signed_rank_test(errors, stub_errors).p_value <= 1.0


def _config(tmp_path: Path, **replacements: str) -> Path:
    text = (REPO_ROOT / "configs" / "wildnav_synthetic.yaml").read_text(encoding="utf-8")
    for old, new in {"map_size: 800": "map_size: 500", "num_frames: 8": "num_frames: 2"}.items():
        assert old in text
        text = text.replace(old, new)
    for old, new in replacements.items():
        text = text.replace(old.replace("__", ": "), new)
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_results_json_is_reproducible(tmp_path: Path) -> None:
    config = _config(tmp_path)
    payloads = []
    for name in ("a", "b"):
        path = run_baseline_experiment(
            config, data_dir=tmp_path, artifacts_dir=tmp_path / "out", run_name=name
        )
        assert path == tmp_path / "out" / name / "results.json"
        payloads.append(json.loads(path.read_text(encoding="utf-8")))
    first = payloads[0]
    assert first["baseline"]["spec"]["id"] == "wildnav_sift"
    assert first["baseline"]["options"] == {"resize_max_px": None}
    assert first["config"]["seed"] == first["seed"] == 0
    assert first["commit_hash"]
    assert [m["condition"] for m in first["metrics"]] == ["ideal", "heading_10", "ideal_R100m"]
    assert len(first["records"]) == 6
    needed = {"pred_x", "pred_y", "pred_heading_deg", "pred_altitude_m", "runtime_s", "accepted"}
    assert needed <= set(first["records"][0])
    for payload in payloads:
        for record in payload["records"]:
            del record["runtime_s"]
    assert payloads[0]["records"] == payloads[1]["records"]


def test_runner_guards_test_split_and_config(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="test"):
        run_baseline_experiment(
            _config(tmp_path, split__dev="split: test"), data_dir=tmp_path, artifacts_dir=tmp_path
        )
    with pytest.raises(ValueError, match="'baseline' mapping"):
        run_baseline_experiment(
            REPO_ROOT / "configs" / "synthetic.yaml", data_dir=tmp_path, artifacts_dir=tmp_path
        )


def test_flight_frame_becomes_a_query(reference: BaselineMap, tmp_path: Path) -> None:
    import cv2

    image = np.zeros((6, 8, 3), dtype=np.uint8)
    image[..., 0] = 200
    path = tmp_path / "frame.png"
    assert cv2.imwrite(str(path), image[..., ::-1])
    frame = FlightFrame(
        frame_id="f0",
        flight_id="flight",
        sequence_index=0,
        image_path=path,
        x=E0,
        y=N0,
        epsg=32636,
        heading_deg=30.0,
        altitude_m=80.0,
        camera=CameraMetadata(model="cam", fov_deg=70.0),
        terrain="urban",
    )
    query = query_from_flight_frame(frame, reference)
    assert np.array_equal(query.image, image)
    assert (query.heading_deg, query.altitude_m, query.fov_deg) == (30.0, 80.0, 70.0)
    other = BaselineMap(reference.image, reference.transform, reference.tiles, epsg=32635)
    with pytest.raises(ValueError, match="EPSG"):
        query_from_flight_frame(frame, other)
