"""Offline tests for Drive sync: split guards, layout normalization, .env and mount mode."""

import importlib.util
import sys
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from uav_geoloc.config import resolve_paths
from uav_geoloc.data import TestSplitAccessError, load_split_manifest
from uav_geoloc.datasets.drive_sync import (
    DriveFile,
    GdownDownloader,
    SyncSelection,
    classify_path,
    map_mounted_drive,
    region_splits,
    sync_from_drive,
)
from uav_geoloc.datasets.uav_visloc import DEFAULT_MANIFEST_PATH
from uav_geoloc.feature_cache import FeatureCacheKey
from uav_geoloc.gcs_ui.sources import DataSourceRegistry

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = load_split_manifest(DEFAULT_MANIFEST_PATH)
REGIONS = region_splits(MANIFEST)
DEV = next(r for r, s in REGIONS.items() if s == "dev")
VAL = next(r for r, s in REGIONS.items() if s == "val")
TEST = next(r for r, s in REGIONS.items() if s == "test")
ENV_VARS = (
    "UAV_GEOLOC_DATA_DIR",
    "UAV_GEOLOC_ARTIFACTS_DIR",
    "UAV_GEOLOC_CACHE_DIR",
    "UAV_GEOLOC_DRIVE_FOLDER_ID",
    "UAV_GEOLOC_COLAB_BACKEND_URL",
    "UAV_GEOLOC_COLAB_TOKEN",
)

REMOTE = (
    f"data/UAV-VisLoc/{DEV}/satellite{DEV}.tif",
    f"data/UAV-VisLoc/{DEV}/drone/a.JPG",
    f"data/UAV-VisLoc/{VAL}/{VAL}.csv",
    f"data/UAV-VisLoc/{TEST}/{TEST}.csv",
    "data/swissimage/dev/orthophoto.tif",
    "data/swissimage/test/orthophoto.tif",
    "cache/features/uav_visloc_dev_dinov2_0123.npz",
    "cache/features/uav_visloc_test_dinov2_0123.npz",
    "cache/features/swissimage_dev_dinov2_0123.npz",
    "notes.txt",
)


class FakeDownloader:
    def __init__(self, paths: Sequence[str] = REMOTE, content: bytes = b"x") -> None:
        self.files = [DriveFile(f"id{i}", p) for i, p in enumerate(paths)]
        self.content = content
        self.downloaded: list[str] = []

    def list_files(self, folder_id: str) -> Sequence[DriveFile]:
        assert folder_id == "FOLDER"
        return self.files

    def download(self, file: DriveFile, dest: Path) -> None:
        self.downloaded.append(file.path)
        dest.write_bytes(self.content)


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ENV_VARS:
        # setenv first, so values load_dotenv adds later are removed again on teardown
        monkeypatch.setenv(var, "")
        monkeypatch.delenv(var)


def _files(root: Path) -> set[str]:
    return {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}


def _sync(tmp_path: Path, selection: SyncSelection, fake: FakeDownloader, dry_run: bool = False):
    return sync_from_drive(
        fake,
        "FOLDER",
        selection,
        manifest=MANIFEST,
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
        dry_run=dry_run,
    )


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("data/UAV-VisLoc/1/01.csv", ("uav_visloc", "dev", "uav_visloc/01/01.csv")),
        ("uav_visloc/01/drone/a.JPG", ("uav_visloc", "dev", "uav_visloc/01/drone/a.JPG")),
        ("SWISSIMAGE/Dev/o.tif", ("swissimage", "dev", "swissimage/dev/o.tif")),
        ("swissimage/o.tif", ("swissimage", None, "swissimage/o.tif")),
        ("swissimage/zurich/test/o.tif", ("swissimage", "test", "swissimage/zurich/test/o.tif")),
        ("data/ornek_harita.tif", ("swissimage", None, "ornek_harita.tif")),
        ("data/karolar.npz", ("swissimage", None, "karolar.npz")),
    ],
)
def test_classify_normalizes_layout(path: str, expected: tuple[str, str | None, str]) -> None:
    target = classify_path(path, REGIONS)
    assert target is not None
    assert (target.dataset, target.split, str(target.rel_path)) == expected
    assert not target.is_cache


@pytest.mark.parametrize(
    "path",
    [
        "data",
        "readme.md",
        "uav_visloc/99/99.csv",
        "uav_visloc/../../evil.tif",
        "swissimage/..\\evil.tif",
        "swissimage/C:evil.tif",
        "/swissimage/o.tif",
    ],
)
def test_classify_rejects_unknown_and_unsafe_paths(path: str) -> None:
    assert classify_path(path, REGIONS) is None


def test_classify_matches_real_cache_filenames() -> None:
    key = FeatureCacheKey(
        dataset="uav_visloc",
        split="test",
        model_name="dinov2_vits14",
        image_size=224,
        tile_overlap=0.5,
        altitude_m=80.0,
        fov_deg=70.0,
        num_tiles=4,
        descriptors=("cls",),
    )
    target = classify_path(f"cache/features/{key.filename()}", REGIONS)
    assert target is not None
    assert (target.dataset, target.split, target.is_cache) == ("uav_visloc", "test", True)


def test_test_split_needs_explicit_opt_in() -> None:
    with pytest.raises(TestSplitAccessError, match="--allow-test"):
        SyncSelection(splits=("test",))
    assert SyncSelection(splits=("test",), allow_test=True).splits == ("test",)


def test_default_sync_never_pulls_test_data(tmp_path: Path) -> None:
    fake = FakeDownloader()
    report = _sync(tmp_path, SyncSelection(), fake)
    assert _files(tmp_path / "data") == {
        f"uav_visloc/{DEV}/satellite{DEV}.tif",
        f"uav_visloc/{DEV}/drone/a.JPG",
        f"uav_visloc/{VAL}/{VAL}.csv",
        "swissimage/dev/orthophoto.tif",
    }
    assert _files(tmp_path / "cache") == {
        "uav_visloc_dev_dinov2_0123.npz",
        "swissimage_dev_dinov2_0123.npz",
    }
    assert report.locked_test == 3
    assert report.unrecognized == ("notes.txt",)


def test_select_dataset_split_and_cache_only(tmp_path: Path) -> None:
    fake = FakeDownloader()
    _sync(tmp_path, SyncSelection(datasets=("uav_visloc",), splits=("val",)), fake)
    assert fake.downloaded == [f"data/UAV-VisLoc/{VAL}/{VAL}.csv"]

    fake = FakeDownloader()
    _sync(tmp_path, SyncSelection(datasets=("uav_visloc",), cache_only=True), fake)
    assert fake.downloaded == ["cache/features/uav_visloc_dev_dinov2_0123.npz"]


def test_allow_test_only_pulls_test(tmp_path: Path) -> None:
    fake = FakeDownloader([*REMOTE, "swissimage/unsplit.tif"])
    _sync(tmp_path, SyncSelection(splits=("test",), allow_test=True), fake)
    assert fake.downloaded == [
        f"data/UAV-VisLoc/{TEST}/{TEST}.csv",
        "data/swissimage/test/orthophoto.tif",
        "cache/features/uav_visloc_test_dinov2_0123.npz",
    ]


def test_rerun_skips_existing_and_dry_run_writes_nothing(tmp_path: Path) -> None:
    report = _sync(tmp_path, SyncSelection(), FakeDownloader(), dry_run=True)
    assert len(report.transferred) == 6
    assert list(tmp_path.iterdir()) == []

    _sync(tmp_path, SyncSelection(), FakeDownloader())
    again = FakeDownloader()
    report = _sync(tmp_path, SyncSelection(), again)
    assert again.downloaded == []
    assert len(report.existing) == 6


def test_empty_download_fails_without_leaving_files(tmp_path: Path) -> None:
    with pytest.raises(OSError, match="no data"):
        _sync(tmp_path, SyncSelection(), FakeDownloader(content=b""))
    assert _files(tmp_path) == set()


def test_conflicting_remote_paths_are_reported(tmp_path: Path) -> None:
    fake = FakeDownloader(["uav_visloc/1/a.csv", "UAV-VisLoc/01/a.csv"])
    with pytest.raises(ValueError, match="both map to"):
        _sync(tmp_path, SyncSelection(), fake)


def test_synced_maps_are_found_by_registry(tmp_path: Path) -> None:
    _sync(tmp_path, SyncSelection(), FakeDownloader())
    registry = DataSourceRegistry(data_dir=tmp_path / "data")
    visloc = registry.get_source_info("uav_visloc")
    assert (visloc["status"], visloc["defaults"]["region_id"]) == ("ready", DEV)
    swiss = registry.get_source_info("swissimage")
    assert Path(swiss["defaults"]["map_path"]) == Path("swissimage/dev/orthophoto.tif")


def test_registry_ignores_swissimage_test_folder(tmp_path: Path) -> None:
    test_map = tmp_path / "swissimage" / "test" / "o.tif"
    test_map.parent.mkdir(parents=True)
    test_map.write_bytes(b"x")
    info = DataSourceRegistry(data_dir=tmp_path).get_source_info("swissimage")
    assert info["status"] == "missing_files"


def _make_mount(root: Path) -> Path:
    for name in REMOTE:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
    return root


@pytest.fixture
def fake_links(monkeypatch: pytest.MonkeyPatch) -> dict[Path, tuple[Path, bool]]:
    """Record symlinks instead of making them (Windows needs extra rights to create them)."""
    links: dict[Path, tuple[Path, bool]] = {}

    def record(self: Path, target: Path, target_is_directory: bool = False) -> None:
        links[self] = (Path(target), target_is_directory)

    monkeypatch.setattr(Path, "symlink_to", record)
    return links


def test_mount_links_regions_but_never_test(
    tmp_path: Path, fake_links: dict[Path, tuple[Path, bool]]
) -> None:
    mount = _make_mount(tmp_path / "drive").resolve()
    data, cache = tmp_path / "data", tmp_path / "cache"
    report = map_mounted_drive(
        mount, SyncSelection(), manifest=MANIFEST, data_dir=data, cache_dir=cache
    )
    features = mount / "cache" / "features"
    assert fake_links == {
        data / "uav_visloc" / DEV: (mount / "data" / "UAV-VisLoc" / DEV, True),
        data / "uav_visloc" / VAL: (mount / "data" / "UAV-VisLoc" / VAL, True),
        data / "swissimage" / "dev" / "orthophoto.tif": (
            mount / "data" / "swissimage" / "dev" / "orthophoto.tif",
            False,
        ),
        cache / "uav_visloc_dev_dinov2_0123.npz": (
            features / "uav_visloc_dev_dinov2_0123.npz",
            False,
        ),
        cache / "swissimage_dev_dinov2_0123.npz": (
            features / "swissimage_dev_dinov2_0123.npz",
            False,
        ),
    }
    assert report.locked_test == 3


def test_mount_refuses_to_replace_local_data(
    tmp_path: Path, fake_links: dict[Path, tuple[Path, bool]]
) -> None:
    mount = _make_mount(tmp_path / "drive")
    (tmp_path / "data" / "uav_visloc" / VAL).mkdir(parents=True)
    with pytest.raises(FileExistsError, match="already exists"):
        map_mounted_drive(
            mount, SyncSelection(), manifest=MANIFEST, data_dir=tmp_path / "data", cache_dir=None
        )
    assert fake_links == {}


def test_mount_real_symlinks_and_rerun(tmp_path: Path) -> None:
    mount = _make_mount(tmp_path / "drive")
    data = tmp_path / "data"
    try:
        first = map_mounted_drive(mount, SyncSelection(), manifest=MANIFEST, data_dir=data)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("creating symlinks needs extra rights on this Windows machine")
        raise
    assert (data / "uav_visloc" / DEV / "drone" / "a.JPG").read_bytes() == b"x"
    assert not (data / "uav_visloc" / TEST).exists()
    second = map_mounted_drive(mount, SyncSelection(), manifest=MANIFEST, data_dir=data)
    assert second.transferred == ()
    assert second.existing == first.transferred


def test_mount_used_directly_as_data_dir_is_a_no_op(tmp_path: Path) -> None:
    for name in (f"data/uav_visloc/{DEV}/a.csv", "data/swissimage/dev/o.tif"):
        path = tmp_path / name
        path.parent.mkdir(parents=True)
        path.write_bytes(b"x")
    report = map_mounted_drive(
        tmp_path, SyncSelection(), manifest=MANIFEST, data_dir=tmp_path / "data"
    )
    assert report.transferred == ()
    assert len(report.existing) == 2


@pytest.mark.usefixtures("clean_env")
def test_resolve_paths_reads_drive_and_colab_settings(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "UAV_GEOLOC_DRIVE_FOLDER_ID=FOLDER\n"
        "UAV_GEOLOC_COLAB_BACKEND_URL=https://example.invalid\n"
        "UAV_GEOLOC_COLAB_TOKEN=not-a-real-token\n",
        encoding="utf-8",
    )
    paths = resolve_paths(env_file=env_file)
    assert paths.drive_folder_id == "FOLDER"
    assert paths.colab_backend_url == "https://example.invalid"
    assert paths.colab_token == "not-a-real-token"
    assert "not-a-real-token" not in repr(paths)


@pytest.mark.usefixtures("clean_env")
def test_resolve_paths_treats_blank_settings_as_unset(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("UAV_GEOLOC_DRIVE_FOLDER_ID=\nUAV_GEOLOC_COLAB_TOKEN=\n", encoding="utf-8")
    paths = resolve_paths(env_file=env_file)
    assert paths.drive_folder_id is None
    assert paths.colab_backend_url is None
    assert paths.colab_token is None


class _FakeDownloadError(Exception):
    pass


def _install_fake_gdown(monkeypatch: pytest.MonkeyPatch, *, fail: bool) -> None:
    def download_folder(**kwargs: object) -> list[SimpleNamespace]:
        assert kwargs["skip_download"] is True
        if fail:
            raise _FakeDownloadError("status code 404")
        return [SimpleNamespace(id="id0", path="data/ornek_harita.tif", local_path="unused")]

    def download(*, output: str, **kwargs: object) -> None:
        if fail:
            raise _FakeDownloadError("quota exceeded")
        Path(output).write_bytes(b"x")

    gdown = ModuleType("gdown")
    exceptions = ModuleType("gdown.exceptions")
    exceptions.DownloadError = _FakeDownloadError  # type: ignore[attr-defined]
    gdown.exceptions = exceptions  # type: ignore[attr-defined]
    gdown.download_folder = download_folder  # type: ignore[attr-defined]
    gdown.download = download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "gdown", gdown)
    monkeypatch.setitem(sys.modules, "gdown.exceptions", exceptions)


def test_gdown_backend_lists_and_downloads(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _install_fake_gdown(monkeypatch, fail=False)
    backend = GdownDownloader()
    files = backend.list_files("FOLDER")
    assert list(files) == [DriveFile("id0", "data/ornek_harita.tif")]
    backend.download(files[0], tmp_path / "out.tif")
    assert (tmp_path / "out.tif").read_bytes() == b"x"


def test_gdown_backend_reports_clear_errors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_fake_gdown(monkeypatch, fail=True)
    backend = GdownDownloader()
    with pytest.raises(RuntimeError, match="Anyone with the link"):
        backend.list_files("FOLDER")
    with pytest.raises(RuntimeError, match="quota exceeded"):
        backend.download(DriveFile("id0", "a.tif"), tmp_path / "a.tif")


def test_missing_gdown_explains_how_to_get_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "gdown", None)
    with pytest.raises(RuntimeError, match="--mount-root"):
        GdownDownloader()


def _load_cli() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "sync_drive_data", REPO_ROOT / "scripts" / "sync_drive_data.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _env_file(tmp_path: Path, extra: str = "") -> str:
    env_file = tmp_path / ".env"
    env_file.write_text(f"UAV_GEOLOC_DATA_DIR={tmp_path / 'data'}\n{extra}", encoding="utf-8")
    return str(env_file)


@pytest.mark.usefixtures("clean_env")
def test_cli_downloads_selection(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    env = _env_file(tmp_path, "UAV_GEOLOC_DRIVE_FOLDER_ID=FOLDER\n")
    fake = FakeDownloader()
    args = ["--env-file", env, "--dataset", "uav_visloc", "--split", "val"]
    assert _load_cli().main(args, downloader=fake) == 0
    assert fake.downloaded == [f"data/UAV-VisLoc/{VAL}/{VAL}.csv"]
    out = capsys.readouterr().out
    assert "Downloaded 1" in out
    assert "FOLDER" not in out


@pytest.mark.usefixtures("clean_env")
@pytest.mark.parametrize(
    ("args", "extra", "message"),
    [
        (["--split", "test"], "UAV_GEOLOC_DRIVE_FOLDER_ID=FOLDER\n", "--allow-test"),
        ([], "", "UAV_GEOLOC_DRIVE_FOLDER_ID"),
        (["--cache-only"], "UAV_GEOLOC_DRIVE_FOLDER_ID=FOLDER\n", "UAV_GEOLOC_CACHE_DIR"),
        (["--mount-root", "does-not-exist"], "", "not found"),
    ],
)
def test_cli_reports_errors(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    args: list[str],
    extra: str,
    message: str,
) -> None:
    fake = FakeDownloader()
    code = _load_cli().main(["--env-file", _env_file(tmp_path, extra), *args], downloader=fake)
    assert code == 1
    assert message in capsys.readouterr().err
    assert fake.downloaded == []


def test_env_example_and_docs_use_placeholders() -> None:
    env_example = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    doc = (REPO_ROOT / "docs" / "colab-mcp.md").read_text(encoding="utf-8")
    for var in ENV_VARS[3:]:
        assert var in env_example
        assert var in doc
    assert "UAV_GEOLOC_DRIVE_FOLDER_ID=<" in env_example
    assert "scripts/sync_drive_data.py" in doc
    assert "drive.google.com/drive/folders/" not in env_example + doc
