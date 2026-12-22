"""Sync datasets and cached tile features from a shared Google Drive folder.

Two modes produce the same local layout, the one ``DataSourceRegistry`` expects:

- **Download** (:func:`sync_from_drive`): pull the selected files through a ``DriveDownloader``.
- **Mount** (:func:`map_mounted_drive`): symlink folders of an already mounted Drive (Colab).

The held-out ``test`` split is refused unless ``allow_test=True``. The split manifest assigns
UAV-VisLoc regions to splits; anything that cannot be assigned is skipped and reported.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Protocol

from uav_geoloc.data import DEFAULT_SPLITS, VALID_SPLITS, SplitManifest, TestSplitAccessError

SYNC_DATASETS: tuple[str, ...] = ("uav_visloc", "swissimage")

# Files DataSourceRegistry looks for directly under the data directory.
_SWISSIMAGE_ROOT_FILES = frozenset({"ornek_harita.tif", "karolar.npz"})
# Matches FeatureCacheKey.filename(): <dataset>_<split>_<model>_<digest>.npz
_CACHE_NAME = re.compile(r"^(uav_visloc|swissimage)_(dev|val|test)_.+\.npz$")


@dataclass(frozen=True)
class DriveFile:
    """A remote file and its path relative to the shared folder."""

    file_id: str
    path: str


class DriveDownloader(Protocol):
    """Minimal interface to a Drive backend, so tests need no network access."""

    def list_files(self, folder_id: str) -> Sequence[DriveFile]: ...

    def download(self, file: DriveFile, dest: Path) -> None: ...


class GdownDownloader:
    """``DriveDownloader`` backed by the optional ``gdown`` package (link-shared folders only)."""

    def __init__(self) -> None:
        try:
            import gdown
            import gdown.exceptions
        except ImportError as exc:
            raise RuntimeError(
                "Downloading from Drive needs the optional 'gdown' package. Run the CLI with "
                "'uv run --with \"gdown>=7\" python scripts/sync_drive_data.py ...', or use "
                "--mount-root if the Drive folder is already mounted."
            ) from exc
        self._gdown = gdown

    def list_files(self, folder_id: str) -> Sequence[DriveFile]:
        try:
            entries = self._gdown.download_folder(id=folder_id, skip_download=True, quiet=True)
        except self._gdown.exceptions.DownloadError as exc:
            raise RuntimeError(
                "Could not list the Drive folder. Check UAV_GEOLOC_DRIVE_FOLDER_ID and that the "
                "folder is shared as 'Anyone with the link', or use --mount-root."
            ) from exc
        return [DriveFile(file_id=e.id, path=str(e.path).replace(os.sep, "/")) for e in entries]

    def download(self, file: DriveFile, dest: Path) -> None:
        try:
            self._gdown.download(
                id=file.file_id, output=str(dest), quiet=True, retries=3, timeout=60
            )
        except self._gdown.exceptions.DownloadError as exc:
            raise RuntimeError(f"Could not download {file.path!r} from Drive: {exc}") from exc


@dataclass(frozen=True)
class SyncSelection:
    """Which datasets and splits to sync, with test-split locking."""

    datasets: tuple[str, ...] = SYNC_DATASETS
    splits: tuple[str, ...] = DEFAULT_SPLITS
    cache_only: bool = False
    allow_test: bool = False

    def __post_init__(self) -> None:
        for dataset in self.datasets:
            if dataset not in SYNC_DATASETS:
                raise ValueError(f"dataset must be one of {SYNC_DATASETS}, got {dataset!r}")
        for split in self.splits:
            if split not in VALID_SPLITS:
                raise ValueError(f"split must be one of {VALID_SPLITS}, got {split!r}")
        if "test" in self.splits and not self.allow_test:
            raise TestSplitAccessError(
                "Refusing to sync the held-out 'test' split. Use 'dev' or 'val', or pass "
                "--allow-test (allow_test=True) for final evaluation."
            )


@dataclass(frozen=True)
class SyncTarget:
    """Normalized local destination of a remote path."""

    dataset: str
    split: str | None  # None: the file is not tied to a split
    is_cache: bool
    rel_path: PurePosixPath  # relative to data_dir, or to cache_dir when is_cache


@dataclass(frozen=True)
class SyncReport:
    """Outcome of a sync. ``transferred`` holds planned destinations on a dry run."""

    transferred: tuple[Path, ...]
    existing: tuple[Path, ...]
    unrecognized: tuple[str, ...]
    locked_test: int


def region_splits(manifest: SplitManifest) -> dict[str, str]:
    """Map every region id in ``manifest`` to its split."""
    return {region.region_id: region.split for region in manifest.regions}


def classify_path(path: str, regions: Mapping[str, str]) -> SyncTarget | None:
    """Return the normalized target for a Drive-relative path, or ``None`` if not recognized."""
    parts = path.split("/")
    if any(part in ("", ".", "..") or "\\" in part or ":" in part for part in parts):
        return None

    cache_match = _CACHE_NAME.match(parts[-1])
    if cache_match:
        return SyncTarget(cache_match[1], cache_match[2], True, PurePosixPath(parts[-1]))

    if parts[0].lower() == "data":
        parts = parts[1:]
    if not parts:
        return None
    if len(parts) == 1:
        if parts[0] in _SWISSIMAGE_ROOT_FILES:
            return SyncTarget("swissimage", None, False, PurePosixPath(parts[0]))
        return None

    top = re.sub(r"[-_ ]", "", parts[0].lower())
    if top == "uavvisloc":
        region_id = parts[1].zfill(2)
        split = regions.get(region_id)
        if split is None:
            return None
        rel = PurePosixPath("uav_visloc", region_id, *parts[2:])
        return SyncTarget("uav_visloc", split, False, rel)
    if top == "swissimage":
        rest = parts[1:]
        if len(rest) > 1 and rest[0].lower() in VALID_SPLITS:
            rest[0] = rest[0].lower()
            return SyncTarget("swissimage", rest[0], False, PurePosixPath("swissimage", *rest))
        # A 'test' folder at any other depth is still held-out data.
        split = "test" if any(p.lower() == "test" for p in rest[:-1]) else None
        return SyncTarget("swissimage", split, False, PurePosixPath("swissimage", *rest))
    return None


@dataclass(frozen=True)
class _Plan:
    items: tuple[tuple[int, Path], ...]  # (index into the source paths, destination)
    unrecognized: tuple[str, ...]
    locked_test: int


def _plan(
    paths: Sequence[str],
    selection: SyncSelection,
    regions: Mapping[str, str],
    data_dir: Path,
    cache_dir: Path | None,
) -> _Plan:
    if selection.cache_only and cache_dir is None:
        raise ValueError("Syncing cached features needs UAV_GEOLOC_CACHE_DIR to be set")

    items: list[tuple[int, Path]] = []
    unrecognized: list[str] = []
    locked_test = 0
    sources: dict[Path, str] = {}
    for index, path in enumerate(paths):
        target = classify_path(path, regions)
        if target is None:
            unrecognized.append(path)
            continue
        if target.dataset not in selection.datasets:
            continue
        if target.split == "test" and not selection.allow_test:
            locked_test += 1
            continue
        if target.split is None:
            if not set(selection.splits) & set(DEFAULT_SPLITS):
                continue
        elif target.split not in selection.splits:
            continue
        if target.is_cache:
            if cache_dir is None:
                continue
            dest = cache_dir / target.rel_path
        elif selection.cache_only:
            continue
        else:
            dest = data_dir / target.rel_path
        if dest in sources:
            raise ValueError(f"{sources[dest]!r} and {path!r} both map to {dest}")
        sources[dest] = path
        items.append((index, dest))
    return _Plan(tuple(items), tuple(unrecognized), locked_test)


def _download_atomic(downloader: DriveDownloader, file: DriveFile, dest: Path) -> None:
    """Download next to ``dest`` and rename, so an interrupted file is never seen as complete."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    try:
        downloader.download(file, part)
        if not part.is_file() or part.stat().st_size == 0:
            raise OSError(f"Download of {file.path!r} produced no data")
        part.replace(dest)
    finally:
        part.unlink(missing_ok=True)


def sync_from_drive(
    downloader: DriveDownloader,
    folder_id: str,
    selection: SyncSelection,
    *,
    manifest: SplitManifest,
    data_dir: Path,
    cache_dir: Path | None = None,
    dry_run: bool = False,
) -> SyncReport:
    """Download the selected files from a shared Drive folder, skipping files already present."""
    files = downloader.list_files(folder_id)
    plan = _plan([f.path for f in files], selection, region_splits(manifest), data_dir, cache_dir)
    transferred: list[Path] = []
    existing: list[Path] = []
    for index, dest in plan.items:
        if dest.is_file():
            existing.append(dest)
            continue
        if not dry_run:
            _download_atomic(downloader, files[index], dest)
        transferred.append(dest)
    return SyncReport(tuple(transferred), tuple(existing), plan.unrecognized, plan.locked_test)


def _iter_mount_paths(root: Path) -> Iterator[Path]:
    """Yield linkable paths: whole UAV-VisLoc region folders, and single files otherwise."""
    base = root / "data" if (root / "data").is_dir() else root
    for child in sorted(base.iterdir()):
        name = re.sub(r"[-_ ]", "", child.name.lower())
        if child.is_dir() and name == "uavvisloc":
            yield from sorted(p for p in child.iterdir() if p.is_dir())
        elif child.is_dir() and name == "swissimage":
            yield from sorted(p for p in child.rglob("*") if p.is_file())
        elif child.is_file() and child.name in _SWISSIMAGE_ROOT_FILES:
            yield child
    cache = root / "cache"
    if cache.is_dir():
        yield from sorted(cache.rglob("*.npz"))


def map_mounted_drive(
    mount_root: Path,
    selection: SyncSelection,
    *,
    manifest: SplitManifest,
    data_dir: Path,
    cache_dir: Path | None = None,
    dry_run: bool = False,
) -> SyncReport:
    """Symlink the selected parts of a mounted Drive folder into the local layout.

    Links are made per region or file, never for a whole dataset, so held-out ``test`` data stays
    unreachable. Existing files, folders and links to other places are never replaced.
    """
    if not mount_root.is_dir():
        raise FileNotFoundError(f"Mounted Drive folder not found: {mount_root}")
    sources = list(_iter_mount_paths(mount_root))
    rel_paths = [p.relative_to(mount_root).as_posix() for p in sources]
    plan = _plan(rel_paths, selection, region_splits(manifest), data_dir, cache_dir)

    pending: list[tuple[Path, Path]] = []
    existing: list[Path] = []
    for index, dest in plan.items:
        source = sources[index].resolve()
        if dest.exists() or dest.is_symlink():
            if dest.resolve() != source:
                raise FileExistsError(f"{dest} already exists and is not a link to {source}")
            existing.append(dest)
        else:
            pending.append((source, dest))
    if not dry_run:
        for source, dest in pending:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.symlink_to(source, target_is_directory=source.is_dir())
    return SyncReport(
        tuple(dest for _, dest in pending), tuple(existing), plan.unrecognized, plan.locked_test
    )
