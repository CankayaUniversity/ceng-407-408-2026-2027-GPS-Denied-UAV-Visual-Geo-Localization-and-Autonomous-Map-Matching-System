"""Cache files kept both in a shared folder and on this computer's own disk.

A synced folder such as Google Drive can accept a file and drop it some seconds later. The own copy
keeps loading fast then, and ``lost_files`` tells which files did not stay. ``lost_file_errors``
tells why, if the copy itself failed.
"""

from __future__ import annotations

import shutil
from pathlib import Path

_EXPECTED: set[Path] = set()
_ERRORS: dict[Path, str] = {}  # shared files whose last copy failed


def _exists(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:  # the folder is not connected any more
        return False


def fetch(name: str, shared: Path, local: Path) -> None:
    """Get the own copy of a shared file, if there is none yet."""
    if _exists(local / name):
        _EXPECTED.add(shared / name)
    elif _exists(shared / name):
        _EXPECTED.add(shared / name)
        _copy(shared / name, local / name)


def publish(name: str, shared: Path, local: Path) -> None:
    """Copy a new file to the shared folder. If that fails, ``lost_files`` lists the file."""
    target = shared / name
    _EXPECTED.add(target)
    error = _copy(local / name, target)
    if error is None:
        _ERRORS.pop(target, None)
    else:
        _ERRORS[target] = error


def lost_files() -> list[str]:
    """Return the names of files that should be in their shared folder, but are not."""
    return sorted(path.name for path in tuple(_EXPECTED) if not _exists(path))


def lost_file_errors() -> dict[str, str]:
    """Return why the copy of a lost file failed. Files that disappeared later are not included."""
    return {path.name: error for path, error in tuple(_ERRORS.items()) if not _exists(path)}


def _copy(source: Path, target: Path) -> str | None:
    """Copy a file, and return the error if that fails: loading goes on without the copy."""
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    except OSError as exc:
        # Without the path, which can hold the ID of the shared folder.
        return exc.strerror or type(exc).__name__
    return None
