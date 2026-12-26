"""The address of the team's Drive folder must never be committed, because this repo is public."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
# Real folder IDs are about 33 characters long. Placeholders and short test values are fine.
PRIVATE = re.compile(rb"(?:/folders/|DRIVE_FOLDER_ID\s*[=:]\s*[\"']?)[A-Za-z0-9_-]{25,}")


def test_no_real_drive_folder_is_committed() -> None:
    assert PRIVATE.search(b"https://drive.google.com/drive/u/2/folders/" + b"a1B2-" * 6)
    assert PRIVATE.search(b"UAV_GEOLOC_DRIVE_FOLDER_ID=" + b"a1B2-" * 6)
    assert not PRIVATE.search(b"UAV_GEOLOC_DRIVE_FOLDER_ID=<shared-drive-folder-id>")

    listed = subprocess.run(
        ["git", "ls-files", "-z"], cwd=REPO_ROOT, capture_output=True, check=True
    ).stdout.decode("utf-8")
    files = [REPO_ROOT / name for name in listed.split("\0") if name]
    assert files
    assert [str(f) for f in files if f.is_file() and PRIVATE.search(f.read_bytes())] == []
