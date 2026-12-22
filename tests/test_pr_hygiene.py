"""Run the real pr-hygiene workflow script against sample PR titles, bodies and authors."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

WORKFLOW = Path(__file__).parents[1] / ".github" / "workflows" / "pr-hygiene.yml"
SH = shutil.which("sh")

pytestmark = pytest.mark.skipif(SH is None, reason="needs a POSIX shell")

BOT = "dependabot[bot]"
BOT_TITLE = "build: bump pyyaml from 6.0.4 to 6.0.5"


def _check(title: str, body: str, author: str) -> int:
    assert SH is not None
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    script = workflow["jobs"]["pr-hygiene"]["steps"][0]["run"]
    env = {**os.environ, "PR_TITLE": title, "PR_BODY": body, "PR_AUTHOR": author}
    return subprocess.run([SH, "-e", "-c", script], env=env, check=False).returncode


@pytest.mark.parametrize(
    ("title", "body", "author", "expected"),
    [
        ("feat(pose): add x", "Closes #12", "someone", 0),
        ("feat(pose): add x", "no link", "someone", 1),
        ("bad title", "Closes #12", "someone", 1),
        (BOT_TITLE, "no link", BOT, 0),
        ("Bump pyyaml", "no link", BOT, 1),
        (BOT_TITLE, "no link", "dependabot", 1),
    ],
)
def test_pr_hygiene(title: str, body: str, author: str, expected: int) -> None:
    assert _check(title, body, author) == expected


def test_author_comes_from_the_pr_not_the_triggering_user() -> None:
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    env = workflow["jobs"]["pr-hygiene"]["steps"][0]["env"]
    assert env["PR_AUTHOR"] == "${{ github.event.pull_request.user.login }}"
