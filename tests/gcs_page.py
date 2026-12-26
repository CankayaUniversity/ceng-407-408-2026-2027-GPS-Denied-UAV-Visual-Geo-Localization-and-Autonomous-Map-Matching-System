"""Run parts of the GCS page's script in Node.js."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from uav_geoloc.gcs_ui import load_index_html

# Enough of a browser for functions that only set texts and toggle classes.
_FAKE_DOM = """
const elements = {};
const $ = (id) => elements[id] ??= {
  textContent: "",
  hidden: false,
  classList: { toggle(_name, on) { elements[id].hidden = on; } },
};
"""


def page_html() -> str:
    return load_index_html().decode("utf-8")


def run_page_functions(tmp_path: Path, names: tuple[str, ...], body: str) -> Any:
    """Run ``body`` with the named page functions, and return the JSON that it prints."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is not installed")
    parts = [_FAKE_DOM]
    for name in names:
        found = re.search(
            rf"^    function {name}\(.*?^    }}$", page_html(), re.DOTALL | re.MULTILINE
        )
        assert found is not None, name
        parts.append(found.group(0))
    script = tmp_path / "part.js"
    script.write_text("\n".join([*parts, body]), encoding="utf-8")
    result = subprocess.run([node, str(script)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)
