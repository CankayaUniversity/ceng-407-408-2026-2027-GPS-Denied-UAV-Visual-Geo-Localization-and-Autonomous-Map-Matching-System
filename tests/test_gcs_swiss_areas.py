"""Which SWISSIMAGE areas the page offers, and which one is chosen first."""

import json
from pathlib import Path
from typing import Any

import pytest
from gcs_page import run_page_functions

AREAS = [
    {"id": "bern", "split": "dev"},
    {"id": "zurich", "split": "val"},
    {"id": "thurgau", "split": "val"},
]


@pytest.mark.parametrize(
    ("local_file", "split", "expected"),
    [
        (True, "dev", ["", "bern", "position"]),
        (False, "dev", ["bern", "position"]),
        (False, "val", ["zurich", "thurgau", "position"]),
    ],
)
def test_first_choice_never_needs_a_file_that_is_not_there(
    tmp_path: Path, local_file: bool, split: str, expected: list[str]
) -> None:
    source: dict[str, Any] = {"areas": AREAS, "local_file": local_file}
    body = (
        f"const options = swissAreaOptions({json.dumps(source)}, {json.dumps(split)});"
        "console.log(JSON.stringify(options.map(([value]) => value)));"
    )
    assert run_page_functions(tmp_path, ("swissAreaOptions",), body) == expected
