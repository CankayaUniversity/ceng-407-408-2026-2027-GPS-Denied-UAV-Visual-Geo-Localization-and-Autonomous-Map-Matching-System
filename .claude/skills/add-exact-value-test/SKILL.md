---
name: add-exact-value-test
description: Write exact-value pytest unit tests for geometry and statistics code in this repo (UTM transforms, similarity-transform pose, R expansion, conformal calibration, Wilson CIs, bootstrap, McNemar etc.). Use when adding or changing such code, or when asked for tests of it.
---

# Add exact-value unit tests

AGENTS.md requires exact-value unit tests for geometry and statistics code. They are cheap and catch the worst
bugs. Tests live in `tests/test_<module>.py` and must run fast, offline, with no weights or network.

## 1. Pick cases with a known answer
Derive the expected value **independently of the code under test**: by hand, from a closed form, or from a
published reference value. Never copy the function's own output into the assertion.

| Code | Good exact cases |
|---|---|
| UTM / geotransform | a tile corner maps to its known easting/northing; round trip pixel -> UTM -> pixel is identity |
| Similarity transform / pose | build a transform from known scale, rotation, translation, apply it to points, recover all three (include 0, 90, 180, -90 deg and a non-trivial angle; check heading wraps) |
| Altitude from scale | known GSD and FOV give a known altitude |
| R expansion | R = prior radius + frames since fix x interval x max speed, with hand-computed numbers; zero elapsed gives the base radius |
| Conformal calibration | tiny score set where the ceil((n+1)(1-alpha))-th order statistic is obvious; check n too small |
| Wilson CI | textbook values (e.g. 0/n, n/n, 50/100) to a stated tolerance |
| McNemar / Wilcoxon / Holm | small tables with hand-computed p-values; Holm ordering and monotonicity |

## 2. Write them
```python
import math
import numpy as np
import pytest


def test_similarity_recovers_known_pose() -> None:
    scale, theta, t = 2.0, math.radians(30), np.array([5.0, -3.0])
    ...
    assert est_scale == pytest.approx(scale, abs=1e-9)
```
- Use `pytest.approx` with an explicit tolerance that fits the maths (1e-9 for pure algebra, looser only with a
  reason in a comment). No bare float `==`.
- Cover edge cases: empty/single input, degenerate geometry, angle wrap-around, boundary probabilities (0 and 1).
- Randomised code: fixed seed via `np.random.default_rng(<seed>)`.
- Tiny synthetic arrays and images only. No real datasets, no model downloads. Mock models behind the small
  interfaces. Mark anything over a few seconds `@pytest.mark.slow`, real data/weights `@pytest.mark.integration`,
  CUDA `@pytest.mark.gpu` (CI runs only unmarked tests).
- Add type hints (`-> None`) so mypy stays green.

## 3. Check
```sh
uv run pytest tests/test_<module>.py -q
uv run ruff format --check . && uv run ruff check . && uv run mypy
```
For a bug fix, confirm the new test **fails without the fix** (stash the fix or revert the line), then passes with it.
