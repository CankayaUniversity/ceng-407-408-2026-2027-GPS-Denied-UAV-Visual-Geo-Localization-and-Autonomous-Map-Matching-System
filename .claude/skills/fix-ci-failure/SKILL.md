---
name: fix-ci-failure
description: Diagnose and fix a failing CI or pr-hygiene check on a pull request in this repo, on the same branch, without skipping tests or loosening thresholds. Use when CI is red, a check failed, or asked to fix the build.
---

# Fix a CI failure

Fix it on the **same branch** as the PR. Never disable or skip tests, mark them xfail, or loosen thresholds to get
green.

## 1. Find what failed
```sh
gh pr checks <PR>
gh run list --branch <branch> --limit 5
gh run view <run-id> --log-failed
```
CI (`.github/workflows/ci.yml`) runs ruff format/check, mypy, the fast pytest set and the skills sync check.
`pr-hygiene` checks the PR title and the issue link.

## 2. Reproduce locally
```sh
uv run ruff format --check . && uv run ruff check .
uv run mypy
uv run pytest -m "not slow and not gpu and not integration"
uv run python scripts/sync_skills.py --check
```
If `uv run` complains about `VIRTUAL_ENV` or "trampoline failed to canonicalize script path", `unset VIRTUAL_ENV`
or use `uv run python -m mypy` / `-m pytest`.

## 3. Common causes
| Symptom | Fix |
|---|---|
| ruff format | `uv run ruff format .` and commit |
| ruff check | `uv run ruff check --fix .`, then fix the rest by hand; duplicates in `__all__` after a merge (RUF068) |
| mypy | fix the types; a narrow `cast`/specific `# type: ignore[code]` with a reason is acceptable, a blanket ignore isn't |
| pytest fails | fix the code or the test's real mistake; if a test is flaky, fix the seed or the cause |
| skills sync | `uv run python scripts/sync_skills.py` and commit `.agents/skills/` |
| pr-hygiene title | `gh pr edit <PR> --title "<type>(<area>): <what>"` |
| pr-hygiene link | add `Closes #<N>` to the PR body (`gh pr edit <PR> --body-file ...`) |
| passes locally, fails in CI | check Python version (3.12), `uv.lock` committed and synced, tests that use network, weights, GPU or unmarked slow tests (mark them) |
| merge conflicts | see `merge-pr` step 2 |

## 4. Push and recheck
Commit with Conventional Commits (`fix(ci): ...`), push, and `gh pr checks <PR> --watch`. If the failure is in CI
config itself (workflows, branch settings), ask a human first. If you can't fix it, say what you tried and
what the log says instead of working around it.
