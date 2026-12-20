---
name: open-pr
description: Verify locally and open a pull request for the current branch of this repo with the required body (Closes #N, what changed, how tested, experiment results). Use when asked to open, create or submit a PR.
---

# Open a pull request

Agent-neutral procedure. Run from the repository root on your issue branch (`<type>/<N>-<slug>`), never `main`.

## 1. Verify locally - all must pass
```sh
uv run ruff format --check . && uv run ruff check .
uv run mypy
uv run pytest -m "not slow and not gpu and not integration"
```
Fix failures; don't skip or xfail tests and don't loosen thresholds. If `uv run <tool>` fails with
"trampoline failed to canonicalize script path" or a `VIRTUAL_ENV` warning, run `unset VIRTUAL_ENV` (or use
`uv run python -m mypy` / `-m pytest`).
If you changed a skill, run `uv run python scripts/sync_skills.py` too. CI fails if `.agents/skills/` is stale.

## 2. Check what you are about to publish
```sh
git status
git diff origin/main --stat
```
- No datasets, tiles, weights, FAISS indexes, secrets or notebook outputs.
- Commits use Conventional Commits and follow the repo's attribution rules (don't add attribution lines unless the
  maintainers ask for them).
- Experiment code never reads the test split (see `run-experiment`).

## 3. Push and open the PR
```sh
git push -u origin HEAD
gh pr create --title "<type>(<area>): <what>" --body-file <body.md>
```
The title must match Conventional Commits and the body must contain `Closes #<N>` (or `Refs #<N>` for partial
work). The `pr-hygiene` check enforces both. Keep the body file outside the repo. Template
(`.github/pull_request_template.md`):
```markdown
Closes #<N>

## What changed
## How it was tested
- [x] ruff format/check  - [x] mypy  - [x] pytest (fast markers)
- Slow / GPU / integration tests run locally: <which, or n/a>
## Experiment results (if any)
<metrics, config file, commit hash, split used (dev/val only)>
```
Draft PRs (`--draft`) are fine for work in progress.

## 4. Watch CI
```sh
gh pr checks <PR> --watch
```
`ci` and `pr-hygiene` must both pass. Fix failures on the same branch (see `fix-ci-failure`). Don't merge
yourself; follow `merge-pr`.
