---
name: setup-dev-env
description: Set up this project on a new computer - uv and Python packages, the private `.env` file, the pre-commit hook and a first test run. Use when asked to set up or install the project, after cloning it, or when imports or the test environment are broken.
---

# Set up the development environment

Agent-neutral procedure for Windows, macOS and Linux. Run the commands from the repository root. Steps marked
**Human** need a person.

## 1. Tools
Check with `git --version` and `uv --version`.
- Git missing: <https://git-scm.com/downloads>
- uv missing: <https://docs.astral.sh/uv/getting-started/installation/>. Open a new terminal afterwards.
- Python does not have to be installed. uv downloads version 3.12 if needed.
- Optional: Node.js. Without it, the tests that run the page's JavaScript are skipped.
- For issues and pull requests: the GitHub CLI `gh`. **Human:** sign in with `gh auth login`.

Agents: ask before installing a tool on the computer.

## 2. Packages
```sh
uv sync
```
It creates `.venv` with the versions of `uv.lock`. The first run downloads PyTorch, so it can take some minutes.
Start everything with `uv run ...`; the environment does not need to be activated.

The default PyTorch on Windows is for the CPU, which is enough for development and the tests. GPU work runs on
Colab (step 6).

## 3. Private settings
Only if there is no `.env` yet, because this overwrites it:
```sh
cp .env.example .env
```
The defaults work for a first start. Then:
- `git check-ignore .env` must print `.env`.
- This repository is public. Folder links and IDs, tokens and other private values belong **only** in `.env`: never
  in code, docs, `.env.example`, commits, issues or pull requests.
- The team's Drive folder: `UAV_GEOLOC_DRIVE_FOLDER_ID` is only needed for the team's data. How to get the ID, set it
  and check it: `setup-colab-cli` skill, "Connect the team's Drive folder".
- Agents: ask the human for private values that are needed, and do not repeat them in your report.

## 4. Commit hook
```sh
uv run pre-commit install
```
It formats and lints the changed files at each commit, and syncs the skill copies.

If it answers "Cowardly refusing to install hooks with `core.hooksPath` set", the human uses their own hooks. Ask them
before changing that setting.

## 5. First check
The same checks as in CI. All must pass on an unchanged `main`:
```sh
uv run ruff format --check .
uv run ruff check .
uv run mypy
uv run pytest -m "not slow and not gpu and not integration"
```
The tests need no dataset, no GPU and no model weights. A few skipped tests are normal.

Then start the interface without any download, and open <http://127.0.0.1:8000>:
```sh
uv run python scripts/launch_gcs_ui.py --synthetic --stub
```
Stop it with Ctrl+C. `--stub` uses a fake model: it only shows that the interface works.

## 6. Next steps
- GPU and the team's data: `setup-colab-cli` skill.
- First change: "Workflow" in `AGENTS.md`, then the `start-issue` skill.

## 7. If something fails
| Problem | Fix |
|---|---|
| `uv` not found after the installation | Open a new terminal |
| `ModuleNotFoundError: uav_geoloc` | Start with `uv run`, from the repository root |
| `uv sync` cannot replace a file on Windows | A program still uses `.venv`: stop your own interface or notebook, then repeat |
| Port 8000 is in use | Add `--port 8001`. Do not stop a program you did not start |
| A check fails on an unchanged `main` | Run `uv sync` again. If it still fails, report the output. Do not skip the test |

## 8. Report
Say which steps worked, the test summary line, and what a human still has to do. No private values.
