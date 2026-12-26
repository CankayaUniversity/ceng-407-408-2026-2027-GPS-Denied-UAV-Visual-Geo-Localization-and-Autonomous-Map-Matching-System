# AGENTS.md

Guidance for AI coding agents working in this repository.

## Skills
Step-by-step procedures written for any AI tool or human. When a task matches one, follow it exactly.
If your tool doesn't load skills automatically, open the file and follow it.

| Task | Skill |
|---|---|
| Set up the project on a new computer (packages, `.env`, first test run) | `.claude/skills/setup-dev-env/SKILL.md` |
| Create an issue (title, labels, acceptance criteria, tasks, sub-issues) | `.claude/skills/create-issue/SKILL.md` |
| Start work on an issue (blockers, `/claim`, branch, plan) | `.claude/skills/start-issue/SKILL.md` |
| Verify locally and open a PR | `.claude/skills/open-pr/SKILL.md` |
| Merge a PR (confirm, green CI, conflicts, squash) | `.claude/skills/merge-pr/SKILL.md` |
| Run the GCS interface, locally or with Colab | `.claude/skills/run-gcs-ui/SKILL.md` |
| Run or add a Group A/B experiment | `.claude/skills/run-experiment/SKILL.md` |
| Check that the dev and val data are complete and usable | `.claude/skills/check-dataset/SKILL.md` |
| Exact-value tests for geometry and statistics code | `.claude/skills/add-exact-value-test/SKILL.md` |
| Set up Colab on this computer: CLI, sign-in, shared Drive folder, Start Colab button | `.claude/skills/setup-colab-cli/SKILL.md` |
| Fix a failing CI or pr-hygiene check | `.claude/skills/fix-ci-failure/SKILL.md` |

- **Source of truth:** `.claude/skills/<name>/` (Claude Code format). Edit skills only there.
- `.agents/skills/<name>/` is the **generated** Antigravity copy (frontmatter reduced to `name` and `description`).
  After editing a skill, run `uv run python scripts/sync_skills.py`. The pre-commit hook does this
  automatically, and CI fails if the copies are out of sync.

## Workflow (mandatory for every change)
1. **Issue first.** Every change starts from a GitHub issue. Find one (`gh issue list`) or create one by
   following the `create-issue` skill. Then **claim it** by commenting `/claim`
   (`gh issue comment <N> --body "/claim"`). Don't start on an issue someone else has claimed. Comment `/release`
   if you stop working on it. `/unclaim @user` frees an abandoned issue.
   **Windows Git Bash:** prefix with `MSYS_NO_PATHCONV=1` (`MSYS_NO_PATHCONV=1 gh issue comment <N> --body "/claim"`).
   Without it, Git Bash rewrites `/claim` into a Windows path like `C:/Program Files/Git/claim`, and the bot
   ignores the comment. PowerShell, cmd, macOS/Linux and the browser are not affected.
2. **Branch per change.** Never commit to `main`. Branch from an up-to-date `main`:
   `git switch main && git pull --ff-only && git switch -c <type>/<issue#>-<slug>`
   (types: `feat`, `fix`, `exp`, `docs`, `refactor`, `test`, `chore`, `ci`). One issue → one branch → one PR.
3. **Plan, then test-first.** Comment a short plan on the issue. Write or extend tests that capture the
   acceptance criteria **before or alongside** the code. A bug fix needs a regression test that fails
   without the fix.
4. **Implement in small commits** using Conventional Commits (`feat(retrieval): add GeM pooling (#12)`).
5. **Verify locally before pushing.** All of these must pass:
   ```
   uv run ruff format --check . && uv run ruff check .
   uv run mypy
   uv run pytest -m "not slow and not gpu and not integration"
   ```
6. **Open a PR** with `gh pr create --fill` and a body that includes `Closes #<issue>`, what changed, how it was
   tested, and any experiment results (numbers + config). Draft PRs are fine for work in progress.
7. **CI must be green** before merging (no review approval required). Use **squash merge** and delete the
   branch. Never force-push to `main`, and never merge with failing or pending CI.
8. If CI fails, fix it on the same branch. Don't disable or skip tests, or loosen thresholds, to get green.

> **Note:** `main` has **no branch protection** right now. GitHub will not block direct pushes or merges
> without CI or review, so these rules are enforced only by discipline. Follow them exactly as if protection
> were on. (Planned: require PRs, a passing `ci` check, and linear history once an admin enables it.)

### Agent rules
- **Dependencies between issues use GitHub's native "blocked by" relationship**, never a `status:blocked`
  label (it no longer exists) or a plain-text "Blocked by #N" note. Link only open blockers, using
  `gh api -X POST repos/{owner}/{repo}/issues/<blocked>/dependencies/blocked_by -F issue_id=<blocker internal id>`
  (see the `create-issue` skill, step 6). Before starting an issue, check its native blockers are closed.
- Ask a human before: merging, closing others' issues/PRs, changing CI or branch settings, adding heavy
  dependencies, or running anything that downloads large models or datasets.
- Never commit datasets, map tiles, model weights, FAISS indexes, secrets, or notebook outputs.
  The ID and link of the team's Drive folder are private too: only in `.env`, also not in issues or PRs.
  Large artifacts go in `data/` and `artifacts/` (git-ignored).
- **Never use test-region data while developing or tuning.** Thresholds and calibration come from
  validation regions only (see evaluation rules below). Code that touches the test split must say so explicitly.
- Experiments must be reproducible: fixed seeds, config files (not hard-coded constants), and results
  logged with the commit hash.

## Engineering conventions
- Python 3.12, `src/` layout (package `uav_geoloc`), managed with **uv** (`uv sync`, `uv add <pkg>`,
  `uv add --dev <pkg>`). Commit `uv.lock`. Run `uv run pre-commit install` once after cloning.
- Layout: `src/uav_geoloc/` (code), `tests/` (pytest), `configs/` (experiment configs),
  `data/` + `artifacts/` (git-ignored).
- Lint/format: ruff. Types: mypy (type hints on public functions). Tests: pytest + pytest-cov.
- Test markers: `slow` (> a few seconds), `gpu` (needs CUDA), `integration` (needs real models or data).
  CI runs only the unmarked fast tests. Unit tests must use tiny synthetic images and tiles, and must **not**
  download weights or need network access. Mock or stub models behind small interfaces.
- Geometry and statistics code (UTM transforms, similarity-transform pose extraction, R expansion, conformal
  calibration, Wilson CIs) needs exact-value unit tests. These are cheap and catch the worst bugs.

## Project
GNSS-denied UAV visual geo-localization (CENG 407/408 senior project).

**Task:** From daytime nadir RGB UAV frames, estimate a 4-DoF pose: position x/y (UTM, meters), heading,
and altitude above ground. Each estimate comes with a confidence score and a calibrated 90% error radius.
All processing happens at the **ground control station (GCS)**, never onboard. The UAV only sends frames and
telemetry, and the RF link is simulated. Out of scope: oblique, night or thermal cameras, and flight control.

**Constraint:** use pre-trained models; no intensive training.

## Pipeline (coarse-to-fine)
1. **Reference map:** tiles with 50% overlap, sized to the UAV footprint (multi-scale for wide altitude
   ranges). Store each tile's geotransform and work in UTM. Extract DINOv2 features, compare
   VLAD+PCA, GeM and CLS aggregation, and index with FAISS.
2. **Retrieval:** north-align the query using telemetry heading and scale it using barometric altitude.
   Search within radius R of the last reliable position. R grows with elapsed time × max speed, where elapsed
   time = frames since the last fix × transmission interval. Without a prior, search the whole map.
3. **Re-ranking:** SuperPoint + LightGlue (also evaluate LoFTR), ranked by RANSAC inlier count.
4. **Pose:** run RoMa (dense) only on the top 1–3 tiles and fit a similarity transform with RANSAC.
   Position comes from the image center, heading from the rotation, altitude from scale + map resolution + FOV.
5. **Confidence & uncertainty:** combine match count, inlier ratio and the top-2 margin. Below the threshold,
   output "no reliable position found" and expand R. Calibrate the confidence score into a 90% error radius on
   validation data. On a comms outage, the radius is the last error radius + speed coefficient × elapsed time,
   with the coefficient calibrated by split conformal prediction on outage samples from separate flights.

## Data & evaluation rules
- Datasets: public UAV–satellite sets (e.g. UAV-VisLoc, SatLoc) plus open reference maps.
- Split the data into **geographically disjoint** dev, validation and test regions. Set thresholds and calibration
  **only on validation**, and never touch the test regions during development. Evaluate on one extra
  independent dataset to check generalization.
- Group A experiments: aggregation method, matcher config, heading error (0/10/30°), search radius R
  (3+ levels plus full map), and stratified by altitude and terrain. Compare against the open-source baseline
  (Gurgu et al. 2022).
- Group B experiments (best config from A): transmission interval (1/5/10 s), SNR (20/10/0 dB, simulated with
  AWGN + packet loss), and random comms outages.
- Metrics: success within 5/10/25/50 m, median/mean error, heading error, relative altitude error,
  time per frame, coverage, radius calibration, and retrieval recall per R.
- Statistics: Wilson 95% CIs with flight-level bootstrap, McNemar and Wilcoxon tests (paired, α=0.05) with Holm
  correction, TOST for H1, and mixed-effects logistic regression (flight as a random effect) for H2. Fix
  metrics and thresholds before looking at test results.

## Deliverable
A web-based GCS interface that shows the estimates and uncertainty regions.
