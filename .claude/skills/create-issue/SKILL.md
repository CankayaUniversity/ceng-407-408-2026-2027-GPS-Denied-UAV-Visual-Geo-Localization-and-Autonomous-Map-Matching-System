---
name: create-issue
description: Create a GitHub issue for this repo with the right title, labels, acceptance criteria and tasks. Use when asked to file, open or create an issue, or to split work into issues.
---

# Create an issue

Agent-neutral procedure. Any AI agent or human can follow it. If you can't run a terminal, write the title,
labels and body as described and give the `gh` command to a human to run.

## 0. Preconditions
- `gh` is authenticated as **your own** GitHub account: `gh api user --jq .login`.
- Run commands from the repository root.

## 1. Check it isn't already tracked
```sh
gh issue list --state all --search "<keywords>" --limit 20
```
If an open issue covers it, comment there instead. If a closed one does, reference it in the new issue.

## 2. Decide scope
- One issue = about **one PR** (one branch, < ~400 changed lines, reviewable in one sitting).
- Bigger than that? Create a **parent issue** that describes the goal, then one **sub-issue** per PR-sized
  piece (step 6). The parent's tasks list the sub-issues.
- One concern per issue. Don't bundle unrelated fixes.

## 3. Title
Conventional Commits style, imperative, ≤ 72 characters. The same prefix will be used for the branch and PR:
```
<type>(<area>): <what>
feat(retrieval): add GeM pooling for DINOv2 descriptors
fix(pose): correct heading sign in similarity transform
exp(matching): compare LightGlue vs LoFTR re-ranking on val regions
```
`type` ∈ feat, fix, exp, docs, refactor, test, chore, ci. `area` is one of the `area:` labels below, without the prefix.

## 4. Labels (required)
Every issue gets **exactly one `type:`**, **at least one `area:`**, and **exactly one `priority:`**.

| Label | Use for |
|---|---|
| `type:feature` | new functionality |
| `type:bug` | broken behavior or wrong results |
| `type:experiment` | experiment, ablation, evaluation run |
| `type:docs` / `type:refactor` / `type:test` / `type:chore` / `type:ci` | as named |
| `area:data` | datasets, loaders, dev/val/test region splits |
| `area:map-tiling` | Stage 1: tiling, UTM, geotransforms |
| `area:retrieval` | Stages 1–2: DINOv2 features, VLAD/GeM/CLS, FAISS, search radius R |
| `area:matching` | Stage 3: SuperPoint+LightGlue / LoFTR re-ranking |
| `area:pose` | Stage 4: RoMa, similarity transform, 4-DoF output |
| `area:confidence` | Stage 5: confidence score, rejection, error-radius calibration, conformal |
| `area:comms-sim` | RF link simulation: interval, SNR/AWGN, packet loss, outages |
| `area:evaluation` | metrics, statistical tests, baseline comparison |
| `area:gcs-ui` | web GCS interface |
| `area:infra` | packaging, CI, tooling |
| `priority:p0` | blocks other work, do first |
| `priority:p1` | normal (default) |
| `priority:p2` | nice to have |

There is **no** `status:blocked` label. Track dependencies with GitHub's native blocked-by links (step 6).
Don't add `status:claimed` yourself. The `/claim` command manages it. Leave `status:needs-triage` off if
you're confident the labels and scope are right; add it if they aren't.

## 5. Body
Write the body to a temporary file (outside the repo, or delete it afterwards) using the template for the type.
These match the issue forms in `.github/ISSUE_TEMPLATE/`.

**Feature / docs / refactor / test / chore / ci**
```markdown
### Goal
<what should exist or work when done, and why it matters for the pipeline>

### Acceptance criteria
- [ ] <verifiable condition; each maps to a test or measurable result>

### Tasks
- [ ] Write tests for the acceptance criteria
- [ ] <implementation step>
- [ ] <docs / config update if needed>

### Area
<area(s)>

### Notes / references
<parent issue, related issues, proposal section, papers, links; dependencies go in step 6, not here>
```

**Bug**
```markdown
### What happens
### Expected behavior
### Steps to reproduce
<commands, config, data subset, commit hash>
### Acceptance criteria
- [ ] Regression test that fails before the fix and passes after
### Area
### Environment
```

**Experiment**
```markdown
### Question / hypothesis
### Setup
<variables and levels, fixed config, dataset + split (dev/val; test only if explicitly approved), seeds>
### Metrics and success criteria
<fixed before looking at results>
### Tasks
- [ ] Add a config file under `configs/`
- [ ] Run and log results with the commit hash
- [ ] Post the results table/plots in the PR
### Area
```

Writing good tasks:
- Each task is a concrete, checkable step (an action plus its output), not "work on X".
- Include the tests explicitly. Geometry and statistics code needs exact-value unit tests.
- Name the files or modules you expect to touch when you know them.
- Record dependencies with GitHub's native blocked-by link (step 6). Don't use a label or a plain-text
  "Blocked by #N" note as the source of truth.

## 6. Create it
```sh
gh issue create \
  --title "feat(retrieval): add GeM pooling for DINOv2 descriptors" \
  --label "type:feature" --label "area:retrieval" --label "priority:p1" \
  --body-file /path/to/body.md
```
Sub-issue of a parent (GitHub needs the child's internal id, not its number):
```sh
child_id=$(gh api repos/{owner}/{repo}/issues/<child-number> --jq .id)
gh api -X POST repos/{owner}/{repo}/issues/<parent-number>/sub_issues -F sub_issue_id="$child_id"
```

Dependencies: if this issue waits on another **open** issue, link it with GitHub's native "blocked by"
relationship (needs the blocker's internal id, not its number). Skip blockers that are already closed.
```sh
blocker_id=$(gh api repos/{owner}/{repo}/issues/<blocker-number> --jq .id)
gh api -X POST repos/{owner}/{repo}/issues/<blocked-number>/dependencies/blocked_by -F issue_id="$blocker_id"
# verify
gh api repos/{owner}/{repo}/issues/<blocked-number>/dependencies/blocked_by --jq '.[].number'
```
GitHub then shows the issue as blocked and clears it when the blocker closes. If a dependency changes,
update the link (`DELETE .../dependencies/blocked_by/<blocker-id>`) instead of editing text.

## 7. After creating
- Report the issue URL.
- To start working on it right away, claim it: `gh issue comment <N> --body "/claim"`, then follow the
  workflow in `AGENTS.md` (branch `<type>/<N>-<slug>`).
  On **Windows Git Bash**, use `MSYS_NO_PATHCONV=1 gh issue comment <N> --body "/claim"`. Otherwise Git Bash
  turns `/claim` into a Windows path and the bot ignores it. Check the posted comment reads exactly `/claim`.
- Don't create issues in bulk without a human confirming the list first.
