---
name: merge-pr
description: Merge a pull request in this repo safely - confirm with a human, require green CI, resolve conflicts, squash and delete the branch. Use when asked to merge a PR.
---

# Merge a pull request

AGENTS.md says to **ask a human before merging**. Proceed only if the human named the PR(s) to merge in this
conversation. `main` has no branch protection, so these checks are the only guard.

## 1. Inspect each PR
```sh
gh pr view <PR> --json number,title,state,isDraft,mergeable,mergeStateStatus,headRefName,statusCheckRollup
```
- `state` is `OPEN` and not a draft.
- `ci` and `pr-hygiene` both `SUCCESS`. **Never merge with failing, pending or missing checks.** Wait with
  `gh pr checks <PR> --watch`.
- `mergeable` is `MERGEABLE`. If `CONFLICTING`, go to step 2.
- The PR body links its issue (`Closes #N`).

## 2. Resolve conflicts on the PR branch (never on main)
```sh
git fetch origin && git switch <branch> && git merge origin/main
```
- Resolve conflicts keeping both sides' intent (common in `src/uav_geoloc/__init__.py` `__all__`; then
  `uv run ruff check --fix --select RUF022,RUF068 <file>`).
- Re-run the local checks from `open-pr` step 1.
- Push. Pushing someone else's branch is outward-facing: if a pre-push hook blocks commits by other authors, stop
  and ask the human. Don't use `--no-verify` unless they explicitly allow it for that push.
- Wait for CI again.
- Rewriting history (amend, force-push) only with `--force-with-lease`, only on the feature branch, and only when
  the human asked for it.

## 3. Merge
```sh
gh pr merge <PR> --squash --delete-branch
gh pr view <PR> --json state --jq .state     # expect MERGED
git switch main && git pull --ff-only
```
Squash only. Never force-push `main`. When merging several PRs, merge one, then re-check the next one's
`mergeStateStatus`, since it may now conflict.

## 4. Report
Say which PRs merged, which were not and why (conflicts, pending/failed CI, blocked push).
