---
name: start-issue
description: Start work on an existing GitHub issue for this repo - check blockers, claim it, branch from up-to-date main and post a plan. Use when asked to work on, pick up, claim or begin an issue.
---

# Start work on an issue

Agent-neutral procedure. Run from the repository root.

## 1. Pick or find the issue
```sh
gh issue list --state open --limit 30
gh issue view <N>
```
No issue yet? Create one with `.claude/skills/create-issue/SKILL.md` first. Every change starts from an issue.

## 2. Check it is free and unblocked
- Already assigned or labelled `status:claimed` to someone else? Stop. Don't take it.
- Native blockers must all be closed:
```sh
gh api repos/{owner}/{repo}/issues/<N>/dependencies/blocked_by --jq '.[] | "\(.number) \(.state) \(.title)"'
```
If any are `open`, tell the human and pick another issue.

## 3. Claim it
```sh
gh issue comment <N> --body "/claim"
```
On **Windows Git Bash** prefix with `MSYS_NO_PATHCONV=1`, otherwise `/claim` becomes a Windows path and the bot
ignores it. Check the issue is now assigned to you. If you stop, comment `/release`.

## 4. Branch from up-to-date main
```sh
git switch main && git pull --ff-only && git switch -c <type>/<N>-<slug>
```
`type` is one of feat, fix, exp, docs, refactor, test, chore, ci. One issue = one branch = one PR. Never commit
to `main`. The working tree must be clean first (`git status`).

## 5. Post a short plan on the issue
```sh
gh issue comment <N> --body-file <plan.md>
```
3-6 bullets: approach, files or modules to touch, which tests cover each acceptance criterion. Keep the plan file
outside the repo.

## 6. Tests first
Write or extend tests for the acceptance criteria before or alongside the code. A bug fix needs a regression test
that fails without the fix. Then implement in small Conventional Commits, e.g. `feat(retrieval): add GeM pooling (#12)`.
When ready, follow `.claude/skills/open-pr/SKILL.md`.
