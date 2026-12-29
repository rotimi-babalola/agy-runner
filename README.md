# agy-runner

A lightweight, zero-dependency local GitHub issue watcher & stacked-PR runner powered by the **official, unmodified Antigravity CLI (`agy -p`)**.

Add a label (`ai-build`) to a rough GitHub issue and `agy-runner` runs your full spec → tickets → stacked PR → fresh-context code review & fix pipeline locally in isolated git worktrees, then notifies you when the PR stack is ready to test and merge.

---

## How it works

1. You add the **`ai-build`** label to any rough GitHub issue (created by you).
2. **`to-spec`** (fresh `agy -p` session) explores the repo and updates that parent issue with a full spec.
3. **`to-tickets`** (fresh `agy -p` session) chooses a tracer-bullet vertical slice breakdown and creates linked GitHub sub-issues in dependency order.
4. **Stacked PR loop** (one sub-ticket at a time, inside an isolated `git worktree` under `~/.agy-runner/worktrees/`):
   - Cuts a branch from the previous PR's branch (starting from your default branch).
   - **`implement`** (fresh `agy -p` session) writes code + tests and commits.
   - Pushes the branch via your local `gh` / `git` auth and opens a **Draft PR** (so your normal cloud preview deploy triggers automatically—no deploy secrets ever touch the agent).
   - **`full-code-review`** (completely fresh `agy -p` session—no shared context from implementation) runs both `code-review-and-quality` and `thermo-nuclear-code-quality-review` and computes a `1–5` severity score.
   - If the score is `1`, `2`, or `3`: a fresh fixer session resolves the findings, re-runs tests, pushes, and triggers a fresh re-review (capped at `max_review_rounds`, default `3`).
   - Once the score is `4/5` or `5/5`: flips the PR from Draft to **Ready for Review**, updates a stack navigation table across all PRs, and stacks the next sub-ticket cleanly on top.
5. **Interactive PR Q&A (`/agy`)**: Comment `/agy <question or tweak>` on any PR created by the runner. It replies in-thread with diff-grounded answers—or applies your requested change, pushes, and automatically rebases downstream PRs in the stack.
6. **Post-merge completion & cleanup**: Each PR links its sub-ticket with `Closes #<sub-ticket>`, and while `agy-runner watch` (or `watch --once`) runs, it detects when stacked PRs are merged and closes each merged sub-ticket as completed (including on partial stack merges and `--resume` runs). Once every PR in an issue's stack is merged, it logs a completion message, posts a final summary comment on the parent issue, removes runner labels, closes the parent issue as completed, sends a macOS notification, and cleans up the issue's local worktree(s).

---

## Google Terms of Service & Responsible Use

This project is designed to stay strictly within Google Antigravity's Terms of Service:

* **Unmodified official CLI only:** Runs the official `agy -p` binary locally as a subprocess. It **never** reads, extracts, copies, or proxies OAuth tokens or credentials.
* **Personal, single-user use:** Keep `allowed_authors` restricted to **your own GitHub username only**. Do not share or pool a personal subscription across a team (for shared team CI, use Google Cloud Vertex AI, Gemini API keys, or Gemini Enterprise).
* **Built-in rate-limit & safety guardrails:** Bounded parallel repos (`max_concurrent_issues` capped at `3`, default `1`, at most 1 active issue per repo), non-blocking `/agy` PR Q&A replies, minimum 15s polling interval (default `60s`), bounded review-fix rounds (default `3`), per-turn timeout (`25m`), and `--sandbox` enabled by default.
* **No secrets stored in this repo:** Your local config (`~/.agy-runner/config.json`) and state (`~/.agy-runner/state.json`) live outside the repository.

---

## Prerequisites

* **Python 3.10+** (standard library only—no `pip install` needed)
* **Antigravity CLI (`agy`)** signed in (`agy login`)
* **GitHub CLI (`gh`)** signed in (`gh auth login`)
* **Git** with a local clone of each repository you want to watch
* **Agent Skills** installed in `~/.agents/skills/`:
  * `to-spec`, `to-tickets`, `implement` (and `tdd`) from [mattpocock/skills](https://github.com/mattpocock/skills)
  * `full-code-review` & `thermo-nuclear-code-quality-review` from [rotimi-babalola/useful-skills](https://github.com/rotimi-babalola/useful-skills)
  * `code-review-and-quality` from [addyosmani/agent-skills](https://github.com/addyosmani/agent-skills)

---

## Installation

```bash
git clone <this-repo-url> ~/Documents/agy-runner
cd ~/Documents/agy-runner
chmod +x agy-runner

# Optional: put `agy-runner` on your PATH so you can run it from anywhere
mkdir -p ~/.local/bin
ln -sf "$(pwd)/agy-runner" ~/.local/bin/agy-runner
```

---

## Quick Setup

### 1. Initialize config (and add any extra repos)

```bash
# First repo (creates ~/.agy-runner/config.json):
agy-runner init \
  --github-user YOUR_GITHUB_USERNAME \
  --repo owner/first-repo \
  --local-path ~/code/first-repo

# Add more repos anytime:
agy-runner add-repo \
  --repo owner/second-repo \
  --local-path ~/code/second-repo
```

### 2. Pre-approve unattended commands in `~/.gemini/antigravity-cli/settings.json`

Because `agy -p` runs without an interactive terminal prompt, allow the test, `git`, and `gh` commands your repos need (and deny destructive ones):

```json
{
  "permissions": {
    "allow": [
      "command(git status)",
      "command(git diff)",
      "command(git log)",
      "command(git add)",
      "command(git commit)",
      "command(regex:(npm|pnpm|yarn|bun) (run )?(test|lint|typecheck|check|build|format).*)",
      "command(regex:(npx|pnpm exec|pnpm dlx) (vitest|jest|tsc|eslint|prettier|biome).*)",
      "command(npm ci)",
      "command(npm install)",
      "command(pnpm install)",
      "command(gh issue view)",
      "command(gh issue edit)",
      "command(gh issue create)",
      "command(gh pr view)",
      "command(gh pr diff)"
    ],
    "deny": [
      "command(rm -rf)",
      "command(sudo)",
      "command(git push --force)",
      "command(git reset --hard)"
    ]
  }
}
```

### 3. Verify setup & create GitHub labels

```bash
agy-runner doctor
agy-runner setup-labels
```

---

## Usage

| Goal | Command |
| :--- | :--- |
| **Hands-free mode (watch labels + `/agy` PR comments)** | `agy-runner watch` |
| **Run automatically on macOS login (LaunchAgent)** | `agy-runner install-launchd` |
| **Poll once and exit** | `agy-runner watch --once` |
| **Run one issue immediately** | `agy-runner run --repo owner/repo --issue 10 -v` |
| **Resume an interrupted issue (skips completed steps)** | `agy-runner run --repo owner/repo --issue 10 --resume -v` |
| **Run fresh-window `full-code-review` loop on one PR** | `agy-runner review --repo owner/repo --pr 15 -v` |
| **Run adversarial bug hunt (`/boost` loop) on one PR** | `agy-runner boost --repo owner/repo --pr 15 -v` |
| **Distill reusable rules from a PR (`/learn`)** | `agy-runner learn --repo owner/repo --pr 15 --write AGENTS.md` |
| **Answer `/agy` comments on one PR now** | `agy-runner chat --repo owner/repo --pr 15 -v` |

### Running unit tests & CI

```bash
python3 -m unittest discover -s tests -v
```

GitHub Actions (`.github/workflows/ci.yml`) automatically runs lint (`ruff`), type checking (`mypy`), syntax/config/CLI smoke checks, and the full test matrix (Python 3.11–3.13 on Ubuntu) on every PR (including stacked PRs targeting non-`main` branches) and on every push/merge to `main`.

---

## Configuration Options

### Per-phase model, effort, and mode overrides (`agy.phases`)

By default every phase uses the top-level `agy.model`, `agy.effort`, and `agy.mode`. You can override any of those per phase (`spec`, `tickets`, `implement`, `review`, `fix`, `chat`, `audit`, `boost`, `learn`)—for example, implementing with one model and running `full-code-review` with a different model and higher reasoning effort for cross-model verification:

```json
"agy": {
  "model": null,
  "effort": "high",
  "mode": "auto",
  "phases": {
    "implement": { "effort": "high" },
    "review": { "model": "gemini-4-neon", "effort": "xhigh" }
  }
}
```

Read-only phases (`spec`, `tickets`, `review`, `audit`, `boost`, and `learn`) are automatically enforced per attempt inside `AgyClient` with a git working-tree guard that restores the worktree and fails loudly if a read-only turn ever modifies or commits repository files. You can also opt into `"mode": "plan"` on a phase if desired (note: `mode: "plan"` is not forced by default on `review` because headless `agy -p --mode plan` can pause for plan approval depending on CLI version).

### Live Monitoring & Remote Control (`agy.use_server`)

Set `"use_server": true` under `agy` to pass `--server` on every `agy -p` turn so runs attach to Antigravity's shared local server instead of isolated one-off processes:

```bash
# Start the shared local server (or use remote-control, which doubles as the server):
agy server start
# Or steer sessions from your phone as well:
agy remote-control start

# Watch all live agy-runner turns across repos in real time:
agy agentview
```

Every PR review comment, `/agy` reply, and failure diagnostic also includes a copy-pasteable `agy --conversation <id>` (or `agy --server --conversation <id>`) resume command so you can jump straight into any session locally. Run `agy-runner doctor` to verify that the shared server is reachable when `use_server` is enabled.

### Plan Approval Gate (`require_plan_approval`)

Set `"require_plan_approval": true` on any repo entry to pause right after `to-spec` and `to-tickets` finish (before writing any code or opening PRs):

1. `agy-runner` updates the parent spec, creates the ordered sub-tickets, swaps the label to **`ai-plan-review`**, and notifies you.
2. You review or tweak the parent spec and sub-ticket bodies on GitHub (to change ticket ordering or re-split tickets, re-run without `--resume`).
3. Add the **`ai-plan-approved`** label (or run `agy-runner run --repo owner/repo --issue <N> --resume`) and `agy-runner` immediately resumes into Phase 3 to build the stacked PRs.

Run `agy-runner setup-labels` to create `ai-plan-review` and `ai-plan-approved` on your repos.

### Post-Stack Success Auditor (`audit_stack`)

Set `"audit_stack": true` on any repo entry to run one final fresh, read-only audit (`phase: "audit"`) after all PRs in the stack pass individual reviews (keeping draft PRs in Draft until the audit passes). It inspects the full combined diff (`default_branch...top_of_stack`) against the **parent issue specification**, checks for dropped requirements or cross-PR integration gaps, posts an audit report on the parent issue, and pauses with `ai-needs-human` if blocking gaps are found.

### Browser Verification Hook (`browser_verify`)

For web/frontend repositories, enable `browser_verify` on a repo entry to instruct both `implement` and `full-code-review` turns to run Chrome DevTools (`/browser`) checks against your app:

```json
"browser_verify": {
  "enabled": true,
  "url": "http://localhost:3000",
  "dev_command": "npm run dev",
  "checks": ["console", "network", "layout", "a11y"]
}
```

### Adversarial Boost Bug Hunting (`ai-boost` / `/agy boost`)

Run multi-round adversarial bug hunting (focused on race conditions, deadlocks, state corruption, and subtle edge cases—each fresh round tries to break the previous round's fix, bounded by `boost_rounds`, default `2`):

* **Automatic per issue:** Add the **`ai-boost`** label alongside `ai-build` on high-risk issues (e.g. concurrency, auth, or migrations).
* **On-demand via PR comment:** Comment `/agy boost` on its own line (or `/agy boost: <focus hint>`) on any PR watched by `agy-runner` (fixes are automatically pushed and downstream PRs restacked, unless the stack is currently running).
* **On-demand via CLI:** Run `agy-runner boost --repo owner/repo --pr <N>`.

### Session Learning (`agy-runner learn`)

Turn past review rounds and `/agy` human corrections into permanent repo rules so `agy-runner` stops repeating the same mistakes (only trusted comments from `allowed_authors` and `agy-runner` review reports are ingested; relative `--write` paths resolve against the target repo's `local_path`):

```bash
# Preview distilled rules in your terminal:
agy-runner learn --repo owner/repo --pr 15

# Append distilled rules directly to AGENTS.md in the target repo (or any absolute path):
agy-runner learn --repo owner/repo --pr 15 --write AGENTS.md
```
