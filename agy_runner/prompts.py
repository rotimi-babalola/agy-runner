"""Prompt templates and JSON schemas driving the user's local Agent Skills."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .config import BrowserVerifyConfig
from .github import GitHubComment, GitHubIssue, GitHubPR

TO_SPEC_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "spec_updated": {"type": "boolean"},
        "summary": {"type": "string"},
        "testing_seams": {
            "type": "array",
            "items": {"type": "string"},
        },
    },
    "required": ["spec_updated", "summary"],
}

TO_TICKETS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "rationale": {"type": "string"},
        "tickets": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "properties": {
                    "number": {"type": "integer"},
                    "title": {"type": "string"},
                    "slug": {"type": "string"},
                    "blocked_by": {
                        "type": "array",
                        "items": {"type": "integer"},
                    },
                    "deliverable": {"type": "string"},
                },
                "required": ["number", "title", "slug", "blocked_by", "deliverable"],
            },
        },
    },
    "required": ["rationale", "tickets"],
}

FULL_REVIEW_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "overall_score": {"type": "integer", "minimum": 1, "maximum": 5},
        "s1_count": {"type": "integer", "minimum": 0},
        "s2_count": {"type": "integer", "minimum": 0},
        "s3_count": {"type": "integer", "minimum": 0},
        "s4_count": {"type": "integer", "minimum": 0},
        "s5_count": {"type": "integer", "minimum": 0},
        "merged_verdict": {"type": "string"},
        "blocking_summary": {"type": "string"},
        "review_markdown": {"type": "string"},
    },
    "required": [
        "overall_score",
        "merged_verdict",
        "blocking_summary",
        "review_markdown",
    ],
}

PR_CHAT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["answered", "edited"]},
        "reply_markdown": {"type": "string"},
        "commit_summary": {"type": "string"},
    },
    "required": ["action", "reply_markdown"],
}

STACK_AUDIT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "passed": {"type": "boolean"},
        "overall_score": {"type": "integer", "minimum": 1, "maximum": 5},
        "missing_requirements": {
            "type": "array",
            "items": {"type": "string"},
        },
        "integration_risks": {
            "type": "array",
            "items": {"type": "string"},
        },
        "audit_markdown": {"type": "string"},
    },
    "required": ["passed", "overall_score", "audit_markdown"],
}

BOOST_ATTACK_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "broken": {"type": "boolean"},
        "severity": {"type": "integer", "minimum": 1, "maximum": 5},
        "repro_summary": {"type": "string"},
        "attack_markdown": {"type": "string"},
    },
    "required": ["broken", "severity", "repro_summary", "attack_markdown"],
}

LEARN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "has_learnings": {"type": "boolean"},
        "summary": {"type": "string"},
        "rules_markdown": {"type": "string"},
        "suggested_targets": {
            "type": "array",
            "items": {"type": "string"},
        },
    },
    "required": ["has_learnings", "summary", "rules_markdown"],
}


def _skill_path(skills_dir: Path, name: str) -> str:
    return str(skills_dir / name / "SKILL.md")


def _tmp_repo_slug(repo: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "-", repo).strip("-") or "repo"


def fenced_code_block(text: str, *, info: str = "") -> str:
    """Wrap `text` in a backtick fence longer than any backtick run inside `text`."""
    longest = max((len(m.group(0)) for m in re.finditer(r"`+", text)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}{info}\n{text}\n{fence}"


def _format_browser_verify_section(
    skills_dir: Path,
    browser_verify: BrowserVerifyConfig | None,
    *,
    readonly: bool,
) -> str:
    if browser_verify is None or not browser_verify.enabled:
        return ""
    checks = ", ".join(browser_verify.checks)
    lines = [
        "",
        "Browser verification (Chrome DevTools / `/browser` — ENABLED for this repo):",
        f"- If present, read `{_skill_path(skills_dir, 'browser-testing-with-devtools')}`.",
        f"- Required checks: {checks}.",
    ]
    if not readonly and browser_verify.dev_command:
        lines.append(
            f"- Local dev server command (if not already running): `{browser_verify.dev_command}`"
        )
    if browser_verify.url:
        lines.append(f"- Target URL to verify: `{browser_verify.url}`")
    if readonly:
        lines.append(
            "- Inspect the rendered UI against an already-running dev server (do NOT start "
            "processes that write cache/build files into the git worktree or modify repository files); "
            "report any console errors, failed network requests, or layout/accessibility regressions "
            "as `[S1]`–`[S3]` findings in `review_markdown`."
        )
    else:
        lines.append(
            "- After unit tests pass, verify the affected UI flows in a real browser "
            "(zero unexpected console/network errors and clean layout) before committing."
        )
    return "\n".join(lines)


def build_to_spec_prompt(
    *, skills_dir: Path, repo: str, issue: GitHubIssue
) -> str:
    tmp_spec_path = f"/tmp/agy-{_tmp_repo_slug(repo)}-issue-{issue.number}-spec.md"
    return f"""You are running in unattended local automation mode on repository `{repo}`.

First, read and follow the skill instructions at:
`{_skill_path(skills_dir, "to-spec")}`

Task:
Turn GitHub issue #{issue.number} into a complete specification and update that SAME GitHub issue body (do NOT create a duplicate issue).

Issue details:
- Repo: `{repo}`
- Issue: #{issue.number} ({issue.url})
- Title: {issue.title}
- Current body:
```markdown
{issue.body}
```

Unattended mode overrides (CRITICAL):
1. Do NOT pause to interview the user or ask for confirmation on testing seams. Explore the codebase, choose the cleanest high-level testing seams, and proceed immediately.
2. Preserve the original short problem note inside a collapsed `<details><summary>Original issue</summary>...</details>` block at the bottom, and replace the main issue body with the full spec template from `to-spec`:
   - Write the full updated markdown body to a temporary file under `/tmp` (e.g. `{tmp_spec_path}`) using file write tools (never inside the git repo).
   - Update the issue with a standalone command: `gh issue edit {issue.number} --repo {repo} --body-file {tmp_spec_path}`.
   - Do NOT use shell command substitution (`$(...)`), heredocs (`<<`), pipes, or `&&` chains with `gh` (those break prefix-based permission allow rules in unattended mode).
3. Do NOT modify or commit any repository code files during this step.
4. Return JSON matching the required schema."""


def build_to_tickets_prompt(
    *, skills_dir: Path, repo: str, parent_issue: GitHubIssue
) -> str:
    tmp_ticket_path = (
        f"/tmp/agy-{_tmp_repo_slug(repo)}-issue-{parent_issue.number}-ticket-1.md"
    )
    return f"""You are running in unattended local automation mode on repository `{repo}`.

First, read and follow the skill instructions at:
`{_skill_path(skills_dir, "to-tickets")}`

Task:
Break the specification in parent GitHub issue #{parent_issue.number} into an ordered sequence of tracer-bullet sub-tickets and publish them to GitHub Issues on `{repo}`.

Parent issue:
- Repo: `{repo}`
- Issue: #{parent_issue.number} ({parent_issue.url})
- Title: {parent_issue.title}
- Spec body:
```markdown
{parent_issue.body}
```

Unattended mode overrides (CRITICAL):
1. Skip Step 4 ("Quiz the user"). Do NOT wait for human approval. Use your best engineering judgment to pick the recommended vertical-slice breakdown.
2. Keep the breakdown practical for a **stacked PR chain**:
   - Aim for 1–5 small, cleanly ordered, strictly sequential vertical slices (each ticket builds cleanly on top of the previous one).
   - If the spec is small enough for a single clean PR, create 1 ticket rather than over-splitting.
3. Publish each ticket to GitHub Issues in dependency order (blockers first):
   - Write each ticket's markdown body to a temporary file under `/tmp` (e.g. `{tmp_ticket_path}`) using file write tools (never inside the git repo).
   - Create each issue with a standalone command: `gh issue create --repo {repo} --title "..." --body-file {tmp_ticket_path}` (with any `--label` flags as needed).
   - CRITICAL: Do NOT use shell command substitution (`$(cat <<'EOF' ...)`), heredocs (`<<`), pipes, or `&&` chains with `gh issue create` (those break prefix-based permission allow rules in unattended mode and will abort the session).
   - Include `Parent: #{parent_issue.number}` in each ticket body and reference real issue numbers for `Blocked by`.
   - Do NOT run mutating `gh api` calls (the `Parent: #{parent_issue.number}` link in the body is sufficient, and unapproved `gh api` calls will abort unattended mode).
   - Do NOT modify or close the parent issue #{parent_issue.number}.
4. Do NOT modify or commit any repository code files during this step.
5. Return the ordered tickets list (topological / stacked PR order, base ticket first) in the required JSON schema."""


def build_implement_prompt(
    *,
    skills_dir: Path,
    repo: str,
    parent_issue: GitHubIssue,
    sub_issue_number: int,
    sub_issue_title: str,
    branch_name: str,
    base_branch: str,
    step_index: int,
    total_steps: int,
    browser_verify: BrowserVerifyConfig | None = None,
) -> str:
    browser_section = _format_browser_verify_section(
        skills_dir, browser_verify, readonly=False
    )
    return f"""You are running in unattended local automation mode on repository `{repo}`.

First, read and follow the skill instructions at:
- `{_skill_path(skills_dir, "implement")}`
- `{_skill_path(skills_dir, "tdd")}` (where applicable)

Task:
Implement **ONLY** sub-ticket #{sub_issue_number} ("{sub_issue_title}"), which is step {step_index} of {total_steps} in a stacked PR chain for parent issue #{parent_issue.number}.

Context:
- Current git branch: `{branch_name}` (branched from `{base_branch}`)
- Fetch the full sub-ticket body using: `gh issue view {sub_issue_number} --repo {repo}`
- Also read the parent spec if needed: `gh issue view {parent_issue.number} --repo {repo}`

Execution rules (CRITICAL):
1. Stay strictly scoped to sub-ticket #{sub_issue_number}. Do not implement future sub-tickets early.
2. Follow TDD at the agreed testing seams. Run typechecking, lint (if configured), and the full relevant test suite until green.
3. Commit all your changes cleanly to the current branch `{branch_name}` (do NOT push or open a PR—the runner handles pushing, PR creation, and the fresh-window full code review).
4. Do NOT modify unrelated files or leave untracked scratch files behind.{browser_section}"""


def build_full_review_prompt(
    *,
    skills_dir: Path,
    repo: str,
    pr: GitHubPR,
    sub_issue_number: int,
    parent_issue_number: int,
    base_ref: str,
    review_round: int,
    browser_verify: BrowserVerifyConfig | None = None,
) -> str:
    browser_section = _format_browser_verify_section(
        skills_dir, browser_verify, readonly=True
    )
    return f"""You are an independent code reviewer starting in a **completely fresh session** with zero prior implementation context.

Read and strictly follow ALL THREE skill files (do NOT skip any dependency):
1. `{_skill_path(skills_dir, "full-code-review")}`
2. `{_skill_path(skills_dir, "code-review-and-quality")}`
3. `{_skill_path(skills_dir, "thermo-nuclear-code-quality-review")}`

Target to review:
- Repository: `{repo}`
- Pull Request: #{pr.number} ({pr.url}) — Review Round {review_round}
- Sub-ticket: #{sub_issue_number} (Parent spec: #{parent_issue_number})
- Exact diff range to review: `git diff {base_ref}...HEAD` (and inspect surrounding files for context, tests, and invariants).

Rules (CRITICAL):
1. Do NOT edit any files or make commits. You are strictly reviewing.
2. Fetch sub-ticket #{sub_issue_number} (`gh issue view {sub_issue_number} --repo {repo}`) so you verify the change matches its acceptance criteria as well as code quality.
3. Run both `code-review-and-quality` and `thermo-nuclear-code-quality-review`, merge findings verbatim per `full-code-review`, tag every finding `[S1]`–`[S5]`, and compute the overall `1–5` severity score (`1` = Critical, `5` = Minimal).
4. Put the complete merged markdown report in `review_markdown`, put the integer `1..5` score in `overall_score`, and summarize all `[S1]`/`[S2]`/`[S3]` items to fix in `blocking_summary` (or "None" if score is 4 or 5).{browser_section}"""


def build_fix_review_prompt(
    *,
    skills_dir: Path,
    repo: str,
    pr: GitHubPR,
    sub_issue_number: int,
    review_round: int,
    overall_score: int,
    review_markdown: str,
) -> str:
    return f"""You are running in unattended local automation mode to resolve code review findings on PR #{pr.number} (`{repo}`).

Context:
- Current branch: `{pr.head_ref}` (targeting `{pr.base_ref}`)
- Sub-ticket: #{sub_issue_number}
- Review Round {review_round} scored **{overall_score}/5** (threshold to ship is 4/5 or 5/5).

Full Code Review findings to address:
```markdown
{review_markdown}
```

Instructions (CRITICAL):
1. Fix every `[S1]` (Critical), `[S2]` (High), and `[S3]` (Moderate) finding thoroughly at the root cause—no superficial workarounds, no suppressing linters/types, and no deleting or weakening tests.
2. You may also address straightforward `[S4]` improvements if they sit cleanly in the same area, without scope creep.
3. Re-run typecheck, lint, and tests until everything passes cleanly.
4. Commit all fixes to `{pr.head_ref}` with a clear commit message referencing Round {review_round} review fixes. (Do NOT push—the runner will push and trigger the next fresh-window review.)"""


def build_pr_chat_prompt(
    *,
    repo: str,
    pr: GitHubPR,
    comment: GitHubComment,
    parent_issue_number: int | None,
    sub_issue_number: int | None,
) -> str:
    location = (
        f"Inline review comment on `{comment.path}` line {comment.line}"
        if comment.path
        else "General PR conversation comment"
    )
    ticket_context = (
        f"- Parent spec issue: #{parent_issue_number}\n- Sub-ticket: #{sub_issue_number}"
        if parent_issue_number and sub_issue_number
        else "- Check the PR body for linked issues."
    )
    return f"""The repository owner asked a question or requested a follow-up change on PR #{pr.number} (`{repo}`).

PR details:
- PR: #{pr.number} — {pr.title} ({pr.url})
- Branch: `{pr.head_ref}` targeting `{pr.base_ref}`
{ticket_context}
- Comment type: {location}
- Comment from @{comment.author}:
```markdown
{comment.body}
```

Instructions (CRITICAL):
1. Inspect the PR diff (`git diff origin/{pr.base_ref}...HEAD`) and relevant codebase files first so every answer is grounded in the actual code.
2. Decide whether the user is **asking a question** or **requesting a code change**:
   - **Question only (`action: "answered"`):** Do NOT edit any files. Answer clearly in plain, everyday words referencing specific files/functions and explaining the reasoning/tradeoffs.
   - **Change requested (`action: "edited"`):** Implement the requested change cleanly on `{pr.head_ref}`, run typecheck & tests until green, commit to `{pr.head_ref}` (do NOT push—the runner pushes and restacks downstream PRs), and explain what you changed and why in simple words.
3. Return JSON matching the required schema."""


def build_stack_audit_prompt(
    *,
    repo: str,
    parent_issue: GitHubIssue,
    default_branch: str,
    top_branch: str,
    stack_summary: str,
) -> str:
    spec_block = fenced_code_block(parent_issue.body, info="markdown")
    return f"""You are an independent **Success Auditor** starting in a completely fresh session with zero prior implementation context.

Task:
Audit the **combined stacked PR diff** for parent issue #{parent_issue.number} (`{repo}`) against the parent issue's full specification before the stack is marked ready to merge.

Context:
- Repository: `{repo}`
- Parent issue: #{parent_issue.number} — {parent_issue.title} ({parent_issue.url})
- Combined diff range: `git diff origin/{default_branch}...HEAD` (currently at top-of-stack branch `{top_branch}`)
- Stacked PRs included:
{stack_summary}
- Parent specification:
{spec_block}

Audit checklist (CRITICAL):
1. Do NOT edit any files or make commits. You are strictly auditing.
2. Verify every requirement and acceptance criterion in parent issue #{parent_issue.number} is actually satisfied by the combined diff (catch requirements silently dropped between sub-tickets).
3. Verify cross-PR integration seams, shared types/interfaces, docs, and tests cohere cleanly on the combined stack without regressions.
4. Score the overall combined stack `1–5` (`1` = critical spec gaps or broken integration, `4–5` = ready to merge). Set `passed: true` only when all critical parent requirements are met and no blocking integration risks remain.
5. Return JSON matching the required schema with `missing_requirements`, `integration_risks`, and a concise, evidence-backed `audit_markdown`."""


def build_boost_attack_prompt(
    *,
    repo: str,
    pr: GitHubPR,
    base_ref: str,
    boost_round: int,
    prior_findings: str | None = None,
    focus_hint: str | None = None,
) -> str:
    prior_block = (
        "\nPrevious boost round findings that were just patched "
        "(actively try to break this fix or expose edge cases it missed):\n"
        f"{fenced_code_block(prior_findings, info='markdown')}\n"
        if prior_findings
        else ""
    )
    focus_block = (
        f"\nOwner focus hint: {focus_hint.strip()}\n"
        if focus_hint and focus_hint.strip()
        else ""
    )
    return f"""You are an adversarial **Bug Hunter** running in a completely fresh read-only session (Boost Round {boost_round}).

Task:
Actively try to **break** PR #{pr.number} (`{repo}`) by hunting for subtle, high-impact bugs that standard reviews miss.

Target:
- PR: #{pr.number} — {pr.title} ({pr.url})
- Diff range: `git diff {base_ref}...HEAD` (inspect surrounding callers, locks, persistence, and error paths too)
{focus_block}{prior_block}
Adversarial hunt focus (CRITICAL):
1. Do NOT edit any files or make commits. You are strictly hunting and proving bugs.
2. Focus on real, concrete failure modes: race conditions, deadlocks, lock-ordering bugs, TOCTOU / stale state, partial-failure corruption, auth/permission bypasses, crash recovery bugs, and unhandled edge inputs.
3. Ignore style nits or hypothetical issues without a concrete failure path.
4. Set `broken: true` ONLY if you found a concrete, reproducible bug (`severity` `1` = Critical .. `3` = Moderate). If the diff withstands adversarial scrutiny, set `broken: false`, `severity: 5` (or `4`), and summarize what you stress-tested in `attack_markdown`.
5. Return JSON matching the required schema."""


def build_boost_fix_prompt(
    *,
    repo: str,
    pr: GitHubPR,
    boost_round: int,
    repro_summary: str,
    attack_markdown: str,
) -> str:
    attack_block = fenced_code_block(attack_markdown, info="markdown")
    return f"""You are running in unattended local automation mode to patch adversarial bug-hunt findings on PR #{pr.number} (`{repo}`, Boost Round {boost_round}).

Branch: `{pr.head_ref}` (targeting `{pr.base_ref}`)
Summary to fix: {repro_summary}

Adversarial report:
{attack_block}

Instructions (CRITICAL):
1. Fix every concrete bug above at the root cause—no superficial guards or silent swallowing of errors.
2. Add focused regression test(s) reproducing the failure mode(s) so a follow-up adversarial round cannot break the fix.
3. Run typecheck, lint (if configured), and the full relevant test suite until green.
4. Commit all fixes to `{pr.head_ref}` cleanly (do NOT push—the runner will push and run the next adversarial verification round)."""


def build_learn_prompt(
    *,
    repo: str,
    pr: GitHubPR,
    base_ref: str,
    comments_markdown: str,
    diff_command: str | None = None,
) -> str:
    diff_hint = diff_command or f"git diff {base_ref}...HEAD"
    comments_block = fenced_code_block(comments_markdown, info="markdown")
    return f"""You are running in read-only **Session Learning** mode (`/learn`) for PR #{pr.number} on `{repo}`.

Task:
Inspect the PR diff (`{diff_hint}`) together with the review-round findings and human `/agy` feedback below, and distill **reusable, high-signal engineering rules or skill updates** so future automated runs avoid repeating the same mistakes.

PR details:
- PR: #{pr.number} — {pr.title} ({pr.url})
- Branch: `{pr.head_ref}` targeting `{pr.base_ref}`

PR Review & Human Feedback History:
{comments_block}

Rules (CRITICAL):
1. Do NOT edit any files or make commits.
2. Extract ONLY generalizable, durable lessons (repo conventions, recurring testing pitfalls, invariants, permission/CLI traps, architecture constraints). Skip one-off typo fixes or ticket-specific details.
3. If there are no durable lessons worth saving, set `has_learnings: false`.
4. Otherwise set `has_learnings: true`, write crisp bullet-point rules in `rules_markdown` (ready to paste into `AGENTS.md`, `.gemini/rules/`, or a `SKILL.md`), and list recommended target file paths in `suggested_targets`.
5. Return JSON matching the required schema."""
