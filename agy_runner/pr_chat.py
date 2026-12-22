"""Standalone PR review, adversarial boost, session learning, and `/agy` comment workflows."""

from __future__ import annotations

import logging
import os
import re
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .agy import AgyClient
from .config import RepoConfig, RunnerConfig
from .git_ops import (
    checkout_existing_remote_branch,
    checkout_pr_head_for_inspection,
    ensure_worktree,
    push_branch,
    restack_branch,
)
from .github import GitHubClient, GitHubComment, GitHubPR
from .pr_gates import ensure_committed, review_and_fix_pr, run_boost_loop
from .prompts import (
    LEARN_SCHEMA,
    PR_CHAT_SCHEMA,
    build_learn_prompt,
    build_pr_chat_prompt,
)
from .stack import BOT_MARKER, notify_macos, pr_worktree_path
from .state import IssueRunState, StateStore

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class LearnResult:
    """Typed output of `run_pr_learn`."""

    has_learnings: bool
    summary: str
    rules_markdown: str
    suggested_targets: tuple[str, ...]
    conversation_id: str | None
    written_to: Path | None = None


def matches_chat_trigger(body: str, trigger: str) -> bool:
    """Match trigger as a standalone token (won't misfire inside URLs or paths)."""
    pattern = rf"(?:^|\s){re.escape(trigger)}(?:\s|$|[:.,?!])"
    return bool(re.search(pattern, body, re.IGNORECASE))


def parse_boost_command(body: str, trigger: str) -> tuple[bool, str | None]:
    """Match a standalone `<trigger> boost` command line with optional `: <focus>` hint.

    Requiring a standalone command line prevents ordinary PR requests such as
    `/agy boost the retry limit to 5` from accidentally launching an adversarial hunt.
    """
    pattern = rf"^[ \t]*{re.escape(trigger)}[ \t]+boost(?:[ \t]*[:—–-]+[ \t]*(.+?))?[ \t]*$"
    match = re.search(pattern, body, re.IGNORECASE | re.MULTILINE)
    if not match:
        return False, None
    focus = match.group(1).strip() if match.group(1) else None
    return True, focus or None


def is_boost_command(body: str, trigger: str) -> bool:
    """Return True when a PR comment invokes a standalone `<trigger> boost` command."""
    matched, _focus = parse_boost_command(body, trigger)
    return matched


def _active_running_stack(
    state_store: StateStore,
    repo: str,
    stack_lookup: tuple[IssueRunState, int] | None,
) -> IssueRunState | None:
    """Return the tracked stack if it is currently running an issue pipeline."""
    if stack_lookup is None:
        return None
    active_stack = state_store.get_issue(repo, stack_lookup[0].parent_issue)
    if active_stack is not None and active_stack.status == "running":
        return active_stack
    return None


def _prepare_pr_worktree(
    *,
    config: RunnerConfig,
    repo_cfg: RepoConfig,
    pr: GitHubPR,
    state_store: StateStore,
    allow_merged_fallback: bool = False,
) -> tuple[Path, tuple[IssueRunState, int] | None, int | None, int | None]:
    """Prepare an isolated detached-HEAD `pr-<N>` worktree and resolve stack metadata.

    PR operations always use their own `pr-<N>` worktree checked out in detached
    HEAD so they never collide with an `issue-<N>` worktree or a sibling PR chat.
    """
    stack_lookup = state_store.find_stack_for_pr(repo_cfg.repo, pr.number)
    parent_num: int | None = None
    sub_num: int | None = None
    if stack_lookup is not None:
        issue_state, stack_idx = stack_lookup
        parent_num = issue_state.parent_issue
        sub_num = issue_state.stack[stack_idx].sub_issue_number

    worktree_dir = pr_worktree_path(config, repo_cfg, pr.number)
    ensure_worktree(
        repo_root=repo_cfg.local_path,
        worktree_dir=worktree_dir,
        start_ref=repo_cfg.default_branch,
    )
    if allow_merged_fallback:
        checkout_pr_head_for_inspection(
            worktree_dir=worktree_dir,
            pr_number=pr.number,
            head_ref=pr.head_ref,
            state=pr.state,
        )
    else:
        checkout_existing_remote_branch(
            worktree_dir=worktree_dir, branch_name=pr.head_ref, detach=True
        )
    return worktree_dir, stack_lookup, parent_num, sub_num


def _atomic_write_text(target: Path, content: str) -> None:
    """Atomically write UTF-8 text to `target` via a sibling temp file."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent), prefix=f".{target.name}-", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
        os.replace(tmp_name, target)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def _restack_downstream(
    *,
    worktree_dir: Path,
    repo_cfg: RepoConfig,
    pr: GitHubPR,
    stack_lookup: tuple[IssueRunState, int],
    state_store: StateStore,
) -> list[str]:
    """Rebase downstream PRs in a tracked stack unless the stack is currently running."""
    active_stack = _active_running_stack(state_store, repo_cfg.repo, stack_lookup)
    if active_stack is not None:
        return [
            f"- Skipped restacking downstream PRs while issue #{active_stack.parent_issue} is still running."
        ]

    notes: list[str] = []
    issue_state, stack_idx = stack_lookup
    prev_branch = pr.head_ref
    for downstream in issue_state.stack[stack_idx + 1 :]:
        if downstream.is_terminal:
            continue
        ok = restack_branch(
            worktree_dir=worktree_dir,
            branch_name=downstream.branch,
            onto_branch=prev_branch,
        )
        if ok:
            note = (
                f"- Restacked PR #{downstream.pr_number} (`{downstream.branch}`) cleanly onto `{prev_branch}`."
            )
            LOG.info("%s", note)
            notes.append(note)
            prev_branch = downstream.branch
        else:
            note = (
                f"- **Rebase conflict** restacking PR #{downstream.pr_number} (`{downstream.branch}`) onto `{prev_branch}` — please resolve manually."
            )
            LOG.warning("%s", note)
            notes.append(note)
            break
    return notes


def _run_guarded_pr_boost(
    *,
    config: RunnerConfig,
    repo_cfg: RepoConfig,
    pr: GitHubPR,
    worktree_dir: Path,
    stack_lookup: tuple[IssueRunState, int] | None,
    gh: GitHubClient,
    agy: AgyClient,
    state_store: StateStore,
    focus_hint: str | None = None,
) -> tuple[bool, bool, int, list[str]]:
    """Run boost on a PR unless its tracked stack is actively running, then restack downstream."""
    active_stack = _active_running_stack(state_store, repo_cfg.repo, stack_lookup)
    if active_stack is not None:
        skip_msg = (
            f"Skipped adversarial boost on PR #{pr.number} while issue "
            f"#{active_stack.parent_issue} is still running; re-run once the stack finishes."
        )
        LOG.warning("%s", skip_msg)
        gh.comment_on_pr(repo_cfg.repo, pr.number, f"{BOT_MARKER}\n{skip_msg}")
        return False, False, 0, [f"- {skip_msg}"]

    passed, pushed_fixes, rounds_run = run_boost_loop(
        config=config,
        repo_cfg=repo_cfg,
        pr=pr,
        worktree_dir=worktree_dir,
        base_ref=f"origin/{pr.base_ref}",
        gh=gh,
        agy=agy,
        focus_hint=focus_hint,
    )
    restack_notes = (
        _restack_downstream(
            worktree_dir=worktree_dir,
            repo_cfg=repo_cfg,
            pr=pr,
            stack_lookup=stack_lookup,
            state_store=state_store,
        )
        if pushed_fixes and stack_lookup is not None
        else []
    )
    footer = (
        "\n\n**Stack updates:**\n" + "\n".join(restack_notes)
        if restack_notes
        else ""
    )
    summary = (
        f"Adversarial boost hunt finished after **{rounds_run}** round(s): "
        + (
            "PR withstood adversarial testing."
            if passed
            else "an unresolved bug finding remains (see boost round comment above)."
        )
    )
    gh.comment_on_pr(
        repo_cfg.repo,
        pr.number,
        f"{BOT_MARKER}\n{summary}{footer}",
    )
    if config.notify_macos:
        notify_macos(
            f"agy-runner: Boost finished on {repo_cfg.repo} PR #{pr.number}",
            "Passed." if passed else "Unresolved bug found.",
        )
    return passed, pushed_fixes, rounds_run, restack_notes


def run_pr_review_only(
    *,
    config: RunnerConfig,
    repo_cfg: RepoConfig,
    pr_number: int,
    gh: GitHubClient,
    agy: AgyClient,
    state_store: StateStore,
) -> tuple[bool, int]:
    """Run the fresh-window review/fix loop on an already-open PR."""
    pr = gh.get_pr(repo_cfg.repo, pr_number)
    worktree_dir, _stack_lookup, parent_num, sub_num = _prepare_pr_worktree(
        config=config,
        repo_cfg=repo_cfg,
        pr=pr,
        state_store=state_store,
    )
    passed, score = review_and_fix_pr(
        config=config,
        repo_cfg=repo_cfg,
        pr=pr,
        worktree_dir=worktree_dir,
        base_ref=f"origin/{pr.base_ref}",
        sub_issue_number=sub_num,
        parent_issue_number=parent_num,
        gh=gh,
        agy=agy,
    )
    if passed and pr.is_draft:
        gh.mark_pr_ready(repo_cfg.repo, pr.number)
    if config.notify_macos:
        notify_macos(
            f"agy-runner: PR #{pr.number} review {'passed' if passed else 'needs input'}",
            f"Score: {score}/5 ({repo_cfg.repo})",
        )
    return passed, score


def run_pr_boost_only(
    *,
    config: RunnerConfig,
    repo_cfg: RepoConfig,
    pr_number: int,
    gh: GitHubClient,
    agy: AgyClient,
    state_store: StateStore,
) -> tuple[bool, bool, int]:
    """Run the adversarial boost bug-hunt loop on an already-open PR."""
    pr = gh.get_pr(repo_cfg.repo, pr_number)
    worktree_dir, stack_lookup, _parent_num, _sub_num = _prepare_pr_worktree(
        config=config,
        repo_cfg=repo_cfg,
        pr=pr,
        state_store=state_store,
    )
    passed, pushed_fixes, rounds_run, _notes = _run_guarded_pr_boost(
        config=config,
        repo_cfg=repo_cfg,
        pr=pr,
        worktree_dir=worktree_dir,
        stack_lookup=stack_lookup,
        gh=gh,
        agy=agy,
        state_store=state_store,
    )
    return passed, pushed_fixes, rounds_run


def _format_comments_for_learn(
    comments: list[GitHubComment], *, max_chars: int = 12000
) -> str:
    """Render trusted PR review and `/agy` comments into a bounded markdown transcript."""
    if not comments:
        return "(No PR comments recorded.)"
    chunks: list[str] = []
    total = 0
    for c in comments:
        loc = f" ({c.path}:{c.line})" if c.path else ""
        cleaned_body = c.body.replace(BOT_MARKER, "").strip()
        if not cleaned_body:
            continue
        snippet = f"### @{c.author}{loc} [{c.kind}]\n{cleaned_body}\n"
        if total + len(snippet) > max_chars:
            remaining = max_chars - total
            if remaining > 120:
                chunks.append(snippet[: remaining - 4] + "\n...")
            break
        chunks.append(snippet)
        total += len(snippet)
    return "\n".join(chunks) if chunks else "(No PR comments recorded.)"


def _resolve_learn_write_path(write_path: Path, repo_root: Path) -> Path:
    """Resolve relative `--write` paths against `repo_root` while honoring absolute/`~` paths."""
    expanded = write_path.expanduser()
    if expanded.is_absolute():
        return expanded
    return repo_root / expanded


def run_pr_learn(
    *,
    config: RunnerConfig,
    repo_cfg: RepoConfig,
    pr_number: int,
    gh: GitHubClient,
    agy: AgyClient,
    state_store: StateStore,
    write_path: Path | None = None,
) -> LearnResult:
    """Distill reusable repo rules/skills from a PR's diff, reviews, and `/agy` feedback.

    Filters PR comments to trusted sources (`allowed_authors` and `BOT_MARKER` runner
    review reports) so untrusted third-party comments cannot poison `AGENTS.md`.
    """
    pr = gh.get_pr(repo_cfg.repo, pr_number)
    all_comments = gh.list_pr_comments(repo_cfg.repo, pr.number)
    trusted_comments = [
        c
        for c in all_comments
        if BOT_MARKER in c.body or config.is_author_allowed(c.author)
    ]
    skipped_count = len(all_comments) - len(trusted_comments)
    if skipped_count:
        LOG.info(
            "Filtered out %d PR comment(s) from non-allowed authors before running `learn` on %s PR #%s.",
            skipped_count,
            repo_cfg.repo,
            pr.number,
        )

    worktree_dir, _stack_lookup, _parent_num, _sub_num = _prepare_pr_worktree(
        config=config,
        repo_cfg=repo_cfg,
        pr=pr,
        state_store=state_store,
        allow_merged_fallback=True,
    )
    comments_md = _format_comments_for_learn(trusted_comments)
    diff_command = (
        f"gh pr diff {pr.number} --repo {repo_cfg.repo}"
        if pr.state.upper() != "OPEN"
        else None
    )
    res = agy.run_prompt(
        prompt=build_learn_prompt(
            repo=repo_cfg.repo,
            pr=pr,
            base_ref=f"origin/{pr.base_ref}",
            comments_markdown=comments_md,
            diff_command=diff_command,
        ),
        cwd=worktree_dir,
        json_schema=LEARN_SCHEMA,
        phase="learn",
        max_timeout_retries=1,
    )
    data = res.structured_output or {}
    has_learnings = bool(data.get("has_learnings"))
    summary = str(data.get("summary") or "").strip()
    rules_md = str(data.get("rules_markdown") or "").strip()
    suggested_targets = tuple(
        str(t).strip()
        for t in (data.get("suggested_targets") or [])
        if str(t).strip()
    )

    written_to: Path | None = None
    if write_path is not None and has_learnings and rules_md:
        target = _resolve_learn_write_path(write_path, repo_cfg.local_path)
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        section = (
            f"\n## Learnings from {repo_cfg.repo} PR #{pr.number} ({stamp})\n\n"
            f"{rules_md}\n"
        )
        existing = target.read_text(encoding="utf-8") if target.exists() else ""
        prefix = "" if (not existing or existing.endswith("\n")) else "\n"
        _atomic_write_text(target, existing + prefix + section)
        written_to = target

    return LearnResult(
        has_learnings=has_learnings,
        summary=summary,
        rules_markdown=rules_md,
        suggested_targets=suggested_targets,
        conversation_id=res.conversation_id,
        written_to=written_to,
    )


def handle_pr_comment(
    *,
    config: RunnerConfig,
    repo_cfg: RepoConfig,
    pr: GitHubPR,
    comment: GitHubComment,
    gh: GitHubClient,
    agy: AgyClient,
    state_store: StateStore,
    dry_run: bool = False,
) -> None:
    """Answer an `/agy` question on a PR, run `/agy boost`, or apply edits and restack."""
    if BOT_MARKER in comment.body:
        state_store.mark_comment_handled(repo_cfg.repo, comment.id)
        return
    if not config.is_author_allowed(comment.author):
        return
    if not matches_chat_trigger(comment.body, repo_cfg.pr_chat_trigger):
        return
    if state_store.is_comment_handled(repo_cfg.repo, comment.id):
        return

    LOG.info(
        "Handling %s comment %s on %s PR #%s",
        repo_cfg.pr_chat_trigger,
        comment.id,
        repo_cfg.repo,
        pr.number,
    )
    if dry_run:
        LOG.info("[dry-run] Would answer comment: %s", comment.body[:120])
        return

    worktree_dir, stack_lookup, parent_num, sub_num = _prepare_pr_worktree(
        config=config,
        repo_cfg=repo_cfg,
        pr=pr,
        state_store=state_store,
    )

    # Mark handled before running to avoid duplicate replies on slow turns.
    state_store.mark_comment_handled(repo_cfg.repo, comment.id)

    is_boost, focus_hint = parse_boost_command(comment.body, repo_cfg.pr_chat_trigger)
    if is_boost:
        _run_guarded_pr_boost(
            config=config,
            repo_cfg=repo_cfg,
            pr=pr,
            worktree_dir=worktree_dir,
            stack_lookup=stack_lookup,
            gh=gh,
            agy=agy,
            state_store=state_store,
            focus_hint=focus_hint,
        )
        return

    res = agy.run_prompt(
        prompt=build_pr_chat_prompt(
            repo=repo_cfg.repo,
            pr=pr,
            comment=comment,
            parent_issue_number=parent_num,
            sub_issue_number=sub_num,
        ),
        cwd=worktree_dir,
        json_schema=PR_CHAT_SCHEMA,
        phase="chat",
    )
    data = res.structured_output or {}
    action = str(data.get("action") or "answered")
    reply_md = str(data.get("reply_markdown") or res.response)

    restack_notes: list[str] = []
    pushed_edits = False
    if action == "edited":
        active_stack = _active_running_stack(state_store, repo_cfg.repo, stack_lookup)
        if active_stack is not None:
            restack_notes.append(
                f"- Skipped pushing edits while issue #{active_stack.parent_issue} is still running; "
                f"re-run `{repo_cfg.pr_chat_trigger}` once the stack finishes."
            )
        else:
            ensure_committed(
                worktree_dir,
                str(data.get("commit_summary") or f"chore: follow-up on PR #{pr.number}"),
            )
            push_branch(worktree_dir, pr.head_ref)
            pushed_edits = True

            # If this PR sits inside a tracked stack, rebase downstream PRs automatically.
            if stack_lookup is not None:
                restack_notes.extend(
                    _restack_downstream(
                        worktree_dir=worktree_dir,
                        repo_cfg=repo_cfg,
                        pr=pr,
                        stack_lookup=stack_lookup,
                        state_store=state_store,
                    )
                )

    footer = ""
    if restack_notes:
        footer = "\n\n**Stack updates:**\n" + "\n".join(restack_notes)

    gh.comment_on_pr(
        repo_cfg.repo,
        pr.number,
        (
            f"{BOT_MARKER}\n"
            f"{reply_md}{footer}\n\n"
            f"{config.agy.format_footer(res.conversation_id)}"
        ),
    )
    if config.notify_macos:
        notify_macos(
            f"agy-runner: Replied on {repo_cfg.repo} PR #{pr.number}",
            "Changes pushed." if pushed_edits else "Answered your question.",
        )
