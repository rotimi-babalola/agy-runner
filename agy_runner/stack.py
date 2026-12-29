"""Stacked PR table formatting, worktree lifecycle, and post-merge reconciliation."""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path
from typing import Literal

from .config import RepoConfig, RunnerConfig
from .git_ops import remove_worktree
from .github import GitHubClient, GitHubError
from .state import (
    IssueRunState,
    IssueStatus,
    PRStatus,
    RECONCILABLE_ISSUE_STATUSES,
    StackEntry,
    StateStore,
)

LOG = logging.getLogger(__name__)
BOT_MARKER = "<!-- agy-runner-bot -->"
STACK_START = "<!-- agy-stack-start -->"
STACK_END = "<!-- agy-stack-end -->"

StackOutcome = Literal["complete", "closed", "active"]
_MISSING_ISSUE_MARKERS = (
    "could not resolve to an issue",
    "not found",
    "http 404",
    "http 410",
    "was deleted",
)


def _is_missing_issue_error(exc: GitHubError) -> bool:
    """Return True when a non-transient GitHub error indicates the issue does not exist."""
    if exc.transient:
        return False
    lowered = str(exc).lower()
    return any(marker in lowered for marker in _MISSING_ISSUE_MARKERS)


def _needs_sub_issue_close(entry: StackEntry, parent_issue: int) -> bool:
    return (
        entry.status == "merged"
        and not entry.sub_issue_closed
        and entry.sub_issue_number > 0
        and entry.sub_issue_number != parent_issue
    )


def _unclosed_merged_sub_issues(
    issue_state: IssueRunState,
    *,
    already_closed: set[int] | None = None,
) -> list[StackEntry]:
    """Return deduplicated merged stack entries whose sub-ticket has not yet been closed."""
    skip = already_closed or set()
    seen: set[int] = set()
    pending: list[StackEntry] = []
    for entry in issue_state.stack:
        sub_num = entry.sub_issue_number
        if (
            not _needs_sub_issue_close(entry, issue_state.parent_issue)
            or sub_num in skip
            or sub_num in seen
        ):
            continue
        seen.add(sub_num)
        pending.append(entry)
    return pending


def close_merged_sub_issues(
    *,
    gh: GitHubClient,
    repo: str,
    issue_state: IssueRunState,
    already_closed: set[int] | None = None,
) -> tuple[set[int], list[int]]:
    """Close sub-tickets for merged PRs in `issue_state` and return `(closed, failed)` issue numbers."""
    closed: set[int] = set()
    failed: list[int] = []
    for entry in _unclosed_merged_sub_issues(issue_state, already_closed=already_closed):
        sub_num = entry.sub_issue_number
        try:
            gh.close_issue(repo, sub_num, reason="completed")
        except GitHubError as exc:
            if _is_missing_issue_error(exc):
                LOG.warning(
                    "Sub-ticket %s#%s (for merged PR #%s) was not found on GitHub; skipping close: %s",
                    repo,
                    sub_num,
                    entry.pr_number,
                    exc,
                )
                closed.add(sub_num)
            else:
                LOG.warning(
                    "Failed closing merged sub-ticket %s#%s for PR #%s (will retry next tick): %s",
                    repo,
                    sub_num,
                    entry.pr_number,
                    exc,
                )
                failed.append(sub_num)
        except Exception:
            LOG.exception(
                "Failed closing merged sub-ticket %s#%s for PR #%s",
                repo,
                sub_num,
                entry.pr_number,
            )
            failed.append(sub_num)
        else:
            closed.add(sub_num)
            LOG.info(
                "Closed sub-ticket %s#%s after PR #%s merged.",
                repo,
                sub_num,
                entry.pr_number,
            )

    if closed:
        for entry in issue_state.stack:
            if entry.sub_issue_number in closed and entry.status == "merged":
                entry.sub_issue_closed = True
    return closed, failed


def notify_macos(title: str, message: str) -> None:
    """Send a native macOS banner notification (best-effort)."""
    subprocess.run(
        [
            "osascript",
            "-e",
            "on run argv",
            "-e",
            "display notification (item 2 of argv) with title (item 1 of argv)",
            "-e",
            "end run",
            "--",
            title,
            message,
        ],
        check=False,
        capture_output=True,
    )


def render_stack_table(
    *,
    parent_issue: int,
    stack: list[StackEntry],
    current_pr_number: int | None = None,
) -> str:
    """Render a clean markdown table linking every PR in the stack."""
    lines = [
        STACK_START,
        f"### Stacked PRs for #{parent_issue}",
        "",
        "| Step | Sub-ticket | PR | Base | Review Score | Status |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for idx, entry in enumerate(stack, start=1):
        marker = " **(this PR)**" if entry.pr_number == current_pr_number else ""
        score = f"{entry.last_score}/5" if entry.last_score is not None else "Pending"
        lines.append(
            f"| {idx}/{len(stack)} | #{entry.sub_issue_number} | "
            f"#{entry.pr_number}{marker} | `{entry.base_branch}` | "
            f"{score} | {entry.status} |"
        )
    lines.append(STACK_END)
    return "\n".join(lines)


def upsert_stack_table(body: str, stack_table: str) -> str:
    """Replace or append the stack overview table inside a PR description."""
    if STACK_START in body and STACK_END in body:
        before = body.split(STACK_START, 1)[0].rstrip()
        after = body.split(STACK_END, 1)[1].lstrip()
        parts = [p for p in (before, stack_table, after) if p]
        return "\n\n".join(parts)
    if not body.strip():
        return stack_table
    return f"{body.rstrip()}\n\n{stack_table}"


def sync_stack_tables(
    gh: GitHubClient, repo: str, parent_issue: int, stack: list[StackEntry]
) -> None:
    """Keep every open PR in the stack updated with links to all sibling PRs."""
    for entry in stack:
        if entry.is_terminal:
            continue
        try:
            pr = gh.get_pr(repo, entry.pr_number)
            if pr.state.upper() != "OPEN":
                continue
            table = render_stack_table(
                parent_issue=parent_issue,
                stack=stack,
                current_pr_number=entry.pr_number,
            )
            gh.update_pr_body(repo, entry.pr_number, upsert_stack_table(pr.body, table))
        except GitHubError as exc:
            LOG.warning(
                "Skipped stack table sync on PR #%s (GitHub error): %s",
                entry.pr_number,
                exc,
            )
        except Exception:
            LOG.exception("Failed to sync stack table on PR #%s", entry.pr_number)


def repo_worktrees_dir(config: RunnerConfig, repo_cfg: RepoConfig) -> Path:
    return config.data_dir / "worktrees" / repo_cfg.repo.replace("/", "__")


def issue_worktree_path(
    config: RunnerConfig, repo_cfg: RepoConfig, issue_num: int
) -> Path:
    return repo_worktrees_dir(config, repo_cfg) / f"issue-{issue_num}"


def pr_worktree_path(
    config: RunnerConfig, repo_cfg: RepoConfig, pr_number: int
) -> Path:
    return repo_worktrees_dir(config, repo_cfg) / f"pr-{pr_number}"


def cleanup_issue_worktrees(
    config: RunnerConfig, repo_cfg: RepoConfig, issue_state: IssueRunState
) -> int:
    """Remove the issue worktree and any per-PR worktrees associated with a stack."""
    candidates: list[Path] = [
        Path(issue_state.worktree_path)
        if issue_state.worktree_path
        else issue_worktree_path(config, repo_cfg, issue_state.parent_issue),
        *(pr_worktree_path(config, repo_cfg, entry.pr_number) for entry in issue_state.stack),
    ]

    removed = 0
    seen: set[Path] = set()
    for wt_dir in candidates:
        resolved = wt_dir.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if wt_dir.exists() and remove_worktree(repo_cfg.local_path, wt_dir):
            removed += 1
    return removed


def _all_planned_tickets_built(issue_state: IssueRunState) -> bool:
    if not issue_state.stack:
        return False
    if issue_state.tickets:
        return len(issue_state.stack) >= len(issue_state.tickets)
    return issue_state.status == "ready"


def _classify_stack(issue_state: IssueRunState) -> StackOutcome:
    """Classify a tracked stack into complete, closed (unmerged), or still active."""
    if not issue_state.stack:
        return "active"
    if all(entry.status == "merged" for entry in issue_state.stack):
        return "complete" if _all_planned_tickets_built(issue_state) else "active"
    if all(entry.is_terminal for entry in issue_state.stack):
        return "closed"
    return "active"


def _refresh_stack_pr_states(
    *,
    gh: GitHubClient,
    repo: str,
    issue_state: IssueRunState,
    open_pr_numbers: set[int] | None,
) -> dict[int, PRStatus]:
    """Query GitHub for non-terminal PRs not in `open_pr_numbers`; mutate entries in place."""
    updates: dict[int, PRStatus] = {}
    for entry in issue_state.stack:
        if entry.is_terminal:
            continue
        if open_pr_numbers is not None and entry.pr_number in open_pr_numbers:
            continue
        try:
            pr = gh.get_pr(repo, entry.pr_number)
        except GitHubError as exc:
            LOG.warning(
                "Skipped merge-status check for %s PR #%s (will retry next tick): %s",
                repo,
                entry.pr_number,
                exc,
            )
            continue
        except Exception:
            LOG.exception(
                "Failed checking merge status for %s PR #%s", repo, entry.pr_number
            )
            continue

        pr_state = pr.state.upper()
        if pr_state == "MERGED":
            entry.status = "merged"
            updates[entry.pr_number] = "merged"
            LOG.info(
                "Detected merged PR #%s for %s#%s (%s).",
                entry.pr_number,
                repo,
                issue_state.parent_issue,
                entry.title,
            )
        elif pr_state == "CLOSED":
            entry.status = "closed"
            updates[entry.pr_number] = "closed"
            LOG.info(
                "Detected closed (unmerged) PR #%s for %s#%s (%s).",
                entry.pr_number,
                repo,
                issue_state.parent_issue,
                entry.title,
            )
    return updates


def _apply_stack_updates(
    *,
    state_store: StateStore,
    repo: str,
    parent_issue: int,
    status_updates: dict[int, PRStatus] | None = None,
    closed_sub_issues: set[int] | None = None,
    allowed_statuses: frozenset[IssueStatus] = RECONCILABLE_ISSUE_STATUSES,
    new_issue_status: IssueStatus | None = None,
    expected_stack_size: int | None = None,
) -> IssueRunState | None:
    """Atomically apply PR status updates, sub-ticket close flags, and optional issue status transition."""
    updates = status_updates or {}
    closed_subs = closed_sub_issues or set()

    def _updater(current: IssueRunState) -> IssueRunState | None:
        if current.status not in allowed_statuses:
            return None
        if expected_stack_size is not None and len(current.stack) != expected_stack_size:
            return None
        for entry in current.stack:
            updated_status = updates.get(entry.pr_number)
            if updated_status is not None:
                entry.status = updated_status
            if entry.sub_issue_number in closed_subs and entry.status == "merged":
                entry.sub_issue_closed = True
        if new_issue_status is not None:
            current.status = new_issue_status
        return current

    return state_store.update_issue(repo, parent_issue, _updater)


def finalize_completed_stack(
    *,
    config: RunnerConfig,
    repo_cfg: RepoConfig,
    gh: GitHubClient,
    state_store: StateStore,
    issue_state: IssueRunState,
    status_updates: dict[int, PRStatus] | None = None,
    allowed_statuses: frozenset[IssueStatus] = RECONCILABLE_ISSUE_STATUSES,
) -> IssueRunState | None:
    """Close merged sub-tickets and parent issue, post summary, remove labels, clean worktrees, mark completed."""
    updates = status_updates or {}
    expected_stack_size = len(issue_state.stack)

    # Re-verify current persisted state before mutating GitHub so a concurrent run isn't clobbered.
    current = state_store.get_issue(repo_cfg.repo, issue_state.parent_issue)
    if current is None or current.status not in allowed_statuses or len(current.stack) != expected_stack_size:
        return None

    already_closed = {
        entry.sub_issue_number for entry in current.stack if entry.sub_issue_closed
    }
    closed_sub_issues, failed_sub_issues = close_merged_sub_issues(
        gh=gh,
        repo=repo_cfg.repo,
        issue_state=issue_state,
        already_closed=already_closed,
    )
    if failed_sub_issues:
        failed_refs = ", ".join(f"#{num}" for num in failed_sub_issues)
        LOG.warning(
            "Failed finalizing merged stack on GitHub for %s#%s (could not close sub-ticket(s) %s; "
            "will retry next tick).",
            repo_cfg.repo,
            issue_state.parent_issue,
            failed_refs,
        )
        if updates or closed_sub_issues:
            _apply_stack_updates(
                state_store=state_store,
                repo=repo_cfg.repo,
                parent_issue=issue_state.parent_issue,
                status_updates=updates,
                closed_sub_issues=closed_sub_issues,
                allowed_statuses=allowed_statuses,
            )
        return None

    stack_md = render_stack_table(
        parent_issue=issue_state.parent_issue, stack=issue_state.stack
    )
    try:
        gh.close_issue(repo_cfg.repo, issue_state.parent_issue, reason="completed")
        gh.comment_on_issue(
            repo_cfg.repo,
            issue_state.parent_issue,
            (
                f"{BOT_MARKER}\n"
                f"All **{len(issue_state.stack)}** stacked PR(s) for "
                f"#{issue_state.parent_issue} have been merged — automation complete!\n\n"
                f"{stack_md}\n\n"
                "Closed this issue and its sub-ticket(s), and cleaned up local worktree(s)."
            ),
        )
    except GitHubError as exc:
        LOG.warning(
            "Failed finalizing merged stack on GitHub for %s#%s (will retry next tick): %s",
            repo_cfg.repo,
            issue_state.parent_issue,
            exc,
        )
        if updates or closed_sub_issues:
            _apply_stack_updates(
                state_store=state_store,
                repo=repo_cfg.repo,
                parent_issue=issue_state.parent_issue,
                status_updates=updates,
                closed_sub_issues=closed_sub_issues,
                allowed_statuses=allowed_statuses,
            )
        return None
    except Exception:
        LOG.exception(
            "Failed finalizing merged stack on GitHub for %s#%s; will retry on next poll.",
            repo_cfg.repo,
            issue_state.parent_issue,
        )
        if updates or closed_sub_issues:
            _apply_stack_updates(
                state_store=state_store,
                repo=repo_cfg.repo,
                parent_issue=issue_state.parent_issue,
                status_updates=updates,
                closed_sub_issues=closed_sub_issues,
                allowed_statuses=allowed_statuses,
            )
        return None

    try:
        gh.update_issue_labels(
            repo_cfg.repo,
            issue_state.parent_issue,
            remove=[
                repo_cfg.done_label,
                repo_cfg.in_progress_label,
                repo_cfg.needs_human_label,
            ],
        )
    except GitHubError as exc:
        LOG.warning(
            "Failed removing runner labels from completed issue %s#%s: %s",
            repo_cfg.repo,
            issue_state.parent_issue,
            exc,
        )
    except Exception:
        LOG.warning(
            "Failed removing runner labels from completed issue %s#%s",
            repo_cfg.repo,
            issue_state.parent_issue,
            exc_info=True,
        )

    persisted = _apply_stack_updates(
        state_store=state_store,
        repo=repo_cfg.repo,
        parent_issue=issue_state.parent_issue,
        status_updates=updates,
        closed_sub_issues=closed_sub_issues,
        allowed_statuses=allowed_statuses,
        new_issue_status="completed",
        expected_stack_size=expected_stack_size,
    )
    if persisted is None:
        return None

    removed_wt = cleanup_issue_worktrees(config, repo_cfg, persisted)
    pr_refs = ", ".join(f"#{entry.pr_number}" for entry in persisted.stack)
    LOG.info(
        "Automation complete for %s#%s: all %d stacked PR(s) merged (%s). "
        "Closed issue and sub-ticket(s), and cleaned up %d worktree(s).",
        repo_cfg.repo,
        persisted.parent_issue,
        len(persisted.stack),
        pr_refs,
        removed_wt,
    )
    if config.notify_macos:
        notify_macos(
            f"agy-runner: Completed ({repo_cfg.repo}#{persisted.parent_issue})",
            f"All {len(persisted.stack)} stacked PR(s) merged. Issue and sub-ticket(s) closed.",
        )
    return persisted


def _finalize_closed_stack(
    *,
    config: RunnerConfig,
    repo_cfg: RepoConfig,
    gh: GitHubClient,
    state_store: StateStore,
    issue_state: IssueRunState,
    status_updates: dict[int, PRStatus],
) -> IssueRunState | None:
    """Close any merged sub-tickets, stop tracking a closed stack, then clean worktrees."""
    expected_stack_size = len(issue_state.stack)
    current = state_store.get_issue(repo_cfg.repo, issue_state.parent_issue)
    if (
        current is None
        or current.status not in RECONCILABLE_ISSUE_STATUSES
        or len(current.stack) != expected_stack_size
    ):
        return None

    already_closed = {
        entry.sub_issue_number for entry in current.stack if entry.sub_issue_closed
    }
    closed_sub_issues, failed_sub_issues = close_merged_sub_issues(
        gh=gh,
        repo=repo_cfg.repo,
        issue_state=issue_state,
        already_closed=already_closed,
    )
    if failed_sub_issues:
        if status_updates or closed_sub_issues:
            _apply_stack_updates(
                state_store=state_store,
                repo=repo_cfg.repo,
                parent_issue=issue_state.parent_issue,
                status_updates=status_updates,
                closed_sub_issues=closed_sub_issues,
            )
        return None

    persisted = _apply_stack_updates(
        state_store=state_store,
        repo=repo_cfg.repo,
        parent_issue=issue_state.parent_issue,
        status_updates=status_updates,
        closed_sub_issues=closed_sub_issues,
        new_issue_status="closed",
        expected_stack_size=expected_stack_size,
    )
    if persisted is None:
        return None

    removed_wt = cleanup_issue_worktrees(config, repo_cfg, persisted)
    LOG.info(
        "Stopped tracking %s#%s (status=closed): PR stack closed without all PRs merged. "
        "Cleaned up %d worktree(s).",
        repo_cfg.repo,
        persisted.parent_issue,
        removed_wt,
    )
    return persisted


def reconcile_merged_stacks(
    *,
    config: RunnerConfig,
    repo_cfg: RepoConfig,
    gh: GitHubClient,
    state_store: StateStore,
    open_pr_numbers: set[int] | None = None,
    skip_parent_issues: set[int] | None = None,
    dry_run: bool = False,
) -> list[IssueRunState]:
    """Detect merged/closed PRs on tracked stacks, close merged sub-tickets, finalize, and clean up worktrees."""
    finalized: list[IssueRunState] = []
    for issue_state in state_store.list_issues(repo_cfg.repo):
        if issue_state.status not in RECONCILABLE_ISSUE_STATUSES or not issue_state.stack:
            continue
        if skip_parent_issues and issue_state.parent_issue in skip_parent_issues:
            continue

        status_updates = _refresh_stack_pr_states(
            gh=gh,
            repo=repo_cfg.repo,
            issue_state=issue_state,
            open_pr_numbers=open_pr_numbers,
        )
        outcome = _classify_stack(issue_state)
        pending_sub_issues = _unclosed_merged_sub_issues(issue_state)

        if dry_run:
            if outcome == "complete":
                LOG.info(
                    "[dry-run] Would mark %s#%s completed (all %d PR(s) merged), "
                    "close %d sub-ticket(s) and parent issue, and clean up worktrees.",
                    repo_cfg.repo,
                    issue_state.parent_issue,
                    len(issue_state.stack),
                    len(pending_sub_issues),
                )
            elif outcome == "closed":
                LOG.info(
                    "[dry-run] Would mark %s#%s closed (PR stack closed without all PRs merged), "
                    "close %d merged sub-ticket(s), and clean up worktrees.",
                    repo_cfg.repo,
                    issue_state.parent_issue,
                    len(pending_sub_issues),
                )
            elif pending_sub_issues:
                LOG.info(
                    "[dry-run] Would close %d merged sub-ticket(s) for active stack %s#%s.",
                    len(pending_sub_issues),
                    repo_cfg.repo,
                    issue_state.parent_issue,
                )
            continue

        if outcome == "complete":
            done = finalize_completed_stack(
                config=config,
                repo_cfg=repo_cfg,
                gh=gh,
                state_store=state_store,
                issue_state=issue_state,
                status_updates=status_updates,
            )
            if done is not None:
                finalized.append(done)
        elif outcome == "closed":
            closed = _finalize_closed_stack(
                config=config,
                repo_cfg=repo_cfg,
                gh=gh,
                state_store=state_store,
                issue_state=issue_state,
                status_updates=status_updates,
            )
            if closed is not None:
                finalized.append(closed)
        elif status_updates or pending_sub_issues:
            current = state_store.get_issue(repo_cfg.repo, issue_state.parent_issue)
            if current is None or current.status not in RECONCILABLE_ISSUE_STATUSES:
                continue
            already_closed = {
                entry.sub_issue_number
                for entry in current.stack
                if entry.sub_issue_closed
            }
            closed_sub_issues, _failed_sub_issues = close_merged_sub_issues(
                gh=gh,
                repo=repo_cfg.repo,
                issue_state=issue_state,
                already_closed=already_closed,
            )
            if status_updates or closed_sub_issues:
                updated = _apply_stack_updates(
                    state_store=state_store,
                    repo=repo_cfg.repo,
                    parent_issue=issue_state.parent_issue,
                    status_updates=status_updates,
                    closed_sub_issues=closed_sub_issues,
                )
                if updated is not None and status_updates:
                    sync_stack_tables(
                        gh, repo_cfg.repo, updated.parent_issue, updated.stack
                    )

    return finalized
