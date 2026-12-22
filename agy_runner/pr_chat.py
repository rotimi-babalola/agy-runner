"""Standalone PR review and interactive `/agy` PR comment workflows."""

from __future__ import annotations

import logging
import re
from pathlib import Path

from .agy import AgyClient, format_conversation_footer
from .config import RepoConfig, RunnerConfig
from .git_ops import (
    checkout_existing_remote_branch,
    ensure_worktree,
    push_branch,
    restack_branch,
)
from .github import GitHubClient, GitHubComment, GitHubPR
from .pipeline import ensure_committed, review_and_fix_pr
from .prompts import PR_CHAT_SCHEMA, build_pr_chat_prompt
from .stack import BOT_MARKER, notify_macos, pr_worktree_path
from .state import IssueRunState, StateStore

LOG = logging.getLogger(__name__)


def matches_chat_trigger(body: str, trigger: str) -> bool:
    """Match trigger as a standalone token (won't misfire inside URLs or paths)."""
    pattern = rf"(?:^|\s){re.escape(trigger)}(?:\s|$|[:.,?!])"
    return bool(re.search(pattern, body, re.IGNORECASE))


def _prepare_pr_worktree(
    *,
    config: RunnerConfig,
    repo_cfg: RepoConfig,
    pr: GitHubPR,
    state_store: StateStore,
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
    checkout_existing_remote_branch(
        worktree_dir=worktree_dir, branch_name=pr.head_ref, detach=True
    )
    return worktree_dir, stack_lookup, parent_num, sub_num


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
    """Answer an `@agy` question on a PR, or apply edits and restack downstream PRs."""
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
        # Re-read stack status to avoid pushing/restacking over a live issue build.
        active_stack = (
            state_store.get_issue(repo_cfg.repo, stack_lookup[0].parent_issue)
            if stack_lookup is not None
            else None
        )
        if active_stack is not None and active_stack.status == "running":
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
                issue_state, stack_idx = stack_lookup
                prev_branch = pr.head_ref
                for downstream in issue_state.stack[stack_idx + 1 :]:
                    ok = restack_branch(
                        worktree_dir=worktree_dir,
                        branch_name=downstream.branch,
                        onto_branch=prev_branch,
                    )
                    if ok:
                        restack_notes.append(
                            f"- Restacked PR #{downstream.pr_number} (`{downstream.branch}`) cleanly onto `{prev_branch}`."
                        )
                        prev_branch = downstream.branch
                    else:
                        restack_notes.append(
                            f"- **Rebase conflict** restacking PR #{downstream.pr_number} (`{downstream.branch}`) onto `{prev_branch}` — please resolve manually."
                        )
                        break

    footer = ""
    if restack_notes:
        footer = "\n\n**Stack updates:**\n" + "\n".join(restack_notes)

    gh.comment_on_pr(
        repo_cfg.repo,
        pr.number,
        (
            f"{BOT_MARKER}\n"
            f"{reply_md}{footer}\n\n"
            f"{format_conversation_footer(res.conversation_id, use_server=config.agy.use_server)}"
        ),
    )
    if config.notify_macos:
        notify_macos(
            f"agy-runner: Replied on {repo_cfg.repo} PR #{pr.number}",
            "Changes pushed." if pushed_edits else "Answered your question.",
        )
