"""Polite local polling loop for GitHub issues and PR Q&A comments."""

from __future__ import annotations

import logging
import signal
import time

from .agy import AgyClient
from .config import RepoConfig, RunnerConfig
from .github import GitHubClient
from .pipeline import (
    BOT_MARKER,
    handle_pr_comment,
    matches_chat_trigger,
    run_issue_pipeline,
)
from .state import StateStore

LOG = logging.getLogger(__name__)


def poll_once(
    *,
    config: RunnerConfig,
    gh: GitHubClient,
    agy: AgyClient,
    state_store: StateStore,
    dry_run: bool = False,
) -> None:
    """Run a single poll pass across all configured repos (PR Q&A first, then new issues)."""
    # 1. Answer PR Q&A comments first (quick turnaround while you review)
    for repo_cfg in config.repos:
        _poll_pr_comments(
            config=config,
            repo_cfg=repo_cfg,
            gh=gh,
            agy=agy,
            state_store=state_store,
            dry_run=dry_run,
        )

    # 2. Pick up at most one labeled issue per poll cycle (serial execution)
    for repo_cfg in config.repos:
        handled = _poll_labeled_issues(
            config=config,
            repo_cfg=repo_cfg,
            gh=gh,
            agy=agy,
            state_store=state_store,
            dry_run=dry_run,
        )
        if handled:
            break


def _poll_pr_comments(
    *,
    config: RunnerConfig,
    repo_cfg: RepoConfig,
    gh: GitHubClient,
    agy: AgyClient,
    state_store: StateStore,
    dry_run: bool,
) -> None:
    try:
        prs = gh.list_open_prs_by_label(repo_cfg.repo, repo_cfg.pr_label)
    except Exception:
        LOG.exception("Failed listing PRs for %s", repo_cfg.repo)
        return

    for pr in prs:
        try:
            comments = gh.list_pr_comments(repo_cfg.repo, pr.number)
        except Exception:
            LOG.exception(
                "Failed listing comments for %s PR #%s", repo_cfg.repo, pr.number
            )
            continue

        for comment in comments:
            if BOT_MARKER in comment.body:
                continue
            if not config.is_author_allowed(comment.author):
                continue
            if not matches_chat_trigger(comment.body, repo_cfg.pr_chat_trigger):
                continue
            if state_store.is_comment_handled(repo_cfg.repo, comment.id):
                continue

            try:
                handle_pr_comment(
                    config=config,
                    repo_cfg=repo_cfg,
                    pr=pr,
                    comment=comment,
                    gh=gh,
                    agy=agy,
                    state_store=state_store,
                    dry_run=dry_run,
                )
            except Exception:
                LOG.exception(
                    "Failed handling PR comment %s on %s PR #%s",
                    comment.id,
                    repo_cfg.repo,
                    pr.number,
                )


def _poll_labeled_issues(
    *,
    config: RunnerConfig,
    repo_cfg: RepoConfig,
    gh: GitHubClient,
    agy: AgyClient,
    state_store: StateStore,
    dry_run: bool,
) -> bool:
    try:
        issues = gh.list_labeled_issues(repo_cfg.repo, repo_cfg.trigger_label)
    except Exception:
        LOG.exception("Failed listing issues for %s", repo_cfg.repo)
        return False

    for issue in issues:
        if not config.is_author_allowed(issue.author):
            LOG.warning(
                "Ignoring %s#%s because author '%s' is not in allowed_authors.",
                repo_cfg.repo,
                issue.number,
                issue.author,
            )
            continue

        if repo_cfg.in_progress_label in issue.labels:
            continue

        existing = state_store.get_issue(repo_cfg.repo, issue.number)
        if existing and existing.status == "running":
            LOG.info(
                "Skipping %s#%s (already marked running in local state).",
                repo_cfg.repo,
                issue.number,
            )
            continue

        try:
            run_issue_pipeline(
                config=config,
                repo_cfg=repo_cfg,
                issue_number=issue.number,
                gh=gh,
                agy=agy,
                state_store=state_store,
                dry_run=dry_run,
            )
        except Exception:
            # Error already logged & reported on GitHub inside run_issue_pipeline.
            pass
        return True

    return False


def watch_forever(
    *,
    config: RunnerConfig,
    gh: GitHubClient,
    agy: AgyClient,
    state_store: StateStore,
    dry_run: bool = False,
) -> None:
    """Continuously poll GitHub until SIGINT/SIGTERM."""
    stop = False

    def _handle_signal(signum: int, _frame: object) -> None:
        nonlocal stop
        LOG.info("Received signal %s; shutting down after current step...", signum)
        stop = True

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    repo_names = ", ".join(r.repo for r in config.repos)
    LOG.info(
        "Watching [%s] every %ds (allowed_authors=%s, dry_run=%s)",
        repo_names,
        config.poll_interval_seconds,
        ", ".join(config.allowed_authors),
        dry_run,
    )

    while not stop:
        poll_once(
            config=config,
            gh=gh,
            agy=agy,
            state_store=state_store,
            dry_run=dry_run,
        )
        for _ in range(config.poll_interval_seconds):
            if stop:
                break
            time.sleep(1)

    LOG.info("Watcher stopped cleanly.")
