"""Polite local polling loop with parallel multi-repo execution and non-blocking PR Q&A."""

from __future__ import annotations

import logging
import signal
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor

from .agy import AgyClient
from .config import RepoConfig, RunnerConfig
from .github import GitHubClient, GitHubComment, GitHubPR
from .pipeline import (
    BOT_MARKER,
    handle_pr_comment,
    matches_chat_trigger,
    run_issue_pipeline,
)
from .state import StateStore

LOG = logging.getLogger(__name__)
MAX_PR_CHAT_WORKERS = 2


class ParallelWatcher:
    """Coordinates up to `max_concurrent_issues` (max 1 per repo) + non-blocking PR chat."""

    def __init__(
        self,
        *,
        config: RunnerConfig,
        gh: GitHubClient,
        agy: AgyClient,
        state_store: StateStore,
        dry_run: bool = False,
    ) -> None:
        self.config = config
        self.gh = gh
        self.agy = agy
        self.state_store = state_store
        self.dry_run = dry_run

        self._lock = threading.Lock()
        self._active_repos: set[str] = set()
        self._active_prs: set[str] = set()
        self._in_flight_comments: set[str] = set()
        self._issue_futures: set[Future[None]] = set()
        self._chat_futures: set[Future[None]] = set()

        self._issue_pool = ThreadPoolExecutor(
            max_workers=config.max_concurrent_issues,
            thread_name_prefix="agy-issue",
        )
        self._chat_pool = ThreadPoolExecutor(
            max_workers=MAX_PR_CHAT_WORKERS,
            thread_name_prefix="agy-chat",
        )

    def poll_tick(self) -> None:
        """Run one non-blocking poll pass across PR comments and labeled issues."""
        self._prune_done_futures()

        # 1. Dispatch PR Q&A comments first on their own pool so they never wait behind builds
        for repo_cfg in self.config.repos:
            self._dispatch_pr_comments(repo_cfg)

        # 2. Dispatch labeled issues across idle repos up to `max_concurrent_issues`
        for repo_cfg in self.config.repos:
            with self._lock:
                if len(self._active_repos) >= self.config.max_concurrent_issues:
                    break
                if repo_cfg.repo.lower() in self._active_repos:
                    continue
            self._dispatch_next_issue(repo_cfg)

    def wait_all(self) -> None:
        """Wait for all currently dispatched issue and PR-chat tasks to finish."""
        with self._lock:
            pending = list(self._issue_futures | self._chat_futures)
        for fut in pending:
            try:
                fut.result()
            except Exception:
                # Worker wrappers already log exceptions.
                pass
        self._prune_done_futures()

    def shutdown(self) -> None:
        """Wait for in-flight workers and close thread pools cleanly."""
        with self._lock:
            active_count = len(self._active_repos) + len(self._active_prs)
        if active_count:
            LOG.info("Waiting for %d active worker(s) to finish cleanly...", active_count)
        self._issue_pool.shutdown(wait=True)
        self._chat_pool.shutdown(wait=True)

    def _prune_done_futures(self) -> None:
        with self._lock:
            self._issue_futures = {f for f in self._issue_futures if not f.done()}
            self._chat_futures = {f for f in self._chat_futures if not f.done()}

    def _dispatch_pr_comments(self, repo_cfg: RepoConfig) -> None:
        try:
            prs = self.gh.list_open_prs_by_label(repo_cfg.repo, repo_cfg.pr_label)
        except Exception:
            LOG.exception("Failed listing PRs for %s", repo_cfg.repo)
            return

        for pr in prs:
            pr_key = f"{repo_cfg.repo.lower()}#{pr.number}"
            with self._lock:
                if pr_key in self._active_prs:
                    continue

            try:
                comments = self.gh.list_pr_comments(repo_cfg.repo, pr.number)
            except Exception:
                LOG.exception(
                    "Failed listing comments for %s PR #%s", repo_cfg.repo, pr.number
                )
                continue

            next_comment: GitHubComment | None = None
            for comment in comments:
                comment_key = f"{repo_cfg.repo.lower()}:{comment.id}"
                if BOT_MARKER in comment.body:
                    continue
                if not self.config.is_author_allowed(comment.author):
                    continue
                if not matches_chat_trigger(comment.body, repo_cfg.pr_chat_trigger):
                    continue
                if self.state_store.is_comment_handled(repo_cfg.repo, comment.id):
                    continue
                with self._lock:
                    if comment_key in self._in_flight_comments:
                        continue
                next_comment = comment
                break

            if next_comment is None:
                continue

            comment_key = f"{repo_cfg.repo.lower()}:{next_comment.id}"
            with self._lock:
                if pr_key in self._active_prs or comment_key in self._in_flight_comments:
                    continue
                self._active_prs.add(pr_key)
                self._in_flight_comments.add(comment_key)

            fut = self._chat_pool.submit(
                self._run_chat_worker,
                repo_cfg,
                pr,
                next_comment,
                pr_key,
                comment_key,
            )
            with self._lock:
                self._chat_futures.add(fut)

    def _run_chat_worker(
        self,
        repo_cfg: RepoConfig,
        pr: GitHubPR,
        comment: GitHubComment,
        pr_key: str,
        comment_key: str,
    ) -> None:
        try:
            handle_pr_comment(
                config=self.config,
                repo_cfg=repo_cfg,
                pr=pr,
                comment=comment,
                gh=self.gh,
                agy=self.agy,
                state_store=self.state_store,
                dry_run=self.dry_run,
            )
        except Exception:
            LOG.exception(
                "Failed handling PR comment %s on %s PR #%s",
                comment.id,
                repo_cfg.repo,
                pr.number,
            )
        finally:
            with self._lock:
                self._active_prs.discard(pr_key)
                self._in_flight_comments.discard(comment_key)

    def _dispatch_next_issue(self, repo_cfg: RepoConfig) -> None:
        try:
            issues = self.gh.list_labeled_issues(repo_cfg.repo, repo_cfg.trigger_label)
        except Exception:
            LOG.exception("Failed listing issues for %s", repo_cfg.repo)
            return

        repo_key = repo_cfg.repo.lower()
        for issue in issues:
            if not self.config.is_author_allowed(issue.author):
                LOG.warning(
                    "Ignoring %s#%s because author '%s' is not in allowed_authors.",
                    repo_cfg.repo,
                    issue.number,
                    issue.author,
                )
                continue

            if repo_cfg.in_progress_label in issue.labels:
                continue

            existing = self.state_store.get_issue(repo_cfg.repo, issue.number)
            if existing and existing.status == "running":
                LOG.info(
                    "Skipping %s#%s (already marked running in local state).",
                    repo_cfg.repo,
                    issue.number,
                )
                continue

            with self._lock:
                if (
                    repo_key in self._active_repos
                    or len(self._active_repos) >= self.config.max_concurrent_issues
                ):
                    return
                self._active_repos.add(repo_key)

            LOG.info(
                "Dispatching %s#%s (%d/%d concurrent repo slots active)",
                repo_cfg.repo,
                issue.number,
                len(self._active_repos),
                self.config.max_concurrent_issues,
            )
            fut = self._issue_pool.submit(
                self._run_issue_worker,
                repo_cfg,
                issue.number,
                repo_key,
            )
            with self._lock:
                self._issue_futures.add(fut)
            return

    def _run_issue_worker(
        self, repo_cfg: RepoConfig, issue_number: int, repo_key: str
    ) -> None:
        try:
            run_issue_pipeline(
                config=self.config,
                repo_cfg=repo_cfg,
                issue_number=issue_number,
                gh=self.gh,
                agy=self.agy,
                state_store=self.state_store,
                dry_run=self.dry_run,
            )
        except Exception:
            # Error already logged & reported on GitHub inside run_issue_pipeline.
            pass
        finally:
            with self._lock:
                self._active_repos.discard(repo_key)


def poll_once(
    *,
    config: RunnerConfig,
    gh: GitHubClient,
    agy: AgyClient,
    state_store: StateStore,
    dry_run: bool = False,
) -> None:
    """Run one poll pass across all configured repos and wait for dispatched work."""
    watcher = ParallelWatcher(
        config=config,
        gh=gh,
        agy=agy,
        state_store=state_store,
        dry_run=dry_run,
    )
    try:
        watcher.poll_tick()
        watcher.wait_all()
    finally:
        watcher.shutdown()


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
        LOG.info("Received signal %s; shutting down after active tasks finish...", signum)
        stop = True

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    repo_names = ", ".join(r.repo for r in config.repos)
    LOG.info(
        "Watching [%s] every %ds (max_concurrent_issues=%d, allowed_authors=%s, dry_run=%s)",
        repo_names,
        config.poll_interval_seconds,
        config.max_concurrent_issues,
        ", ".join(config.allowed_authors),
        dry_run,
    )

    watcher = ParallelWatcher(
        config=config,
        gh=gh,
        agy=agy,
        state_store=state_store,
        dry_run=dry_run,
    )
    try:
        while not stop:
            watcher.poll_tick()
            for _ in range(config.poll_interval_seconds):
                if stop:
                    break
                time.sleep(1)
    finally:
        watcher.shutdown()

    LOG.info("Watcher stopped cleanly.")
