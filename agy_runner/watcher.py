"""Polite local polling loop with parallel multi-repo execution and non-blocking PR Q&A."""

from __future__ import annotations

import logging
import signal
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor

from .agy import AgyClient
from .config import RepoConfig, RunnerConfig
from .github import GitHubClient, GitHubComment, GitHubError, GitHubPR
from .pipeline import (
    BOT_MARKER,
    handle_pr_comment,
    matches_chat_trigger,
    run_issue_pipeline,
)
from .stack import reconcile_merged_stacks
from .state import StateStore

LOG = logging.getLogger(__name__)
MAX_PR_CHAT_WORKERS = 2
MAX_RECONCILE_WORKERS = 2


class _KeyedPool:
    """Thread pool enforcing at most one in-flight task per logical key."""

    def __init__(
        self,
        *,
        max_workers: int,
        thread_name_prefix: str,
        max_active: int | None = None,
    ) -> None:
        self._max_active = max_active
        self._lock = threading.Lock()
        self._active: dict[str, Future[None]] = {}
        self._pool = ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix=thread_name_prefix,
        )

    def is_active(self, key: str) -> bool:
        with self._lock:
            return key in self._active

    def has_capacity(self) -> bool:
        with self._lock:
            return self._max_active is None or len(self._active) < self._max_active

    def active_count(self) -> int:
        with self._lock:
            return len(self._active)

    def active_keys(self) -> set[str]:
        with self._lock:
            return set(self._active.keys())

    def try_submit(self, key: str, fn: Callable[[], None]) -> int | None:
        """Submit `fn` if `key` is idle and capacity permits; return new active count."""
        def _wrapped() -> None:
            try:
                fn()
            finally:
                with self._lock:
                    self._active.pop(key, None)

        with self._lock:
            if key in self._active:
                return None
            if self._max_active is not None and len(self._active) >= self._max_active:
                return None
            fut = self._pool.submit(_wrapped)
            self._active[key] = fut
            return len(self._active)

    def wait_all(self) -> None:
        with self._lock:
            pending = list(self._active.values())
        for fut in pending:
            try:
                fut.result()
            except Exception:
                # Worker callables already log exceptions.
                pass

    def shutdown(self) -> None:
        self._pool.shutdown(wait=True)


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

        self._repo_cursor = 0
        self._active_issues_lock = threading.Lock()
        self._active_issue_by_repo: dict[str, int] = {}
        self._issues = _KeyedPool(
            max_workers=config.max_concurrent_issues,
            thread_name_prefix="agy-issue",
            max_active=config.max_concurrent_issues,
        )
        self._chats = _KeyedPool(
            max_workers=MAX_PR_CHAT_WORKERS,
            thread_name_prefix="agy-chat",
        )
        self._reconciles = _KeyedPool(
            max_workers=MAX_RECONCILE_WORKERS,
            thread_name_prefix="agy-reconcile",
        )

    def poll_tick(self) -> None:
        """Run one non-blocking poll pass across PR comments, labeled issues, and merged stacks."""
        # 1. Dispatch PR Q&A comments first on their own pool so they never wait behind builds
        open_pr_snapshots: list[tuple[RepoConfig, set[int]]] = []
        for repo_cfg in self.config.repos:
            open_pr_numbers = self._dispatch_pr_comments(repo_cfg)
            if open_pr_numbers is not None:
                open_pr_snapshots.append((repo_cfg, open_pr_numbers))

        # 2. Dispatch labeled issues across idle repos in round-robin order
        repos = self.config.repos
        if repos:
            start = self._repo_cursor % len(repos)
            ordered_repos = repos[start:] + repos[:start]
            self._repo_cursor = (start + 1) % len(repos)

            for repo_cfg in ordered_repos:
                if not self._issues.has_capacity():
                    break
                if self._issues.is_active(repo_cfg.repo.lower()):
                    continue
                self._dispatch_next_issue(repo_cfg)

        # 3. Reconcile merged/closed stacked PRs non-blockingly using step 1's open-PR snapshots
        for repo_cfg, open_pr_numbers in open_pr_snapshots:
            busy_issues = self._busy_parent_issues(repo_cfg.repo)
            self._reconciles.try_submit(
                repo_cfg.repo.lower(),
                lambda rc=repo_cfg, open_prs=open_pr_numbers, skip=busy_issues: self._run_reconcile_worker(
                    rc, open_prs, skip
                ),
            )

    def wait_all(self) -> None:
        """Wait for all currently dispatched issue, PR-chat, and reconcile tasks to finish."""
        self._issues.wait_all()
        self._chats.wait_all()
        self._reconciles.wait_all()

    def shutdown(self) -> None:
        """Wait for in-flight workers and close thread pools cleanly."""
        active_count = (
            self._issues.active_count()
            + self._chats.active_count()
            + self._reconciles.active_count()
        )
        if active_count:
            LOG.info("Waiting for %d active worker(s) to finish cleanly...", active_count)
        self._issues.shutdown()
        self._chats.shutdown()
        self._reconciles.shutdown()

    def _busy_parent_issues(self, repo: str) -> set[int]:
        """Return parent issue numbers currently active in PR chat or issue workers."""
        busy: set[int] = set()
        stack_prefix = f"{repo.lower()}#stack-"
        for key in self._chats.active_keys():
            if key.startswith(stack_prefix):
                try:
                    busy.add(int(key.removeprefix(stack_prefix)))
                except ValueError:
                    pass
        with self._active_issues_lock:
            active_num = self._active_issue_by_repo.get(repo.lower())
            if active_num is not None:
                busy.add(active_num)
        return busy

    def _chat_slot_key(self, repo: str, pr_number: int) -> str:
        """Serialize PR chats per tracked stack so restacking sibling PRs never races."""
        stack_lookup = self.state_store.find_stack_for_pr(repo, pr_number)
        if stack_lookup is not None:
            issue_state, _ = stack_lookup
            return f"{repo.lower()}#stack-{issue_state.parent_issue}"
        return f"{repo.lower()}#pr-{pr_number}"

    def _dispatch_pr_comments(self, repo_cfg: RepoConfig) -> set[int] | None:
        try:
            prs = self.gh.list_open_prs_by_label(repo_cfg.repo, repo_cfg.pr_label)
        except GitHubError as exc:
            LOG.warning(
                "Skipped PR poll for %s (will retry next tick): %s",
                repo_cfg.repo,
                exc,
            )
            return None
        except Exception:
            LOG.exception("Failed listing PRs for %s", repo_cfg.repo)
            return None

        grouped: dict[str, list[tuple[GitHubPR, list[GitHubComment]]]] = {}
        for pr in prs:
            chat_key = self._chat_slot_key(repo_cfg.repo, pr.number)
            if self._chats.is_active(chat_key):
                continue

            try:
                comments = self.gh.list_pr_comments(repo_cfg.repo, pr.number)
            except GitHubError as exc:
                LOG.warning(
                    "Skipped comment poll for %s PR #%s (will retry next tick): %s",
                    repo_cfg.repo,
                    pr.number,
                    exc,
                )
                continue
            except Exception:
                LOG.exception(
                    "Failed listing comments for %s PR #%s", repo_cfg.repo, pr.number
                )
                continue

            pending_comments = [
                comment
                for comment in comments
                if BOT_MARKER not in comment.body
                and self.config.is_author_allowed(comment.author)
                and matches_chat_trigger(comment.body, repo_cfg.pr_chat_trigger)
                and not self.state_store.is_comment_handled(repo_cfg.repo, comment.id)
            ]
            if pending_comments:
                grouped.setdefault(chat_key, []).append((pr, pending_comments))

        for chat_key, pr_batches in grouped.items():
            self._chats.try_submit(
                chat_key,
                lambda rc=repo_cfg, batches=pr_batches: self._run_chat_worker(
                    rc, batches
                ),
            )
        return {pr.number for pr in prs}

    def _run_reconcile_worker(
        self,
        repo_cfg: RepoConfig,
        open_pr_numbers: set[int],
        skip_parent_issues: set[int],
    ) -> None:
        try:
            reconcile_merged_stacks(
                config=self.config,
                repo_cfg=repo_cfg,
                gh=self.gh,
                state_store=self.state_store,
                open_pr_numbers=open_pr_numbers,
                skip_parent_issues=skip_parent_issues,
                dry_run=self.dry_run,
            )
        except Exception:
            LOG.exception("Failed reconciling merged stacks for %s", repo_cfg.repo)

    def _run_chat_worker(
        self,
        repo_cfg: RepoConfig,
        pr_batches: list[tuple[GitHubPR, list[GitHubComment]]],
    ) -> None:
        for pr, comments in pr_batches:
            for comment in comments:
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

    def _dispatch_next_issue(self, repo_cfg: RepoConfig) -> None:
        try:
            issues = self.gh.list_labeled_issues(repo_cfg.repo, repo_cfg.trigger_label)
        except GitHubError as exc:
            LOG.warning(
                "Skipped issue poll for %s (will retry next tick): %s",
                repo_cfg.repo,
                exc,
            )
            return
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

            with self._active_issues_lock:
                self._active_issue_by_repo[repo_key] = issue.number
            active_slots = self._issues.try_submit(
                repo_key,
                lambda rc=repo_cfg, num=issue.number, rk=repo_key: self._run_issue_worker(
                    rc, num, rk
                ),
            )
            if active_slots is None:
                with self._active_issues_lock:
                    if self._active_issue_by_repo.get(repo_key) == issue.number:
                        self._active_issue_by_repo.pop(repo_key, None)
                return
            LOG.info(
                "Dispatching %s#%s (%d/%d concurrent repo slots active)",
                repo_cfg.repo,
                issue.number,
                active_slots,
                self.config.max_concurrent_issues,
            )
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
            with self._active_issues_lock:
                if self._active_issue_by_repo.get(repo_key) == issue_number:
                    self._active_issue_by_repo.pop(repo_key, None)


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
    stop_signal: int | None = None

    def _handle_signal(signum: int, _frame: object) -> None:
        nonlocal stop_signal
        # Keep signal handler async-signal-safe (never acquire logging locks here).
        stop_signal = signum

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
        while stop_signal is None:
            watcher.poll_tick()
            for _ in range(config.poll_interval_seconds):
                if stop_signal is not None:
                    break
                time.sleep(1)
        LOG.info(
            "Received signal %s; shutting down after active tasks finish...",
            stop_signal,
        )
    finally:
        watcher.shutdown()

    LOG.info("Watcher stopped cleanly.")
