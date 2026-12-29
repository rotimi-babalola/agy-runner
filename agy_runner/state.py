"""Thread-safe and process-safe local JSON state tracking."""

from __future__ import annotations

import fcntl
import json
import logging
import os
import shutil
import tempfile
import threading
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Literal, cast, get_args

PRStatus = Literal["draft", "ready", "needs_human", "merged", "closed"]
IssueStatus = Literal[
    "running",
    "awaiting_plan_approval",
    "ready",
    "needs_human",
    "failed",
    "completed",
    "closed",
]
VALID_PR_STATUSES: frozenset[str] = frozenset(get_args(PRStatus))
VALID_ISSUE_STATUSES: frozenset[str] = frozenset(get_args(IssueStatus))
TERMINAL_PR_STATUSES: frozenset[PRStatus] = frozenset({"merged", "closed"})
RECONCILABLE_ISSUE_STATUSES: frozenset[IssueStatus] = frozenset({"ready", "needs_human"})
RESUMABLE_ISSUE_STATUSES: frozenset[IssueStatus] = frozenset(
    {"failed", "needs_human", "ready"}
)


def _parse_pr_status(value: Any) -> PRStatus:
    raw = str(value)
    if raw not in VALID_PR_STATUSES:
        raise ValueError(f"Invalid PR status: {raw!r}")
    return cast(PRStatus, raw)


def _parse_issue_status(value: Any) -> IssueStatus:
    raw = str(value)
    if raw not in VALID_ISSUE_STATUSES:
        raise ValueError(f"Invalid issue status: {raw!r}")
    return cast(IssueStatus, raw)

LOG = logging.getLogger(__name__)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class StackEntry:
    """One PR inside a stacked PR sequence."""

    sub_issue_number: int
    title: str
    branch: str
    base_branch: str
    pr_number: int
    pr_url: str
    status: PRStatus
    last_score: int | None = None
    sub_issue_closed: bool = False

    @property
    def is_terminal(self) -> bool:
        return self.status in TERMINAL_PR_STATUSES

    def to_dict(self) -> dict[str, Any]:
        return {
            "sub_issue_number": self.sub_issue_number,
            "title": self.title,
            "branch": self.branch,
            "base_branch": self.base_branch,
            "pr_number": self.pr_number,
            "pr_url": self.pr_url,
            "status": self.status,
            "last_score": self.last_score,
            "sub_issue_closed": self.sub_issue_closed,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StackEntry:
        return cls(
            sub_issue_number=int(data["sub_issue_number"]),
            title=str(data["title"]),
            branch=str(data["branch"]),
            base_branch=str(data["base_branch"]),
            pr_number=int(data["pr_number"]),
            pr_url=str(data["pr_url"]),
            status=_parse_pr_status(data["status"]),
            last_score=data.get("last_score"),
            sub_issue_closed=bool(data.get("sub_issue_closed", False)),
        )


@dataclass
class IssueRunState:
    """Persisted run state for a parent GitHub issue."""

    repo: str
    parent_issue: int
    status: IssueStatus
    worktree_path: str | None = None
    tickets: list[dict[str, Any]] = field(default_factory=list)
    stack: list[StackEntry] = field(default_factory=list)
    updated_at: str = field(default_factory=_utc_now)

    @property
    def can_auto_resume(self) -> bool:
        """Whether re-triggering this issue should resume existing tickets/PRs."""
        return self.status in RESUMABLE_ISSUE_STATUSES and bool(
            self.tickets or self.stack
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo": self.repo,
            "parent_issue": self.parent_issue,
            "status": self.status,
            "worktree_path": self.worktree_path,
            "tickets": self.tickets,
            "stack": [entry.to_dict() for entry in self.stack],
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> IssueRunState:
        return cls(
            repo=str(data["repo"]),
            parent_issue=int(data["parent_issue"]),
            status=_parse_issue_status(data["status"]),
            worktree_path=data.get("worktree_path"),
            tickets=list(data.get("tickets") or []),
            stack=[StackEntry.from_dict(s) for s in data.get("stack", [])],
            updated_at=str(data.get("updated_at", _utc_now())),
        )


class StateStore:
    """Thread-safe and cross-process-safe atomic JSON store for runner state."""

    def __init__(self, state_path: Path) -> None:
        self.state_path = state_path
        self.lock_path = state_path.with_suffix(state_path.suffix + ".lock")
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        # Non-reentrant Lock matches POSIX flock(2) semantics (each open() creates
        # an independent open file description, so re-entry would self-deadlock).
        self._thread_lock = threading.Lock()
        self._cache_sig: tuple[int, int, int] | None = None
        self._cache_data: dict[str, Any] | None = None

    def _stat_signature(self) -> tuple[int, int, int] | None:
        try:
            st = self.state_path.stat()
        except FileNotFoundError:
            return None
        return (st.st_ino, st.st_mtime_ns, st.st_size)

    @contextmanager
    def _locked_data(
        self, *, write: bool = False, commit: list[bool] | None = None
    ) -> Iterator[dict[str, Any]]:
        """Acquire thread + file lock (with stat-validated read cache) and optionally flush.

        When `write=True`, callers may pass a single-element `commit` flag list (e.g. `[False]`)
        to decide dynamically whether to flush changes back to disk before releasing the lock.
        """
        with self._thread_lock:
            if not write:
                sig = self._stat_signature()
                if sig is None:
                    self._cache_sig = None
                    self._cache_data = None
                    yield {"issues": {}, "handled_comments": {}}
                    return
                if sig == self._cache_sig and self._cache_data is not None:
                    yield self._cache_data
                    return

            with self.lock_path.open("a+", encoding="utf-8") as lock_file:
                lock_mode = fcntl.LOCK_EX if write else fcntl.LOCK_SH
                fcntl.flock(lock_file.fileno(), lock_mode)
                try:
                    data = self._read_disk(backup_if_corrupt=write)
                    if not write:
                        self._cache_sig = self._stat_signature()
                        self._cache_data = data
                    yield data
                    should_commit = write and (commit is None or commit[0])
                    if should_commit:
                        self._write_disk(data)
                        self._cache_sig = self._stat_signature()
                        self._cache_data = data
                finally:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def _read_disk(self, *, backup_if_corrupt: bool = False) -> dict[str, Any]:
        if not self.state_path.exists():
            return {"issues": {}, "handled_comments": {}}
        try:
            loaded = json.loads(self.state_path.read_text(encoding="utf-8"))
            if not isinstance(loaded, dict):
                raise ValueError("State JSON root is not an object")
            loaded.setdefault("issues", {})
            loaded.setdefault("handled_comments", {})
            return loaded
        except (json.JSONDecodeError, ValueError) as exc:
            if backup_if_corrupt:
                backup_path = self.state_path.with_suffix(
                    self.state_path.suffix + ".corrupt"
                )
                try:
                    shutil.copy2(self.state_path, backup_path)
                    LOG.warning(
                        "State file %s was corrupt (%s); backed up to %s before resetting.",
                        self.state_path,
                        exc,
                        backup_path,
                    )
                except OSError:
                    LOG.warning(
                        "State file %s was corrupt (%s); failed to write backup.",
                        self.state_path,
                        exc,
                    )
            else:
                LOG.warning(
                    "State file %s was corrupt (%s); returning empty state.",
                    self.state_path,
                    exc,
                )
            return {"issues": {}, "handled_comments": {}}

    def _write_disk(self, data: dict[str, Any]) -> None:
        fd, tmp_name = tempfile.mkstemp(
            dir=str(self.state_path.parent), prefix=".state-", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(data, handle, indent=2, sort_keys=True)
            os.replace(tmp_name, self.state_path)
        finally:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)

    @staticmethod
    def _issue_key(repo: str, issue_number: int) -> str:
        return f"{repo.lower()}#{issue_number}"

    def get_issue(self, repo: str, issue_number: int) -> IssueRunState | None:
        with self._locked_data(write=False) as data:
            raw = data["issues"].get(self._issue_key(repo, issue_number))
            return IssueRunState.from_dict(raw) if raw else None

    def save_issue(self, state: IssueRunState) -> None:
        state.updated_at = _utc_now()
        with self._locked_data(write=True) as data:
            data["issues"][self._issue_key(state.repo, state.parent_issue)] = (
                state.to_dict()
            )

    def update_issue(
        self,
        repo: str,
        issue_number: int,
        updater: Callable[[IssueRunState], IssueRunState | None],
    ) -> IssueRunState | None:
        """Atomically load, transform, and persist one tracked issue under exclusive lock.

        If the issue does not exist or `updater` returns `None`, no write occurs.
        """
        key = self._issue_key(repo, issue_number)
        commit = [False]
        with self._locked_data(write=True, commit=commit) as data:
            raw = data["issues"].get(key)
            if raw is None:
                return None
            current = IssueRunState.from_dict(raw)
            updated = updater(current)
            if updated is None:
                return None
            updated.updated_at = _utc_now()
            data["issues"][key] = updated.to_dict()
            commit[0] = True
            return updated

    def list_issues(self, repo: str | None = None) -> list[IssueRunState]:
        """Return tracked issue states, optionally filtered by repository slug."""
        repo_lower = repo.lower() if repo is not None else None
        with self._locked_data(write=False) as data:
            results: list[IssueRunState] = []
            for raw in data["issues"].values():
                if (
                    repo_lower is not None
                    and str(raw.get("repo", "")).lower() != repo_lower
                ):
                    continue
                results.append(IssueRunState.from_dict(raw))
            results.sort(key=lambda item: (item.repo.lower(), item.parent_issue))
            return results

    def find_stack_for_pr(
        self, repo: str, pr_number: int
    ) -> tuple[IssueRunState, int] | None:
        """Return (IssueRunState, index_in_stack) if a PR belongs to a tracked stack."""
        repo_lower = repo.lower()
        with self._locked_data(write=False) as data:
            for raw in data["issues"].values():
                if str(raw.get("repo", "")).lower() != repo_lower:
                    continue
                issue_state = IssueRunState.from_dict(raw)
                for idx, entry in enumerate(issue_state.stack):
                    if entry.pr_number == pr_number:
                        return issue_state, idx
            return None

    def is_comment_handled(self, repo: str, comment_id: str) -> bool:
        key = f"{repo.lower()}:{comment_id}"
        with self._locked_data(write=False) as data:
            return key in data["handled_comments"]

    def mark_comment_handled(self, repo: str, comment_id: str) -> None:
        key = f"{repo.lower()}:{comment_id}"
        with self._locked_data(write=True) as data:
            data["handled_comments"][key] = _utc_now()
