"""Atomic local JSON state tracking for processed issues, PR stacks, and comments."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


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
    status: str  # "draft" | "ready" | "needs_human"
    last_score: int | None = None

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
            status=str(data["status"]),
            last_score=data.get("last_score"),
        )


@dataclass
class IssueRunState:
    """Persisted run state for a parent GitHub issue."""

    repo: str
    parent_issue: int
    status: str  # "running" | "ready" | "needs_human" | "failed"
    worktree_path: str | None = None
    tickets: list[dict[str, Any]] = field(default_factory=list)
    stack: list[StackEntry] = field(default_factory=list)
    updated_at: str = field(default_factory=_utc_now)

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
            status=str(data["status"]),
            worktree_path=data.get("worktree_path"),
            tickets=list(data.get("tickets") or []),
            stack=[StackEntry.from_dict(s) for s in data.get("stack", [])],
            updated_at=str(data.get("updated_at", _utc_now())),
        )


class StateStore:
    """Atomic file-backed store for runner state."""

    def __init__(self, state_path: Path) -> None:
        self.state_path = state_path
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self._data = self._load()

    def _load(self) -> dict[str, Any]:
        if not self.state_path.exists():
            return {"issues": {}, "handled_comments": {}}
        try:
            loaded = json.loads(self.state_path.read_text(encoding="utf-8"))
            loaded.setdefault("issues", {})
            loaded.setdefault("handled_comments", {})
            return loaded
        except json.JSONDecodeError:
            return {"issues": {}, "handled_comments": {}}

    def _save(self) -> None:
        fd, tmp_name = tempfile.mkstemp(
            dir=str(self.state_path.parent), prefix=".state-", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(self._data, handle, indent=2, sort_keys=True)
            os.replace(tmp_name, self.state_path)
        finally:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)

    @staticmethod
    def _issue_key(repo: str, issue_number: int) -> str:
        return f"{repo.lower()}#{issue_number}"

    def get_issue(self, repo: str, issue_number: int) -> IssueRunState | None:
        raw = self._data["issues"].get(self._issue_key(repo, issue_number))
        return IssueRunState.from_dict(raw) if raw else None

    def save_issue(self, state: IssueRunState) -> None:
        state.updated_at = _utc_now()
        self._data["issues"][self._issue_key(state.repo, state.parent_issue)] = (
            state.to_dict()
        )
        self._save()

    def find_stack_for_pr(
        self, repo: str, pr_number: int
    ) -> tuple[IssueRunState, int] | None:
        """Return (IssueRunState, index_in_stack) if a PR belongs to a tracked stack."""
        repo_lower = repo.lower()
        for raw in self._data["issues"].values():
            if str(raw.get("repo", "")).lower() != repo_lower:
                continue
            issue_state = IssueRunState.from_dict(raw)
            for idx, entry in enumerate(issue_state.stack):
                if entry.pr_number == pr_number:
                    return issue_state, idx
        return None

    def is_comment_handled(self, repo: str, comment_id: str) -> bool:
        key = f"{repo.lower()}:{comment_id}"
        return key in self._data["handled_comments"]

    def mark_comment_handled(self, repo: str, comment_id: str) -> None:
        key = f"{repo.lower()}:{comment_id}"
        self._data["handled_comments"][key] = _utc_now()
        self._save()
