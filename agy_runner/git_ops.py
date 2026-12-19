"""Isolated git worktree and stacked-branch operations."""

from __future__ import annotations

import logging
import re
import subprocess
import threading
from pathlib import Path

LOG = logging.getLogger(__name__)
_REPO_LOCKS: dict[Path, threading.Lock] = {}
_REPO_LOCKS_GUARD = threading.Lock()


def _repo_lock(repo_root: Path) -> threading.Lock:
    resolved = repo_root.resolve()
    with _REPO_LOCKS_GUARD:
        lock = _REPO_LOCKS.get(resolved)
        if lock is None:
            lock = threading.Lock()
            _REPO_LOCKS[resolved] = lock
        return lock


class GitError(RuntimeError):
    """Raised when a git command fails."""


def slugify(text: str, max_len: int = 36) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return (slug[:max_len].rstrip("-")) or "task"


def run_git(args: list[str], cwd: Path) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise GitError(
            f"`git {' '.join(args)}` failed in {cwd}: {proc.stderr.strip()}"
        )
    return proc.stdout.strip()


def ensure_worktree(
    *,
    repo_root: Path,
    worktree_dir: Path,
    start_ref: str,
) -> Path:
    """Create or refresh an isolated git worktree without touching main checkout."""
    with _repo_lock(repo_root):
        run_git(["fetch", "origin", "--prune"], cwd=repo_root)
        worktree_dir.parent.mkdir(parents=True, exist_ok=True)

        if worktree_dir.exists() and (worktree_dir / ".git").exists():
            run_git(["fetch", "origin", "--prune"], cwd=worktree_dir)
            return worktree_dir

        run_git(
            ["worktree", "add", "--detach", str(worktree_dir), f"origin/{start_ref}"],
            cwd=repo_root,
        )
        return worktree_dir


def checkout_branch(
    *,
    worktree_dir: Path,
    branch_name: str,
    base_ref: str,
) -> None:
    """Create (or reset) `branch_name` starting from `base_ref`."""
    run_git(["checkout", "-B", branch_name, base_ref], cwd=worktree_dir)


def checkout_existing_remote_branch(
    *, worktree_dir: Path, branch_name: str
) -> None:
    """Fetch and check out an existing remote branch cleanly."""
    run_git(["fetch", "origin", branch_name], cwd=worktree_dir)
    run_git(
        ["checkout", "-B", branch_name, f"origin/{branch_name}"],
        cwd=worktree_dir,
    )


def has_commits_ahead(worktree_dir: Path, base_ref: str) -> bool:
    count = run_git(["rev-list", "--count", f"{base_ref}..HEAD"], cwd=worktree_dir)
    return int(count or "0") > 0


def has_uncommitted_changes(worktree_dir: Path) -> bool:
    status = run_git(["status", "--porcelain"], cwd=worktree_dir)
    return bool(status.strip())


def push_branch(
    worktree_dir: Path, branch_name: str, *, force_with_lease: bool = False
) -> None:
    args = ["push", "-u", "origin", branch_name]
    if force_with_lease:
        args.insert(1, "--force-with-lease")
    run_git(args, cwd=worktree_dir)


def restack_branch(
    *, worktree_dir: Path, branch_name: str, onto_branch: str
) -> bool:
    """Rebase `branch_name` onto updated `onto_branch`. Returns False on conflict."""
    run_git(["fetch", "origin"], cwd=worktree_dir)
    checkout_existing_remote_branch(
        worktree_dir=worktree_dir, branch_name=branch_name
    )
    proc = subprocess.run(
        ["git", "rebase", f"origin/{onto_branch}"],
        cwd=str(worktree_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        LOG.warning(
            "Rebase conflict while restacking %s onto %s; aborting rebase.",
            branch_name,
            onto_branch,
        )
        subprocess.run(
            ["git", "rebase", "--abort"], cwd=str(worktree_dir), check=False
        )
        return False

    push_branch(worktree_dir, branch_name, force_with_lease=True)
    return True


def remove_worktree(repo_root: Path, worktree_dir: Path) -> None:
    if worktree_dir.exists():
        with _repo_lock(repo_root):
            subprocess.run(
                ["git", "worktree", "remove", "--force", str(worktree_dir)],
                cwd=str(repo_root),
                check=False,
            )
