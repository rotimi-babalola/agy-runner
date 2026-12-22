"""Isolated git worktree and stacked-branch operations."""

from __future__ import annotations

import logging
import re
import subprocess
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

LOG = logging.getLogger(__name__)
_REPO_LOCKS: dict[Path, threading.Lock] = {}
_REPO_LOCKS_GUARD = threading.Lock()


def _git_common_dir(path: Path) -> Path:
    """Resolve the shared `.git` common directory for both main checkouts and worktrees."""
    resolved = path.resolve()
    dot_git = resolved / ".git"
    if dot_git.is_dir():
        return dot_git.resolve()
    if dot_git.is_file():
        try:
            first_line = dot_git.read_text(encoding="utf-8").splitlines()[0].strip()
            if first_line.startswith("gitdir:"):
                raw_gitdir = first_line.split(":", 1)[1].strip()
                gitdir = Path(raw_gitdir)
                if not gitdir.is_absolute():
                    gitdir = (resolved / gitdir).resolve()
                commondir_file = gitdir / "commondir"
                if commondir_file.is_file():
                    raw_common = commondir_file.read_text(encoding="utf-8").strip()
                    common = Path(raw_common)
                    if not common.is_absolute():
                        common = (gitdir / common).resolve()
                    return common.resolve()
                return gitdir.resolve()
        except (OSError, IndexError):
            pass
    return resolved


def _repo_lock(path: Path) -> threading.Lock:
    """Return a per-repository lock shared across the main checkout and all its worktrees."""
    key = _git_common_dir(path)
    with _REPO_LOCKS_GUARD:
        lock = _REPO_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _REPO_LOCKS[key] = lock
        return lock


class GitError(RuntimeError):
    """Raised when a git command fails."""


class ReadOnlyViolationError(GitError):
    """Raised when a read-only agent phase modifies tracked or untracked files."""


def _restore_readonly_worktree(
    worktree_dir: Path,
    *,
    phase: str,
    before_head: str,
    before_status: str,
    after_head: str,
) -> None:
    """Restore repository state after a read-only phase mutates files or HEAD."""
    try:
        if not before_status:
            run_git(["reset", "--hard", before_head], cwd=worktree_dir)
            run_git(["clean", "-fd"], cwd=worktree_dir)
        elif after_head != before_head:
            # Undo rogue commits without clobbering pre-existing uncommitted work.
            run_git(["reset", "--mixed", before_head], cwd=worktree_dir)
    except GitError:
        LOG.warning(
            "Failed to restore worktree %s after read-only violation in phase '%s'.",
            worktree_dir,
            phase,
        )


@contextmanager
def guard_readonly_worktree(worktree_dir: Path, *, phase: str) -> Iterator[None]:
    """Ensure a read-only phase leaves HEAD and working-tree status unchanged.

    Skips checks if `worktree_dir` is not a git worktree (e.g. unit test fixtures).
    Always restores unexpected mutations in a `finally` block (including on timeouts
    or non-zero CLI exits) so dirty state never leaks into retries or later steps.
    """
    if not (worktree_dir / ".git").exists():
        yield
        return

    before_head = run_git(["rev-parse", "HEAD"], cwd=worktree_dir)
    before_status = run_git(["status", "--porcelain"], cwd=worktree_dir)
    raised = False
    try:
        yield
    except BaseException:
        raised = True
        raise
    finally:
        try:
            after_head = run_git(["rev-parse", "HEAD"], cwd=worktree_dir)
            after_status = run_git(["status", "--porcelain"], cwd=worktree_dir)
        except GitError:
            if not raised:
                raise
            LOG.warning(
                "Could not inspect worktree %s after exception in read-only phase '%s'.",
                worktree_dir,
                phase,
            )
        else:
            if after_head != before_head or after_status != before_status:
                _restore_readonly_worktree(
                    worktree_dir,
                    phase=phase,
                    before_head=before_head,
                    before_status=before_status,
                    after_head=after_head,
                )
                details: list[str] = []
                if after_head != before_head:
                    details.append(
                        f"HEAD moved from {before_head[:10]} to {after_head[:10]}"
                    )
                if after_status != before_status:
                    changed = ", ".join(
                        line.strip() for line in after_status.splitlines()[:5]
                    )
                    details.append(f"working tree changed ({changed or 'modified'})")
                if raised:
                    LOG.warning(
                        "Restored worktree %s after read-only phase '%s' mutated state before failing (%s).",
                        worktree_dir,
                        phase,
                        "; ".join(details),
                    )
                else:
                    raise ReadOnlyViolationError(
                        f"Read-only phase '{phase}' unexpectedly modified repository state: {'; '.join(details)}."
                    )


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
    *, worktree_dir: Path, branch_name: str, detach: bool = False
) -> None:
    """Fetch and check out an existing remote branch cleanly.

    Use `detach=True` for secondary worktrees (e.g. PR Q&A / review) so checking
    out a branch never collides with a local branch already checked out in
    another worktree.
    """
    with _repo_lock(worktree_dir):
        run_git(["fetch", "origin", branch_name], cwd=worktree_dir)
    if detach:
        run_git(["checkout", "--detach", f"origin/{branch_name}"], cwd=worktree_dir)
        return
    run_git(
        ["checkout", "-B", branch_name, f"origin/{branch_name}"],
        cwd=worktree_dir,
    )


def head_sha(worktree_dir: Path) -> str | None:
    """Return current HEAD commit SHA, or `None` if `worktree_dir` is not a git worktree."""
    if not (worktree_dir / ".git").exists():
        return None
    return run_git(["rev-parse", "HEAD"], cwd=worktree_dir)


def checkout_pr_head_for_inspection(
    *, worktree_dir: Path, pr_number: int, head_ref: str, state: str
) -> bool:
    """Check out a PR's head commit in detached mode, even if its branch was deleted.

    For open PRs, checks out `origin/<head_ref>`. For merged/closed PRs (or if the
    branch was already deleted on GitHub), falls back to `refs/pull/<pr_number>/head`.
    Returns True if a PR head commit was checked out, False if unreachable.
    """
    if state.upper() == "OPEN":
        try:
            checkout_existing_remote_branch(
                worktree_dir=worktree_dir, branch_name=head_ref, detach=True
            )
            return True
        except GitError:
            pass

    try:
        with _repo_lock(worktree_dir):
            run_git(["fetch", "origin", f"pull/{pr_number}/head"], cwd=worktree_dir)
        run_git(["checkout", "--detach", "FETCH_HEAD"], cwd=worktree_dir)
        return True
    except GitError:
        LOG.warning(
            "Could not fetch PR #%s head ref (%s); falling back to default branch checkout.",
            pr_number,
            head_ref,
        )
        return False


def has_commits_ahead(worktree_dir: Path, base_ref: str) -> bool:
    count = run_git(["rev-list", "--count", f"{base_ref}..HEAD"], cwd=worktree_dir)
    return int(count or "0") > 0


def has_uncommitted_changes(worktree_dir: Path) -> bool:
    status = run_git(["status", "--porcelain"], cwd=worktree_dir)
    return bool(status.strip())


def _remote_branch_exists(worktree_dir: Path, branch_name: str) -> bool:
    proc = subprocess.run(
        ["git", "show-ref", "--verify", "--quiet", f"refs/remotes/origin/{branch_name}"],
        cwd=str(worktree_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0


def push_branch(
    worktree_dir: Path, branch_name: str, *, force_with_lease: bool = False
) -> None:
    """Push current HEAD (attached or detached) to `origin/<branch_name>`."""
    with _repo_lock(worktree_dir):
        args = ["push", "origin", f"HEAD:refs/heads/{branch_name}"]
        if force_with_lease:
            lease = (
                f"refs/heads/{branch_name}:origin/{branch_name}"
                if _remote_branch_exists(worktree_dir, branch_name)
                else f"refs/heads/{branch_name}:"
            )
            args.insert(1, f"--force-with-lease={lease}")
        run_git(args, cwd=worktree_dir)


def restack_branch(
    *, worktree_dir: Path, branch_name: str, onto_branch: str
) -> bool:
    """Rebase `branch_name` onto updated `onto_branch`. Returns False on conflict."""
    with _repo_lock(worktree_dir):
        run_git(["fetch", "origin"], cwd=worktree_dir)
    checkout_existing_remote_branch(
        worktree_dir=worktree_dir, branch_name=branch_name, detach=True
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


def remove_worktree(repo_root: Path, worktree_dir: Path) -> bool:
    """Remove a linked git worktree; return True only if it was actually removed."""
    with _repo_lock(repo_root):
        if not worktree_dir.exists():
            return False
        proc = subprocess.run(
            ["git", "worktree", "remove", "--force", str(worktree_dir)],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0 or worktree_dir.exists():
            LOG.warning(
                "Failed removing worktree %s (exit %s): %s",
                worktree_dir,
                proc.returncode,
                proc.stderr.strip(),
            )
            return False
        return True
