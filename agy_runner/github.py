"""Thin wrapper around the `gh` CLI for GitHub Issues and Pull Requests."""

from __future__ import annotations

import json
import logging
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

LOG = logging.getLogger(__name__)
DEFAULT_GH_TIMEOUT_SECONDS = 30.0
_PR_JSON_FIELDS = "number,title,body,url,headRefName,baseRefName,isDraft,state"

_TRANSIENT_ERROR_MARKERS = (
    "connection reset by peer",
    "unexpected eof",
    ": eof",
    "broken pipe",
    "tls handshake timeout",
    "i/o timeout",
    "context deadline exceeded",
    "connection timed out",
    "connection refused",
    "no such host",
    "temporary failure in name resolution",
    "server closed idle connection",
    "stream error",
    "http 500",
    "http 502",
    "http 503",
    "http 504",
    "bad gateway",
    "service unavailable",
    "gateway timeout",
    "internal server error",
)


def is_transient_github_error(stderr: str) -> bool:
    """Return True when `gh` stderr indicates a transient network or 5xx failure."""
    lowered = stderr.lower()
    return any(marker in lowered for marker in _TRANSIENT_ERROR_MARKERS)


class GitHubError(RuntimeError):
    """Raised when a `gh` CLI call fails."""

    def __init__(self, message: str, *, transient: bool = False) -> None:
        super().__init__(message)
        self.transient = transient


def _is_missing_label_error(exc: GitHubError) -> bool:
    """Return True when a non-transient `gh` error reports one or more missing labels."""
    return not exc.transient and "' not found" in str(exc).lower()


_MISSING_ISSUE_MARKERS = (
    "could not resolve to an issue",
    "was deleted",
    "http 410",
)


def is_missing_issue_error(exc: GitHubError) -> bool:
    """Return True when a non-transient GitHub error specifically indicates the issue does not exist."""
    if exc.transient:
        return False
    lowered = str(exc).lower()
    return any(marker in lowered for marker in _MISSING_ISSUE_MARKERS)


def _with_missing_label_hint(exc: GitHubError) -> GitHubError:
    return GitHubError(
        f"{exc} (hint: run `agy-runner setup-labels` to create missing GitHub labels)",
        transient=False,
    )


@dataclass(frozen=True)
class GitHubIssue:
    number: int
    title: str
    body: str
    url: str
    author: str
    labels: tuple[str, ...]
    comments: tuple[dict[str, Any], ...] = ()
    state: str = "OPEN"


@dataclass(frozen=True)
class GitHubComment:
    id: str
    author: str
    body: str
    created_at: str
    url: str
    kind: str  # "issue_comment" | "review_comment"
    path: str | None = None
    line: int | None = None


@dataclass(frozen=True)
class GitHubPR:
    number: int
    title: str
    body: str
    url: str
    head_ref: str
    base_ref: str
    is_draft: bool
    state: str


@dataclass(frozen=True)
class GitHubRefState:
    """Minimal status snapshot for a GitHub issue or pull request reference."""

    number: int
    state: str
    title: str | None = None
    is_resolved: bool = False

    def format_ref(self) -> str:
        if self.title:
            return f"#{self.number} ({self.title} — {self.state})"
        return f"#{self.number} ({self.state})"


def _parse_issue(
    data: dict[str, Any], *, include_comments: bool = False
) -> GitHubIssue:
    return GitHubIssue(
        number=int(data["number"]),
        title=str(data["title"]),
        body=str(data.get("body") or ""),
        url=str(data["url"]),
        author=str((data.get("author") or {}).get("login") or ""),
        labels=tuple(lbl["name"] for lbl in (data.get("labels") or [])),
        comments=tuple(data.get("comments") or []) if include_comments else (),
        state=str(data.get("state") or "OPEN"),
    )


def _parse_pr(data: dict[str, Any]) -> GitHubPR:
    return GitHubPR(
        number=int(data["number"]),
        title=str(data["title"]),
        body=str(data.get("body") or ""),
        url=str(data["url"]),
        head_ref=str(data["headRefName"]),
        base_ref=str(data["baseRefName"]),
        is_draft=bool(data["isDraft"]),
        state=str(data["state"]),
    )


class GitHubClient:
    """Runs GitHub operations via the authenticated local `gh` CLI."""

    def __init__(
        self,
        *,
        max_retries: int = 2,
        retry_backoff_seconds: float = 1.0,
        timeout_seconds: float = DEFAULT_GH_TIMEOUT_SECONDS,
        should_stop: Callable[[], bool] | None = None,
    ) -> None:
        self.max_retries = max(0, max_retries)
        self.retry_backoff_seconds = max(0.0, retry_backoff_seconds)
        self.timeout_seconds = max(1.0, timeout_seconds)
        self._should_stop = should_stop

    def set_stop_check(self, should_stop: Callable[[], bool] | None) -> None:
        """Configure a lock-free stop predicate consulted during retry backoff."""
        self._should_stop = should_stop

    def _sleep_backoff(self, delay: float) -> bool:
        """Sleep up to `delay` seconds; return False if interrupted by `should_stop`."""
        if delay <= 0:
            return not (self._should_stop and self._should_stop())
        if self._should_stop is None:
            time.sleep(delay)
            return True
        deadline = time.monotonic() + delay
        while True:
            if self._should_stop():
                return False
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return True
            time.sleep(min(0.2, remaining))

    def _run(
        self,
        args: list[str],
        *,
        input_text: str | None = None,
        retry: bool = False,
    ) -> str:
        cmd = ["gh", *args]
        max_attempts = (1 + self.max_retries) if retry else 1
        cmd_preview = " ".join(args[:4])
        attempt = 0

        while True:
            LOG.debug("Running: %s", " ".join(cmd))
            try:
                proc = subprocess.run(
                    cmd,
                    input=input_text,
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=self.timeout_seconds,
                )
                if proc.returncode == 0:
                    return proc.stdout
                stderr = proc.stderr.strip()
                error_detail = f"exit {proc.returncode}): {stderr}"
                transient = is_transient_github_error(stderr)
            except subprocess.TimeoutExpired:
                stderr = f"timed out after {self.timeout_seconds:.0f}s"
                error_detail = f"{stderr})"
                transient = True

            can_retry = (
                retry
                and attempt < max_attempts - 1
                and transient
                and not (self._should_stop and self._should_stop())
            )
            if can_retry:
                delay = self.retry_backoff_seconds * (2**attempt)
                LOG.warning(
                    "Transient GitHub error on `gh %s` (attempt %d/%d); retrying in %.1fs: %s",
                    cmd_preview,
                    attempt + 1,
                    max_attempts,
                    delay,
                    stderr,
                )
                if self._sleep_backoff(delay):
                    attempt += 1
                    continue

            raise GitHubError(
                f"`gh {cmd_preview}` failed ({error_detail}", transient=transient
            )

    def list_labeled_issues(self, repo: str, label: str) -> list[GitHubIssue]:
        out = self._run(
            [
                "issue",
                "list",
                "--repo",
                repo,
                "--label",
                label,
                "--state",
                "open",
                "--json",
                "number,title,body,url,author,labels,state",
                "--limit",
                "20",
            ],
            retry=True,
        )
        items = json.loads(out or "[]")
        return [_parse_issue(i) for i in items]

    def get_issue(self, repo: str, issue_number: int) -> GitHubIssue:
        out = self._run(
            [
                "issue",
                "view",
                str(issue_number),
                "--repo",
                repo,
                "--json",
                "number,title,body,url,author,labels,comments,state",
            ],
            retry=True,
        )
        return _parse_issue(json.loads(out), include_comments=True)

    def get_ref_state(self, repo: str, number: int) -> GitHubRefState:
        """Fetch minimal `(title, state)` for an issue or PR without full bodies/comments.

        Falls back from `gh issue view` to `gh pr view` only on non-transient errors
        (e.g. when `number` refers to a PR), avoiding double-retry amplification during
        network or 5xx outages.
        """
        try:
            out = self._run(
                [
                    "issue",
                    "view",
                    str(number),
                    "--repo",
                    repo,
                    "--json",
                    "title,state",
                ],
                retry=True,
            )
            data = json.loads(out)
            state = str(data.get("state") or "OPEN").upper()
            title = str(data.get("title") or "").strip() or None
            return GitHubRefState(
                number=number,
                title=title,
                state=state,
                is_resolved=(state == "CLOSED"),
            )
        except GitHubError as issue_exc:
            if issue_exc.transient or is_transient_github_error(str(issue_exc)):
                LOG.warning(
                    "Transient error checking blocker %s#%s (%s); treating as unresolved.",
                    repo,
                    number,
                    issue_exc,
                )
                return GitHubRefState(number=number, state="UNVERIFIED")
            LOG.debug(
                "Could not fetch %s#%s as an issue (%s); checking as PR.",
                repo,
                number,
                issue_exc,
            )

        try:
            out = self._run(
                [
                    "pr",
                    "view",
                    str(number),
                    "--repo",
                    repo,
                    "--json",
                    "title,state",
                ],
                retry=True,
            )
            data = json.loads(out)
            state = str(data.get("state") or "OPEN").upper()
            title = str(data.get("title") or "").strip() or None
            return GitHubRefState(
                number=number,
                title=title,
                state=state,
                is_resolved=(state == "MERGED"),
            )
        except GitHubError as pr_exc:
            LOG.warning(
                "Could not verify state of external blocker %s#%s (%s); treating as unresolved.",
                repo,
                number,
                pr_exc,
            )
            return GitHubRefState(number=number, state="UNVERIFIED")

    def ensure_label(
        self, repo: str, name: str, color: str, description: str
    ) -> None:
        self._run(
            [
                "label",
                "create",
                name,
                "--repo",
                repo,
                "--color",
                color,
                "--description",
                description,
                "--force",
            ],
            retry=True,
        )

    @staticmethod
    def _build_label_edit_args(
        repo: str,
        issue_number: int,
        *,
        add: list[str],
        remove: list[str],
    ) -> list[str]:
        args = ["issue", "edit", str(issue_number), "--repo", repo]
        for lbl in add:
            args.extend(["--add-label", lbl])
        for lbl in remove:
            args.extend(["--remove-label", lbl])
        return args

    def _get_issue_labels(self, repo: str, issue_number: int) -> set[str]:
        """Return lowercased label names currently attached to an issue."""
        out = self._run(
            [
                "issue",
                "view",
                str(issue_number),
                "--repo",
                repo,
                "--json",
                "labels",
            ],
            retry=True,
        )
        data = json.loads(out or "{}")
        return {
            str(lbl["name"]).lower()
            for lbl in (data.get("labels") or [])
            if isinstance(lbl, dict) and lbl.get("name")
        }

    def update_issue_labels(
        self,
        repo: str,
        issue_number: int,
        *,
        add: list[str] | None = None,
        remove: list[str] | None = None,
    ) -> None:
        add_list = list(add or [])
        remove_list = list(remove or [])
        args = self._build_label_edit_args(
            repo, issue_number, add=add_list, remove=remove_list
        )
        if len(args) <= 5:
            return
        try:
            self._run(args, retry=True)
        except GitHubError as exc:
            if not _is_missing_label_error(exc):
                raise
            if not remove_list:
                raise _with_missing_label_hint(exc) from exc
            try:
                current_labels = self._get_issue_labels(repo, issue_number)
            except GitHubError as view_exc:
                raise exc from view_exc
            filtered_remove = [
                lbl for lbl in remove_list if lbl.lower() in current_labels
            ]
            if len(filtered_remove) == len(remove_list):
                raise _with_missing_label_hint(exc) from exc
            skipped = [lbl for lbl in remove_list if lbl.lower() not in current_labels]
            LOG.warning(
                "Skipping absent label(s) %s on %s#%s (run `agy-runner setup-labels` to sync repo labels).",
                ", ".join(skipped),
                repo,
                issue_number,
            )
            retry_args = self._build_label_edit_args(
                repo, issue_number, add=add_list, remove=filtered_remove
            )
            if len(retry_args) <= 5:
                return
            try:
                self._run(retry_args, retry=True)
            except GitHubError as retry_exc:
                if _is_missing_label_error(retry_exc):
                    raise _with_missing_label_hint(retry_exc) from retry_exc
                raise

    def comment_on_issue(self, repo: str, issue_number: int, body: str) -> None:
        self._run(
            [
                "issue",
                "comment",
                str(issue_number),
                "--repo",
                repo,
                "--body-file",
                "-",
            ],
            input_text=body,
        )

    def close_issue(
        self, repo: str, issue_number: int, *, reason: str = "completed"
    ) -> None:
        self._run(
            [
                "issue",
                "close",
                str(issue_number),
                "--repo",
                repo,
                "--reason",
                reason,
            ],
            retry=True,
        )

    def create_draft_pr(
        self,
        *,
        repo: str,
        head: str,
        base: str,
        title: str,
        body: str,
        labels: list[str] | None = None,
    ) -> GitHubPR:
        args = [
            "pr",
            "create",
            "--repo",
            repo,
            "--head",
            head,
            "--base",
            base,
            "--title",
            title,
            "--body-file",
            "-",
            "--draft",
        ]
        for lbl in labels or []:
            args.extend(["--label", lbl])
        url = self._run(args, input_text=body).strip().splitlines()[-1].strip()
        return self.get_pr(repo, url)

    def get_pr(self, repo: str, pr_ref: int | str) -> GitHubPR:
        out = self._run(
            [
                "pr",
                "view",
                str(pr_ref),
                "--repo",
                repo,
                "--json",
                _PR_JSON_FIELDS,
            ],
            retry=True,
        )
        return _parse_pr(json.loads(out))

    def find_pr_by_head(self, repo: str, head_branch: str) -> GitHubPR | None:
        """Return an open PR for `head_branch`, if one already exists."""
        out = self._run(
            [
                "pr",
                "list",
                "--repo",
                repo,
                "--head",
                head_branch,
                "--state",
                "open",
                "--json",
                _PR_JSON_FIELDS,
                "--limit",
                "1",
            ],
            retry=True,
        )
        items = json.loads(out or "[]")
        return _parse_pr(items[0]) if items else None

    def update_pr_body(self, repo: str, pr_number: int, body: str) -> None:
        self._run(
            [
                "pr",
                "edit",
                str(pr_number),
                "--repo",
                repo,
                "--body-file",
                "-",
            ],
            input_text=body,
            retry=True,
        )

    def mark_pr_ready(self, repo: str, pr_number: int) -> None:
        self._run(["pr", "ready", str(pr_number), "--repo", repo], retry=True)

    def add_pr_label(self, repo: str, pr_number: int, label: str) -> None:
        self._run(
            ["pr", "edit", str(pr_number), "--repo", repo, "--add-label", label],
            retry=True,
        )

    def comment_on_pr(self, repo: str, pr_number: int, body: str) -> None:
        self._run(
            [
                "pr",
                "comment",
                str(pr_number),
                "--repo",
                repo,
                "--body-file",
                "-",
            ],
            input_text=body,
        )

    def list_open_prs_by_label(self, repo: str, label: str) -> list[GitHubPR]:
        out = self._run(
            [
                "pr",
                "list",
                "--repo",
                repo,
                "--label",
                label,
                "--state",
                "open",
                "--json",
                _PR_JSON_FIELDS,
                "--limit",
                "30",
            ],
            retry=True,
        )
        items = json.loads(out or "[]")
        return [_parse_pr(p) for p in items]

    def list_pr_comments(self, repo: str, pr_number: int) -> list[GitHubComment]:
        """Return both general PR issue comments and inline review comments."""
        comments: list[GitHubComment] = []

        issue_out = self._run(
            ["api", f"repos/{repo}/issues/{pr_number}/comments", "--paginate"],
            retry=True,
        )
        for c in json.loads(issue_out or "[]"):
            comments.append(
                GitHubComment(
                    id=f"issue:{c['id']}",
                    author=str((c.get("user") or {}).get("login") or ""),
                    body=str(c.get("body") or ""),
                    created_at=str(c.get("created_at") or ""),
                    url=str(c.get("html_url") or ""),
                    kind="issue_comment",
                )
            )

        review_out = self._run(
            ["api", f"repos/{repo}/pulls/{pr_number}/comments", "--paginate"],
            retry=True,
        )
        for c in json.loads(review_out or "[]"):
            comments.append(
                GitHubComment(
                    id=f"review:{c['id']}",
                    author=str((c.get("user") or {}).get("login") or ""),
                    body=str(c.get("body") or ""),
                    created_at=str(c.get("created_at") or ""),
                    url=str(c.get("html_url") or ""),
                    kind="review_comment",
                    path=c.get("path"),
                    line=c.get("line") or c.get("original_line"),
                )
            )

        comments.sort(key=lambda item: item.created_at)
        return comments
