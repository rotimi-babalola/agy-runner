"""Thin wrapper around the `gh` CLI for GitHub Issues and Pull Requests."""

from __future__ import annotations

import json
import logging
import subprocess
import time
from dataclasses import dataclass
from typing import Any

LOG = logging.getLogger(__name__)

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


@dataclass(frozen=True)
class GitHubIssue:
    number: int
    title: str
    body: str
    url: str
    author: str
    labels: tuple[str, ...]
    comments: tuple[dict[str, Any], ...] = ()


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


class GitHubClient:
    """Runs GitHub operations via the authenticated local `gh` CLI."""

    def __init__(
        self,
        *,
        max_retries: int = 2,
        retry_backoff_seconds: float = 1.0,
    ) -> None:
        self.max_retries = max(0, max_retries)
        self.retry_backoff_seconds = max(0.0, retry_backoff_seconds)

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

        for attempt in range(max_attempts):
            LOG.debug("Running: %s", " ".join(cmd))
            proc = subprocess.run(
                cmd,
                input=input_text,
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode == 0:
                return proc.stdout

            stderr = proc.stderr.strip()
            if (
                retry
                and attempt < max_attempts - 1
                and is_transient_github_error(stderr)
            ):
                delay = self.retry_backoff_seconds * (2**attempt)
                LOG.warning(
                    "Transient GitHub error on `gh %s` (attempt %d/%d); retrying in %.1fs: %s",
                    cmd_preview,
                    attempt + 1,
                    max_attempts,
                    delay,
                    stderr,
                )
                if delay > 0:
                    time.sleep(delay)
                continue

            raise GitHubError(
                f"`gh {cmd_preview}` failed (exit {proc.returncode}): {stderr}"
            )

        raise GitHubError(f"`gh {cmd_preview}` failed after {max_attempts} attempts.")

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
                "number,title,body,url,author,labels",
                "--limit",
                "20",
            ],
            retry=True,
        )
        items = json.loads(out or "[]")
        return [
            GitHubIssue(
                number=int(i["number"]),
                title=str(i["title"]),
                body=str(i.get("body") or ""),
                url=str(i["url"]),
                author=str((i.get("author") or {}).get("login") or ""),
                labels=tuple(lbl["name"] for lbl in (i.get("labels") or [])),
            )
            for i in items
        ]

    def get_issue(self, repo: str, issue_number: int) -> GitHubIssue:
        out = self._run(
            [
                "issue",
                "view",
                str(issue_number),
                "--repo",
                repo,
                "--json",
                "number,title,body,url,author,labels,comments",
            ],
            retry=True,
        )
        i = json.loads(out)
        return GitHubIssue(
            number=int(i["number"]),
            title=str(i["title"]),
            body=str(i.get("body") or ""),
            url=str(i["url"]),
            author=str((i.get("author") or {}).get("login") or ""),
            labels=tuple(lbl["name"] for lbl in (i.get("labels") or [])),
            comments=tuple(i.get("comments") or []),
        )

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

    def update_issue_labels(
        self,
        repo: str,
        issue_number: int,
        *,
        add: list[str] | None = None,
        remove: list[str] | None = None,
    ) -> None:
        args = ["issue", "edit", str(issue_number), "--repo", repo]
        for lbl in add or []:
            args.extend(["--add-label", lbl])
        for lbl in remove or []:
            args.extend(["--remove-label", lbl])
        if len(args) > 5:
            self._run(args, retry=True)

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
                "number,title,body,url,headRefName,baseRefName,isDraft,state",
            ],
            retry=True,
        )
        p = json.loads(out)
        return GitHubPR(
            number=int(p["number"]),
            title=str(p["title"]),
            body=str(p.get("body") or ""),
            url=str(p["url"]),
            head_ref=str(p["headRefName"]),
            base_ref=str(p["baseRefName"]),
            is_draft=bool(p["isDraft"]),
            state=str(p["state"]),
        )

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
                "number,title,body,url,headRefName,baseRefName,isDraft,state",
                "--limit",
                "1",
            ],
            retry=True,
        )
        items = json.loads(out or "[]")
        if not items:
            return None
        p = items[0]
        return GitHubPR(
            number=int(p["number"]),
            title=str(p["title"]),
            body=str(p.get("body") or ""),
            url=str(p["url"]),
            head_ref=str(p["headRefName"]),
            base_ref=str(p["baseRefName"]),
            is_draft=bool(p["isDraft"]),
            state=str(p["state"]),
        )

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
                "number,title,body,url,headRefName,baseRefName,isDraft,state",
                "--limit",
                "30",
            ],
            retry=True,
        )
        items = json.loads(out or "[]")
        return [
            GitHubPR(
                number=int(p["number"]),
                title=str(p["title"]),
                body=str(p.get("body") or ""),
                url=str(p["url"]),
                head_ref=str(p["headRefName"]),
                base_ref=str(p["baseRefName"]),
                is_draft=bool(p["isDraft"]),
                state=str(p["state"]),
            )
            for p in items
        ]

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
