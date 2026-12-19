"""Configuration loading and validation for agy-issue-runner."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_SKILLS_DIR = Path.home() / ".agents" / "skills"
DEFAULT_DATA_DIR = Path.home() / ".agy-runner"
DEFAULT_CONFIG_PATH = DEFAULT_DATA_DIR / "config.json"


@dataclass(frozen=True)
class RepoConfig:
    """Configuration for a single watched GitHub repository."""

    repo: str  # "owner/name"
    local_path: Path  # path to existing local clone
    default_branch: str = "main"
    trigger_label: str = "ai-build"
    in_progress_label: str = "ai-in-progress"
    done_label: str = "ai-ready-for-review"
    needs_human_label: str = "ai-needs-human"
    pr_label: str = "ai-pr"
    pr_chat_trigger: str = "/agy"


@dataclass(frozen=True)
class AgyConfig:
    """Settings passed to the unmodified `agy -p` binary."""

    binary: str = "agy"
    model: str | None = None  # None = use your default Antigravity model
    effort: str | None = "high"  # none|low|medium|high|xhigh|max
    mode: str = "auto"  # accept-edits | auto | plan
    sandbox: bool = True
    dangerously_skip_permissions: bool = False
    print_timeout: str = "25m"
    skills_dir: Path = DEFAULT_SKILLS_DIR


@dataclass(frozen=True)
class RunnerConfig:
    """Top-level configuration for the local watcher and pipeline."""

    allowed_authors: tuple[str, ...]
    repos: tuple[RepoConfig, ...]
    agy: AgyConfig = field(default_factory=AgyConfig)
    data_dir: Path = DEFAULT_DATA_DIR
    poll_interval_seconds: int = 60
    max_concurrent_issues: int = 1  # capped at 3; at most 1 active issue per repo
    max_review_rounds: int = 3
    min_passing_severity_score: int = 4  # 1=Critical .. 5=Minimal; >=4 passes
    notify_macos: bool = True
    cleanup_worktrees: bool = False  # keep worktrees for fast PR Q&A follow-ups

    def get_repo(self, repo_slug: str) -> RepoConfig:
        for entry in self.repos:
            if entry.repo.lower() == repo_slug.lower():
                return entry
        raise KeyError(f"Repository '{repo_slug}' not found in config.")

    def is_author_allowed(self, login: str | None) -> bool:
        if not login:
            return False
        normalized = login.strip().lower()
        return any(a.strip().lower() == normalized for a in self.allowed_authors)


def _expand_path(raw: str) -> Path:
    return Path(raw).expanduser().resolve()


def load_config(path: Path | None = None) -> RunnerConfig:
    """Load and validate JSON configuration."""
    config_path = path or DEFAULT_CONFIG_PATH
    if not config_path.exists():
        raise FileNotFoundError(
            f"Config file not found at {config_path}. "
            "Run `./agy-runner init` or copy `config.example.json`."
        )

    raw: dict[str, Any] = json.loads(config_path.read_text(encoding="utf-8"))

    allowed_authors = tuple(raw.get("allowed_authors") or [])
    if not allowed_authors:
        raise ValueError(
            "`allowed_authors` must contain at least your GitHub username so no one "
            "else can trigger your Ultra subscription."
        )

    repos_raw = raw.get("repos") or []
    if not repos_raw:
        raise ValueError("`repos` must contain at least one repository entry.")

    repos: list[RepoConfig] = []
    for item in repos_raw:
        repo_slug = str(item["repo"]).strip()
        if "/" not in repo_slug:
            raise ValueError(f"Invalid repo slug '{repo_slug}'; expected 'owner/name'.")
        repos.append(
            RepoConfig(
                repo=repo_slug,
                local_path=_expand_path(item["local_path"]),
                default_branch=str(item.get("default_branch", "main")),
                trigger_label=str(item.get("trigger_label", "ai-build")),
                in_progress_label=str(item.get("in_progress_label", "ai-in-progress")),
                done_label=str(item.get("done_label", "ai-ready-for-review")),
                needs_human_label=str(item.get("needs_human_label", "ai-needs-human")),
                pr_label=str(item.get("pr_label", "ai-pr")),
                pr_chat_trigger=str(item.get("pr_chat_trigger", "/agy")),
            )
        )

    agy_raw = raw.get("agy") or {}
    agy_cfg = AgyConfig(
        binary=str(agy_raw.get("binary", "agy")),
        model=agy_raw.get("model"),
        effort=agy_raw.get("effort", "high"),
        mode=str(agy_raw.get("mode", "auto")),
        sandbox=bool(agy_raw.get("sandbox", True)),
        dangerously_skip_permissions=bool(
            agy_raw.get("dangerously_skip_permissions", False)
        ),
        print_timeout=str(agy_raw.get("print_timeout", "25m")),
        skills_dir=_expand_path(agy_raw["skills_dir"])
        if "skills_dir" in agy_raw
        else DEFAULT_SKILLS_DIR,
    )

    max_rounds = int(raw.get("max_review_rounds", 3))
    if not 1 <= max_rounds <= 5:
        raise ValueError("`max_review_rounds` must be between 1 and 5.")

    min_score = int(raw.get("min_passing_severity_score", 4))
    if not 1 <= min_score <= 5:
        raise ValueError("`min_passing_severity_score` must be between 1 and 5.")

    poll_interval = int(raw.get("poll_interval_seconds", 60))
    if poll_interval < 15:
        raise ValueError("`poll_interval_seconds` must be at least 15 seconds.")

    max_concurrent = int(raw.get("max_concurrent_issues", 1))
    if not 1 <= max_concurrent <= 3:
        raise ValueError("`max_concurrent_issues` must be between 1 and 3.")

    return RunnerConfig(
        allowed_authors=allowed_authors,
        repos=tuple(repos),
        agy=agy_cfg,
        data_dir=_expand_path(raw["data_dir"])
        if "data_dir" in raw
        else DEFAULT_DATA_DIR,
        poll_interval_seconds=poll_interval,
        max_concurrent_issues=max_concurrent,
        max_review_rounds=max_rounds,
        min_passing_severity_score=min_score,
        notify_macos=bool(raw.get("notify_macos", True)),
        cleanup_worktrees=bool(raw.get("cleanup_worktrees", False)),
    )
