"""Configuration loading and validation for agy-issue-runner."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_SKILLS_DIR = Path.home() / ".agents" / "skills"
DEFAULT_DATA_DIR = Path.home() / ".agy-runner"
DEFAULT_CONFIG_PATH = DEFAULT_DATA_DIR / "config.json"

VALID_EFFORTS: frozenset[str] = frozenset(
    {"none", "low", "medium", "high", "xhigh", "max"}
)
VALID_MODES: frozenset[str] = frozenset({"auto", "accept-edits", "plan"})
PHASE_NAMES: tuple[str, ...] = (
    "spec",
    "tickets",
    "implement",
    "review",
    "fix",
    "chat",
    "audit",
    "boost",
    "learn",
)

DEFAULT_BROWSER_CHECKS: tuple[str, ...] = ("console", "network", "layout")


@dataclass(frozen=True)
class BrowserVerifyConfig:
    """Optional Chrome DevTools / `/browser` verification settings for web repos."""

    enabled: bool = False
    url: str | None = None
    dev_command: str | None = None
    checks: tuple[str, ...] = DEFAULT_BROWSER_CHECKS


@dataclass(frozen=True)
class PhaseConfig:
    """Optional per-phase overrides for `agy -p` model, effort, and mode."""

    model: str | None = None
    effort: str | None = None
    mode: str | None = None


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
    require_plan_approval: bool = False
    plan_review_label: str = "ai-plan-review"
    plan_approved_label: str = "ai-plan-approved"
    audit_stack: bool = False
    boost_label: str = "ai-boost"
    browser_verify: BrowserVerifyConfig = field(default_factory=BrowserVerifyConfig)


@dataclass(frozen=True)
class AgyConfig:
    """Settings passed to the unmodified `agy -p` binary."""

    binary: str = "agy"
    model: str | None = None  # None = use your default Antigravity model
    effort: str | None = "high"  # none|low|medium|high|xhigh|max
    mode: str = "auto"  # accept-edits | auto | plan
    sandbox: bool = True
    dangerously_skip_permissions: bool = False
    use_server: bool = False
    print_timeout: str = "25m"
    skills_dir: Path = DEFAULT_SKILLS_DIR
    phases: dict[str, PhaseConfig] = field(default_factory=dict)

    def for_phase(self, phase: str | None) -> PhaseConfig:
        """Return effective `(model, effort, mode)` for `phase`, falling back to defaults."""
        override = self.phases.get(phase) if phase else None
        return PhaseConfig(
            model=override.model if (override and override.model is not None) else self.model,
            effort=override.effort if (override and override.effort is not None) else self.effort,
            mode=override.mode if (override and override.mode is not None) else self.mode,
        )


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
    boost_rounds: int = 2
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
        bv_raw = item.get("browser_verify") or {}
        if not isinstance(bv_raw, dict):
            raise ValueError(f"`browser_verify` for '{repo_slug}' must be a JSON object.")
        raw_checks = bv_raw.get("checks")
        if raw_checks is None:
            bv_checks = DEFAULT_BROWSER_CHECKS
        elif isinstance(raw_checks, list):
            bv_checks = tuple(
                str(c).strip() for c in raw_checks if str(c).strip()
            ) or DEFAULT_BROWSER_CHECKS
        else:
            raise ValueError(
                f"`browser_verify.checks` for '{repo_slug}' must be a list of strings."
            )
        bv_url = bv_raw.get("url")
        bv_dev_cmd = bv_raw.get("dev_command")
        browser_verify = BrowserVerifyConfig(
            enabled=bool(bv_raw.get("enabled", False)),
            url=str(bv_url).strip() if bv_url is not None and str(bv_url).strip() else None,
            dev_command=(
                str(bv_dev_cmd).strip()
                if bv_dev_cmd is not None and str(bv_dev_cmd).strip()
                else None
            ),
            checks=bv_checks,
        )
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
                require_plan_approval=bool(item.get("require_plan_approval", False)),
                plan_review_label=str(item.get("plan_review_label", "ai-plan-review")),
                plan_approved_label=str(item.get("plan_approved_label", "ai-plan-approved")),
                audit_stack=bool(item.get("audit_stack", False)),
                boost_label=str(item.get("boost_label", "ai-boost")),
                browser_verify=browser_verify,
            )
        )

    agy_raw = raw.get("agy") or {}
    top_effort = agy_raw.get("effort", "high")
    if top_effort is not None:
        top_effort = str(top_effort).strip() or None
        if top_effort is not None and top_effort not in VALID_EFFORTS:
            raise ValueError(
                f"Invalid agy.effort '{top_effort}'; expected one of: {', '.join(sorted(VALID_EFFORTS))}."
            )
    top_mode = str(agy_raw.get("mode", "auto")).strip()
    if top_mode not in VALID_MODES:
        raise ValueError(
            f"Invalid agy.mode '{top_mode}'; expected one of: {', '.join(sorted(VALID_MODES))}."
        )

    phases_raw = agy_raw.get("phases") or {}
    if not isinstance(phases_raw, dict):
        raise ValueError("`agy.phases` must be a JSON object keyed by phase name.")
    phases: dict[str, PhaseConfig] = {}
    for phase_name, phase_val in phases_raw.items():
        if phase_name not in PHASE_NAMES:
            raise ValueError(
                f"Unknown phase '{phase_name}' in `agy.phases`; expected one of: {', '.join(PHASE_NAMES)}."
            )
        if not isinstance(phase_val, dict):
            raise ValueError(f"`agy.phases.{phase_name}` must be a JSON object.")
        p_model = phase_val.get("model")
        if p_model is not None:
            p_model = str(p_model).strip() or None
        p_effort = phase_val.get("effort")
        if p_effort is not None:
            p_effort = str(p_effort).strip() or None
            if p_effort is not None and p_effort not in VALID_EFFORTS:
                raise ValueError(
                    f"Invalid agy.phases.{phase_name}.effort '{p_effort}'; "
                    f"expected one of: {', '.join(sorted(VALID_EFFORTS))}."
                )
        p_mode = phase_val.get("mode")
        if p_mode is not None:
            p_mode = str(p_mode).strip() or None
            if p_mode is not None and p_mode not in VALID_MODES:
                raise ValueError(
                    f"Invalid agy.phases.{phase_name}.mode '{p_mode}'; "
                    f"expected one of: {', '.join(sorted(VALID_MODES))}."
                )
        phases[phase_name] = PhaseConfig(model=p_model, effort=p_effort, mode=p_mode)

    agy_cfg = AgyConfig(
        binary=str(agy_raw.get("binary", "agy")),
        model=agy_raw.get("model"),
        effort=top_effort,
        mode=top_mode,
        sandbox=bool(agy_raw.get("sandbox", True)),
        dangerously_skip_permissions=bool(
            agy_raw.get("dangerously_skip_permissions", False)
        ),
        use_server=bool(agy_raw.get("use_server", False)),
        print_timeout=str(agy_raw.get("print_timeout", "25m")),
        skills_dir=_expand_path(agy_raw["skills_dir"])
        if "skills_dir" in agy_raw
        else DEFAULT_SKILLS_DIR,
        phases=phases,
    )

    max_rounds = int(raw.get("max_review_rounds", 3))
    if not 1 <= max_rounds <= 5:
        raise ValueError("`max_review_rounds` must be between 1 and 5.")

    boost_rounds = int(raw.get("boost_rounds", 2))
    if not 1 <= boost_rounds <= 5:
        raise ValueError("`boost_rounds` must be between 1 and 5.")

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
        boost_rounds=boost_rounds,
        min_passing_severity_score=min_score,
        notify_macos=bool(raw.get("notify_macos", True)),
        cleanup_worktrees=bool(raw.get("cleanup_worktrees", False)),
    )
