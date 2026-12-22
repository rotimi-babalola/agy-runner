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
READONLY_PHASES: frozenset[str] = frozenset(
    {"spec", "tickets", "review", "audit", "boost", "learn"}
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
            model=(
                override.model
                if (override and override.model is not None)
                else self.model
            ),
            effort=(
                override.effort
                if (override and override.effort is not None)
                else self.effort
            ),
            mode=(
                override.mode
                if (override and override.mode is not None)
                else self.mode
            ),
        )

    def resume_command(self, conversation_id: str | None) -> str | None:
        """Return a CLI resume command bound to this config's binary and `--server` flag."""
        cleaned = _clean_optional_str(conversation_id)
        if not cleaned or cleaned.lower() == "unknown":
            return None
        server_flag = " --server" if self.use_server else ""
        return f"{self.binary}{server_flag} --conversation {cleaned}"

    def format_footer(self, conversation_id: str | None) -> str:
        """Render a PR/issue comment footer with conversation ID and resume command."""
        cleaned = _clean_optional_str(conversation_id)
        if not cleaned or cleaned.lower() == "unknown":
            return "<sub>Antigravity conversation: `n/a`</sub>"
        resume_cmd = self.resume_command(cleaned)
        return (
            f"<sub>Antigravity conversation: `{cleaned}` "
            f"— resume with `{resume_cmd}`</sub>"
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


def _clean_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    cleaned = str(value).strip()
    return cleaned or None


def _parse_choice(
    value: Any,
    *,
    field_name: str,
    valid: frozenset[str],
    allow_none: bool,
) -> str | None:
    cleaned = _clean_optional_str(value)
    if cleaned is None:
        if allow_none:
            return None
        raise ValueError(
            f"Invalid {field_name} '{value}'; expected one of: {', '.join(sorted(valid))}."
        )
    if cleaned not in valid:
        raise ValueError(
            f"Invalid {field_name} '{cleaned}'; expected one of: {', '.join(sorted(valid))}."
        )
    return cleaned


def _parse_int_range(
    raw: dict[str, Any],
    key: str,
    *,
    default: int,
    min_val: int,
    max_val: int | None = None,
    unit: str = "",
) -> int:
    value = raw.get(key, default)
    if isinstance(value, bool) or value is None:
        raise ValueError(f"`{key}` must be an integer.")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"`{key}` must be an integer.") from exc

    if max_val is not None:
        if not min_val <= parsed <= max_val:
            raise ValueError(f"`{key}` must be between {min_val} and {max_val}.")
    elif parsed < min_val:
        suffix = f" {unit}" if unit else ""
        raise ValueError(f"`{key}` must be at least {min_val}{suffix}.")
    return parsed


def _parse_browser_verify(raw_item: dict[str, Any], repo_slug: str) -> BrowserVerifyConfig:
    bv_raw = raw_item.get("browser_verify")
    if bv_raw is None:
        return BrowserVerifyConfig()
    if not isinstance(bv_raw, dict):
        raise ValueError(f"`browser_verify` for '{repo_slug}' must be a JSON object.")

    raw_checks = bv_raw.get("checks")
    if raw_checks is None:
        checks = DEFAULT_BROWSER_CHECKS
    elif isinstance(raw_checks, list):
        checks = (
            tuple(str(c).strip() for c in raw_checks if str(c).strip())
            or DEFAULT_BROWSER_CHECKS
        )
    else:
        raise ValueError(
            f"`browser_verify.checks` for '{repo_slug}' must be a list of strings."
        )

    return BrowserVerifyConfig(
        enabled=bool(bv_raw.get("enabled", False)),
        url=_clean_optional_str(bv_raw.get("url")),
        dev_command=_clean_optional_str(bv_raw.get("dev_command")),
        checks=checks,
    )


def _parse_repo_config(item: dict[str, Any]) -> RepoConfig:
    repo_slug = str(item["repo"]).strip()
    if "/" not in repo_slug:
        raise ValueError(f"Invalid repo slug '{repo_slug}'; expected 'owner/name'.")
    return RepoConfig(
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
        browser_verify=_parse_browser_verify(item, repo_slug),
    )


def _parse_agy_config(raw: dict[str, Any]) -> AgyConfig:
    agy_raw = raw.get("agy")
    if agy_raw is None:
        agy_raw = {}
    elif not isinstance(agy_raw, dict):
        raise ValueError("`agy` must be a JSON object.")

    top_effort = _parse_choice(
        agy_raw.get("effort", "high"),
        field_name="agy.effort",
        valid=VALID_EFFORTS,
        allow_none=True,
    )
    top_mode = _parse_choice(
        agy_raw.get("mode", "auto"),
        field_name="agy.mode",
        valid=VALID_MODES,
        allow_none=False,
    )
    assert top_mode is not None

    phases_raw = agy_raw.get("phases")
    if phases_raw is None:
        phases_raw = {}
    elif not isinstance(phases_raw, dict):
        raise ValueError("`agy.phases` must be a JSON object keyed by phase name.")

    phases: dict[str, PhaseConfig] = {}
    for phase_name, phase_val in phases_raw.items():
        if phase_name not in PHASE_NAMES:
            raise ValueError(
                f"Unknown phase '{phase_name}' in `agy.phases`; expected one of: {', '.join(PHASE_NAMES)}."
            )
        if not isinstance(phase_val, dict):
            raise ValueError(f"`agy.phases.{phase_name}` must be a JSON object.")
        phases[phase_name] = PhaseConfig(
            model=_clean_optional_str(phase_val.get("model")),
            effort=_parse_choice(
                phase_val.get("effort"),
                field_name=f"agy.phases.{phase_name}.effort",
                valid=VALID_EFFORTS,
                allow_none=True,
            ),
            mode=_parse_choice(
                phase_val.get("mode"),
                field_name=f"agy.phases.{phase_name}.mode",
                valid=VALID_MODES,
                allow_none=True,
            ),
        )

    return AgyConfig(
        binary=_clean_optional_str(agy_raw.get("binary")) or "agy",
        model=_clean_optional_str(agy_raw.get("model")),
        effort=top_effort,
        mode=top_mode,
        sandbox=bool(agy_raw.get("sandbox", True)),
        dangerously_skip_permissions=bool(
            agy_raw.get("dangerously_skip_permissions", False)
        ),
        use_server=bool(agy_raw.get("use_server", False)),
        print_timeout=str(agy_raw.get("print_timeout", "25m")),
        skills_dir=(
            _expand_path(agy_raw["skills_dir"])
            if "skills_dir" in agy_raw
            else DEFAULT_SKILLS_DIR
        ),
        phases=phases,
    )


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

    return RunnerConfig(
        allowed_authors=allowed_authors,
        repos=tuple(_parse_repo_config(item) for item in repos_raw),
        agy=_parse_agy_config(raw),
        data_dir=(
            _expand_path(raw["data_dir"]) if "data_dir" in raw else DEFAULT_DATA_DIR
        ),
        poll_interval_seconds=_parse_int_range(
            raw, "poll_interval_seconds", default=60, min_val=15, unit="seconds"
        ),
        max_concurrent_issues=_parse_int_range(
            raw, "max_concurrent_issues", default=1, min_val=1, max_val=3
        ),
        max_review_rounds=_parse_int_range(
            raw, "max_review_rounds", default=3, min_val=1, max_val=5
        ),
        boost_rounds=_parse_int_range(
            raw, "boost_rounds", default=2, min_val=1, max_val=5
        ),
        min_passing_severity_score=_parse_int_range(
            raw, "min_passing_severity_score", default=4, min_val=1, max_val=5
        ),
        notify_macos=bool(raw.get("notify_macos", True)),
        cleanup_worktrees=bool(raw.get("cleanup_worktrees", False)),
    )
