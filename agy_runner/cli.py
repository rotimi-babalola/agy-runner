"""CLI entrypoints for agy-issue-runner."""

from __future__ import annotations

import argparse
import json
import os
import plistlib
import shutil
import subprocess
import sys
from pathlib import Path

from .agy import AgyClient
from .config import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_DATA_DIR,
    RepoConfig,
    RunnerConfig,
    load_config,
)
from .github import GitHubClient
from .logging_utils import setup_logging
from .pipeline import run_issue_pipeline
from .pr_chat import (
    handle_pr_comment,
    matches_chat_trigger,
    run_pr_boost_only,
    run_pr_learn,
    run_pr_review_only,
)
from .stack import BOT_MARKER
from .state import StateStore
from .watcher import poll_once, watch_forever

LAUNCHD_LABEL = "com.local.agy-issue-runner"
LAUNCHD_PLIST = Path.home() / "Library" / "LaunchAgents" / f"{LAUNCHD_LABEL}.plist"

REQUIRED_SKILLS = (
    "to-spec",
    "to-tickets",
    "implement",
    "full-code-review",
    "code-review-and-quality",
    "thermo-nuclear-code-quality-review",
)

LABEL_SPECS = (
    ("trigger_label", "1D76DB", "Trigger local agy-runner (spec -> tickets -> stacked PRs)"),
    ("in_progress_label", "FBCA04", "agy-runner is currently working on this issue"),
    ("done_label", "0E8A16", "agy-runner stacked PRs passed review and are ready to test"),
    ("needs_human_label", "D93F0B", "agy-runner paused and needs your input"),
    ("plan_review_label", "C5DEF5", "agy-runner paused after spec/tickets awaiting human plan review"),
    ("plan_approved_label", "006B75", "Approve spec/tickets so agy-runner resumes building stacked PRs"),
    ("boost_label", "B60205", "Run multi-round adversarial boost bug hunting on every PR in this issue"),
    ("pr_label", "5319E7", "PR created by agy-runner (watched for /agy comments)"),
)


def _default_repo_entry(
    *,
    repo: str,
    local_path: str,
    default_branch: str = "main",
    trigger_label: str = "ai-build",
    pr_chat_trigger: str = "/agy",
) -> dict[str, object]:
    """Build a starter repository config entry shared by `init` and `add-repo`."""
    return {
        "repo": repo,
        "local_path": local_path,
        "default_branch": default_branch,
        "trigger_label": trigger_label,
        "in_progress_label": "ai-in-progress",
        "done_label": "ai-ready-for-review",
        "needs_human_label": "ai-needs-human",
        "pr_label": "ai-pr",
        "pr_chat_trigger": pr_chat_trigger,
        "require_plan_approval": False,
        "plan_review_label": "ai-plan-review",
        "plan_approved_label": "ai-plan-approved",
        "audit_stack": False,
        "boost_label": "ai-boost",
        "browser_verify": {
            "enabled": False,
            "url": None,
            "dev_command": None,
            "checks": ["console", "network", "layout"],
        },
    }


def _load_repo_runtime(
    args: argparse.Namespace,
) -> tuple[RunnerConfig, RepoConfig, GitHubClient, AgyClient, StateStore]:
    """Load config, resolve `--repo`, and initialize runner clients/state store."""
    cfg = load_config(Path(args.config).expanduser())
    repo_cfg = cfg.get_repo(args.repo)
    return (
        cfg,
        repo_cfg,
        GitHubClient(),
        AgyClient(cfg.agy),
        StateStore(cfg.data_dir / "state.json"),
    )


def _cmd_init(args: argparse.Namespace) -> int:
    config_path = Path(args.config).expanduser()
    if config_path.exists() and not args.force:
        print(f"Config already exists at {config_path}. Pass --force to overwrite.")
        return 1

    config_path.parent.mkdir(parents=True, exist_ok=True)
    template = {
        "allowed_authors": [args.github_user or "YOUR_GITHUB_USERNAME"],
        "repos": [
            _default_repo_entry(
                repo=args.repo or "owner/repo-name",
                local_path=args.local_path or "~/code/repo-name",
            )
        ],
        "agy": {
            "binary": shutil.which("agy") or "agy",
            "model": None,
            "effort": "high",
            "mode": "auto",
            "sandbox": True,
            "dangerously_skip_permissions": False,
            "use_server": False,
            "print_timeout": "25m",
            "skills_dir": "~/.agents/skills",
        },
        "poll_interval_seconds": 60,
        "max_concurrent_issues": 1,
        "max_review_rounds": 3,
        "boost_rounds": 2,
        "min_passing_severity_score": 4,
        "notify_macos": True,
        "cleanup_worktrees": False,
    }
    config_path.write_text(json.dumps(template, indent=2) + "\n", encoding="utf-8")
    print(f"Created config template at: {config_path}")
    print("Next steps:")
    print(f"  1. Edit {config_path} with your GitHub username and repo path(s).")
    print("  2. Add more repos anytime with `./agy-runner add-repo --repo owner/other --local-path ~/path`.")
    print("  3. Run `./agy-runner doctor` to verify tools, auth, and skills.")
    print("  4. Run `./agy-runner setup-labels` to create the GitHub labels.")
    return 0


def _cmd_add_repo(args: argparse.Namespace) -> int:
    config_path = Path(args.config).expanduser()
    if not config_path.exists():
        print(f"Config not found at {config_path}. Run `./agy-runner init` first.")
        return 1

    raw = json.loads(config_path.read_text(encoding="utf-8"))
    repos = raw.setdefault("repos", [])
    repo_slug = args.repo.strip()
    if "/" not in repo_slug:
        print(f"Invalid repo '{repo_slug}'. Expected format: owner/name")
        return 1

    if any(str(r.get("repo", "")).lower() == repo_slug.lower() for r in repos):
        print(f"Repository '{repo_slug}' is already in {config_path}.")
        return 1

    repos.append(
        _default_repo_entry(
            repo=repo_slug,
            local_path=args.local_path,
            default_branch=args.default_branch,
            trigger_label=args.trigger_label,
            pr_chat_trigger=args.pr_chat_trigger,
        )
    )
    config_path.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")
    print(f"Added '{repo_slug}' ({args.local_path}) to {config_path}.")
    print("Run `./agy-runner doctor && ./agy-runner setup-labels` to verify and create its labels.")
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    ok = True
    config_path = Path(args.config).expanduser()
    print("Checking environment...\n")

    for tool in ("agy", "gh", "git"):
        path = shutil.which(tool)
        if path:
            print(f"  [OK] {tool}: {path}")
        else:
            print(f"  [MISSING] {tool} not found on PATH")
            ok = False

    # Check gh auth
    gh_auth = subprocess.run(
        ["gh", "auth", "status"], capture_output=True, text=True, check=False
    )
    if gh_auth.returncode == 0:
        print("  [OK] gh CLI is authenticated")
    else:
        print("  [WARN] gh CLI not authenticated — run `gh auth login`")
        ok = False

    # Check config & skills
    cfg: RunnerConfig | None = None
    if config_path.exists():
        try:
            cfg = load_config(config_path)
            print(f"  [OK] Config loaded: {config_path} ({len(cfg.repos)} repo(s))")
            for repo_cfg in cfg.repos:
                if (repo_cfg.local_path / ".git").exists():
                    print(f"  [OK] Local repo exists: {repo_cfg.repo} -> {repo_cfg.local_path}")
                else:
                    print(f"  [MISSING] Not a git repo: {repo_cfg.local_path}")
                    ok = False
        except Exception as exc:
            print(f"  [ERROR] Config invalid: {exc}")
            ok = False
    else:
        print(f"  [WARN] No config at {config_path} — run `./agy-runner init`")
        ok = False

    if cfg and cfg.agy.use_server:
        try:
            srv = subprocess.run(
                [cfg.agy.binary, "server", "status"],
                capture_output=True,
                text=True,
                check=False,
                timeout=10,
            )
            if srv.returncode == 0:
                print("  [OK] agy shared server is running (--server enabled)")
            else:
                print(
                    "  [WARN] agy.use_server is true, but no shared server is running "
                    "— start with `agy server start` (or `agy remote-control start`)"
                )
                ok = False
        except FileNotFoundError:
            print(f"  [MISSING] agy binary '{cfg.agy.binary}' not found for server status check")
            ok = False
        except subprocess.TimeoutExpired:
            print("  [WARN] `agy server status` timed out after 10s")
            ok = False

    skills_dir = cfg.agy.skills_dir if cfg else (Path.home() / ".agents" / "skills")
    print(f"\nChecking skills in {skills_dir}:")
    for skill in REQUIRED_SKILLS:
        skill_md = skills_dir / skill / "SKILL.md"
        if skill_md.exists():
            print(f"  [OK] {skill}")
        else:
            print(f"  [MISSING] {skill} ({skill_md})")
            ok = False

    if cfg and any(r.browser_verify.enabled for r in cfg.repos):
        bv_skill = skills_dir / "browser-testing-with-devtools" / "SKILL.md"
        if bv_skill.exists():
            print("  [OK] browser-testing-with-devtools (browser_verify enabled)")
        else:
            print(
                f"  [WARN] browser_verify is enabled, but optional skill "
                f"`browser-testing-with-devtools` was not found at {bv_skill}"
            )
        if cfg.agy.sandbox:
            print(
                "  [WARN] browser_verify is enabled while `agy.sandbox` is true "
                "(sandboxed turns cannot reach localhost dev servers unless allowed)"
            )

    print("\nDoctor result:", "ALL CHECKS PASSED" if ok else "ACTION NEEDED")
    return 0 if ok else 1


def _cmd_setup_labels(args: argparse.Namespace) -> int:
    cfg = load_config(Path(args.config).expanduser())
    gh = GitHubClient()
    for repo_cfg in cfg.repos:
        print(f"Ensuring labels on {repo_cfg.repo}...")
        for attr, color, desc in LABEL_SPECS:
            name = getattr(repo_cfg, attr)
            gh.ensure_label(repo_cfg.repo, name, color, desc)
            print(f"  [OK] {name}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    cfg, repo_cfg, gh, agy, store = _load_repo_runtime(args)

    state = run_issue_pipeline(
        config=cfg,
        repo_cfg=repo_cfg,
        issue_number=args.issue,
        gh=gh,
        agy=agy,
        state_store=store,
        dry_run=args.dry_run,
        resume=args.resume,
    )
    print(f"Finished {repo_cfg.repo}#{args.issue} with status: {state.status}")
    return (
        0
        if state.status in {"ready", "running", "completed", "awaiting_plan_approval"}
        else 2
    )


def _cmd_review(args: argparse.Namespace) -> int:
    cfg, repo_cfg, gh, agy, store = _load_repo_runtime(args)

    passed, score = run_pr_review_only(
        config=cfg,
        repo_cfg=repo_cfg,
        pr_number=args.pr,
        gh=gh,
        agy=agy,
        state_store=store,
    )
    print(f"PR #{args.pr} review finished: score={score}/5, passed={passed}")
    return 0 if passed else 2


def _cmd_boost(args: argparse.Namespace) -> int:
    cfg, repo_cfg, gh, agy, store = _load_repo_runtime(args)

    passed, pushed_fixes, rounds_run = run_pr_boost_only(
        config=cfg,
        repo_cfg=repo_cfg,
        pr_number=args.pr,
        gh=gh,
        agy=agy,
        state_store=store,
    )
    print(
        f"PR #{args.pr} boost finished in {rounds_run} round(s): "
        f"passed={passed}, pushed_fixes={pushed_fixes}"
    )
    return 0 if passed else 2


def _cmd_learn(args: argparse.Namespace) -> int:
    cfg, repo_cfg, gh, agy, store = _load_repo_runtime(args)

    write_path = Path(args.write) if args.write else None
    result = run_pr_learn(
        config=cfg,
        repo_cfg=repo_cfg,
        pr_number=args.pr,
        gh=gh,
        agy=agy,
        state_store=store,
        write_path=write_path,
    )
    print(f"Summary: {result.summary}")
    if result.has_learnings and result.rules_markdown:
        print("\nDistilled rules:\n")
        print(result.rules_markdown)
        if result.suggested_targets:
            print("\nSuggested targets:", ", ".join(result.suggested_targets))
        if result.written_to is not None:
            print(f"\nAppended learnings to: {result.written_to}")
    else:
        print("No reusable learnings extracted from this PR.")
    return 0


def _cmd_chat(args: argparse.Namespace) -> int:
    cfg, repo_cfg, gh, agy, store = _load_repo_runtime(args)

    pr = gh.get_pr(repo_cfg.repo, args.pr)
    comments = gh.list_pr_comments(repo_cfg.repo, pr.number)
    handled_any = False
    for comment in comments:
        if BOT_MARKER in comment.body:
            continue
        if not cfg.is_author_allowed(comment.author):
            continue
        if not matches_chat_trigger(comment.body, repo_cfg.pr_chat_trigger):
            continue
        if store.is_comment_handled(repo_cfg.repo, comment.id):
            continue
        handle_pr_comment(
            config=cfg,
            repo_cfg=repo_cfg,
            pr=pr,
            comment=comment,
            gh=gh,
            agy=agy,
            state_store=store,
            dry_run=args.dry_run,
        )
        handled_any = True

    if not handled_any:
        print(f"No unhandled {repo_cfg.pr_chat_trigger} comments on {repo_cfg.repo} PR #{pr.number}.")
    return 0


def _cmd_watch(args: argparse.Namespace) -> int:
    cfg = load_config(Path(args.config).expanduser())
    gh = GitHubClient()
    agy = AgyClient(cfg.agy)
    store = StateStore(cfg.data_dir / "state.json")

    if args.once:
        poll_once(
            config=cfg, gh=gh, agy=agy, state_store=store, dry_run=args.dry_run
        )
        return 0

    watch_forever(
        config=cfg, gh=gh, agy=agy, state_store=store, dry_run=args.dry_run
    )
    return 0


def _cmd_install_launchd(args: argparse.Namespace) -> int:
    cfg = load_config(Path(args.config).expanduser())
    runner_bin = Path(__file__).resolve().parent.parent / "agy-runner"
    log_dir = cfg.data_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    # Preserve the user's current PATH so launchd can find `agy`, `gh`, `node`, etc.
    current_path = os.environ.get(
        "PATH", "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"
    )
    local_bin = str(Path.home() / ".local" / "bin")
    if local_bin not in current_path.split(":"):
        current_path = f"{local_bin}:{current_path}"

    plist_data = {
        "Label": LAUNCHD_LABEL,
        "ProgramArguments": [
            sys.executable,
            str(runner_bin),
            "--config",
            str(Path(args.config).expanduser().resolve()),
            "watch",
        ],
        "EnvironmentVariables": {
            "PATH": current_path,
            "HOME": str(Path.home()),
        },
        "RunAtLoad": True,
        "KeepAlive": True,
        "StandardOutPath": str(log_dir / "stdout.log"),
        "StandardErrorPath": str(log_dir / "stderr.log"),
    }

    LAUNCHD_PLIST.parent.mkdir(parents=True, exist_ok=True)
    with LAUNCHD_PLIST.open("wb") as handle:
        plistlib.dump(plist_data, handle)

    print(f"Wrote LaunchAgent plist: {LAUNCHD_PLIST}")
    print("To start it in the background on macOS, run:")
    print(f"  launchctl bootstrap gui/$(id -u) {LAUNCHD_PLIST}")
    print("To view logs:")
    print(f"  tail -f {log_dir / 'stderr.log'}")
    return 0


def _cmd_uninstall_launchd(_args: argparse.Namespace) -> int:
    if LAUNCHD_PLIST.exists():
        print("Stop it first (if running):")
        print(f"  launchctl bootout gui/$(id -u) {LAUNCHD_PLIST}")
        LAUNCHD_PLIST.unlink()
        print(f"Removed {LAUNCHD_PLIST}")
    else:
        print(f"No LaunchAgent plist found at {LAUNCHD_PLIST}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--config",
        default=argparse.SUPPRESS,
        help=f"Path to config.json (default: {DEFAULT_CONFIG_PATH})",
    )
    common.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Verbose logs",
    )

    parser = argparse.ArgumentParser(
        prog="agy-runner",
        description="Local GitHub issue watcher & stacked-PR runner powered by unmodified `agy -p`.",
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help=f"Path to config.json (default: {DEFAULT_CONFIG_PATH})",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose logs")

    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", parents=[common], help="Create a starter config.json")
    p_init.add_argument("--github-user", help="Your GitHub username")
    p_init.add_argument("--repo", help="GitHub repo slug (owner/name)")
    p_init.add_argument("--local-path", help="Local path to repo clone")
    p_init.add_argument("--force", action="store_true", help="Overwrite existing config")
    p_init.set_defaults(func=_cmd_init)

    p_add = sub.add_parser("add-repo", parents=[common], help="Add another repository to config.json")
    p_add.add_argument("--repo", required=True, help="GitHub repo slug (owner/name)")
    p_add.add_argument("--local-path", required=True, help="Local path to repo clone")
    p_add.add_argument("--default-branch", default="main", help="Default branch (default: main)")
    p_add.add_argument("--trigger-label", default="ai-build", help="Issue trigger label (default: ai-build)")
    p_add.add_argument("--pr-chat-trigger", default="/agy", help="PR comment trigger (default: /agy)")
    p_add.set_defaults(func=_cmd_add_repo)

    p_doc = sub.add_parser("doctor", parents=[common], help="Verify agy, gh, git, config, and skills")
    p_doc.set_defaults(func=_cmd_doctor)

    p_lbl = sub.add_parser("setup-labels", parents=[common], help="Create runner labels on configured repos")
    p_lbl.set_defaults(func=_cmd_setup_labels)

    p_run = sub.add_parser("run", parents=[common], help="Run the full pipeline once on a single issue")
    p_run.add_argument("--repo", required=True, help="Repo slug (owner/name)")
    p_run.add_argument("--issue", required=True, type=int, help="GitHub issue number")
    p_run.add_argument("--resume", action="store_true", help="Resume an interrupted run without re-running to-spec/to-tickets")
    p_run.add_argument("--dry-run", action="store_true", help="Preview without running agy")
    p_run.set_defaults(func=_cmd_run)

    p_rev = sub.add_parser("review", parents=[common], help="Run the fresh-window review/fix loop on an existing PR")
    p_rev.add_argument("--repo", required=True, help="Repo slug (owner/name)")
    p_rev.add_argument("--pr", required=True, type=int, help="Pull request number")
    p_rev.set_defaults(func=_cmd_review)

    p_boost = sub.add_parser("boost", parents=[common], help="Run multi-round adversarial bug hunting on an existing PR")
    p_boost.add_argument("--repo", required=True, help="Repo slug (owner/name)")
    p_boost.add_argument("--pr", required=True, type=int, help="Pull request number")
    p_boost.set_defaults(func=_cmd_boost)

    p_learn = sub.add_parser("learn", parents=[common], help="Distill reusable repo rules/skills from a PR's reviews and /agy feedback")
    p_learn.add_argument("--repo", required=True, help="Repo slug (owner/name)")
    p_learn.add_argument("--pr", required=True, type=int, help="Pull request number")
    p_learn.add_argument("--write", help="Optional markdown file (e.g. AGENTS.md) to append distilled rules to")
    p_learn.set_defaults(func=_cmd_learn)

    p_chat = sub.add_parser("chat", parents=[common], help="Check and answer /agy comments on one PR")
    p_chat.add_argument("--repo", required=True, help="Repo slug (owner/name)")
    p_chat.add_argument("--pr", required=True, type=int, help="Pull request number")
    p_chat.add_argument("--dry-run", action="store_true", help="Preview without running agy")
    p_chat.set_defaults(func=_cmd_chat)

    p_watch = sub.add_parser("watch", parents=[common], help="Continuously watch configured repos")
    p_watch.add_argument("--once", action="store_true", help="Run one poll cycle and exit")
    p_watch.add_argument("--dry-run", action="store_true", help="Preview without running agy")
    p_watch.set_defaults(func=_cmd_watch)

    p_inst = sub.add_parser("install-launchd", parents=[common], help="Generate macOS LaunchAgent plist")
    p_inst.set_defaults(func=_cmd_install_launchd)

    p_uninst = sub.add_parser("uninstall-launchd", parents=[common], help="Remove macOS LaunchAgent plist")
    p_uninst.set_defaults(func=_cmd_uninstall_launchd)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    setup_logging(args.verbose)
    return int(args.func(args))
