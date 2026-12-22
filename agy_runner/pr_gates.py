"""Standalone PR quality-gate loops (`full-code-review` and adversarial `boost`)."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .agy import AgyClient
from .config import RepoConfig, RunnerConfig
from .git_ops import (
    checkout_existing_remote_branch,
    has_uncommitted_changes,
    head_sha,
    push_branch,
    run_git,
)
from .github import GitHubClient, GitHubIssue, GitHubPR
from .prompts import (
    BOOST_ATTACK_SCHEMA,
    FULL_REVIEW_SCHEMA,
    STACK_AUDIT_SCHEMA,
    build_boost_attack_prompt,
    build_boost_fix_prompt,
    build_fix_review_prompt,
    build_full_review_prompt,
    build_stack_audit_prompt,
)
from .stack import BOT_MARKER
from .state import StackEntry

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class _GateRoundOutcome:
    """Result of one read-only evaluation round inside a PR gate loop."""

    passed: bool
    comment_markdown: str
    fix_prompt: str | None
    commit_message: str


def ensure_committed(worktree_dir: Path, fallback_message: str) -> None:
    """Commit any leftover working tree edits if the agent forgot the final commit."""
    if has_uncommitted_changes(worktree_dir):
        run_git(["add", "-A"], cwd=worktree_dir)
        run_git(["commit", "-m", fallback_message], cwd=worktree_dir)


def _run_pr_gate_loop(
    *,
    max_rounds: int,
    repo: str,
    pr: GitHubPR,
    worktree_dir: Path,
    gh: GitHubClient,
    agy: AgyClient,
    phase_label: str,
    judge_round: Callable[[int], _GateRoundOutcome],
) -> tuple[bool, bool, int]:
    """Run a bounded read-only judge -> comment -> fix -> push loop on a PR.

    Returns `(passed, pushed_fixes, rounds_run)`. If a fixer turn produces zero
    new commits in a real git worktree, skips pushing and stops early so we
    never trigger no-op force-pushes or re-evaluate an unchanged diff.
    """
    passed = False
    pushed_fixes = False
    rounds_run = 0

    for round_num in range(1, max_rounds + 1):
        rounds_run = round_num
        outcome = judge_round(round_num)
        gh.comment_on_pr(repo, pr.number, outcome.comment_markdown)

        if outcome.passed:
            passed = True
            break

        if round_num < max_rounds and outcome.fix_prompt is not None:
            before_head = head_sha(worktree_dir)
            agy.run_prompt(
                prompt=outcome.fix_prompt,
                cwd=worktree_dir,
                phase="fix",
            )
            ensure_committed(worktree_dir, outcome.commit_message)
            after_head = head_sha(worktree_dir)
            if before_head is not None and after_head == before_head:
                LOG.warning(
                    "PR #%s %s round %d fixer produced no new commits; skipping push and stopping loop.",
                    pr.number,
                    phase_label,
                    round_num,
                )
                break
            push_branch(worktree_dir, pr.head_ref)
            pushed_fixes = True

    return passed, pushed_fixes, rounds_run


def review_and_fix_pr(
    *,
    config: RunnerConfig,
    repo_cfg: RepoConfig,
    pr: GitHubPR,
    worktree_dir: Path,
    base_ref: str,
    sub_issue_number: int | None,
    parent_issue_number: int | None,
    gh: GitHubClient,
    agy: AgyClient,
    on_score: Callable[[int], Any] | None = None,
) -> tuple[bool, int]:
    """Run fresh-window `full-code-review` -> fix -> re-review loop on a PR."""
    last_score = 1

    def _judge(review_round: int) -> _GateRoundOutcome:
        nonlocal last_score
        LOG.info(
            "PR #%s: Fresh-window `full-code-review` round %d/%d",
            pr.number,
            review_round,
            config.max_review_rounds,
        )
        review_res = agy.run_prompt(
            prompt=build_full_review_prompt(
                skills_dir=config.agy.skills_dir,
                repo=repo_cfg.repo,
                pr=pr,
                sub_issue_number=sub_issue_number or pr.number,
                parent_issue_number=parent_issue_number or pr.number,
                base_ref=base_ref,
                review_round=review_round,
                browser_verify=repo_cfg.browser_verify,
            ),
            cwd=worktree_dir,
            json_schema=FULL_REVIEW_SCHEMA,
            phase="review",
            max_timeout_retries=1,
        )
        review_data = review_res.structured_output or {}
        raw_score = review_data.get("overall_score")
        last_score = int(raw_score) if raw_score is not None else 1
        review_md = str(review_data.get("review_markdown") or review_res.response)
        if on_score is not None:
            on_score(last_score)

        passed = last_score >= config.min_passing_severity_score
        comment_md = (
            f"{BOT_MARKER}\n"
            f"## Fresh-Window Full Code Review — Round {review_round}/{config.max_review_rounds} "
            f"(Score: **{last_score}/5**)\n\n"
            f"{review_md}\n\n"
            f"{config.agy.format_footer(review_res.conversation_id)}"
        )
        fix_prompt: str | None = None
        if not passed and review_round < config.max_review_rounds:
            LOG.info(
                "PR #%s scored %d/5 (< %d/5). Running fresh fixer session...",
                pr.number,
                last_score,
                config.min_passing_severity_score,
            )
            fix_prompt = build_fix_review_prompt(
                skills_dir=config.agy.skills_dir,
                repo=repo_cfg.repo,
                pr=pr,
                sub_issue_number=sub_issue_number or pr.number,
                review_round=review_round,
                overall_score=last_score,
                review_markdown=review_md,
            )
        return _GateRoundOutcome(
            passed=passed,
            comment_markdown=comment_md,
            fix_prompt=fix_prompt,
            commit_message=f"fix: address round {review_round} code review findings for PR #{pr.number}",
        )

    passed_review, _pushed, _rounds = _run_pr_gate_loop(
        max_rounds=config.max_review_rounds,
        repo=repo_cfg.repo,
        pr=pr,
        worktree_dir=worktree_dir,
        gh=gh,
        agy=agy,
        phase_label="review",
        judge_round=_judge,
    )
    return passed_review, last_score


def run_boost_loop(
    *,
    config: RunnerConfig,
    repo_cfg: RepoConfig,
    pr: GitHubPR,
    worktree_dir: Path,
    base_ref: str,
    gh: GitHubClient,
    agy: AgyClient,
    focus_hint: str | None = None,
) -> tuple[bool, bool, int]:
    """Run multi-round adversarial bug-hunt -> fix -> re-attack loop on a PR.

    Returns `(passed, pushed_fixes, rounds_run)`.
    """
    prior_findings: str | None = None

    def _judge(boost_round: int) -> _GateRoundOutcome:
        nonlocal prior_findings
        LOG.info(
            "PR #%s: Adversarial boost hunt round %d/%d",
            pr.number,
            boost_round,
            config.boost_rounds,
        )
        attack_res = agy.run_prompt(
            prompt=build_boost_attack_prompt(
                repo=repo_cfg.repo,
                pr=pr,
                base_ref=base_ref,
                boost_round=boost_round,
                prior_findings=prior_findings,
                focus_hint=focus_hint,
            ),
            cwd=worktree_dir,
            json_schema=BOOST_ATTACK_SCHEMA,
            phase="boost",
            max_timeout_retries=1,
        )
        attack_data = attack_res.structured_output or {}
        broken = bool(attack_data.get("broken", False))
        raw_severity = attack_data.get("severity")
        severity = (
            int(raw_severity)
            if raw_severity is not None
            else (5 if not broken else 2)
        )
        repro_summary = str(attack_data.get("repro_summary") or "").strip()
        attack_md = str(attack_data.get("attack_markdown") or attack_res.response)

        verdict = "BUG FOUND" if broken else "HELD FIRM"
        comment_md = (
            f"{BOT_MARKER}\n"
            f"## Adversarial Boost Hunt — Round {boost_round}/{config.boost_rounds} "
            f"(**{verdict}**, Severity: **{severity}/5**)\n\n"
            f"{attack_md}\n\n"
            f"{config.agy.format_footer(attack_res.conversation_id)}"
        )

        fix_prompt: str | None = None
        if broken:
            prior_findings = attack_md
            if boost_round < config.boost_rounds:
                LOG.info(
                    "PR #%s boost round %d found bug (severity=%d/5). Running fresh fixer session...",
                    pr.number,
                    boost_round,
                    severity,
                )
                fix_prompt = build_boost_fix_prompt(
                    repo=repo_cfg.repo,
                    pr=pr,
                    boost_round=boost_round,
                    repro_summary=repro_summary or "Adversarial bug-hunt finding",
                    attack_markdown=attack_md,
                )

        return _GateRoundOutcome(
            passed=not broken,
            comment_markdown=comment_md,
            fix_prompt=fix_prompt,
            commit_message=f"fix: address adversarial boost round {boost_round} findings for PR #{pr.number}",
        )

    return _run_pr_gate_loop(
        max_rounds=config.boost_rounds,
        repo=repo_cfg.repo,
        pr=pr,
        worktree_dir=worktree_dir,
        gh=gh,
        agy=agy,
        phase_label="boost",
        judge_round=_judge,
    )


def run_stack_audit(
    *,
    config: RunnerConfig,
    repo_cfg: RepoConfig,
    worktree_dir: Path,
    specced_issue: GitHubIssue,
    stack: list[StackEntry],
    top_branch: str,
    gh: GitHubClient,
    agy: AgyClient,
) -> tuple[bool, int | None]:
    """Run a fresh read-only Success Auditor over the full combined PR stack.

    Returns `(passed, score)`. Returns `(True, None)` when there are no open
    PRs left to audit.
    """
    repo = repo_cfg.repo
    issue_number = specced_issue.number
    open_entries = [e for e in stack if e.status != "merged"]
    if not open_entries or top_branch == repo_cfg.default_branch:
        return True, None

    LOG.info(
        "Running post-stack Success Auditor for %s#%s (%s..%s)",
        repo,
        issue_number,
        repo_cfg.default_branch,
        top_branch,
    )
    checkout_existing_remote_branch(
        worktree_dir=worktree_dir, branch_name=top_branch, detach=True
    )
    stack_summary = "\n".join(
        f"- PR #{e.pr_number} (sub-ticket #{e.sub_issue_number}): {e.title} [{e.status}]"
        for e in stack
    )
    audit_res = agy.run_prompt(
        prompt=build_stack_audit_prompt(
            repo=repo,
            parent_issue=specced_issue,
            default_branch=repo_cfg.default_branch,
            top_branch=top_branch,
            stack_summary=stack_summary,
        ),
        cwd=worktree_dir,
        json_schema=STACK_AUDIT_SCHEMA,
        phase="audit",
        max_timeout_retries=1,
    )

    audit_data = audit_res.structured_output or {}
    raw_score = audit_data.get("overall_score")
    score = int(raw_score) if raw_score is not None else 1
    passed_flag = bool(audit_data.get("passed", False))
    passed = passed_flag and score >= config.min_passing_severity_score
    missing = [
        str(item).strip()
        for item in (audit_data.get("missing_requirements") or [])
        if str(item).strip()
    ]
    risks = [
        str(item).strip()
        for item in (audit_data.get("integration_risks") or [])
        if str(item).strip()
    ]
    audit_md = str(audit_data.get("audit_markdown") or audit_res.response)

    extra_sections: list[str] = []
    if missing:
        extra_sections.append(
            "**Missing parent requirements:**\n"
            + "\n".join(f"- {m}" for m in missing)
        )
    if risks:
        extra_sections.append(
            "**Cross-PR integration risks:**\n"
            + "\n".join(f"- {r}" for r in risks)
        )
    extra_block = ("\n\n" + "\n\n".join(extra_sections)) if extra_sections else ""
    verdict_label = "PASSED" if passed else "NEEDS ATTENTION"
    gh.comment_on_issue(
        repo,
        issue_number,
        (
            f"{BOT_MARKER}\n"
            f"## Post-Stack Success Audit — **{verdict_label}** (Score: **{score}/5**)\n\n"
            f"{audit_md}{extra_block}\n\n"
            f"{config.agy.format_footer(audit_res.conversation_id)}"
        ),
    )

    if passed:
        LOG.info(
            "Post-stack Success Audit passed for %s#%s (score=%d/5).",
            repo,
            issue_number,
            score,
        )
    else:
        LOG.warning(
            "Post-stack Success Audit flagged gaps for %s#%s (passed=%s, score=%d/5).",
            repo,
            issue_number,
            passed_flag,
            score,
        )
    return passed, score
