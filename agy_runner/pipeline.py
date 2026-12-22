"""End-to-end orchestration: to-spec -> to-tickets -> stacked PRs -> review/fix loop -> PR Q&A."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .agy import AgyClient, format_conversation_footer
from .config import RepoConfig, RunnerConfig
from .git_ops import (
    checkout_branch,
    checkout_existing_remote_branch,
    ensure_worktree,
    guard_readonly_worktree,
    has_commits_ahead,
    has_uncommitted_changes,
    push_branch,
    remove_worktree,
    run_git,
    slugify,
)
from .github import GitHubClient, GitHubError, GitHubIssue, GitHubPR, GitHubRefState
from .prompts import (
    BOOST_ATTACK_SCHEMA,
    FULL_REVIEW_SCHEMA,
    STACK_AUDIT_SCHEMA,
    TO_SPEC_SCHEMA,
    TO_TICKETS_SCHEMA,
    build_boost_attack_prompt,
    build_boost_fix_prompt,
    build_fix_review_prompt,
    build_full_review_prompt,
    build_implement_prompt,
    build_stack_audit_prompt,
    build_to_spec_prompt,
    build_to_tickets_prompt,
)
from .stack import (
    BOT_MARKER,
    finalize_completed_stack,
    issue_worktree_path,
    notify_macos,
    render_stack_table,
    sync_stack_tables,
)
from .state import IssueRunState, PRStatus, StackEntry, StateStore

LOG = logging.getLogger(__name__)


def parse_tickets_from_issue_comments(
    comments: tuple[dict[str, Any], ...],
) -> list[dict[str, Any]]:
    """Recover ordered sub-tickets from the runner's previous summary comment."""
    pattern = re.compile(
        r"^\s*\d+\.\s+#(\d+)\s+[—-]\s+(.+?)(?:\s+\(blocked by (#\d+(?:,\s*#\d+)*)\))?\s*$"
    )
    for comment in reversed(comments):
        body = str(comment.get("body") or "")
        if BOT_MARKER not in body or "ordered sub-ticket" not in body:
            continue
        found: list[dict[str, Any]] = []
        for line in body.splitlines():
            match = pattern.match(line)
            if match:
                num = int(match.group(1))
                title = match.group(2).strip()
                raw_blockers = (
                    [tok.strip() for tok in match.group(3).split(",")]
                    if match.group(3)
                    else []
                )
                entry: dict[str, Any] = {
                    "number": num,
                    "title": title,
                    "slug": slugify(title),
                }
                if raw_blockers:
                    entry["blocked_by"] = _parse_blocker_numbers(raw_blockers)
                found.append(entry)
        if found:
            return found
    return []


def ensure_committed(worktree_dir: Path, fallback_message: str) -> None:
    """Commit any leftover working tree edits if the agent forgot the final commit."""
    if has_uncommitted_changes(worktree_dir):
        run_git(["add", "-A"], cwd=worktree_dir)
        run_git(["commit", "-m", fallback_message], cwd=worktree_dir)


def _record_score(
    stack_entry: StackEntry,
    score: int,
    run_state: IssueRunState,
    state_store: StateStore,
) -> None:
    stack_entry.last_score = score
    state_store.save_issue(run_state)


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
    on_score: Any = None,
) -> tuple[bool, int]:
    """Run fresh-window `full-code-review` -> fix -> re-review loop on a PR."""
    passed_review = False
    last_score = 1
    for review_round in range(1, config.max_review_rounds + 1):
        LOG.info(
            "PR #%s: Fresh-window `full-code-review` round %d/%d",
            pr.number,
            review_round,
            config.max_review_rounds,
        )
        with guard_readonly_worktree(worktree_dir, phase="review"):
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
        last_score = int(review_data.get("overall_score", 1))
        review_md = str(review_data.get("review_markdown") or review_res.response)
        if on_score is not None:
            on_score(last_score)

        gh.comment_on_pr(
            repo_cfg.repo,
            pr.number,
            (
                f"{BOT_MARKER}\n"
                f"## Fresh-Window Full Code Review — Round {review_round}/{config.max_review_rounds} "
                f"(Score: **{last_score}/5**)\n\n"
                f"{review_md}\n\n"
                f"{format_conversation_footer(review_res.conversation_id, use_server=config.agy.use_server)}"
            ),
        )

        if last_score >= config.min_passing_severity_score:
            passed_review = True
            break

        if review_round < config.max_review_rounds:
            LOG.info(
                "PR #%s scored %d/5 (< %d/5). Running fresh fixer session...",
                pr.number,
                last_score,
                config.min_passing_severity_score,
            )
            agy.run_prompt(
                prompt=build_fix_review_prompt(
                    skills_dir=config.agy.skills_dir,
                    repo=repo_cfg.repo,
                    pr=pr,
                    sub_issue_number=sub_issue_number or pr.number,
                    review_round=review_round,
                    overall_score=last_score,
                    review_markdown=review_md,
                ),
                cwd=worktree_dir,
                phase="fix",
            )
            ensure_committed(
                worktree_dir,
                f"fix: address round {review_round} code review findings for PR #{pr.number}",
            )
            push_branch(worktree_dir, pr.head_ref)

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
) -> tuple[bool, bool, int]:
    """Run multi-round adversarial bug-hunt -> fix -> re-attack loop on a PR.

    Returns `(passed, pushed_fixes, rounds_run)`.
    """
    passed = False
    pushed_fixes = False
    prior_findings: str | None = None
    rounds_run = 0

    for boost_round in range(1, config.boost_rounds + 1):
        rounds_run = boost_round
        LOG.info(
            "PR #%s: Adversarial boost hunt round %d/%d",
            pr.number,
            boost_round,
            config.boost_rounds,
        )
        with guard_readonly_worktree(worktree_dir, phase="boost"):
            attack_res = agy.run_prompt(
                prompt=build_boost_attack_prompt(
                    repo=repo_cfg.repo,
                    pr=pr,
                    base_ref=base_ref,
                    boost_round=boost_round,
                    prior_findings=prior_findings,
                ),
                cwd=worktree_dir,
                json_schema=BOOST_ATTACK_SCHEMA,
                phase="boost",
                max_timeout_retries=1,
            )
        attack_data = attack_res.structured_output or {}
        broken = bool(attack_data.get("broken", False))
        severity = int(attack_data.get("severity", 5 if not broken else 2))
        repro_summary = str(attack_data.get("repro_summary") or "").strip()
        attack_md = str(attack_data.get("attack_markdown") or attack_res.response)

        verdict = "BUG FOUND" if broken else "HELD FIRM"
        gh.comment_on_pr(
            repo_cfg.repo,
            pr.number,
            (
                f"{BOT_MARKER}\n"
                f"## Adversarial Boost Hunt — Round {boost_round}/{config.boost_rounds} "
                f"(**{verdict}**, Severity: **{severity}/5**)\n\n"
                f"{attack_md}\n\n"
                f"{format_conversation_footer(attack_res.conversation_id, use_server=config.agy.use_server)}"
            ),
        )

        if not broken:
            passed = True
            break

        prior_findings = attack_md
        if boost_round < config.boost_rounds:
            LOG.info(
                "PR #%s boost round %d found bug (severity=%d/5). Running fresh fixer session...",
                pr.number,
                boost_round,
                severity,
            )
            agy.run_prompt(
                prompt=build_boost_fix_prompt(
                    repo=repo_cfg.repo,
                    pr=pr,
                    boost_round=boost_round,
                    repro_summary=repro_summary or "Adversarial bug-hunt finding",
                    attack_markdown=attack_md,
                ),
                cwd=worktree_dir,
                phase="fix",
            )
            ensure_committed(
                worktree_dir,
                f"fix: address adversarial boost round {boost_round} findings for PR #{pr.number}",
            )
            push_branch(worktree_dir, pr.head_ref)
            pushed_fixes = True

    return passed, pushed_fixes, rounds_run


@dataclass
class _PipelineContext:
    """Shared dependencies and state for a single issue pipeline run."""

    config: RunnerConfig
    repo_cfg: RepoConfig
    gh: GitHubClient
    agy: AgyClient
    state_store: StateStore
    worktree_dir: Path
    run_state: IssueRunState


def _upsert_stack_entry(
    ctx: _PipelineContext,
    *,
    existing: StackEntry | None,
    sub_issue_number: int,
    title: str,
    pr: GitHubPR,
    status: PRStatus,
) -> StackEntry:
    """Create or update a PR's `StackEntry` and persist `run_state` if changed."""
    if existing is None:
        entry = StackEntry(
            sub_issue_number=sub_issue_number,
            title=title,
            branch=pr.head_ref,
            base_branch=pr.base_ref,
            pr_number=pr.number,
            pr_url=pr.url,
            status=status,
        )
        ctx.run_state.stack.append(entry)
        ctx.state_store.save_issue(ctx.run_state)
        return entry
    if existing.status != status:
        existing.status = status
        ctx.state_store.save_issue(ctx.run_state)
    return existing


def _resolve_tickets(
    ctx: _PipelineContext, issue: GitHubIssue, *, resume: bool
) -> tuple[GitHubIssue, list[dict[str, Any]]]:
    """Run Phase 1 (`to-spec`) and Phase 2 (`to-tickets`), or recover saved tickets on resume."""
    repo = ctx.repo_cfg.repo
    issue_number = issue.number
    if resume:
        tickets = list(ctx.run_state.tickets) or parse_tickets_from_issue_comments(
            issue.comments
        )
        if not tickets:
            raise RuntimeError(
                f"Cannot resume {repo}#{issue_number}: no saved sub-tickets "
                "found in local state or issue comments. Run without `--resume` instead."
            )
        ctx.run_state.tickets = tickets
        ctx.state_store.save_issue(ctx.run_state)
        LOG.info(
            "Resuming %s#%s with %d sub-ticket(s) (skipping to-spec & to-tickets).",
            repo,
            issue_number,
            len(tickets),
        )
        return issue, tickets

    LOG.info("Phase 1/3: Running `to-spec` for %s#%s", repo, issue_number)
    with guard_readonly_worktree(ctx.worktree_dir, phase="spec"):
        spec_res = ctx.agy.run_prompt(
            prompt=build_to_spec_prompt(
                skills_dir=ctx.config.agy.skills_dir, repo=repo, issue=issue
            ),
            cwd=ctx.worktree_dir,
            json_schema=TO_SPEC_SCHEMA,
            phase="spec",
        )
    LOG.info(
        "to-spec finished (conv=%s): %s",
        spec_res.conversation_id,
        (spec_res.structured_output or {}).get("summary", ""),
    )

    specced_issue = ctx.gh.get_issue(repo, issue_number)

    LOG.info("Phase 2/3: Running `to-tickets` for %s#%s", repo, issue_number)
    with guard_readonly_worktree(ctx.worktree_dir, phase="tickets"):
        tickets_res = ctx.agy.run_prompt(
            prompt=build_to_tickets_prompt(
                skills_dir=ctx.config.agy.skills_dir, repo=repo, parent_issue=specced_issue
            ),
            cwd=ctx.worktree_dir,
            json_schema=TO_TICKETS_SCHEMA,
            phase="tickets",
        )
    tickets_payload = tickets_res.structured_output or {}
    tickets = list(tickets_payload.get("tickets") or [])
    if not tickets:
        raise RuntimeError("`to-tickets` returned an empty tickets list.")

    ctx.run_state.tickets = tickets
    ctx.state_store.save_issue(ctx.run_state)

    ticket_lines = "\n".join(
        _format_ticket_summary_line(i, t) for i, t in enumerate(tickets, start=1)
    )
    next_step_line = (
        f"Pausing for your plan review before building PRs. Review/edit the spec or sub-tickets, "
        f"then add the `{ctx.repo_cfg.plan_approved_label}` label (or run "
        f"`./agy-runner run --repo {repo} --issue {issue_number} --resume`) to start building."
        if ctx.repo_cfg.require_plan_approval
        else "Building them sequentially as a stacked PR chain now."
    )
    ctx.gh.comment_on_issue(
        repo,
        issue_number,
        (
            f"{BOT_MARKER}\n"
            f"Spec updated and split into **{len(tickets)}** ordered sub-ticket(s):\n\n"
            f"{ticket_lines}\n\n"
            f"Rationale: {tickets_payload.get('rationale', '')}\n\n"
            f"{next_step_line}"
        ),
    )
    return specced_issue, tickets


def _pause_for_plan_approval(
    ctx: _PipelineContext, *, issue: GitHubIssue, total_tickets: int
) -> IssueRunState:
    """Pause after to-spec + to-tickets so the user can review the plan before coding starts."""
    repo = ctx.repo_cfg.repo
    issue_number = issue.number
    ctx.run_state.status = "awaiting_plan_approval"
    ctx.state_store.save_issue(ctx.run_state)
    ctx.gh.update_issue_labels(
        repo,
        issue_number,
        add=[ctx.repo_cfg.plan_review_label],
        remove=[ctx.repo_cfg.in_progress_label, ctx.repo_cfg.plan_approved_label],
    )
    LOG.info(
        "Paused %s#%s (status=awaiting_plan_approval): %d sub-ticket(s) awaiting `%s` label.",
        repo,
        issue_number,
        total_tickets,
        ctx.repo_cfg.plan_approved_label,
    )
    if ctx.config.notify_macos:
        notify_macos(
            f"agy-runner: Plan ready ({repo}#{issue_number})",
            f"{total_tickets} sub-ticket(s) ready for review. Add '{ctx.repo_cfg.plan_approved_label}' to build.",
        )
    return ctx.run_state


def _run_stack_audit(
    ctx: _PipelineContext,
    *,
    specced_issue: GitHubIssue,
    top_branch: str,
) -> tuple[_HaltInfo | None, int | None]:
    """Run a fresh read-only Success Auditor over the full combined PR stack."""
    repo = ctx.repo_cfg.repo
    issue_number = specced_issue.number
    open_entries = [e for e in ctx.run_state.stack if e.status != "merged"]
    if not open_entries or top_branch == ctx.repo_cfg.default_branch:
        return None, None

    LOG.info(
        "Running post-stack Success Auditor for %s#%s (%s..%s)",
        repo,
        issue_number,
        ctx.repo_cfg.default_branch,
        top_branch,
    )
    checkout_existing_remote_branch(
        worktree_dir=ctx.worktree_dir, branch_name=top_branch, detach=True
    )
    stack_summary = "\n".join(
        f"- PR #{e.pr_number} (sub-ticket #{e.sub_issue_number}): {e.title} [{e.status}]"
        for e in ctx.run_state.stack
    )
    with guard_readonly_worktree(ctx.worktree_dir, phase="audit"):
        audit_res = ctx.agy.run_prompt(
            prompt=build_stack_audit_prompt(
                repo=repo,
                parent_issue=specced_issue,
                default_branch=ctx.repo_cfg.default_branch,
                top_branch=top_branch,
                stack_summary=stack_summary,
            ),
            cwd=ctx.worktree_dir,
            json_schema=STACK_AUDIT_SCHEMA,
            phase="audit",
            max_timeout_retries=1,
        )

    audit_data = audit_res.structured_output or {}
    score = int(audit_data.get("overall_score", 1))
    passed_flag = bool(audit_data.get("passed", False))
    passed = passed_flag and score >= ctx.config.min_passing_severity_score
    missing = [str(item).strip() for item in (audit_data.get("missing_requirements") or []) if str(item).strip()]
    risks = [str(item).strip() for item in (audit_data.get("integration_risks") or []) if str(item).strip()]
    audit_md = str(audit_data.get("audit_markdown") or audit_res.response)

    extra_sections: list[str] = []
    if missing:
        extra_sections.append(
            "**Missing parent requirements:**\n" + "\n".join(f"- {m}" for m in missing)
        )
    if risks:
        extra_sections.append(
            "**Cross-PR integration risks:**\n" + "\n".join(f"- {r}" for r in risks)
        )
    extra_block = ("\n\n" + "\n\n".join(extra_sections)) if extra_sections else ""
    verdict_label = "PASSED" if passed else "NEEDS ATTENTION"
    ctx.gh.comment_on_issue(
        repo,
        issue_number,
        (
            f"{BOT_MARKER}\n"
            f"## Post-Stack Success Audit — **{verdict_label}** (Score: **{score}/5**)\n\n"
            f"{audit_md}{extra_block}\n\n"
            f"{format_conversation_footer(audit_res.conversation_id, use_server=ctx.config.agy.use_server)}"
        ),
    )

    if passed:
        LOG.info(
            "Post-stack Success Audit passed for %s#%s (score=%d/5).",
            repo,
            issue_number,
            score,
        )
        return None, score

    LOG.warning(
        "Post-stack Success Audit flagged gaps for %s#%s (passed=%s, score=%d/5).",
        repo,
        issue_number,
        passed_flag,
        score,
    )
    return (
        _HaltInfo(
            comment_summary=(
                f"Post-stack Success Audit scored **{score}/5** (threshold: "
                f"{ctx.config.min_passing_severity_score}/5) and flagged spec or "
                "integration gaps before merge. Check the audit report above and use "
                f"`{ctx.repo_cfg.pr_chat_trigger} ...` on the relevant PR to fix them."
            ),
            log_reason=f"post-stack audit flagged gaps (score={score}/5)",
            notification_body=f"Stack audit scored {score}/5 and flagged gaps before merge.",
        ),
        score,
    )


@dataclass(frozen=True)
class _HaltInfo:
    """Details explaining why the pipeline paused cleanly for human intervention."""

    comment_summary: str
    log_reason: str
    notification_body: str


def _parse_blocker_numbers(raw_blockers: Any) -> list[int]:
    """Extract unique positive issue/PR numbers from a ticket's `blocked_by` field."""
    if not isinstance(raw_blockers, (list, tuple)):
        return []
    result: list[int] = []
    seen: set[int] = set()
    for item in raw_blockers:
        num: int | None = None
        if isinstance(item, int) and not isinstance(item, bool):
            num = item
        elif isinstance(item, str):
            cleaned = item.strip().lstrip("#").strip()
            if cleaned.isascii() and cleaned.isdigit():
                num = int(cleaned)
            elif cleaned:
                LOG.debug("Ignoring unrecognized blocker reference %r.", item)
        if num is not None and num > 0 and num not in seen:
            seen.add(num)
            result.append(num)
    return result


def _format_ticket_summary_line(idx: int, ticket: dict[str, Any]) -> str:
    """Render one numbered sub-ticket line, preserving blockers for comment-based resume."""
    blockers = _parse_blocker_numbers(ticket.get("blocked_by"))
    suffix = (
        f" (blocked by {', '.join(f'#{num}' for num in blockers)})"
        if blockers
        else ""
    )
    return f"{idx}. #{ticket['number']} — {ticket['title']}{suffix}"


def _fenced_code_block(text: str) -> str:
    """Wrap `text` in a backtick fence longer than any backtick run inside `text`."""
    longest = max((len(m.group(0)) for m in re.finditer(r"`+", text)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}\n{text}\n{fence}"


def _check_external_blockers_halt(
    ctx: _PipelineContext,
    *,
    ticket: dict[str, Any],
    sub_num: int,
    sub_title: str,
    idx: int,
    total_tickets: int,
    in_stack_numbers: set[int],
    parent_issue_number: int,
) -> _HaltInfo | None:
    """Return pause details if `ticket` has unresolved external blockers, else `None`."""
    repo = ctx.repo_cfg.repo
    external_nums = [
        num
        for num in _parse_blocker_numbers(ticket.get("blocked_by"))
        if num not in in_stack_numbers and num != parent_issue_number
    ]
    unresolved: list[GitHubRefState] = [
        ref
        for num in external_nums
        if not (ref := ctx.gh.get_ref_state(repo, num)).is_resolved
    ]
    if not unresolved:
        return None

    blocker_refs = ", ".join(f"#{b.number}" for b in unresolved)
    blocker_bullets = "\n".join(f"- {b.format_ref()}" for b in unresolved)
    LOG.info(
        "Phase 3/3 [%d/%d]: Sub-ticket #%s is blocked by unresolved external issue(s) %s — pausing stack.",
        idx,
        total_tickets,
        sub_num,
        blocker_refs,
    )
    return _HaltInfo(
        comment_summary=(
            f"Paused stack before sub-ticket **#{sub_num}** ({sub_title}) — "
            "waiting on unresolved external blocker(s):\n"
            f"{blocker_bullets}\n\n"
            "Earlier PR(s) in this stack (if any) are ready to review/merge. "
            "Once the blocker(s) are resolved (closed/merged), resume with:\n"
            "```bash\n"
            f"./agy-runner run --repo {repo} --issue {parent_issue_number} --resume\n"
            "```"
        ),
        log_reason=(
            f"sub-ticket #{sub_num} waiting on external blocker(s): {blocker_refs}"
        ),
        notification_body=(
            f"Sub-ticket #{sub_num} is waiting on external blocker(s): {blocker_refs}."
        ),
    )


def _implement_and_open_draft_pr(
    ctx: _PipelineContext,
    *,
    specced_issue: GitHubIssue,
    sub_num: int,
    sub_title: str,
    idx: int,
    total_tickets: int,
    branch_name: str,
    base_branch: str,
    base_ref: str,
    force_with_lease: bool = False,
) -> GitHubPR:
    """Implement a single sub-ticket on a fresh branch, push it, and open a Draft PR."""
    LOG.info(
        "Phase 3/3 [%d/%d]: Implementing #%s on %s (base: %s)",
        idx,
        total_tickets,
        sub_num,
        branch_name,
        base_branch,
    )
    checkout_branch(
        worktree_dir=ctx.worktree_dir, branch_name=branch_name, base_ref=base_ref
    )
    impl_res = ctx.agy.run_prompt(
        prompt=build_implement_prompt(
            skills_dir=ctx.config.agy.skills_dir,
            repo=ctx.repo_cfg.repo,
            parent_issue=specced_issue,
            sub_issue_number=sub_num,
            sub_issue_title=sub_title,
            branch_name=branch_name,
            base_branch=base_branch,
            step_index=idx,
            total_steps=total_tickets,
            browser_verify=ctx.repo_cfg.browser_verify,
        ),
        cwd=ctx.worktree_dir,
        phase="implement",
    )
    ensure_committed(ctx.worktree_dir, f"feat: implement #{sub_num} ({sub_title})")

    if not has_commits_ahead(ctx.worktree_dir, base_ref):
        raise RuntimeError(
            impl_res.format_diagnostic(
                f"Implement step produced no commits for sub-ticket #{sub_num}",
                use_server=ctx.config.agy.use_server,
            )
        )

    push_branch(ctx.worktree_dir, branch_name, force_with_lease=force_with_lease)

    pr_body = (
        f"Implements #{sub_num} (part of #{specced_issue.number}).\n\n"
        f"Ask me questions anytime by commenting `{ctx.repo_cfg.pr_chat_trigger} ...` on this PR."
    )
    return ctx.gh.create_draft_pr(
        repo=ctx.repo_cfg.repo,
        head=branch_name,
        base=base_branch,
        title=f"[{idx}/{total_tickets}] {sub_title}",
        body=pr_body,
        labels=[ctx.repo_cfg.pr_label],
    )


def _execute_ticket_step(
    ctx: _PipelineContext,
    *,
    issue: GitHubIssue,
    specced_issue: GitHubIssue,
    ticket: dict[str, Any],
    idx: int,
    total_tickets: int,
    in_stack_numbers: set[int],
    base_branch: str,
    base_ref: str,
    resume: bool,
) -> tuple[_HaltInfo | None, str, str]:
    """Process one sub-ticket in the stack; return `(halt_info, next_base_branch, next_base_ref)`."""
    repo = ctx.repo_cfg.repo
    issue_number = issue.number
    sub_num = int(ticket["number"])
    sub_title = str(ticket["title"])
    sub_slug = slugify(str(ticket.get("slug") or sub_title))
    default_branch_name = f"ai/issue-{issue_number}-{idx:02d}-{sub_slug}"
    branch_name = default_branch_name

    existing_entry = next(
        (s for s in ctx.run_state.stack if s.sub_issue_number == sub_num),
        None,
    )
    pr: GitHubPR | None = None
    if existing_entry is not None:
        pr = ctx.gh.get_pr(repo, existing_entry.pr_number)
        branch_name = pr.head_ref
    elif resume:
        pr = ctx.gh.find_pr_by_head(repo, branch_name)

    pr_state = pr.state.upper() if pr is not None else None
    if pr is not None and pr_state == "MERGED":
        LOG.info(
            "Phase 3/3 [%d/%d]: PR #%s for #%s is already merged — skipping.",
            idx,
            total_tickets,
            pr.number,
            sub_num,
        )
        _upsert_stack_entry(
            ctx,
            existing=existing_entry,
            sub_issue_number=sub_num,
            title=sub_title,
            pr=pr,
            status="merged",
        )
        # Leave base_branch / base_ref unchanged: a merged PR is already landed
        # on the current base (avoiding stale deleted pr.base_ref values).
        return None, base_branch, base_ref

    recreated_branch = False
    if pr is not None and pr_state == "CLOSED":
        LOG.info(
            "Phase 3/3 [%d/%d]: Previous PR #%s for #%s was closed without merging — recreating from %s.",
            idx,
            total_tickets,
            pr.number,
            sub_num,
            base_branch,
        )
        if existing_entry is not None:
            ctx.run_state.stack.remove(existing_entry)
            ctx.state_store.save_issue(ctx.run_state)
        pr = None
        existing_entry = None
        branch_name = default_branch_name
        recreated_branch = True

    if (
        pr is not None
        and pr_state == "OPEN"
        and not pr.is_draft
        and (existing_entry is None or existing_entry.status == "ready")
    ):
        LOG.info(
            "Phase 3/3 [%d/%d]: PR #%s for #%s is already ready — skipping.",
            idx,
            total_tickets,
            pr.number,
            sub_num,
        )
        _upsert_stack_entry(
            ctx,
            existing=existing_entry,
            sub_issue_number=sub_num,
            title=sub_title,
            pr=pr,
            status="ready",
        )
        return None, pr.head_ref, f"origin/{pr.head_ref}"

    if pr is not None:
        pr_kind = "Draft PR" if pr.is_draft else "PR"
        LOG.info(
            "Phase 3/3 [%d/%d]: Resuming review on existing %s #%s (%s)",
            idx,
            total_tickets,
            pr_kind,
            pr.number,
            pr.head_ref,
        )
        checkout_existing_remote_branch(
            worktree_dir=ctx.worktree_dir, branch_name=pr.head_ref
        )
        stack_entry = _upsert_stack_entry(
            ctx,
            existing=existing_entry,
            sub_issue_number=sub_num,
            title=sub_title,
            pr=pr,
            status=existing_entry.status if existing_entry is not None else "draft",
        )
    else:
        blocker_halt = _check_external_blockers_halt(
            ctx,
            ticket=ticket,
            sub_num=sub_num,
            sub_title=sub_title,
            idx=idx,
            total_tickets=total_tickets,
            in_stack_numbers=in_stack_numbers,
            parent_issue_number=issue_number,
        )
        if blocker_halt is not None:
            return blocker_halt, base_branch, base_ref

        pr = _implement_and_open_draft_pr(
            ctx,
            specced_issue=specced_issue,
            sub_num=sub_num,
            sub_title=sub_title,
            idx=idx,
            total_tickets=total_tickets,
            branch_name=branch_name,
            base_branch=base_branch,
            base_ref=base_ref,
            force_with_lease=recreated_branch,
        )
        stack_entry = _upsert_stack_entry(
            ctx,
            existing=None,
            sub_issue_number=sub_num,
            title=sub_title,
            pr=pr,
            status="draft",
        )
        sync_stack_tables(ctx.gh, repo, issue_number, ctx.run_state.stack)

    passed_review, last_score = review_and_fix_pr(
        config=ctx.config,
        repo_cfg=ctx.repo_cfg,
        pr=pr,
        worktree_dir=ctx.worktree_dir,
        base_ref=base_ref,
        sub_issue_number=sub_num,
        parent_issue_number=issue_number,
        gh=ctx.gh,
        agy=ctx.agy,
        on_score=lambda s: _record_score(
            stack_entry, s, ctx.run_state, ctx.state_store
        ),
    )

    if passed_review and ctx.repo_cfg.boost_label in issue.labels:
        boost_passed, _boost_pushed, boost_rounds_run = run_boost_loop(
            config=ctx.config,
            repo_cfg=ctx.repo_cfg,
            pr=pr,
            worktree_dir=ctx.worktree_dir,
            base_ref=base_ref,
            gh=ctx.gh,
            agy=ctx.agy,
        )
        if not boost_passed:
            stack_entry.status = "needs_human"
            ctx.gh.add_pr_label(repo, pr.number, ctx.repo_cfg.needs_human_label)
            ctx.gh.comment_on_pr(
                repo,
                pr.number,
                (
                    f"{BOT_MARKER}\n"
                    f"@{issue.author} Adversarial boost hunt reached {boost_rounds_run} rounds "
                    "with an unresolved bug finding. Pausing the stack here so remaining "
                    "sub-tickets aren't stacked on top of it."
                ),
            )
            sync_stack_tables(ctx.gh, repo, issue_number, ctx.run_state.stack)
            return (
                _HaltInfo(
                    comment_summary=(
                        "Paused stack — adversarial boost hunt found an unresolved bug "
                        f"on PR #{pr.number} after {boost_rounds_run} round(s)."
                    ),
                    log_reason="adversarial boost found unresolved bug",
                    notification_body=f"Boost hunt flagged an unresolved bug on PR #{pr.number}.",
                ),
                base_branch,
                base_ref,
            )

    if passed_review:
        stack_entry.status = "ready"
        if pr.is_draft:
            ctx.gh.mark_pr_ready(repo, pr.number)
        sync_stack_tables(ctx.gh, repo, issue_number, ctx.run_state.stack)
        ctx.state_store.save_issue(ctx.run_state)
        return None, branch_name, f"origin/{branch_name}"

    stack_entry.status = "needs_human"
    ctx.gh.add_pr_label(repo, pr.number, ctx.repo_cfg.needs_human_label)
    ctx.gh.comment_on_pr(
        repo,
        pr.number,
        (
            f"{BOT_MARKER}\n"
            f"@{issue.author} Review loop reached {ctx.config.max_review_rounds} rounds "
            f"with score **{last_score}/5** (threshold: {ctx.config.min_passing_severity_score}/5).\n"
            "Pausing the stack here so remaining sub-tickets aren't stacked on top of unresolved issues. "
            f"Reply with `{ctx.repo_cfg.pr_chat_trigger} ...` to discuss or request targeted fixes."
        ),
    )
    sync_stack_tables(ctx.gh, repo, issue_number, ctx.run_state.stack)
    return (
        _HaltInfo(
            comment_summary=(
                "Paused stack — one PR still needs your eyes after "
                f"{ctx.config.max_review_rounds} review rounds."
            ),
            log_reason="awaiting human input",
            notification_body="Review loop hit max rounds. Check PR comments.",
        ),
        base_branch,
        base_ref,
    )


def _finalize_issue_run(
    ctx: _PipelineContext,
    *,
    issue: GitHubIssue,
    total_tickets: int,
    halt_info: _HaltInfo | None,
) -> IssueRunState:
    """Persist final parent issue status, update GitHub labels/comments, and clean up if configured."""
    repo = ctx.repo_cfg.repo
    issue_number = issue.number

    if halt_info is not None:
        ctx.run_state.status = "needs_human"
        ctx.gh.update_issue_labels(
            repo,
            issue_number,
            add=[ctx.repo_cfg.needs_human_label],
            remove=[ctx.repo_cfg.in_progress_label],
        )
        comment_body = f"{BOT_MARKER}\n@{issue.author} {halt_info.comment_summary}"
        if ctx.run_state.stack:
            stack_md = render_stack_table(
                parent_issue=issue_number, stack=ctx.run_state.stack
            )
            comment_body = f"{comment_body}\n\n{stack_md}"
        ctx.gh.comment_on_issue(repo, issue_number, comment_body)
        LOG.info(
            "Paused %s#%s (status=needs_human): %d/%d stacked PR(s) created; %s.",
            repo,
            issue_number,
            len(ctx.run_state.stack),
            total_tickets,
            halt_info.log_reason,
        )
        if ctx.config.notify_macos:
            notify_macos(
                f"agy-runner: Needs input ({repo}#{issue_number})",
                halt_info.notification_body,
            )
    elif ctx.run_state.stack and all(
        entry.status == "merged" for entry in ctx.run_state.stack
    ):
        completed = finalize_completed_stack(
            config=ctx.config,
            repo_cfg=ctx.repo_cfg,
            gh=ctx.gh,
            state_store=ctx.state_store,
            issue_state=ctx.run_state,
            allowed_statuses=frozenset({"running"}),
        )
        if completed is not None:
            return completed
        # Finalization on GitHub failed: mark needs_human (non-zero CLI exit, still reconcilable by watcher).
        ctx.run_state.status = "needs_human"
        LOG.warning(
            "All PRs for %s#%s are merged, but GitHub finalization failed; "
            "marking status=needs_human so watch reconciliation can retry.",
            repo,
            issue_number,
        )
        try:
            ctx.gh.update_issue_labels(
                repo,
                issue_number,
                add=[ctx.repo_cfg.needs_human_label],
                remove=[ctx.repo_cfg.in_progress_label],
            )
        except GitHubError as exc:
            LOG.warning(
                "Could not swap labels on %s#%s after finalization failure: %s",
                repo,
                issue_number,
                exc,
            )
    else:
        stack_md = render_stack_table(
            parent_issue=issue_number, stack=ctx.run_state.stack
        )
        ctx.run_state.status = "ready"
        ctx.gh.update_issue_labels(
            repo,
            issue_number,
            add=[ctx.repo_cfg.done_label],
            remove=[ctx.repo_cfg.in_progress_label],
        )
        ctx.gh.comment_on_issue(
            repo,
            issue_number,
            (
                f"{BOT_MARKER}\n"
                f"@{issue.author} All **{len(ctx.run_state.stack)}** stacked PR(s) passed "
                f"`full-code-review` (≥ {ctx.config.min_passing_severity_score}/5) and are ready for you to test and merge!\n\n"
                f"{stack_md}\n\n"
                f"Ask questions or request tweaks on any PR by commenting `{ctx.repo_cfg.pr_chat_trigger} <your question>`."
            ),
        )
        pr_refs = ", ".join(f"#{entry.pr_number}" for entry in ctx.run_state.stack)
        LOG.info(
            "Finished %s#%s (status=ready): %d stacked PR(s) passed full-code-review and are ready to merge (%s).",
            repo,
            issue_number,
            len(ctx.run_state.stack),
            pr_refs,
        )
        if ctx.config.notify_macos:
            notify_macos(
                f"agy-runner: Ready to test ({repo}#{issue_number})",
                f"{len(ctx.run_state.stack)} stacked PR(s) passed full-code-review.",
            )

    ctx.state_store.save_issue(ctx.run_state)
    if ctx.config.cleanup_worktrees and ctx.run_state.status == "ready":
        remove_worktree(ctx.repo_cfg.local_path, ctx.worktree_dir)
    return ctx.run_state


def run_issue_pipeline(
    *,
    config: RunnerConfig,
    repo_cfg: RepoConfig,
    issue_number: int,
    gh: GitHubClient,
    agy: AgyClient,
    state_store: StateStore,
    dry_run: bool = False,
    resume: bool = False,
) -> IssueRunState:
    """Run (or resume) to-spec -> to-tickets -> stacked PRs -> full-code-review."""
    issue = gh.get_issue(repo_cfg.repo, issue_number)
    if not config.is_author_allowed(issue.author):
        raise PermissionError(
            f"Issue #{issue_number} author '{issue.author}' is not in `allowed_authors`."
        )

    worktree_dir = issue_worktree_path(config, repo_cfg, issue_number)
    existing_state = state_store.get_issue(repo_cfg.repo, issue_number) if resume else None
    run_state = (
        existing_state
        if existing_state is not None
        else IssueRunState(
            repo=repo_cfg.repo,
            parent_issue=issue_number,
            status="running",
            worktree_path=str(worktree_dir),
        )
    )
    run_state.status = "running"
    run_state.worktree_path = str(worktree_dir)

    if dry_run:
        LOG.info(
            "[dry-run] Would %s %s#%s in %s",
            "resume" if resume else "run",
            repo_cfg.repo,
            issue_number,
            worktree_dir,
        )
        return run_state

    ctx = _PipelineContext(
        config=config,
        repo_cfg=repo_cfg,
        gh=gh,
        agy=agy,
        state_store=state_store,
        worktree_dir=worktree_dir,
        run_state=run_state,
    )
    state_store.save_issue(run_state)
    gh.update_issue_labels(
        repo_cfg.repo,
        issue_number,
        add=[repo_cfg.in_progress_label],
        remove=[
            repo_cfg.trigger_label,
            repo_cfg.needs_human_label,
            repo_cfg.done_label,
            repo_cfg.plan_review_label,
            repo_cfg.plan_approved_label,
        ],
    )
    if not resume:
        gh.comment_on_issue(
            repo_cfg.repo,
            issue_number,
            (
                f"{BOT_MARKER}\n"
                f"Picked up issue #{issue_number} locally via `agy -p`.\n"
                "Pipeline: `to-spec` → `to-tickets` → stacked PRs with fresh-context "
                "`full-code-review` fix loop."
            ),
        )

    try:
        ensure_worktree(
            repo_root=repo_cfg.local_path,
            worktree_dir=worktree_dir,
            start_ref=repo_cfg.default_branch,
        )
        specced_issue, tickets = _resolve_tickets(ctx, issue, resume=resume)
        if repo_cfg.require_plan_approval and not resume:
            return _pause_for_plan_approval(
                ctx, issue=issue, total_tickets=len(tickets)
            )

        base_branch = repo_cfg.default_branch
        base_ref = f"origin/{base_branch}"
        in_stack_numbers = {int(t["number"]) for t in tickets}
        halt_info: _HaltInfo | None = None
        for idx, ticket in enumerate(tickets, start=1):
            halt_info, base_branch, base_ref = _execute_ticket_step(
                ctx,
                issue=issue,
                specced_issue=specced_issue,
                ticket=ticket,
                idx=idx,
                total_tickets=len(tickets),
                in_stack_numbers=in_stack_numbers,
                base_branch=base_branch,
                base_ref=base_ref,
                resume=resume,
            )
            if halt_info is not None:
                break

        if halt_info is None and repo_cfg.audit_stack:
            halt_info, _audit_score = _run_stack_audit(
                ctx, specced_issue=specced_issue, top_branch=base_branch
            )

        return _finalize_issue_run(
            ctx,
            issue=issue,
            total_tickets=len(tickets),
            halt_info=halt_info,
        )
    except Exception as exc:
        LOG.exception("Pipeline failed on %s#%s", repo_cfg.repo, issue_number)
        run_state.status = "failed"
        state_store.save_issue(run_state)
        try:
            gh.update_issue_labels(
                repo_cfg.repo,
                issue_number,
                add=[repo_cfg.needs_human_label],
                remove=[repo_cfg.in_progress_label],
            )
            gh.comment_on_issue(
                repo_cfg.repo,
                issue_number,
                (
                    f"{BOT_MARKER}\n"
                    f"@{issue.author} Automation hit an error and stopped safely:\n"
                    f"{_fenced_code_block(str(exc)[:1500])}"
                ),
            )
        except Exception:
            LOG.exception("Also failed to post error comment on GitHub")
        raise
