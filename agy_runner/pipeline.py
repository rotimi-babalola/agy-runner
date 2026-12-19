"""End-to-end orchestration: to-spec -> to-tickets -> stacked PRs -> review/fix loop -> PR Q&A."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

from .agy import AgyClient
from .config import RepoConfig, RunnerConfig
from .git_ops import (
    checkout_branch,
    checkout_existing_remote_branch,
    ensure_worktree,
    has_commits_ahead,
    has_uncommitted_changes,
    push_branch,
    remove_worktree,
    restack_branch,
    run_git,
    slugify,
)
from .github import GitHubClient, GitHubComment, GitHubPR
from .prompts import (
    FULL_REVIEW_SCHEMA,
    PR_CHAT_SCHEMA,
    TO_SPEC_SCHEMA,
    TO_TICKETS_SCHEMA,
    build_fix_review_prompt,
    build_full_review_prompt,
    build_implement_prompt,
    build_pr_chat_prompt,
    build_to_spec_prompt,
    build_to_tickets_prompt,
)
from .stack import (
    BOT_MARKER,
    STACK_END,
    STACK_START,
    finalize_completed_stack,
    issue_worktree_path,
    notify_macos,
    pr_worktree_path,
    reconcile_merged_stacks,
    render_stack_table,
    sync_stack_tables,
    upsert_stack_table,
)
from .state import IssueRunState, StackEntry, StateStore

LOG = logging.getLogger(__name__)
__all__ = [
    "BOT_MARKER",
    "STACK_END",
    "STACK_START",
    "handle_pr_comment",
    "matches_chat_trigger",
    "notify_macos",
    "parse_tickets_from_issue_comments",
    "reconcile_merged_stacks",
    "render_stack_table",
    "review_and_fix_pr",
    "run_issue_pipeline",
    "run_pr_review_only",
    "upsert_stack_table",
]


def matches_chat_trigger(body: str, trigger: str) -> bool:
    """Match trigger as a standalone token (won't misfire inside URLs or paths)."""
    pattern = rf"(?:^|\s){re.escape(trigger)}(?:\s|$|[:.,?!])"
    return bool(re.search(pattern, body, re.IGNORECASE))


def parse_tickets_from_issue_comments(
    comments: tuple[dict[str, Any], ...],
) -> list[dict[str, Any]]:
    """Recover ordered sub-tickets from the runner's previous summary comment."""
    pattern = re.compile(r"^\s*\d+\.\s+#(\d+)\s+[—-]\s+(.+?)\s*$")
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
                found.append(
                    {
                        "number": num,
                        "title": title,
                        "slug": slugify(title),
                    }
                )
        if found:
            return found
    return []


def _prepare_pr_worktree(
    *,
    config: RunnerConfig,
    repo_cfg: RepoConfig,
    pr: GitHubPR,
    state_store: StateStore,
) -> tuple[Path, tuple[IssueRunState, int] | None, int | None, int | None]:
    """Prepare an isolated detached-HEAD `pr-<N>` worktree and resolve stack metadata.

    PR operations always use their own `pr-<N>` worktree checked out in detached
    HEAD so they never collide with an `issue-<N>` worktree or a sibling PR chat.
    """
    stack_lookup = state_store.find_stack_for_pr(repo_cfg.repo, pr.number)
    parent_num: int | None = None
    sub_num: int | None = None
    if stack_lookup is not None:
        issue_state, stack_idx = stack_lookup
        parent_num = issue_state.parent_issue
        sub_num = issue_state.stack[stack_idx].sub_issue_number

    worktree_dir = pr_worktree_path(config, repo_cfg, pr.number)
    ensure_worktree(
        repo_root=repo_cfg.local_path,
        worktree_dir=worktree_dir,
        start_ref=repo_cfg.default_branch,
    )
    checkout_existing_remote_branch(
        worktree_dir=worktree_dir, branch_name=pr.head_ref, detach=True
    )
    return worktree_dir, stack_lookup, parent_num, sub_num


def _ensure_committed(worktree_dir: Path, fallback_message: str) -> None:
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
        review_res = agy.run_prompt(
            prompt=build_full_review_prompt(
                skills_dir=config.agy.skills_dir,
                repo=repo_cfg.repo,
                pr=pr,
                sub_issue_number=sub_issue_number or pr.number,
                parent_issue_number=parent_issue_number or pr.number,
                base_ref=base_ref,
                review_round=review_round,
            ),
            cwd=worktree_dir,
            json_schema=FULL_REVIEW_SCHEMA,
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
                f"<sub>Antigravity conversation: `{review_res.conversation_id or 'n/a'}`</sub>"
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
            )
            _ensure_committed(
                worktree_dir,
                f"fix: address round {review_round} code review findings for PR #{pr.number}",
            )
            push_branch(worktree_dir, pr.head_ref)

    return passed_review, last_score


def run_pr_review_only(
    *,
    config: RunnerConfig,
    repo_cfg: RepoConfig,
    pr_number: int,
    gh: GitHubClient,
    agy: AgyClient,
    state_store: StateStore,
) -> tuple[bool, int]:
    """Run the fresh-window review/fix loop on an already-open PR."""
    pr = gh.get_pr(repo_cfg.repo, pr_number)
    worktree_dir, _stack_lookup, parent_num, sub_num = _prepare_pr_worktree(
        config=config,
        repo_cfg=repo_cfg,
        pr=pr,
        state_store=state_store,
    )
    passed, score = review_and_fix_pr(
        config=config,
        repo_cfg=repo_cfg,
        pr=pr,
        worktree_dir=worktree_dir,
        base_ref=f"origin/{pr.base_ref}",
        sub_issue_number=sub_num,
        parent_issue_number=parent_num,
        gh=gh,
        agy=agy,
    )
    if passed and pr.is_draft:
        gh.mark_pr_ready(repo_cfg.repo, pr.number)
    if config.notify_macos:
        notify_macos(
            f"agy-runner: PR #{pr.number} review {'passed' if passed else 'needs input'}",
            f"Score: {score}/5 ({repo_cfg.repo})",
        )
    return passed, score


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

    state_store.save_issue(run_state)
    gh.update_issue_labels(
        repo_cfg.repo,
        issue_number,
        add=[repo_cfg.in_progress_label],
        remove=[repo_cfg.trigger_label, repo_cfg.needs_human_label],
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

        tickets: list[dict[str, Any]] = []
        specced_issue = issue

        if resume:
            tickets = list(run_state.tickets) or parse_tickets_from_issue_comments(
                issue.comments
            )
            if not tickets:
                raise RuntimeError(
                    f"Cannot resume {repo_cfg.repo}#{issue_number}: no saved sub-tickets "
                    "found in local state or issue comments. Run without `--resume` instead."
                )
            run_state.tickets = tickets
            state_store.save_issue(run_state)
            LOG.info(
                "Resuming %s#%s with %d sub-ticket(s) (skipping to-spec & to-tickets).",
                repo_cfg.repo,
                issue_number,
                len(tickets),
            )
        else:
            # 1. Phase 1: to-spec (updates parent issue in-place)
            LOG.info("Phase 1/3: Running `to-spec` for %s#%s", repo_cfg.repo, issue_number)
            spec_res = agy.run_prompt(
                prompt=build_to_spec_prompt(
                    skills_dir=config.agy.skills_dir,
                    repo=repo_cfg.repo,
                    issue=issue,
                ),
                cwd=worktree_dir,
                json_schema=TO_SPEC_SCHEMA,
            )
            LOG.info(
                "to-spec finished (conv=%s): %s",
                spec_res.conversation_id,
                (spec_res.structured_output or {}).get("summary", ""),
            )

            # Refresh parent issue body now that `to-spec` updated it.
            specced_issue = gh.get_issue(repo_cfg.repo, issue_number)

            # 2. Phase 2: to-tickets (auto-accepts recommended breakdown, creates sub-issues)
            LOG.info(
                "Phase 2/3: Running `to-tickets` for %s#%s", repo_cfg.repo, issue_number
            )
            tickets_res = agy.run_prompt(
                prompt=build_to_tickets_prompt(
                    skills_dir=config.agy.skills_dir,
                    repo=repo_cfg.repo,
                    parent_issue=specced_issue,
                ),
                cwd=worktree_dir,
                json_schema=TO_TICKETS_SCHEMA,
            )
            tickets_payload = tickets_res.structured_output or {}
            tickets = list(tickets_payload.get("tickets") or [])
            if not tickets:
                raise RuntimeError("`to-tickets` returned an empty tickets list.")

            run_state.tickets = tickets
            state_store.save_issue(run_state)

            ticket_lines = "\n".join(
                f"{i}. #{t['number']} — {t['title']}"
                for i, t in enumerate(tickets, start=1)
            )
            gh.comment_on_issue(
                repo_cfg.repo,
                issue_number,
                (
                    f"{BOT_MARKER}\n"
                    f"Spec updated and split into **{len(tickets)}** ordered sub-ticket(s):\n\n"
                    f"{ticket_lines}\n\n"
                    f"Rationale: {tickets_payload.get('rationale', '')}\n\n"
                    "Building them sequentially as a stacked PR chain now."
                ),
            )

        # 3. Phase 3: Sequential stacked PR implementation + fresh-context review/fix loop
        base_branch = repo_cfg.default_branch
        base_ref = f"origin/{base_branch}"
        halted_for_human = False

        for idx, ticket in enumerate(tickets, start=1):
            sub_num = int(ticket["number"])
            sub_title = str(ticket["title"])
            sub_slug = slugify(str(ticket.get("slug") or sub_title))
            branch_name = f"ai/issue-{issue_number}-{idx:02d}-{sub_slug}"

            # Check if this sub-ticket already has a PR (when resuming an interrupted run)
            existing_entry = next(
                (s for s in run_state.stack if s.sub_issue_number == sub_num),
                None,
            )
            pr: GitHubPR | None = None
            if existing_entry is not None:
                pr = gh.get_pr(repo_cfg.repo, existing_entry.pr_number)
                branch_name = pr.head_ref
            elif resume:
                pr = gh.find_pr_by_head(repo_cfg.repo, branch_name)

            pr_state = pr.state.upper() if pr is not None else None
            if pr is not None and pr_state == "MERGED":
                LOG.info(
                    "Phase 3/3 [%d/%d]: PR #%s for #%s is already merged — skipping.",
                    idx,
                    len(tickets),
                    pr.number,
                    sub_num,
                )
                if existing_entry is None:
                    run_state.stack.append(
                        StackEntry(
                            sub_issue_number=sub_num,
                            title=sub_title,
                            branch=pr.head_ref,
                            base_branch=pr.base_ref,
                            pr_number=pr.number,
                            pr_url=pr.url,
                            status="merged",
                        )
                    )
                    state_store.save_issue(run_state)
                elif existing_entry.status != "merged":
                    existing_entry.status = "merged"
                    state_store.save_issue(run_state)
                # Leave base_branch / base_ref unchanged: a merged PR is already landed
                # on the current base (avoiding stale deleted pr.base_ref values).
                continue

            if pr is not None and pr_state == "CLOSED":
                LOG.info(
                    "Phase 3/3 [%d/%d]: Previous PR #%s for #%s was closed without merging — recreating from %s.",
                    idx,
                    len(tickets),
                    pr.number,
                    sub_num,
                    base_branch,
                )
                if existing_entry is not None:
                    run_state.stack.remove(existing_entry)
                    state_store.save_issue(run_state)
                pr = None
                existing_entry = None
                branch_name = f"ai/issue-{issue_number}-{idx:02d}-{sub_slug}"

            if (
                pr is not None
                and pr_state == "OPEN"
                and not pr.is_draft
                and (existing_entry is None or existing_entry.status == "ready")
            ):
                LOG.info(
                    "Phase 3/3 [%d/%d]: PR #%s for #%s is already ready — skipping.",
                    idx,
                    len(tickets),
                    pr.number,
                    sub_num,
                )
                if existing_entry is None:
                    run_state.stack.append(
                        StackEntry(
                            sub_issue_number=sub_num,
                            title=sub_title,
                            branch=pr.head_ref,
                            base_branch=pr.base_ref,
                            pr_number=pr.number,
                            pr_url=pr.url,
                            status="ready",
                        )
                    )
                    state_store.save_issue(run_state)
                base_branch = pr.head_ref
                base_ref = f"origin/{base_branch}"
                continue

            if pr is not None:
                LOG.info(
                    "Phase 3/3 [%d/%d]: Resuming review on existing Draft PR #%s (%s)",
                    idx,
                    len(tickets),
                    pr.number,
                    pr.head_ref,
                )
                checkout_existing_remote_branch(
                    worktree_dir=worktree_dir, branch_name=pr.head_ref
                )
                stack_entry = existing_entry or StackEntry(
                    sub_issue_number=sub_num,
                    title=sub_title,
                    branch=pr.head_ref,
                    base_branch=pr.base_ref,
                    pr_number=pr.number,
                    pr_url=pr.url,
                    status="draft",
                )
                if existing_entry is None:
                    run_state.stack.append(stack_entry)
                    state_store.save_issue(run_state)
            else:
                LOG.info(
                    "Phase 3/3 [%d/%d]: Implementing #%s on %s (base: %s)",
                    idx,
                    len(tickets),
                    sub_num,
                    branch_name,
                    base_branch,
                )
                checkout_branch(
                    worktree_dir=worktree_dir,
                    branch_name=branch_name,
                    base_ref=base_ref,
                )

                # 3a. Implement sub-ticket in a fresh `agy -p` session
                agy.run_prompt(
                    prompt=build_implement_prompt(
                        skills_dir=config.agy.skills_dir,
                        repo=repo_cfg.repo,
                        parent_issue=specced_issue,
                        sub_issue_number=sub_num,
                        sub_issue_title=sub_title,
                        branch_name=branch_name,
                        base_branch=base_branch,
                        step_index=idx,
                        total_steps=len(tickets),
                    ),
                    cwd=worktree_dir,
                )
                _ensure_committed(
                    worktree_dir, f"feat: implement #{sub_num} ({sub_title})"
                )

                if not has_commits_ahead(worktree_dir, base_ref):
                    raise RuntimeError(
                        f"Implement step produced no commits for sub-ticket #{sub_num}."
                    )

                push_branch(worktree_dir, branch_name)

                # 3b. Open Draft PR targeting `base_branch`
                pr_body = (
                    f"Implements #{sub_num} (part of #{issue_number}).\n\n"
                    f"Ask me questions anytime by commenting `{repo_cfg.pr_chat_trigger} ...` on this PR."
                )
                pr = gh.create_draft_pr(
                    repo=repo_cfg.repo,
                    head=branch_name,
                    base=base_branch,
                    title=f"[{idx}/{len(tickets)}] {sub_title}",
                    body=pr_body,
                    labels=[repo_cfg.pr_label],
                )

                stack_entry = StackEntry(
                    sub_issue_number=sub_num,
                    title=sub_title,
                    branch=branch_name,
                    base_branch=base_branch,
                    pr_number=pr.number,
                    pr_url=pr.url,
                    status="draft",
                )
                run_state.stack.append(stack_entry)
                state_store.save_issue(run_state)
                sync_stack_tables(gh, repo_cfg.repo, issue_number, run_state.stack)

            # 3c. Fresh-context `full-code-review` -> fix -> re-review loop
            passed_review, last_score = review_and_fix_pr(
                config=config,
                repo_cfg=repo_cfg,
                pr=pr,
                worktree_dir=worktree_dir,
                base_ref=base_ref,
                sub_issue_number=sub_num,
                parent_issue_number=issue_number,
                gh=gh,
                agy=agy,
                on_score=lambda s: _record_score(stack_entry, s, run_state, state_store),
            )

            if passed_review:
                stack_entry.status = "ready"
                gh.mark_pr_ready(repo_cfg.repo, pr.number)
                sync_stack_tables(gh, repo_cfg.repo, issue_number, run_state.stack)
                state_store.save_issue(run_state)

                # Advance stack base only AFTER this PR is reviewed & fixed!
                base_branch = branch_name
                base_ref = f"origin/{branch_name}"
            else:
                stack_entry.status = "needs_human"
                halted_for_human = True
                gh.add_pr_label(repo_cfg.repo, pr.number, repo_cfg.needs_human_label)
                gh.comment_on_pr(
                    repo_cfg.repo,
                    pr.number,
                    (
                        f"{BOT_MARKER}\n"
                        f"@{issue.author} Review loop reached {config.max_review_rounds} rounds "
                        f"with score **{last_score}/5** (threshold: {config.min_passing_severity_score}/5).\n"
                        "Pausing the stack here so remaining sub-tickets aren't stacked on top of unresolved issues. "
                        f"Reply with `{repo_cfg.pr_chat_trigger} ...` to discuss or request targeted fixes."
                    ),
                )
                sync_stack_tables(gh, repo_cfg.repo, issue_number, run_state.stack)
                break

        # Finalize parent issue status + notify user
        stack_md = render_stack_table(
            parent_issue=issue_number, stack=run_state.stack
        )
        if halted_for_human:
            run_state.status = "needs_human"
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
                    f"@{issue.author} Paused stack — one PR still needs your eyes after "
                    f"{config.max_review_rounds} review rounds.\n\n{stack_md}"
                ),
            )
            LOG.info(
                "Paused %s#%s (status=needs_human): %d/%d stacked PR(s) created; awaiting human input.",
                repo_cfg.repo,
                issue_number,
                len(run_state.stack),
                len(tickets),
            )
            if config.notify_macos:
                notify_macos(
                    f"agy-runner: Needs input ({repo_cfg.repo}#{issue_number})",
                    "Review loop hit max rounds. Check PR comments.",
                )
        elif run_state.stack and all(
            entry.status == "merged" for entry in run_state.stack
        ):
            completed = finalize_completed_stack(
                config=config,
                repo_cfg=repo_cfg,
                gh=gh,
                state_store=state_store,
                issue_state=run_state,
                allowed_statuses=frozenset({"running"}),
            )
            if completed is not None:
                return completed
            run_state.status = "ready"
        else:
            run_state.status = "ready"
            gh.update_issue_labels(
                repo_cfg.repo,
                issue_number,
                add=[repo_cfg.done_label],
                remove=[repo_cfg.in_progress_label],
            )
            gh.comment_on_issue(
                repo_cfg.repo,
                issue_number,
                (
                    f"{BOT_MARKER}\n"
                    f"@{issue.author} All **{len(run_state.stack)}** stacked PR(s) passed "
                    f"`full-code-review` (≥ {config.min_passing_severity_score}/5) and are ready for you to test and merge!\n\n"
                    f"{stack_md}\n\n"
                    f"Ask questions or request tweaks on any PR by commenting `{repo_cfg.pr_chat_trigger} <your question>`."
                ),
            )
            pr_refs = ", ".join(f"#{entry.pr_number}" for entry in run_state.stack)
            LOG.info(
                "Finished %s#%s (status=ready): %d stacked PR(s) passed full-code-review and are ready to merge (%s).",
                repo_cfg.repo,
                issue_number,
                len(run_state.stack),
                pr_refs,
            )
            if config.notify_macos:
                notify_macos(
                    f"agy-runner: Ready to test ({repo_cfg.repo}#{issue_number})",
                    f"{len(run_state.stack)} stacked PR(s) passed full-code-review.",
                )

        state_store.save_issue(run_state)
        if config.cleanup_worktrees and not halted_for_human:
            remove_worktree(repo_cfg.local_path, worktree_dir)
        return run_state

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
                    f"```\n{str(exc)[:1500]}\n```"
                ),
            )
        except Exception:
            LOG.exception("Also failed to post error comment on GitHub")
        raise


def handle_pr_comment(
    *,
    config: RunnerConfig,
    repo_cfg: RepoConfig,
    pr: GitHubPR,
    comment: GitHubComment,
    gh: GitHubClient,
    agy: AgyClient,
    state_store: StateStore,
    dry_run: bool = False,
) -> None:
    """Answer an `@agy` question on a PR, or apply edits and restack downstream PRs."""
    if BOT_MARKER in comment.body:
        state_store.mark_comment_handled(repo_cfg.repo, comment.id)
        return
    if not config.is_author_allowed(comment.author):
        return
    if not matches_chat_trigger(comment.body, repo_cfg.pr_chat_trigger):
        return
    if state_store.is_comment_handled(repo_cfg.repo, comment.id):
        return

    LOG.info(
        "Handling %s comment %s on %s PR #%s",
        repo_cfg.pr_chat_trigger,
        comment.id,
        repo_cfg.repo,
        pr.number,
    )
    if dry_run:
        LOG.info("[dry-run] Would answer comment: %s", comment.body[:120])
        return

    worktree_dir, stack_lookup, parent_num, sub_num = _prepare_pr_worktree(
        config=config,
        repo_cfg=repo_cfg,
        pr=pr,
        state_store=state_store,
    )

    # Mark handled before running to avoid duplicate replies on slow turns.
    state_store.mark_comment_handled(repo_cfg.repo, comment.id)

    res = agy.run_prompt(
        prompt=build_pr_chat_prompt(
            repo=repo_cfg.repo,
            pr=pr,
            comment=comment,
            parent_issue_number=parent_num,
            sub_issue_number=sub_num,
        ),
        cwd=worktree_dir,
        json_schema=PR_CHAT_SCHEMA,
    )
    data = res.structured_output or {}
    action = str(data.get("action") or "answered")
    reply_md = str(data.get("reply_markdown") or res.response)

    restack_notes: list[str] = []
    pushed_edits = False
    if action == "edited":
        # Re-read stack status to avoid pushing/restacking over a live issue build.
        active_stack = (
            state_store.get_issue(repo_cfg.repo, stack_lookup[0].parent_issue)
            if stack_lookup is not None
            else None
        )
        if active_stack is not None and active_stack.status == "running":
            restack_notes.append(
                f"- Skipped pushing edits while issue #{active_stack.parent_issue} is still running; "
                f"re-run `{repo_cfg.pr_chat_trigger}` once the stack finishes."
            )
        else:
            _ensure_committed(
                worktree_dir,
                str(data.get("commit_summary") or f"chore: follow-up on PR #{pr.number}"),
            )
            push_branch(worktree_dir, pr.head_ref)
            pushed_edits = True

            # If this PR sits inside a tracked stack, rebase downstream PRs automatically.
            if stack_lookup is not None:
                issue_state, stack_idx = stack_lookup
                prev_branch = pr.head_ref
                for downstream in issue_state.stack[stack_idx + 1 :]:
                    ok = restack_branch(
                        worktree_dir=worktree_dir,
                        branch_name=downstream.branch,
                        onto_branch=prev_branch,
                    )
                    if ok:
                        restack_notes.append(
                            f"- Restacked PR #{downstream.pr_number} (`{downstream.branch}`) cleanly onto `{prev_branch}`."
                        )
                        prev_branch = downstream.branch
                    else:
                        restack_notes.append(
                            f"- **Rebase conflict** restacking PR #{downstream.pr_number} (`{downstream.branch}`) onto `{prev_branch}` — please resolve manually."
                        )
                        break

    footer = ""
    if restack_notes:
        footer = "\n\n**Stack updates:**\n" + "\n".join(restack_notes)

    gh.comment_on_pr(
        repo_cfg.repo,
        pr.number,
        (
            f"{BOT_MARKER}\n"
            f"{reply_md}{footer}\n\n"
            f"<sub>Antigravity conversation: `{res.conversation_id or 'n/a'}`</sub>"
        ),
    )
    if config.notify_macos:
        notify_macos(
            f"agy-runner: Replied on {repo_cfg.repo} PR #{pr.number}",
            "Changes pushed." if pushed_edits else "Answered your question.",
        )
