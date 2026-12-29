"""Unit tests for post-merge stack reconciliation, worktree cleanup, and resume edge cases."""

from __future__ import annotations

import logging
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import MagicMock, call, patch

from agy_runner.agy import AgyResult
from agy_runner.config import AgyConfig, RepoConfig, RunnerConfig
from agy_runner.git_ops import checkout_branch, ensure_worktree, push_branch
from agy_runner.github import GitHubError, GitHubIssue, GitHubPR
from agy_runner.pipeline import run_issue_pipeline
from agy_runner.stack import (
    BOT_MARKER,
    cleanup_issue_worktrees,
    reconcile_merged_stacks,
)
from agy_runner.state import IssueRunState, StackEntry, StateStore
from agy_runner.watcher import ParallelWatcher, poll_once


class TestPostMergeCompletion(unittest.TestCase):
    def _make_config(self, tmp: Path) -> tuple[RunnerConfig, RepoConfig]:
        repo_cfg = RepoConfig(repo="alice/app", local_path=tmp)
        cfg = RunnerConfig(
            allowed_authors=("alice",),
            repos=(repo_cfg,),
            agy=AgyConfig(skills_dir=tmp),
            data_dir=tmp / "data",
            notify_macos=False,
        )
        return cfg, repo_cfg

    @patch("agy_runner.stack.remove_worktree", return_value=True)
    def test_reconcile_tracks_partial_merge_then_completes_closes_and_cleans_worktrees(
        self, mock_remove_wt: MagicMock
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            cfg, repo_cfg = self._make_config(tmp)
            store = StateStore(tmp / "state.json")

            issue_wt = cfg.data_dir / "worktrees" / "alice__app" / "issue-10"
            pr50_wt = cfg.data_dir / "worktrees" / "alice__app" / "pr-50"
            issue_wt.mkdir(parents=True)
            pr50_wt.mkdir(parents=True)

            store.save_issue(
                IssueRunState(
                    repo="alice/app",
                    parent_issue=10,
                    status="ready",
                    worktree_path=str(issue_wt),
                    tickets=[
                        {"number": 11, "title": "Slice 1"},
                        {"number": 12, "title": "Slice 2"},
                    ],
                    stack=[
                        StackEntry(11, "Slice 1", "ai/issue-10-01", "main", 50, "https://x/50", "ready", 5),
                        StackEntry(12, "Slice 2", "ai/issue-10-02", "ai/issue-10-01", 51, "https://x/51", "ready", 4),
                    ],
                )
            )

            gh = MagicMock()

            # 1. Both PRs still open -> zero extra gh.get_pr calls.
            res1 = reconcile_merged_stacks(
                config=cfg,
                repo_cfg=repo_cfg,
                gh=gh,
                state_store=store,
                open_pr_numbers={50, 51},
            )
            self.assertEqual(res1, [])
            gh.get_pr.assert_not_called()
            gh.close_issue.assert_not_called()

            # 2. PR #50 merged while PR #51 stays open -> marks #50 merged & syncs #51 table.
            pr50_merged = GitHubPR(50, "PR 50", "body", "https://x/50", "ai/issue-10-01", "main", False, "MERGED")
            pr51_open = GitHubPR(51, "PR 51", "body", "https://x/51", "ai/issue-10-02", "ai/issue-10-01", False, "OPEN")
            gh.get_pr.side_effect = lambda _repo, num: pr50_merged if num == 50 else pr51_open

            with self.assertLogs("agy_runner.stack", level="INFO") as cm_partial:
                res2 = reconcile_merged_stacks(
                    config=cfg,
                    repo_cfg=repo_cfg,
                    gh=gh,
                    state_store=store,
                    open_pr_numbers={51},
                )
            self.assertEqual(res2, [])
            self.assertTrue(any("Detected merged PR #50" in line for line in cm_partial.output))
            gh.close_issue.assert_called_once_with("alice/app", 11, reason="completed")
            mock_remove_wt.assert_not_called()
            gh.update_pr_body.assert_called_once()
            self.assertIn("| merged |", gh.update_pr_body.call_args.args[2])

            mid_state = store.get_issue("alice/app", 10)
            assert mid_state is not None
            self.assertEqual(mid_state.status, "ready")
            self.assertEqual(mid_state.stack[0].status, "merged")
            self.assertTrue(mid_state.stack[0].sub_issue_closed)
            self.assertEqual(mid_state.stack[1].status, "ready")
            self.assertFalse(mid_state.stack[1].sub_issue_closed)

            # 3. PR #51 merged -> completes issue, closes #12 and #10 (not #11 again), comments, cleans up worktrees.
            gh.reset_mock()
            pr51_merged = GitHubPR(51, "PR 51", "body", "https://x/51", "ai/issue-10-02", "main", False, "MERGED")
            gh.get_pr.side_effect = lambda _repo, num: pr51_merged

            with self.assertLogs("agy_runner.stack", level="INFO") as cm_done:
                res3 = reconcile_merged_stacks(
                    config=cfg,
                    repo_cfg=repo_cfg,
                    gh=gh,
                    state_store=store,
                    open_pr_numbers=set(),
                )
            self.assertEqual(len(res3), 1)
            self.assertEqual(res3[0].status, "completed")
            self.assertTrue(all(e.sub_issue_closed for e in res3[0].stack))
            gh.get_pr.assert_called_once_with("alice/app", 51)
            self.assertEqual(
                gh.close_issue.call_args_list,
                [
                    call("alice/app", 12, reason="completed"),
                    call("alice/app", 10, reason="completed"),
                ],
            )
            gh.comment_on_issue.assert_called_once()
            comment_body = gh.comment_on_issue.call_args.args[2]
            self.assertIn(BOT_MARKER, comment_body)
            self.assertIn("automation complete", comment_body)
            self.assertEqual(comment_body.count("| merged |"), 2)
            gh.update_issue_labels.assert_called_once_with(
                "alice/app",
                10,
                remove=["ai-ready-for-review", "ai-in-progress", "ai-needs-human"],
            )
            removed_paths = {call.args[1] for call in mock_remove_wt.call_args_list}
            self.assertEqual(removed_paths, {issue_wt, pr50_wt})
            self.assertTrue(
                any("Automation complete for alice/app#10" in line for line in cm_done.output)
            )

            # 4. Subsequent poll ticks ignore already-completed issues.
            gh.reset_mock()
            res4 = reconcile_merged_stacks(
                config=cfg,
                repo_cfg=repo_cfg,
                gh=gh,
                state_store=store,
                open_pr_numbers=set(),
            )
            self.assertEqual(res4, [])
            gh.get_pr.assert_not_called()

    @patch("agy_runner.stack.remove_worktree", return_value=True)
    def test_reconcile_syncs_sibling_table_when_pr_closed_unmerged(
        self, mock_remove_wt: MagicMock
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            cfg, repo_cfg = self._make_config(tmp)
            store = StateStore(tmp / "state.json")

            store.save_issue(
                IssueRunState(
                    repo="alice/app",
                    parent_issue=10,
                    status="ready",
                    tickets=[{"number": 11, "title": "Slice 1"}, {"number": 12, "title": "Slice 2"}],
                    stack=[
                        StackEntry(11, "Slice 1", "b1", "main", 50, "https://x/50", "ready", 5),
                        StackEntry(12, "Slice 2", "b2", "b1", 51, "https://x/51", "ready", 5),
                    ],
                )
            )

            gh = MagicMock()
            pr50_closed = GitHubPR(50, "PR 50", "body", "https://x/50", "b1", "main", False, "CLOSED")
            pr51_open = GitHubPR(51, "PR 51", "body", "https://x/51", "b2", "b1", False, "OPEN")
            gh.get_pr.side_effect = lambda _repo, num: pr50_closed if num == 50 else pr51_open

            res = reconcile_merged_stacks(
                config=cfg,
                repo_cfg=repo_cfg,
                gh=gh,
                state_store=store,
                open_pr_numbers={51},
            )
            self.assertEqual(res, [])
            gh.update_pr_body.assert_called_once()
            self.assertIn("| closed |", gh.update_pr_body.call_args.args[2])
            mock_remove_wt.assert_not_called()

    @patch("agy_runner.stack.remove_worktree", return_value=True)
    def test_reconcile_closed_unmerged_stack_cleans_up_without_closing_issue(
        self, mock_remove_wt: MagicMock
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            cfg, repo_cfg = self._make_config(tmp)
            store = StateStore(tmp / "state.json")

            issue_wt = cfg.data_dir / "worktrees" / "alice__app" / "issue-10"
            issue_wt.mkdir(parents=True)
            store.save_issue(
                IssueRunState(
                    repo="alice/app",
                    parent_issue=10,
                    status="ready",
                    worktree_path=str(issue_wt),
                    tickets=[{"number": 11, "title": "Slice 1"}, {"number": 12, "title": "Slice 2"}],
                    stack=[
                        StackEntry(11, "Slice 1", "b1", "main", 50, "https://x/50", "ready", 5),
                        StackEntry(12, "Slice 2", "b2", "b1", 51, "https://x/51", "ready", 5),
                    ],
                )
            )

            gh = MagicMock()
            gh.get_pr.side_effect = lambda _repo, num: GitHubPR(
                num, f"PR {num}", "body", f"https://x/{num}", f"b{num}", "main", False,
                "MERGED" if num == 50 else "CLOSED",
            )

            res = reconcile_merged_stacks(
                config=cfg,
                repo_cfg=repo_cfg,
                gh=gh,
                state_store=store,
                open_pr_numbers=set(),
            )
            self.assertEqual(len(res), 1)
            self.assertEqual(res[0].status, "closed")
            gh.close_issue.assert_called_once_with("alice/app", 11, reason="completed")
            self.assertTrue(res[0].stack[0].sub_issue_closed)
            self.assertFalse(res[0].stack[1].sub_issue_closed)
            gh.comment_on_issue.assert_not_called()
            mock_remove_wt.assert_called_once_with(repo_cfg.local_path, issue_wt)

    @patch("agy_runner.stack.remove_worktree", return_value=True)
    def test_reconcile_partial_needs_human_stack_does_not_close_parent_issue(
        self, mock_remove_wt: MagicMock
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            cfg, repo_cfg = self._make_config(tmp)
            store = StateStore(tmp / "state.json")

            store.save_issue(
                IssueRunState(
                    repo="alice/app",
                    parent_issue=10,
                    status="needs_human",
                    tickets=[{"number": 11, "title": "Slice 1"}, {"number": 12, "title": "Slice 2"}],
                    stack=[
                        StackEntry(11, "Slice 1", "b1", "main", 50, "https://x/50", "needs_human", 2),
                    ],
                )
            )

            gh = MagicMock()
            gh.get_pr.return_value = GitHubPR(50, "PR 50", "body", "https://x/50", "b1", "main", False, "MERGED")

            res = reconcile_merged_stacks(
                config=cfg,
                repo_cfg=repo_cfg,
                gh=gh,
                state_store=store,
                open_pr_numbers=set(),
            )
            self.assertEqual(res, [])
            saved = store.get_issue("alice/app", 10)
            assert saved is not None
            self.assertEqual(saved.status, "needs_human")
            self.assertEqual(saved.stack[0].status, "merged")
            self.assertTrue(saved.stack[0].sub_issue_closed)
            gh.close_issue.assert_called_once_with("alice/app", 11, reason="completed")
            mock_remove_wt.assert_not_called()

    @patch("agy_runner.stack.remove_worktree", return_value=True)
    def test_reconcile_retries_after_github_finalization_failure_and_ignores_label_error(
        self, mock_remove_wt: MagicMock
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            cfg, repo_cfg = self._make_config(tmp)
            store = StateStore(tmp / "state.json")

            issue_wt = cfg.data_dir / "worktrees" / "alice__app" / "issue-10"
            issue_wt.mkdir(parents=True)
            store.save_issue(
                IssueRunState(
                    repo="alice/app",
                    parent_issue=10,
                    status="ready",
                    worktree_path=str(issue_wt),
                    tickets=[{"number": 11, "title": "Slice 1"}],
                    stack=[
                        StackEntry(11, "Slice 1", "b1", "main", 50, "https://x/50", "ready", 5),
                    ],
                )
            )

            gh = MagicMock()
            gh.get_pr.return_value = GitHubPR(50, "PR 50", "body", "https://x/50", "b1", "main", False, "MERGED")
            gh.close_issue.side_effect = GitHubError("transient 502")

            # 1. First poll fails to close issue -> logs concise WARNING (no traceback),
            #    persists PR merged status, keeps issue ready.
            with self.assertLogs("agy_runner.stack", level="WARNING") as cm_err:
                res1 = reconcile_merged_stacks(
                    config=cfg,
                    repo_cfg=repo_cfg,
                    gh=gh,
                    state_store=store,
                    open_pr_numbers=set(),
                )
            self.assertEqual(res1, [])
            self.assertTrue(
                any("Failed finalizing merged stack" in line for line in cm_err.output)
            )
            self.assertTrue(
                all(
                    rec.levelno == logging.WARNING and rec.exc_info is None
                    for rec in cm_err.records
                )
            )
            mid = store.get_issue("alice/app", 10)
            assert mid is not None
            self.assertEqual(mid.status, "ready")
            self.assertEqual(mid.stack[0].status, "merged")
            self.assertFalse(mid.stack[0].sub_issue_closed)
            mock_remove_wt.assert_not_called()

            # 2. Second poll succeeds even if removing labels raises; zero redundant get_pr calls.
            gh.reset_mock()
            gh.close_issue.side_effect = None
            gh.update_issue_labels.side_effect = GitHubError("missing label")
            with self.assertLogs("agy_runner.stack", level="WARNING") as cm_warn:
                res2 = reconcile_merged_stacks(
                    config=cfg,
                    repo_cfg=repo_cfg,
                    gh=gh,
                    state_store=store,
                    open_pr_numbers=set(),
                )
            self.assertEqual(len(res2), 1)
            self.assertEqual(res2[0].status, "completed")
            self.assertTrue(res2[0].stack[0].sub_issue_closed)
            self.assertTrue(any("Failed removing runner labels" in line for line in cm_warn.output))
            gh.get_pr.assert_not_called()
            self.assertEqual(
                gh.close_issue.call_args_list,
                [
                    call("alice/app", 11, reason="completed"),
                    call("alice/app", 10, reason="completed"),
                ],
            )
            mock_remove_wt.assert_called_once_with(repo_cfg.local_path, issue_wt)

    @patch("agy_runner.stack.remove_worktree", return_value=True)
    def test_reconcile_skips_busy_issues_and_does_not_clobber_concurrent_resume(
        self, mock_remove_wt: MagicMock
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            cfg, repo_cfg = self._make_config(tmp)
            store = StateStore(tmp / "state.json")

            issue_wt = cfg.data_dir / "worktrees" / "alice__app" / "issue-10"
            issue_wt.mkdir(parents=True)
            store.save_issue(
                IssueRunState(
                    repo="alice/app",
                    parent_issue=10,
                    status="ready",
                    worktree_path=str(issue_wt),
                    tickets=[{"number": 11, "title": "Slice 1"}],
                    stack=[
                        StackEntry(11, "Slice 1", "b1", "main", 50, "https://x/50", "ready", 5),
                    ],
                )
            )

            # 1. Explicit skip_parent_issues skips without calling GitHub.
            gh = MagicMock()
            res_skip = reconcile_merged_stacks(
                config=cfg,
                repo_cfg=repo_cfg,
                gh=gh,
                state_store=store,
                open_pr_numbers=set(),
                skip_parent_issues={10},
            )
            self.assertEqual(res_skip, [])
            gh.get_pr.assert_not_called()

            # 2. Simulate concurrent --resume switching status to "running" during gh.get_pr().
            def _get_pr_while_resume_starts(_repo: str, _num: int) -> GitHubPR:
                concurrent = store.get_issue("alice/app", 10)
                assert concurrent is not None
                concurrent.status = "running"
                concurrent.stack.append(
                    StackEntry(12, "Slice 2", "b2", "main", 51, "https://x/51", "draft")
                )
                store.save_issue(concurrent)
                return GitHubPR(50, "PR 50", "body", "https://x/50", "b1", "main", False, "MERGED")

            gh.get_pr.side_effect = _get_pr_while_resume_starts
            res_race = reconcile_merged_stacks(
                config=cfg,
                repo_cfg=repo_cfg,
                gh=gh,
                state_store=store,
                open_pr_numbers=set(),
            )
            self.assertEqual(res_race, [])
            gh.close_issue.assert_not_called()
            mock_remove_wt.assert_not_called()
            saved = store.get_issue("alice/app", 10)
            assert saved is not None
            self.assertEqual(saved.status, "running")
            self.assertEqual(len(saved.stack), 2)

    @patch("agy_runner.stack.remove_worktree", return_value=False)
    def test_cleanup_issue_worktrees_only_counts_successful_removals(
        self, mock_remove_wt: MagicMock
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            cfg, repo_cfg = self._make_config(tmp)
            issue_wt = cfg.data_dir / "worktrees" / "alice__app" / "issue-10"
            issue_wt.mkdir(parents=True)
            state = IssueRunState(
                repo="alice/app",
                parent_issue=10,
                status="ready",
                worktree_path=str(issue_wt),
                stack=[StackEntry(11, "Slice 1", "b1", "main", 50, "https://x/50", "merged", 5)],
            )
            removed = cleanup_issue_worktrees(cfg, repo_cfg, state)
            self.assertEqual(removed, 0)
            mock_remove_wt.assert_called_once_with(repo_cfg.local_path, issue_wt)

    @patch("agy_runner.stack.remove_worktree", return_value=True)
    def test_poll_once_detects_merged_stack_and_dry_run_is_readonly(
        self, mock_remove_wt: MagicMock
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            cfg, repo_cfg = self._make_config(tmp)
            store = StateStore(tmp / "state.json")

            issue_wt = cfg.data_dir / "worktrees" / "alice__app" / "issue-10"
            issue_wt.mkdir(parents=True)
            store.save_issue(
                IssueRunState(
                    repo="alice/app",
                    parent_issue=10,
                    status="ready",
                    worktree_path=str(issue_wt),
                    tickets=[{"number": 11, "title": "Slice 1"}],
                    stack=[
                        StackEntry(11, "Slice 1", "b1", "main", 50, "https://x/50", "ready", 5),
                    ],
                )
            )

            gh = MagicMock()
            gh.list_open_prs_by_label.return_value = []
            gh.list_labeled_issues.return_value = []
            gh.get_pr.return_value = GitHubPR(50, "PR 50", "body", "https://x/50", "b1", "main", False, "MERGED")

            # Dry-run should not mutate state, GitHub, or worktrees.
            poll_once(config=cfg, gh=gh, agy=MagicMock(), state_store=store, dry_run=True)
            gh.close_issue.assert_not_called()
            mock_remove_wt.assert_not_called()
            saved_dry = store.get_issue("alice/app", 10)
            assert saved_dry is not None
            self.assertEqual(saved_dry.status, "ready")

            # Real poll_once completes and closes sub-ticket and parent issue.
            poll_once(config=cfg, gh=gh, agy=MagicMock(), state_store=store, dry_run=False)
            self.assertEqual(
                gh.close_issue.call_args_list,
                [
                    call("alice/app", 11, reason="completed"),
                    call("alice/app", 10, reason="completed"),
                ],
            )
            mock_remove_wt.assert_called_once_with(repo_cfg.local_path, issue_wt)
            saved_done = store.get_issue("alice/app", 10)
            assert saved_done is not None
            self.assertEqual(saved_done.status, "completed")

    def test_watcher_busy_parent_issues_tracks_chats_and_active_issues(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            cfg, _repo_cfg = self._make_config(tmp)
            store = StateStore(tmp / "state.json")
            watcher = ParallelWatcher(
                config=cfg, gh=MagicMock(), agy=MagicMock(), state_store=store
            )
            release = threading.Event()
            started = threading.Barrier(3, timeout=5)
            try:
                watcher._chats.try_submit(
                    "alice/app#stack-10",
                    lambda: (started.wait(), release.wait(timeout=5)),
                    meta=("alice/app", 10),
                )
                watcher._issues.try_submit(
                    "alice/app",
                    lambda: (started.wait(), release.wait(timeout=5)),
                    meta=("alice/app", 22),
                )
                started.wait()
                self.assertEqual(watcher._busy_parent_issues("alice/app"), {10, 22})
                self.assertEqual(watcher._busy_parent_issues("alice/other"), set())
            finally:
                release.set()
                watcher.shutdown()

    @patch("agy_runner.pipeline.push_branch")
    @patch("agy_runner.pipeline.has_commits_ahead", return_value=True)
    @patch("agy_runner.pr_gates.has_uncommitted_changes", return_value=False)
    @patch("agy_runner.pipeline.checkout_branch")
    @patch("agy_runner.pipeline.ensure_worktree")
    def test_resume_skips_merged_prs_without_trusting_stale_deleted_base_ref(
        self,
        _mock_wt: MagicMock,
        mock_checkout: MagicMock,
        _mock_uncommitted: MagicMock,
        _mock_ahead: MagicMock,
        _mock_push: MagicMock,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            cfg, repo_cfg = self._make_config(tmp)
            store = StateStore(tmp / "state.json")

            # 3-PR stack: PR #50 merged into main, PR #51 merged into PR #50's now-deleted branch!
            store.save_issue(
                IssueRunState(
                    repo="alice/app",
                    parent_issue=10,
                    status="needs_human",
                    tickets=[
                        {"number": 11, "title": "Slice 1", "slug": "slice-1"},
                        {"number": 12, "title": "Slice 2", "slug": "slice-2"},
                        {"number": 13, "title": "Slice 3", "slug": "slice-3"},
                    ],
                    stack=[
                        StackEntry(11, "Slice 1", "ai/issue-10-01-slice-1", "main", 50, "https://x/50", "merged", 4),
                        StackEntry(12, "Slice 2", "ai/issue-10-02-slice-2", "ai/issue-10-01-slice-1", 51, "https://x/51", "merged", 4),
                    ],
                )
            )

            gh = MagicMock()
            gh.get_issue.return_value = GitHubIssue(
                number=10,
                title="Add exports",
                body="Spec",
                url="https://github.com/alice/app/issues/10",
                author="alice",
                labels=("ai-needs-human",),
            )
            pr50 = GitHubPR(50, "[1/3] Slice 1", "body", "https://x/50", "ai/issue-10-01-slice-1", "main", False, "MERGED")
            pr51 = GitHubPR(51, "[2/3] Slice 2", "body", "https://x/51", "ai/issue-10-02-slice-2", "ai/issue-10-01-slice-1", False, "MERGED")
            pr52 = GitHubPR(52, "[3/3] Slice 3", "body", "https://x/52", "ai/issue-10-03-slice-3", "main", True, "OPEN")
            gh.get_pr.side_effect = lambda _repo, num: {50: pr50, 51: pr51, 52: pr52}[num]
            gh.find_pr_by_head.return_value = None
            gh.create_draft_pr.return_value = pr52

            agy = MagicMock()
            agy.run_prompt.side_effect = [
                AgyResult("impl3", None, "c1", 1.0, {}),
                AgyResult("r1", {"overall_score": 5, "merged_verdict": "Pass", "blocking_summary": "None", "review_markdown": "Clean"}, "c2", 1.0, {}),
            ]

            with self.assertLogs("agy_runner.pipeline", level="INFO") as cm:
                result = run_issue_pipeline(
                    config=cfg,
                    repo_cfg=repo_cfg,
                    issue_number=10,
                    gh=gh,
                    agy=agy,
                    state_store=store,
                    resume=True,
                )

            self.assertEqual(result.status, "ready")
            # Ticket #13 must branch off origin/main, NOT PR #51's stale deleted base_ref!
            self.assertEqual(mock_checkout.call_args.kwargs["base_ref"], "origin/main")
            self.assertTrue(
                any("Finished alice/app#10 (status=ready)" in line for line in cm.output)
            )

    @patch("agy_runner.pipeline.push_branch")
    @patch("agy_runner.pipeline.has_commits_ahead", return_value=True)
    @patch("agy_runner.pr_gates.has_uncommitted_changes", return_value=False)
    @patch("agy_runner.pipeline.checkout_branch")
    @patch("agy_runner.pipeline.ensure_worktree")
    def test_resume_recreates_closed_unmerged_pr_instead_of_treating_it_as_ready(
        self,
        _mock_wt: MagicMock,
        mock_checkout: MagicMock,
        _mock_uncommitted: MagicMock,
        _mock_ahead: MagicMock,
        _mock_push: MagicMock,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            cfg, repo_cfg = self._make_config(tmp)
            store = StateStore(tmp / "state.json")

            store.save_issue(
                IssueRunState(
                    repo="alice/app",
                    parent_issue=10,
                    status="needs_human",
                    tickets=[{"number": 11, "title": "Slice 1", "slug": "slice-1"}],
                    stack=[
                        StackEntry(11, "Slice 1", "ai/issue-10-01-slice-1", "main", 50, "https://x/50", "ready", 5),
                    ],
                )
            )

            gh = MagicMock()
            gh.get_issue.return_value = GitHubIssue(
                number=10,
                title="Add exports",
                body="Spec",
                url="https://github.com/alice/app/issues/10",
                author="alice",
                labels=("ai-needs-human",),
            )
            pr50_closed = GitHubPR(50, "[1/1] Slice 1", "body", "https://x/50", "ai/issue-10-01-slice-1", "main", False, "CLOSED")
            pr51_new = GitHubPR(51, "[1/1] Slice 1", "body", "https://x/51", "ai/issue-10-01-slice-1", "main", True, "OPEN")
            gh.get_pr.side_effect = lambda _repo, num: pr50_closed if num == 50 else pr51_new
            gh.create_draft_pr.return_value = pr51_new

            agy = MagicMock()
            agy.run_prompt.side_effect = [
                AgyResult("impl1", None, "c1", 1.0, {}),
                AgyResult("r1", {"overall_score": 5, "merged_verdict": "Pass", "blocking_summary": "None", "review_markdown": "Clean"}, "c2", 1.0, {}),
            ]

            result = run_issue_pipeline(
                config=cfg,
                repo_cfg=repo_cfg,
                issue_number=10,
                gh=gh,
                agy=agy,
                state_store=store,
                resume=True,
            )

            self.assertEqual(result.status, "ready")
            self.assertEqual([e.pr_number for e in result.stack], [51])
            mock_checkout.assert_called_once()
            self.assertEqual(mock_checkout.call_args.kwargs["base_ref"], "origin/main")
            gh.create_draft_pr.assert_called_once()

    @patch("agy_runner.stack.remove_worktree", return_value=True)
    @patch("agy_runner.pipeline.ensure_worktree")
    def test_resume_when_all_prs_already_merged_finalizes_issue_as_completed(
        self,
        _mock_wt: MagicMock,
        mock_remove_wt: MagicMock,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            cfg, repo_cfg = self._make_config(tmp)
            store = StateStore(tmp / "state.json")

            issue_wt = cfg.data_dir / "worktrees" / "alice__app" / "issue-10"
            issue_wt.mkdir(parents=True)
            store.save_issue(
                IssueRunState(
                    repo="alice/app",
                    parent_issue=10,
                    status="needs_human",
                    worktree_path=str(issue_wt),
                    tickets=[{"number": 11, "title": "Slice 1", "slug": "slice-1"}],
                    stack=[
                        StackEntry(11, "Slice 1", "ai/issue-10-01-slice-1", "main", 50, "https://x/50", "ready", 5),
                    ],
                )
            )

            gh = MagicMock()
            gh.get_issue.return_value = GitHubIssue(
                number=10,
                title="Add exports",
                body="Spec",
                url="https://github.com/alice/app/issues/10",
                author="alice",
                labels=("ai-needs-human",),
            )
            gh.get_pr.return_value = GitHubPR(
                50, "[1/1] Slice 1", "body", "https://x/50", "ai/issue-10-01-slice-1", "main", False, "MERGED"
            )

            result = run_issue_pipeline(
                config=cfg,
                repo_cfg=repo_cfg,
                issue_number=10,
                gh=gh,
                agy=MagicMock(),
                state_store=store,
                resume=True,
            )

            self.assertEqual(result.status, "completed")
            self.assertEqual(
                gh.close_issue.call_args_list,
                [
                    call("alice/app", 11, reason="completed"),
                    call("alice/app", 10, reason="completed"),
                ],
            )
            mock_remove_wt.assert_called_once_with(repo_cfg.local_path, issue_wt)

    @patch("agy_runner.pipeline.ensure_worktree")
    def test_resume_all_merged_finalization_failure_marks_needs_human_not_ready(
        self, _mock_wt: MagicMock
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            cfg, repo_cfg = self._make_config(tmp)
            store = StateStore(tmp / "state.json")
            store.save_issue(
                IssueRunState(
                    repo="alice/app",
                    parent_issue=10,
                    status="needs_human",
                    tickets=[{"number": 11, "title": "Slice 1", "slug": "slice-1"}],
                    stack=[
                        StackEntry(11, "Slice 1", "ai/issue-10-01-slice-1", "main", 50, "https://x/50", "ready", 5),
                    ],
                )
            )
            gh = MagicMock()
            gh.get_issue.return_value = GitHubIssue(
                10, "Add exports", "Spec", "https://x/10", "alice", ("ai-needs-human",)
            )
            gh.get_pr.return_value = GitHubPR(
                50, "[1/1] Slice 1", "body", "https://x/50", "ai/issue-10-01-slice-1", "main", False, "MERGED"
            )
            gh.close_issue.side_effect = GitHubError("transient 502")

            with self.assertLogs("agy_runner.pipeline", level="WARNING"):
                result = run_issue_pipeline(
                    config=cfg,
                    repo_cfg=repo_cfg,
                    issue_number=10,
                    gh=gh,
                    agy=MagicMock(),
                    state_store=store,
                    resume=True,
                )

            self.assertEqual(result.status, "needs_human")
            gh.update_issue_labels.assert_any_call(
                "alice/app",
                10,
                add=["ai-needs-human"],
                remove=["ai-in-progress"],
            )

    def test_resume_recreates_closed_unmerged_pr_pushes_over_existing_remote_branch(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            remote = tmp / "remote.git"
            repo = tmp / "repo"
            subprocess.run(["git", "init", "--bare", str(remote)], check=True, capture_output=True)
            subprocess.run(["git", "init", "-b", "main", str(repo)], check=True, capture_output=True)
            subprocess.run(["git", "config", "user.email", "alice@example.com"], cwd=repo, check=True)
            subprocess.run(["git", "config", "user.name", "Alice"], cwd=repo, check=True)
            (repo / "base.txt").write_text("v1\n", encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "remote", "add", "origin", str(remote)], cwd=repo, check=True)
            subprocess.run(["git", "push", "-u", "origin", "main"], cwd=repo, check=True, capture_output=True)

            repo_cfg = RepoConfig(repo="alice/app", local_path=repo)
            cfg = RunnerConfig(
                allowed_authors=("alice",),
                repos=(repo_cfg,),
                agy=AgyConfig(skills_dir=tmp),
                data_dir=tmp / "data",
                notify_macos=False,
            )
            store = StateStore(tmp / "state.json")

            # Push an old branch for the closed PR #50 so origin/ai/issue-10-01-slice-1 already exists!
            issue_wt = cfg.data_dir / "worktrees" / "alice__app" / "issue-10"
            ensure_worktree(repo_root=repo, worktree_dir=issue_wt, start_ref="main")
            checkout_branch(worktree_dir=issue_wt, branch_name="ai/issue-10-01-slice-1", base_ref="origin/main")
            (issue_wt / "old.txt").write_text("closed pr attempt\n", encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=issue_wt, check=True)
            subprocess.run(["git", "commit", "-m", "old attempt"], cwd=issue_wt, check=True, capture_output=True)
            push_branch(issue_wt, "ai/issue-10-01-slice-1")

            store.save_issue(
                IssueRunState(
                    repo="alice/app",
                    parent_issue=10,
                    status="needs_human",
                    worktree_path=str(issue_wt),
                    tickets=[{"number": 11, "title": "Slice 1", "slug": "slice-1"}],
                    stack=[
                        StackEntry(11, "Slice 1", "ai/issue-10-01-slice-1", "main", 50, "https://x/50", "ready", 5),
                    ],
                )
            )

            gh = MagicMock()
            gh.get_issue.return_value = GitHubIssue(
                10, "Add exports", "Spec", "https://x/10", "alice", ("ai-needs-human",)
            )
            pr50_closed = GitHubPR(
                50, "[1/1] Slice 1", "body", "https://x/50", "ai/issue-10-01-slice-1", "main", False, "CLOSED"
            )
            pr51_new = GitHubPR(
                51, "[1/1] Slice 1", "body", "https://x/51", "ai/issue-10-01-slice-1", "main", True, "OPEN"
            )
            gh.get_pr.side_effect = lambda _repo, num: pr50_closed if num == 50 else pr51_new
            gh.create_draft_pr.return_value = pr51_new

            def fake_implement(**kwargs: object) -> AgyResult:
                if kwargs.get("json_schema") is None:
                    cwd = kwargs["cwd"]
                    assert isinstance(cwd, Path)
                    (cwd / "new.txt").write_text("recreated attempt\n", encoding="utf-8")
                    return AgyResult("impl", None, "c1", 1.0, {})
                return AgyResult(
                    "r1",
                    {"overall_score": 5, "merged_verdict": "Pass", "blocking_summary": "None", "review_markdown": "Clean"},
                    "c2",
                    1.0,
                    {},
                )

            agy = MagicMock()
            agy.run_prompt.side_effect = fake_implement

            result = run_issue_pipeline(
                config=cfg,
                repo_cfg=repo_cfg,
                issue_number=10,
                gh=gh,
                agy=agy,
                state_store=store,
                resume=True,
            )

            self.assertEqual(result.status, "ready")
            self.assertEqual([e.pr_number for e in result.stack], [51])
            remote_content = subprocess.run(
                ["git", "--git-dir", str(remote), "show", "ai/issue-10-01-slice-1:new.txt"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout
            self.assertEqual(remote_content, "recreated attempt\n")

    @patch("agy_runner.stack.remove_worktree", return_value=True)
    def test_reconcile_retries_failed_sub_issue_close_on_active_stack(
        self, mock_remove_wt: MagicMock
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            cfg, repo_cfg = self._make_config(tmp)
            store = StateStore(tmp / "state.json")

            store.save_issue(
                IssueRunState(
                    repo="alice/app",
                    parent_issue=10,
                    status="ready",
                    tickets=[
                        {"number": 11, "title": "Slice 1"},
                        {"number": 12, "title": "Slice 2"},
                    ],
                    stack=[
                        StackEntry(11, "Slice 1", "b1", "main", 50, "https://x/50", "ready", 5),
                        StackEntry(12, "Slice 2", "b2", "b1", 51, "https://x/51", "ready", 5),
                    ],
                )
            )

            gh = MagicMock()
            pr50_merged = GitHubPR(50, "PR 50", "body", "https://x/50", "b1", "main", False, "MERGED")
            pr51_open = GitHubPR(51, "PR 51", "body", "https://x/51", "b2", "b1", False, "OPEN")
            gh.get_pr.side_effect = lambda _repo, num: pr50_merged if num == 50 else pr51_open
            gh.close_issue.side_effect = GitHubError("transient 502", transient=True)

            # Tick 1: PR #50 merged persisted & table synced, sub-ticket close failed transiently.
            with self.assertLogs("agy_runner.stack", level="WARNING") as cm_warn:
                res1 = reconcile_merged_stacks(
                    config=cfg,
                    repo_cfg=repo_cfg,
                    gh=gh,
                    state_store=store,
                    open_pr_numbers={51},
                )
            self.assertEqual(res1, [])
            self.assertTrue(any("Failed closing merged sub-ticket" in line for line in cm_warn.output))
            mid = store.get_issue("alice/app", 10)
            assert mid is not None
            self.assertEqual(mid.stack[0].status, "merged")
            self.assertFalse(mid.stack[0].sub_issue_closed)
            gh.update_pr_body.assert_called_once()
            mock_remove_wt.assert_not_called()

            # Tick 2: PR #51 still open -> zero get_pr calls, retries close_issue(11), no PR body edit.
            gh.reset_mock()
            gh.close_issue.side_effect = None
            res2 = reconcile_merged_stacks(
                config=cfg,
                repo_cfg=repo_cfg,
                gh=gh,
                state_store=store,
                open_pr_numbers={51},
            )
            self.assertEqual(res2, [])
            gh.get_pr.assert_not_called()
            gh.close_issue.assert_called_once_with("alice/app", 11, reason="completed")
            gh.update_pr_body.assert_not_called()
            after = store.get_issue("alice/app", 10)
            assert after is not None
            self.assertTrue(after.stack[0].sub_issue_closed)

            # Tick 3: nothing pending -> zero GitHub calls.
            gh.reset_mock()
            reconcile_merged_stacks(
                config=cfg,
                repo_cfg=repo_cfg,
                gh=gh,
                state_store=store,
                open_pr_numbers={51},
            )
            gh.get_pr.assert_not_called()
            gh.close_issue.assert_not_called()
            gh.update_pr_body.assert_not_called()

    @patch("agy_runner.stack.remove_worktree", return_value=True)
    def test_reconcile_does_not_reclose_sub_issue_when_parent_close_fails_then_retries(
        self, mock_remove_wt: MagicMock
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            cfg, repo_cfg = self._make_config(tmp)
            store = StateStore(tmp / "state.json")

            store.save_issue(
                IssueRunState(
                    repo="alice/app",
                    parent_issue=10,
                    status="ready",
                    tickets=[{"number": 11, "title": "Slice 1"}],
                    stack=[
                        StackEntry(11, "Slice 1", "b1", "main", 50, "https://x/50", "ready", 5),
                    ],
                )
            )

            gh = MagicMock()
            gh.get_pr.return_value = GitHubPR(50, "PR 50", "body", "https://x/50", "b1", "main", False, "MERGED")

            def _close_parent_fails(_repo: str, num: int, *, reason: str = "completed") -> None:
                if num == 10:
                    raise GitHubError("transient 502", transient=True)

            gh.close_issue.side_effect = _close_parent_fails

            with self.assertLogs("agy_runner.stack", level="WARNING"):
                res1 = reconcile_merged_stacks(
                    config=cfg,
                    repo_cfg=repo_cfg,
                    gh=gh,
                    state_store=store,
                    open_pr_numbers=set(),
                )
            self.assertEqual(res1, [])
            mid = store.get_issue("alice/app", 10)
            assert mid is not None
            self.assertEqual(mid.status, "ready")
            self.assertTrue(mid.stack[0].sub_issue_closed)
            self.assertEqual(
                gh.close_issue.call_args_list,
                [
                    call("alice/app", 11, reason="completed"),
                    call("alice/app", 10, reason="completed"),
                ],
            )
            mock_remove_wt.assert_not_called()

            # Tick 2: only parent #10 is closed; #11 is already marked closed.
            gh.reset_mock()
            gh.close_issue.side_effect = None
            res2 = reconcile_merged_stacks(
                config=cfg,
                repo_cfg=repo_cfg,
                gh=gh,
                state_store=store,
                open_pr_numbers=set(),
            )
            self.assertEqual(len(res2), 1)
            self.assertEqual(res2[0].status, "completed")
            gh.close_issue.assert_called_once_with("alice/app", 10, reason="completed")

    @patch("agy_runner.stack.remove_worktree", return_value=True)
    def test_reconcile_skips_deleted_sub_issue_and_completes_parent(
        self, _mock_remove_wt: MagicMock
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            cfg, repo_cfg = self._make_config(tmp)
            store = StateStore(tmp / "state.json")

            store.save_issue(
                IssueRunState(
                    repo="alice/app",
                    parent_issue=10,
                    status="ready",
                    tickets=[{"number": 11, "title": "Slice 1"}],
                    stack=[
                        StackEntry(11, "Slice 1", "b1", "main", 50, "https://x/50", "ready", 5),
                    ],
                )
            )

            gh = MagicMock()
            gh.get_pr.return_value = GitHubPR(50, "PR 50", "body", "https://x/50", "b1", "main", False, "MERGED")

            def _missing_sub(_repo: str, num: int, *, reason: str = "completed") -> None:
                if num == 11:
                    raise GitHubError(
                        "GraphQL: Could not resolve to an Issue with the number of 11",
                        transient=False,
                    )

            gh.close_issue.side_effect = _missing_sub

            with self.assertLogs("agy_runner.stack", level="WARNING") as cm_warn:
                res = reconcile_merged_stacks(
                    config=cfg,
                    repo_cfg=repo_cfg,
                    gh=gh,
                    state_store=store,
                    open_pr_numbers=set(),
                )
            self.assertEqual(len(res), 1)
            self.assertEqual(res[0].status, "completed")
            self.assertTrue(res[0].stack[0].sub_issue_closed)
            self.assertTrue(any("was not found on GitHub; skipping close" in line for line in cm_warn.output))
            self.assertEqual(
                gh.close_issue.call_args_list,
                [
                    call("alice/app", 11, reason="completed"),
                    call("alice/app", 10, reason="completed"),
                ],
            )

    @patch("agy_runner.stack.remove_worktree", return_value=True)
    def test_reconcile_retries_failed_sub_issue_close_on_closed_unmerged_stack(
        self, mock_remove_wt: MagicMock
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            cfg, repo_cfg = self._make_config(tmp)
            store = StateStore(tmp / "state.json")

            issue_wt = cfg.data_dir / "worktrees" / "alice__app" / "issue-10"
            issue_wt.mkdir(parents=True)
            store.save_issue(
                IssueRunState(
                    repo="alice/app",
                    parent_issue=10,
                    status="ready",
                    worktree_path=str(issue_wt),
                    tickets=[
                        {"number": 11, "title": "Slice 1"},
                        {"number": 12, "title": "Slice 2"},
                    ],
                    stack=[
                        StackEntry(11, "Slice 1", "b1", "main", 50, "https://x/50", "ready", 5),
                        StackEntry(12, "Slice 2", "b2", "b1", 51, "https://x/51", "ready", 5),
                    ],
                )
            )

            gh = MagicMock()
            gh.get_pr.side_effect = lambda _repo, num: GitHubPR(
                num, f"PR {num}", "body", f"https://x/{num}", f"b{num}", "main", False,
                "MERGED" if num == 50 else "CLOSED",
            )
            gh.close_issue.side_effect = GitHubError("transient 502", transient=True)

            # Tick 1: close_issue(11) fails -> stays reconcilable with terminal PR statuses saved.
            with self.assertLogs("agy_runner.stack", level="WARNING"):
                res1 = reconcile_merged_stacks(
                    config=cfg,
                    repo_cfg=repo_cfg,
                    gh=gh,
                    state_store=store,
                    open_pr_numbers=set(),
                )
            self.assertEqual(res1, [])
            mid = store.get_issue("alice/app", 10)
            assert mid is not None
            self.assertEqual(mid.status, "ready")
            self.assertEqual(mid.stack[0].status, "merged")
            self.assertEqual(mid.stack[1].status, "closed")
            self.assertFalse(mid.stack[0].sub_issue_closed)
            mock_remove_wt.assert_not_called()

            # Tick 2: retries close_issue(11), transitions to closed, cleans worktree.
            gh.reset_mock()
            gh.close_issue.side_effect = None
            res2 = reconcile_merged_stacks(
                config=cfg,
                repo_cfg=repo_cfg,
                gh=gh,
                state_store=store,
                open_pr_numbers=set(),
            )
            self.assertEqual(len(res2), 1)
            self.assertEqual(res2[0].status, "closed")
            self.assertTrue(res2[0].stack[0].sub_issue_closed)
            self.assertFalse(res2[0].stack[1].sub_issue_closed)
            gh.get_pr.assert_not_called()
            gh.close_issue.assert_called_once_with("alice/app", 11, reason="completed")
            mock_remove_wt.assert_called_once_with(repo_cfg.local_path, issue_wt)

    @patch("agy_runner.stack.remove_worktree", return_value=True)
    def test_reconcile_skips_closing_sub_issue_matching_parent_and_legacy_state_defaults(
        self, _mock_remove_wt: MagicMock
    ) -> None:
        # Legacy StackEntry dict without sub_issue_closed defaults to False.
        legacy = StackEntry.from_dict(
            {
                "sub_issue_number": 11,
                "title": "Slice 1",
                "branch": "b1",
                "base_branch": "main",
                "pr_number": 50,
                "pr_url": "https://x/50",
                "status": "merged",
            }
        )
        self.assertFalse(legacy.sub_issue_closed)

        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            cfg, repo_cfg = self._make_config(tmp)
            store = StateStore(tmp / "state.json")

            # Case A: sub_issue_number == parent_issue must not be closed on partial merge.
            store.save_issue(
                IssueRunState(
                    repo="alice/app",
                    parent_issue=10,
                    status="ready",
                    tickets=[
                        {"number": 10, "title": "Self"},
                        {"number": 12, "title": "Slice 2"},
                    ],
                    stack=[
                        StackEntry(10, "Self", "b1", "main", 50, "https://x/50", "ready", 5),
                        StackEntry(12, "Slice 2", "b2", "b1", 51, "https://x/51", "ready", 5),
                    ],
                )
            )
            gh = MagicMock()
            pr50_merged = GitHubPR(50, "PR 50", "body", "https://x/50", "b1", "main", False, "MERGED")
            pr51_open = GitHubPR(51, "PR 51", "body", "https://x/51", "b2", "b1", False, "OPEN")
            gh.get_pr.side_effect = lambda _repo, num: pr50_merged if num == 50 else pr51_open

            res_self = reconcile_merged_stacks(
                config=cfg,
                repo_cfg=repo_cfg,
                gh=gh,
                state_store=store,
                open_pr_numbers={51},
            )
            self.assertEqual(res_self, [])
            gh.close_issue.assert_not_called()

            # Case B: concurrent --resume during active partial merge must not close sub-ticket.
            store.save_issue(
                IssueRunState(
                    repo="alice/app",
                    parent_issue=20,
                    status="ready",
                    tickets=[
                        {"number": 21, "title": "Slice 1"},
                        {"number": 22, "title": "Slice 2"},
                    ],
                    stack=[
                        StackEntry(21, "Slice 1", "b1", "main", 60, "https://x/60", "ready", 5),
                        StackEntry(22, "Slice 2", "b2", "b1", 61, "https://x/61", "ready", 5),
                    ],
                )
            )
            gh.reset_mock()

            def _get_pr_while_resume_starts(_repo: str, num: int) -> GitHubPR:
                concurrent = store.get_issue("alice/app", 20)
                assert concurrent is not None
                concurrent.status = "running"
                store.save_issue(concurrent)
                return GitHubPR(num, f"PR {num}", "body", f"https://x/{num}", f"b{num}", "main", False, "MERGED")

            gh.get_pr.side_effect = _get_pr_while_resume_starts
            res_race = reconcile_merged_stacks(
                config=cfg,
                repo_cfg=repo_cfg,
                gh=gh,
                state_store=store,
                open_pr_numbers={61},
                skip_parent_issues={10},
            )
            self.assertEqual(res_race, [])
            gh.close_issue.assert_not_called()
            saved_20 = store.get_issue("alice/app", 20)
            assert saved_20 is not None
            self.assertEqual(saved_20.status, "running")

    @patch("agy_runner.pipeline.push_branch")
    @patch("agy_runner.pipeline.has_commits_ahead", return_value=True)
    @patch("agy_runner.pr_gates.has_uncommitted_changes", return_value=False)
    @patch("agy_runner.pipeline.checkout_branch")
    @patch("agy_runner.pipeline.ensure_worktree")
    def test_implement_pr_body_uses_closes_for_sub_issue(
        self,
        _mock_wt: MagicMock,
        _mock_checkout: MagicMock,
        _mock_uncommitted: MagicMock,
        _mock_ahead: MagicMock,
        _mock_push: MagicMock,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            cfg, repo_cfg = self._make_config(tmp)
            store = StateStore(tmp / "state.json")
            store.save_issue(
                IssueRunState(
                    repo="alice/app",
                    parent_issue=10,
                    status="needs_human",
                    tickets=[
                        {"number": 11, "title": "Slice 1", "slug": "slice-1"},
                        {"number": 10, "title": "Self slice", "slug": "self-slice"},
                    ],
                )
            )
            gh = MagicMock()
            gh.get_issue.return_value = GitHubIssue(
                10, "Add exports", "Spec", "https://x/10", "alice", ("ai-needs-human",)
            )
            gh.find_pr_by_head.return_value = None
            pr51 = GitHubPR(51, "[1/2] Slice 1", "body", "https://x/51", "ai/issue-10-01-slice-1", "main", True, "OPEN")
            pr52 = GitHubPR(52, "[2/2] Self slice", "body", "https://x/52", "ai/issue-10-02-self-slice", "ai/issue-10-01-slice-1", True, "OPEN")
            gh.create_draft_pr.side_effect = [pr51, pr52]

            agy = MagicMock()
            agy.run_prompt.side_effect = [
                AgyResult("impl1", None, "c1", 1.0, {}),
                AgyResult("r1", {"overall_score": 5, "merged_verdict": "Pass", "blocking_summary": "None", "review_markdown": "Clean"}, "c2", 1.0, {}),
                AgyResult("impl2", None, "c3", 1.0, {}),
                AgyResult("r2", {"overall_score": 5, "merged_verdict": "Pass", "blocking_summary": "None", "review_markdown": "Clean"}, "c4", 1.0, {}),
            ]

            result = run_issue_pipeline(
                config=cfg,
                repo_cfg=repo_cfg,
                issue_number=10,
                gh=gh,
                agy=agy,
                state_store=store,
                resume=True,
            )
            self.assertEqual(result.status, "ready")
            self.assertEqual(gh.create_draft_pr.call_count, 2)
            body_sub = gh.create_draft_pr.call_args_list[0].kwargs["body"]
            body_self = gh.create_draft_pr.call_args_list[1].kwargs["body"]
            self.assertIn("Closes #11 (part of #10).", body_sub)
            self.assertIn("Implements #10 (part of #10).", body_self)


if __name__ == "__main__":
    unittest.main()
