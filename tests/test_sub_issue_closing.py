"""Unit tests for sub-ticket closing, missing-issue classification, and PR linking."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, call, patch

from agy_runner.agy import AgyResult
from agy_runner.config import AgyConfig, RepoConfig, RunnerConfig
from agy_runner.github import (
    GitHubError,
    GitHubIssue,
    GitHubPR,
    GitHubRefState,
    is_missing_issue_error,
)
from agy_runner.pipeline import run_issue_pipeline
from agy_runner.stack import reconcile_merged_stacks
from agy_runner.state import IssueRunState, StackEntry, StateStore


class TestSubIssueClosing(unittest.TestCase):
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

    def test_is_missing_issue_error_only_matches_issue_specific_errors(self) -> None:
        self.assertTrue(
            is_missing_issue_error(
                GitHubError(
                    "GraphQL: Could not resolve to an Issue with the number of 11",
                    transient=False,
                )
            )
        )
        self.assertTrue(
            is_missing_issue_error(
                GitHubError("This issue was deleted", transient=False)
            )
        )
        self.assertTrue(
            is_missing_issue_error(GitHubError("HTTP 410: Gone", transient=False))
        )

        # Auth/repo 404s and transient errors must NOT permanently skip closing.
        self.assertFalse(
            is_missing_issue_error(GitHubError("HTTP 404: Not Found", transient=False))
        )
        self.assertFalse(
            is_missing_issue_error(
                GitHubError("GraphQL: Could not resolve to a Repository", transient=False)
            )
        )
        self.assertFalse(
            is_missing_issue_error(
                GitHubError("repository 'alice/app' not found", transient=False)
            )
        )
        self.assertFalse(
            is_missing_issue_error(
                GitHubError(
                    "GraphQL: Could not resolve to an Issue with the number of 11",
                    transient=True,
                )
            )
        )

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
    def test_reconcile_retries_auth_or_repo_404_instead_of_marking_closed(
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
                    tickets=[
                        {"number": 11, "title": "Slice 1"},
                        {"number": 12, "title": "Slice 2"},
                    ],
                    stack=[
                        StackEntry(11, "Slice 1", "b1", "main", 50, "https://x/50", "merged", 5),
                        StackEntry(12, "Slice 2", "b2", "b1", 51, "https://x/51", "ready", 5),
                    ],
                )
            )

            gh = MagicMock()
            gh.close_issue.side_effect = GitHubError("HTTP 404: Not Found", transient=False)

            with self.assertLogs("agy_runner.stack", level="WARNING") as cm_warn:
                reconcile_merged_stacks(
                    config=cfg,
                    repo_cfg=repo_cfg,
                    gh=gh,
                    state_store=store,
                    open_pr_numbers={51},
                )
            self.assertTrue(
                any("will retry next tick" in line for line in cm_warn.output)
            )
            mid = store.get_issue("alice/app", 10)
            assert mid is not None
            self.assertFalse(mid.stack[0].sub_issue_closed)

            gh.reset_mock()
            gh.close_issue.side_effect = None
            reconcile_merged_stacks(
                config=cfg,
                repo_cfg=repo_cfg,
                gh=gh,
                state_store=store,
                open_pr_numbers={51},
            )
            gh.close_issue.assert_called_once_with("alice/app", 11, reason="completed")
            after = store.get_issue("alice/app", 10)
            assert after is not None
            self.assertTrue(after.stack[0].sub_issue_closed)

    @patch("agy_runner.stack.remove_worktree", return_value=True)
    def test_reconcile_active_stack_skips_when_stack_size_changed_concurrently(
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

            def _get_pr_while_stack_grows(_repo: str, num: int) -> GitHubPR:
                concurrent = store.get_issue("alice/app", 10)
                assert concurrent is not None
                concurrent.stack.append(
                    StackEntry(13, "Slice 3", "b3", "b2", 52, "https://x/52", "ready", 5)
                )
                store.save_issue(concurrent)
                return GitHubPR(
                    num, f"PR {num}", "body", f"https://x/{num}", f"b{num}", "main", False, "MERGED"
                )

            gh.get_pr.side_effect = _get_pr_while_stack_grows
            res = reconcile_merged_stacks(
                config=cfg,
                repo_cfg=repo_cfg,
                gh=gh,
                state_store=store,
                open_pr_numbers={51},
            )
            self.assertEqual(res, [])
            gh.close_issue.assert_not_called()
            gh.update_pr_body.assert_not_called()
            saved = store.get_issue("alice/app", 10)
            assert saved is not None
            self.assertEqual(len(saved.stack), 3)
            self.assertEqual(saved.stack[0].status, "ready")

    @patch("agy_runner.stack.remove_worktree", return_value=True)
    def test_reconcile_dry_run_active_stack_logs_without_closing(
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
                    tickets=[
                        {"number": 11, "title": "Slice 1"},
                        {"number": 12, "title": "Slice 2"},
                    ],
                    stack=[
                        StackEntry(11, "Slice 1", "b1", "main", 50, "https://x/50", "merged", 5),
                        StackEntry(12, "Slice 2", "b2", "b1", 51, "https://x/51", "ready", 5),
                    ],
                )
            )
            gh = MagicMock()
            with self.assertLogs("agy_runner.stack", level="INFO") as cm:
                res = reconcile_merged_stacks(
                    config=cfg,
                    repo_cfg=repo_cfg,
                    gh=gh,
                    state_store=store,
                    open_pr_numbers={51},
                    dry_run=True,
                )
            self.assertEqual(res, [])
            gh.close_issue.assert_not_called()
            self.assertTrue(
                any(
                    "[dry-run] Would close 1 merged sub-ticket(s) for active stack alice/app#10."
                    in line
                    for line in cm.output
                )
            )
            saved = store.get_issue("alice/app", 10)
            assert saved is not None
            self.assertFalse(saved.stack[0].sub_issue_closed)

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

    @patch("agy_runner.pipeline.ensure_worktree")
    def test_finalize_needs_human_closes_merged_sub_issues(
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
                    tickets=[
                        {"number": 11, "title": "Slice 1", "slug": "slice-1"},
                        {
                            "number": 12,
                            "title": "Slice 2",
                            "slug": "slice-2",
                            "blocked_by": [99],
                        },
                    ],
                    stack=[
                        StackEntry(11, "Slice 1", "b1", "main", 50, "https://x/50", "ready", 5),
                    ],
                )
            )
            gh = MagicMock()
            gh.get_issue.return_value = GitHubIssue(
                10, "Add exports", "Spec", "https://x/10", "alice", ("ai-needs-human",)
            )
            gh.get_pr.return_value = GitHubPR(
                50, "[1/2] Slice 1", "body", "https://x/50", "b1", "main", False, "MERGED"
            )
            gh.find_pr_by_head.return_value = None
            gh.get_ref_state.return_value = GitHubRefState(
                number=99, title="Upstream blocker", state="OPEN", is_resolved=False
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
            self.assertEqual(result.status, "needs_human")
            gh.close_issue.assert_called_once_with("alice/app", 11, reason="completed")
            self.assertTrue(result.stack[0].sub_issue_closed)

    @patch("agy_runner.pipeline.ensure_worktree")
    def test_failed_resume_still_closes_merged_sub_issues(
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
                    tickets=[
                        {"number": 11, "title": "Slice 1", "slug": "slice-1"},
                        {"number": 12, "title": "Slice 2", "slug": "slice-2"},
                    ],
                    stack=[
                        StackEntry(11, "Slice 1", "b1", "main", 50, "https://x/50", "ready", 5),
                    ],
                )
            )
            gh = MagicMock()
            gh.get_issue.return_value = GitHubIssue(
                10, "Add exports", "Spec", "https://x/10", "alice", ("ai-needs-human",)
            )
            gh.get_pr.return_value = GitHubPR(
                50, "[1/2] Slice 1", "body", "https://x/50", "b1", "main", False, "MERGED"
            )
            gh.find_pr_by_head.side_effect = RuntimeError("boom on slice 2")

            with self.assertLogs("agy_runner.pipeline", level="ERROR"):
                with self.assertRaisesRegex(RuntimeError, "boom on slice 2"):
                    run_issue_pipeline(
                        config=cfg,
                        repo_cfg=repo_cfg,
                        issue_number=10,
                        gh=gh,
                        agy=MagicMock(),
                        state_store=store,
                        resume=True,
                    )

            gh.close_issue.assert_called_once_with("alice/app", 11, reason="completed")
            saved = store.get_issue("alice/app", 10)
            assert saved is not None
            self.assertEqual(saved.status, "failed")
            self.assertTrue(saved.stack[0].sub_issue_closed)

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
