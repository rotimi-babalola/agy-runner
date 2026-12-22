"""Unit tests for plan approval gate and post-stack Success Auditor."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from agy_runner.agy import AgyResult
from agy_runner.config import AgyConfig, RepoConfig, RunnerConfig, load_config
from agy_runner.github import GitHubIssue, GitHubPR
from agy_runner.pipeline import run_issue_pipeline
from agy_runner.state import IssueRunState, StateStore
from agy_runner.watcher import poll_once


class TestPlanApprovalGateAndStackAudit(unittest.TestCase):
    def _make_config(
        self,
        tmp: Path,
        *,
        require_plan_approval: bool = False,
        audit_stack: bool = False,
    ) -> tuple[RunnerConfig, RepoConfig]:
        repo_cfg = RepoConfig(
            repo="alice/app",
            local_path=tmp,
            require_plan_approval=require_plan_approval,
            audit_stack=audit_stack,
        )
        cfg = RunnerConfig(
            allowed_authors=("alice",),
            repos=(repo_cfg,),
            agy=AgyConfig(skills_dir=tmp),
            data_dir=tmp / "data",
            notify_macos=False,
        )
        return cfg, repo_cfg

    def test_load_config_reads_plan_gate_and_audit_options(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "allowed_authors": ["alice"],
                        "repos": [
                            {
                                "repo": "alice/app",
                                "local_path": tmp,
                                "require_plan_approval": True,
                                "plan_review_label": "plan-pending",
                                "plan_approved_label": "plan-go",
                                "audit_stack": True,
                            }
                        ],
                        "agy": {"phases": {"audit": {"effort": "xhigh"}}},
                    }
                ),
                encoding="utf-8",
            )
            cfg = load_config(cfg_path)
            rc = cfg.repos[0]
            self.assertTrue(rc.require_plan_approval)
            self.assertEqual(rc.plan_review_label, "plan-pending")
            self.assertEqual(rc.plan_approved_label, "plan-go")
            self.assertTrue(rc.audit_stack)
            self.assertEqual(cfg.agy.for_phase("audit").effort, "xhigh")

    @patch("agy_runner.pipeline.ensure_worktree")
    def test_plan_approval_gate_pauses_after_tickets_without_creating_prs(
        self, _mock_wt: MagicMock
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            cfg, repo_cfg = self._make_config(tmp, require_plan_approval=True)
            store = StateStore(tmp / "state.json")

            gh = MagicMock()
            gh.get_issue.return_value = GitHubIssue(
                10, "Add billing", "Rough idea", "https://x/10", "alice", ("ai-build",)
            )
            agy = MagicMock()
            agy.run_prompt.side_effect = [
                AgyResult("spec", {"spec_updated": True, "summary": "Spec ok"}, "c1", 1.0, {}),
                AgyResult(
                    "tickets",
                    {
                        "rationale": "Two slices",
                        "tickets": [
                            {"number": 11, "title": "Slice 1", "slug": "slice-1", "blocked_by": [], "deliverable": "D1"},
                            {"number": 12, "title": "Slice 2", "slug": "slice-2", "blocked_by": [11], "deliverable": "D2"},
                        ],
                    },
                    "c2",
                    1.0,
                    {},
                ),
            ]

            result = run_issue_pipeline(
                config=cfg,
                repo_cfg=repo_cfg,
                issue_number=10,
                gh=gh,
                agy=agy,
                state_store=store,
            )

            self.assertEqual(result.status, "awaiting_plan_approval")
            self.assertEqual(len(result.tickets), 2)
            self.assertEqual(result.stack, [])
            # Must NOT auto-resume on trigger_label (only explicit plan_approved_label resumes)
            self.assertFalse(result.can_auto_resume)
            gh.create_draft_pr.assert_not_called()

            # Last label swap adds ai-plan-review and removes ai-in-progress
            last_label_call = gh.update_issue_labels.call_args_list[-1]
            self.assertEqual(last_label_call.kwargs["add"], ["ai-plan-review"])
            self.assertIn("ai-in-progress", last_label_call.kwargs["remove"])

            # Ticket comment mentions ai-plan-approved instead of claiming PRs are building now
            ticket_comment = gh.comment_on_issue.call_args_list[-1].args[2]
            self.assertIn("ai-plan-approved", ticket_comment)

    @patch("agy_runner.watcher.reconcile_merged_stacks")
    @patch("agy_runner.watcher.run_issue_pipeline")
    def test_watcher_resumes_only_on_plan_approved_and_never_bypasses_gate_on_trigger(
        self, mock_pipeline: MagicMock, _mock_reconcile: MagicMock
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            cfg, repo_cfg = self._make_config(tmp, require_plan_approval=True)
            store = StateStore(tmp / "state.json")
            store.save_issue(
                IssueRunState(
                    repo="alice/app",
                    parent_issue=10,
                    status="awaiting_plan_approval",
                    tickets=[{"number": 11, "title": "Slice 1", "slug": "slice-1"}],
                )
            )

            gh = MagicMock()
            gh.list_open_prs_by_label.return_value = []

            # 1. Re-applying ai-build while awaiting approval must NOT set resume=True
            gh.list_labeled_issues.side_effect = lambda _repo, label: (
                [GitHubIssue(10, "Add billing", "Spec", "https://x/10", "alice", ("ai-build", "ai-plan-review"))]
                if label == "ai-build"
                else []
            )
            poll_once(config=cfg, gh=gh, agy=MagicMock(), state_store=store)
            mock_pipeline.assert_called_once()
            self.assertFalse(mock_pipeline.call_args.kwargs["resume"])

            # 2. Applying ai-plan-approved to an unplanned issue is ignored safely
            mock_pipeline.reset_mock()
            gh.list_labeled_issues.side_effect = lambda _repo, label: (
                [GitHubIssue(99, "Unplanned", "Body", "https://x/99", "alice", ("ai-plan-approved",))]
                if label == "ai-plan-approved"
                else []
            )
            poll_once(config=cfg, gh=gh, agy=MagicMock(), state_store=store)
            mock_pipeline.assert_not_called()

            # 3. Applying ai-plan-approved on the awaiting issue resumes with resume=True
            gh.list_labeled_issues.side_effect = lambda _repo, label: (
                [GitHubIssue(10, "Add billing", "Spec", "https://x/10", "alice", ("ai-plan-review", "ai-plan-approved"))]
                if label == "ai-plan-approved"
                else []
            )
            poll_once(config=cfg, gh=gh, agy=MagicMock(), state_store=store)
            mock_pipeline.assert_called_once()
            self.assertEqual(mock_pipeline.call_args.kwargs["issue_number"], 10)
            self.assertTrue(mock_pipeline.call_args.kwargs["resume"])

    @patch("agy_runner.pr_gates.checkout_existing_remote_branch")
    @patch("agy_runner.pipeline.push_branch")
    @patch("agy_runner.pipeline.has_commits_ahead", return_value=True)
    @patch("agy_runner.pr_gates.has_uncommitted_changes", return_value=False)
    @patch("agy_runner.pipeline.checkout_branch")
    @patch("agy_runner.pipeline.ensure_worktree")
    def test_post_stack_audit_passes_and_marks_ready_after_audit(
        self,
        _mock_wt: MagicMock,
        _mock_checkout: MagicMock,
        _mock_uncommitted: MagicMock,
        _mock_ahead: MagicMock,
        _mock_push: MagicMock,
        mock_checkout_remote: MagicMock,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            cfg, repo_cfg = self._make_config(tmp, audit_stack=True)
            store = StateStore(tmp / "state.json")

            gh = MagicMock()
            gh.get_issue.return_value = GitHubIssue(
                10, "Feature", "Full parent spec", "https://x/10", "alice", ("ai-build",)
            )
            gh.create_draft_pr.return_value = GitHubPR(
                50, "[1/1] Slice 1", "body", "https://x/50", "ai/issue-10-01-slice-1", "main", True, "OPEN"
            )
            gh.get_pr.return_value = GitHubPR(
                50, "[1/1] Slice 1", "body", "https://x/50", "ai/issue-10-01-slice-1", "main", True, "OPEN"
            )

            agy = MagicMock()
            agy.run_prompt.side_effect = [
                AgyResult("spec", {"spec_updated": True, "summary": "Spec"}, "c1", 1.0, {}),
                AgyResult(
                    "tickets",
                    {
                        "rationale": "One slice",
                        "tickets": [
                            {"number": 11, "title": "Slice 1", "slug": "slice-1", "blocked_by": [], "deliverable": "D1"}
                        ],
                    },
                    "c2",
                    1.0,
                    {},
                ),
                AgyResult("impl", None, "c3", 1.0, {}),
                AgyResult(
                    "rev",
                    {"overall_score": 5, "merged_verdict": "Pass", "blocking_summary": "None", "review_markdown": "Clean"},
                    "c4",
                    1.0,
                    {},
                ),
                AgyResult(
                    "audit",
                    {
                        "passed": True,
                        "overall_score": 5,
                        "missing_requirements": [],
                        "integration_risks": [],
                        "audit_markdown": "All parent spec requirements satisfied.",
                    },
                    "c-audit",
                    1.0,
                    {},
                ),
            ]

            result = run_issue_pipeline(
                config=cfg,
                repo_cfg=repo_cfg,
                issue_number=10,
                gh=gh,
                agy=agy,
                state_store=store,
            )

            self.assertEqual(result.status, "ready")
            mock_checkout_remote.assert_called_once()
            gh.mark_pr_ready.assert_called_once_with("alice/app", 50)
            self.assertEqual(agy.run_prompt.call_args_list[-1].kwargs.get("phase"), "audit")
            self.assertEqual(agy.run_prompt.call_args_list[-1].kwargs.get("max_timeout_retries"), 1)
            comments = [c.args[2] for c in gh.comment_on_issue.call_args_list]
            self.assertTrue(any("Post-Stack Success Audit — **PASSED**" in c for c in comments))

    @patch("agy_runner.pr_gates.checkout_existing_remote_branch")
    @patch("agy_runner.pipeline.push_branch")
    @patch("agy_runner.pipeline.has_commits_ahead", return_value=True)
    @patch("agy_runner.pr_gates.has_uncommitted_changes", return_value=False)
    @patch("agy_runner.pipeline.checkout_branch")
    @patch("agy_runner.pipeline.ensure_worktree")
    def test_post_stack_audit_failure_halts_with_needs_human_and_keeps_pr_draft(
        self,
        _mock_wt: MagicMock,
        _mock_checkout: MagicMock,
        _mock_uncommitted: MagicMock,
        _mock_ahead: MagicMock,
        _mock_push: MagicMock,
        _mock_checkout_remote: MagicMock,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            cfg, repo_cfg = self._make_config(tmp, audit_stack=True)
            store = StateStore(tmp / "state.json")

            gh = MagicMock()
            gh.get_issue.return_value = GitHubIssue(
                10, "Feature", "Full parent spec", "https://x/10", "alice", ("ai-build",)
            )
            gh.create_draft_pr.return_value = GitHubPR(
                50, "[1/1] Slice 1", "body", "https://x/50", "ai/issue-10-01-slice-1", "main", True, "OPEN"
            )
            gh.get_pr.return_value = GitHubPR(
                50, "[1/1] Slice 1", "body", "https://x/50", "ai/issue-10-01-slice-1", "main", True, "OPEN"
            )

            agy = MagicMock()
            agy.run_prompt.side_effect = [
                AgyResult("spec", {"spec_updated": True, "summary": "Spec"}, "c1", 1.0, {}),
                AgyResult(
                    "tickets",
                    {
                        "rationale": "One slice",
                        "tickets": [
                            {"number": 11, "title": "Slice 1", "slug": "slice-1", "blocked_by": [], "deliverable": "D1"}
                        ],
                    },
                    "c2",
                    1.0,
                    {},
                ),
                AgyResult("impl", None, "c3", 1.0, {}),
                AgyResult(
                    "rev",
                    {"overall_score": 5, "merged_verdict": "Pass", "blocking_summary": "None", "review_markdown": "Clean"},
                    "c4",
                    1.0,
                    {},
                ),
                AgyResult(
                    "audit",
                    {
                        "passed": False,
                        "overall_score": 2,
                        "missing_requirements": ["CSV export endpoint was dropped"],
                        "integration_risks": ["Schema mismatch between PR #50 and client"],
                        "audit_markdown": "Parent spec requirement missing.",
                    },
                    "c-audit-fail",
                    1.0,
                    {},
                ),
            ]

            result = run_issue_pipeline(
                config=cfg,
                repo_cfg=repo_cfg,
                issue_number=10,
                gh=gh,
                agy=agy,
                state_store=store,
            )

            self.assertEqual(result.status, "needs_human")
            # Draft PR must remain Draft when post-stack audit fails!
            gh.mark_pr_ready.assert_not_called()
            last_label_call = gh.update_issue_labels.call_args_list[-1]
            self.assertEqual(last_label_call.kwargs["add"], ["ai-needs-human"])
            comments = [c.args[2] for c in gh.comment_on_issue.call_args_list]
            self.assertTrue(any("CSV export endpoint was dropped" in c for c in comments))
            self.assertTrue(any("Post-Stack Success Audit — **NEEDS ATTENTION**" in c for c in comments))


if __name__ == "__main__":
    unittest.main()
