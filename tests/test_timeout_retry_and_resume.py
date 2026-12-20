"""Unit tests for print_timeout retries, non-zero exit diagnostics, and watcher auto-resume."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from agy_runner.agy import (
    AgyClient,
    AgyResult,
    AgyRunError,
    parse_agy_json_output,
    transcript_path_for,
)
from agy_runner.config import AgyConfig, RepoConfig, RunnerConfig
from agy_runner.github import GitHubIssue, GitHubPR
from agy_runner.pipeline import review_and_fix_pr
from agy_runner.prompts import FULL_REVIEW_SCHEMA
from agy_runner.state import IssueRunState, StackEntry, StateStore
from agy_runner.watcher import poll_once


def _timeout_proc(conv_id: str) -> subprocess.CompletedProcess[str]:
    stderr = (
        "[agy] print timeout after 25m0s with turn in progress; returning partial output\n"
        "error: print timeout after 25m0s with the turn still in progress; the response is partial\n"
        'AGY_ERROR: {"short_error":"print timeout after 25m0s with the turn still in progress; '
        'the response is partial","status":"DEADLINE_EXCEEDED","retryable":false,"reason":"print_timeout"}\n'
    )
    stdout = json.dumps(
        {
            "conversation_id": conv_id,
            "status": "ERROR",
            "response": "",
            "error": "print timeout after 25m0s with the turn still in progress; the response is partial",
            "duration_seconds": 1460.6,
            "num_turns": 1,
            "json_schema": FULL_REVIEW_SCHEMA,
        }
    )
    return subprocess.CompletedProcess(["agy"], 3, stdout=stdout, stderr=stderr)


def _success_review_proc(conv_id: str, score: int = 5) -> subprocess.CompletedProcess[str]:
    stdout = json.dumps(
        {
            "conversation_id": conv_id,
            "status": "SUCCESS",
            "response": "Looks clean",
            "duration_seconds": 42.5,
            "structured_output": {
                "overall_score": score,
                "merged_verdict": "Pass",
                "blocking_summary": "None",
                "review_markdown": "All checks passed.",
            },
        }
    )
    return subprocess.CompletedProcess(["agy"], 0, stdout=stdout, stderr="")


class TestAgyTimeoutDiagnosticsAndRetries(unittest.TestCase):
    @patch("agy_runner.agy.subprocess.run")
    def test_nonzero_exit_timeout_populates_metadata_and_surfaces_transcript_first(
        self, mock_run: MagicMock
    ) -> None:
        conv_id = "1769dac7-98f4-41ae-ade1-0f3ab901b94b"
        mock_run.return_value = _timeout_proc(conv_id)
        client = AgyClient(AgyConfig())

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(AgyRunError) as ctx:
                client.run_prompt(
                    prompt="Review PR",
                    cwd=Path(tmp),
                    json_schema=FULL_REVIEW_SCHEMA,
                )

        err = ctx.exception
        self.assertEqual(mock_run.call_count, 1)
        self.assertEqual(err.exit_code, 3)
        self.assertEqual(err.reason, "print_timeout")
        self.assertEqual(err.conversation_id, conv_id)
        self.assertTrue(err.is_timeout)

        msg = str(err)
        expected_transcript = transcript_path_for(conv_id)
        assert expected_transcript is not None
        self.assertIn(f"(conv={conv_id})", msg)
        self.assertIn(f"Transcript: `{expected_transcript}`", msg)
        # Transcript line must appear before stderr/stdout previews so truncation never hides it.
        self.assertLess(msg.index("Transcript:"), msg.index("stderr:"))

    @patch("agy_runner.agy.subprocess.run")
    def test_run_prompt_retries_once_on_print_timeout_and_succeeds(
        self, mock_run: MagicMock
    ) -> None:
        mock_run.side_effect = [
            _timeout_proc("conv-timeout-1"),
            _success_review_proc("conv-ok-2", score=4),
        ]
        client = AgyClient(AgyConfig())

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertLogs("agy_runner.agy", level="WARNING") as logs:
                result = client.run_prompt(
                    prompt="Review PR",
                    cwd=Path(tmp),
                    json_schema=FULL_REVIEW_SCHEMA,
                    max_timeout_retries=1,
                )

        self.assertEqual(mock_run.call_count, 2)
        self.assertEqual(result.conversation_id, "conv-ok-2")
        self.assertEqual((result.structured_output or {}).get("overall_score"), 4)
        self.assertTrue(
            any("conv-timeout-1" in line and "retrying in a fresh session" in line for line in logs.output)
        )
        # Temp schema file should have been cleaned up after retry completed.
        first_cmd = mock_run.call_args_list[0].args[0]
        schema_path = Path(first_cmd[first_cmd.index("--json-schema") + 1])
        self.assertFalse(schema_path.exists())

    @patch("agy_runner.agy.subprocess.run")
    def test_run_prompt_raises_after_exhausting_timeout_retries(
        self, mock_run: MagicMock
    ) -> None:
        mock_run.side_effect = [
            _timeout_proc("conv-timeout-1"),
            _timeout_proc("conv-timeout-2"),
        ]
        client = AgyClient(AgyConfig())

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertLogs("agy_runner.agy", level="WARNING"):
                with self.assertRaises(AgyRunError) as ctx:
                    client.run_prompt(
                        prompt="Review PR",
                        cwd=Path(tmp),
                        json_schema=FULL_REVIEW_SCHEMA,
                        max_timeout_retries=1,
                    )

        self.assertEqual(mock_run.call_count, 2)
        self.assertTrue(ctx.exception.is_timeout)
        self.assertEqual(ctx.exception.conversation_id, "conv-timeout-2")

    @patch("agy_runner.agy.subprocess.run")
    def test_run_prompt_does_not_retry_non_timeout_errors_and_surfaces_transcript(
        self, mock_run: MagicMock
    ) -> None:
        mock_run.return_value = subprocess.CompletedProcess(
            ["agy"],
            1,
            stdout=json.dumps(
                {
                    "conversation_id": "conv-denied-1",
                    "status": "ERROR",
                    "response": "",
                    "error": "permission denied",
                }
            ),
            stderr='AGY_ERROR: {"short_error":"tool denied","status":"PERMISSION_DENIED","reason":"tool_denied"}\n',
        )
        client = AgyClient(AgyConfig())

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(AgyRunError) as ctx:
                client.run_prompt(
                    prompt="Review PR",
                    cwd=Path(tmp),
                    max_timeout_retries=1,
                )

        err = ctx.exception
        self.assertEqual(mock_run.call_count, 1)
        self.assertFalse(err.is_timeout)
        self.assertEqual(err.reason, "tool_denied")
        self.assertEqual(err.conversation_id, "conv-denied-1")
        self.assertIn("conv-denied-1", str(err))
        self.assertIn("transcript.jsonl", str(err))

    @patch("agy_runner.agy.subprocess.run")
    def test_parse_agy_json_output_timeout_status_retries_when_enabled(
        self, mock_run: MagicMock
    ) -> None:
        raw_err = json.dumps(
            {
                "conversation_id": "conv-zero-timeout",
                "status": "ERROR",
                "error": "print timeout after 25m0s with turn in progress",
            }
        )
        with self.assertRaises(AgyRunError) as direct_ctx:
            parse_agy_json_output(raw_err, expect_structured=True)
        self.assertTrue(direct_ctx.exception.is_timeout)
        self.assertEqual(direct_ctx.exception.conversation_id, "conv-zero-timeout")
        self.assertIn("Transcript:", str(direct_ctx.exception))

        mock_run.side_effect = [
            subprocess.CompletedProcess(["agy"], 0, stdout=raw_err, stderr=""),
            _success_review_proc("conv-recovered", score=5),
        ]
        client = AgyClient(AgyConfig())
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertLogs("agy_runner.agy", level="WARNING"):
                result = client.run_prompt(
                    prompt="Review PR",
                    cwd=Path(tmp),
                    json_schema=FULL_REVIEW_SCHEMA,
                    max_timeout_retries=1,
                )
        self.assertEqual(mock_run.call_count, 2)
        self.assertEqual(result.conversation_id, "conv-recovered")

    def test_run_prompt_rejects_negative_max_timeout_retries(self) -> None:
        client = AgyClient(AgyConfig())
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                client.run_prompt(
                    prompt="hi",
                    cwd=Path(tmp),
                    dry_run=True,
                    max_timeout_retries=-1,
                )


class TestReviewTimeoutRetryWiring(unittest.TestCase):
    @patch("agy_runner.pipeline.push_branch")
    @patch("agy_runner.pipeline.ensure_committed")
    def test_review_and_fix_pr_enables_timeout_retry_only_for_readonly_review(
        self, _mock_commit: MagicMock, _mock_push: MagicMock
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            repo_cfg = RepoConfig(repo="alice/app", local_path=tmp)
            cfg = RunnerConfig(
                allowed_authors=("alice",),
                repos=(repo_cfg,),
                agy=AgyConfig(skills_dir=tmp),
                data_dir=tmp / "data",
                max_review_rounds=3,
                min_passing_severity_score=4,
                notify_macos=False,
            )
            pr = GitHubPR(
                113,
                "[3/4] Harden worker",
                "body",
                "https://x/113",
                "ai/issue-16-03-worker-edge-hardening",
                "ai/issue-16-02-worker-per-request-packs-and-keys",
                True,
                "OPEN",
            )
            gh = MagicMock()
            agy = MagicMock()
            agy.run_prompt.side_effect = [
                AgyResult(
                    "r1",
                    {
                        "overall_score": 2,
                        "merged_verdict": "Block",
                        "blocking_summary": "Fix rate limiter",
                        "review_markdown": "[S2] Fix rate limiter",
                    },
                    "c-rev-1",
                    10.0,
                    {},
                ),
                AgyResult("fixed", None, "c-fix-1", 8.0, {}),
                AgyResult(
                    "r2",
                    {
                        "overall_score": 5,
                        "merged_verdict": "Pass",
                        "blocking_summary": "None",
                        "review_markdown": "Clean",
                    },
                    "c-rev-2",
                    9.0,
                    {},
                ),
            ]

            passed, score = review_and_fix_pr(
                config=cfg,
                repo_cfg=repo_cfg,
                pr=pr,
                worktree_dir=tmp,
                base_ref="origin/ai/issue-16-02-worker-per-request-packs-and-keys",
                sub_issue_number=109,
                parent_issue_number=16,
                gh=gh,
                agy=agy,
            )

        self.assertTrue(passed)
        self.assertEqual(score, 5)
        self.assertEqual(agy.run_prompt.call_count, 3)
        # Round 1 review and Round 2 review opt into 1 timeout retry; fixer does not.
        self.assertEqual(agy.run_prompt.call_args_list[0].kwargs.get("max_timeout_retries"), 1)
        self.assertEqual(agy.run_prompt.call_args_list[1].kwargs.get("max_timeout_retries", 0), 0)
        self.assertEqual(agy.run_prompt.call_args_list[2].kwargs.get("max_timeout_retries"), 1)


class TestWatcherAutoResume(unittest.TestCase):
    def test_issue_run_state_can_auto_resume_matrix(self) -> None:
        sample_ticket = [{"number": 109, "title": "Slice 3", "slug": "slice-3"}]
        sample_stack = [
            StackEntry(109, "Slice 3", "ai/issue-16-03", "main", 113, "https://x/113", "draft")
        ]

        for status in ("failed", "needs_human", "ready"):
            self.assertTrue(
                IssueRunState("alice/app", 16, status, tickets=sample_ticket).can_auto_resume
            )
            self.assertTrue(
                IssueRunState("alice/app", 16, status, stack=sample_stack).can_auto_resume
            )
            self.assertFalse(
                IssueRunState("alice/app", 16, status).can_auto_resume
            )

        for status in ("running", "completed", "closed"):
            self.assertFalse(
                IssueRunState(
                    "alice/app",
                    16,
                    status,
                    tickets=sample_ticket,
                    stack=sample_stack,
                ).can_auto_resume
            )

    @patch("agy_runner.watcher.reconcile_merged_stacks")
    @patch("agy_runner.watcher.run_issue_pipeline")
    def test_watcher_auto_resumes_only_when_saved_resumable_state_exists(
        self, mock_pipeline: MagicMock, _mock_reconcile: MagicMock
    ) -> None:
        cases = [
            (
                "failed_with_tickets",
                IssueRunState(
                    "alice/app",
                    16,
                    "failed",
                    tickets=[{"number": 109, "title": "Slice 3", "slug": "slice-3"}],
                ),
                True,
            ),
            (
                "needs_human_with_tickets",
                IssueRunState(
                    "alice/app",
                    17,
                    "needs_human",
                    tickets=[{"number": 110, "title": "Slice 1", "slug": "slice-1"}],
                ),
                True,
            ),
            (
                "failed_before_tickets_saved",
                IssueRunState("alice/app", 18, "failed"),
                False,
            ),
            (
                "completed_with_tickets",
                IssueRunState(
                    "alice/app",
                    19,
                    "completed",
                    tickets=[{"number": 111, "title": "Slice 1", "slug": "slice-1"}],
                ),
                False,
            ),
            ("brand_new_issue", None, False),
        ]

        for label, saved_state, expected_resume in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp_str:
                tmp = Path(tmp_str)
                repo_cfg = RepoConfig(repo="alice/app", local_path=tmp)
                cfg = RunnerConfig(
                    allowed_authors=("alice",),
                    repos=(repo_cfg,),
                    agy=AgyConfig(skills_dir=tmp),
                    data_dir=tmp / "data",
                    notify_macos=False,
                )
                store = StateStore(tmp / "state.json")
                issue_number = saved_state.parent_issue if saved_state is not None else 20
                if saved_state is not None:
                    store.save_issue(saved_state)

                gh = MagicMock()
                gh.list_open_prs_by_label.return_value = []
                gh.list_labeled_issues.return_value = [
                    GitHubIssue(
                        number=issue_number,
                        title="Parent",
                        body="Body",
                        url=f"https://github.com/alice/app/issues/{issue_number}",
                        author="alice",
                        labels=("ai-build",),
                    )
                ]
                agy = MagicMock()
                mock_pipeline.reset_mock()

                poll_once(config=cfg, gh=gh, agy=agy, state_store=store)

                self.assertEqual(mock_pipeline.call_count, 1)
                self.assertEqual(mock_pipeline.call_args.kwargs["issue_number"], issue_number)
                self.assertIs(mock_pipeline.call_args.kwargs["resume"], expected_resume)


if __name__ == "__main__":
    unittest.main()
