"""Unit tests for GitHub retries/timeouts, agy diagnostics, prompt paths, and pretty logging."""

from __future__ import annotations

import io
import json
import logging
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from agy_runner.agy import AgyResult, AgyRunError, _display_cwd, parse_agy_json_output
from agy_runner.config import AgyConfig, RepoConfig, RunnerConfig
from agy_runner.github import (
    GitHubClient,
    GitHubError,
    GitHubIssue,
    is_transient_github_error,
)
from agy_runner.logging_utils import PrettyFormatter, _supports_color, setup_logging
from agy_runner.prompts import build_to_spec_prompt, build_to_tickets_prompt
from agy_runner.state import IssueRunState, StackEntry, StateStore
from agy_runner.watcher import ParallelWatcher


class TestGitHubRetriesAndTimeouts(unittest.TestCase):
    def test_transient_error_classifier(self) -> None:
        self.assertTrue(
            is_transient_github_error(
                'Post "https://api.github.com/graphql": read: connection reset by peer'
            )
        )
        self.assertTrue(is_transient_github_error("HTTP 502: Bad Gateway"))
        self.assertFalse(is_transient_github_error("HTTP 404: Not Found"))
        self.assertFalse(is_transient_github_error("authentication required"))

    @patch("agy_runner.github.time.sleep")
    @patch("agy_runner.github.subprocess.run")
    def test_read_calls_retry_transient_connection_reset(
        self, mock_run: MagicMock, mock_sleep: MagicMock
    ) -> None:
        mock_run.side_effect = [
            subprocess.CompletedProcess(
                ["gh"], 1, stdout="", stderr="read: connection reset by peer"
            ),
            subprocess.CompletedProcess(
                ["gh"],
                0,
                stdout=json.dumps(
                    [
                        {
                            "number": 50,
                            "title": "PR 50",
                            "body": "Body",
                            "url": "https://x/50",
                            "headRefName": "b1",
                            "baseRefName": "main",
                            "isDraft": False,
                            "state": "OPEN",
                        }
                    ]
                ),
                stderr="",
            ),
        ]
        gh = GitHubClient(max_retries=2, retry_backoff_seconds=0.5, timeout_seconds=15.0)
        with self.assertLogs("agy_runner.github", level="WARNING") as cm:
            prs = gh.list_open_prs_by_label("alice/app", "ai-pr")

        self.assertEqual(len(prs), 1)
        self.assertEqual(prs[0].number, 50)
        self.assertEqual(mock_run.call_count, 2)
        self.assertEqual(mock_run.call_args.kwargs["timeout"], 15.0)
        mock_sleep.assert_called_once_with(0.5)
        self.assertTrue(any("Transient GitHub error" in line for line in cm.output))

    @patch("agy_runner.github.time.sleep")
    @patch("agy_runner.github.subprocess.run")
    def test_timeout_is_retried_and_respects_stop_check(
        self, mock_run: MagicMock, mock_sleep: MagicMock
    ) -> None:
        # 1. Timeout on first attempt retries and succeeds on second attempt.
        mock_run.side_effect = [
            subprocess.TimeoutExpired(["gh"], timeout=10.0),
            subprocess.CompletedProcess(["gh"], 0, stdout="[]", stderr=""),
        ]
        gh = GitHubClient(max_retries=2, retry_backoff_seconds=0.5, timeout_seconds=10.0)
        with self.assertLogs("agy_runner.github", level="WARNING"):
            issues = gh.list_labeled_issues("alice/app", "ai-build")
        self.assertEqual(issues, [])
        self.assertEqual(mock_run.call_count, 2)
        mock_sleep.assert_called_once_with(0.5)

        # 2. When should_stop is True, transient errors abort immediately without sleeping.
        mock_run.reset_mock()
        mock_sleep.reset_mock()
        mock_run.side_effect = subprocess.TimeoutExpired(["gh"], timeout=10.0)
        gh.set_stop_check(lambda: True)
        with self.assertRaises(GitHubError) as ctx:
            gh.list_labeled_issues("alice/app", "ai-build")
        self.assertIn("timed out", str(ctx.exception))
        self.assertEqual(mock_run.call_count, 1)
        mock_sleep.assert_not_called()

    @patch("agy_runner.github.time.sleep")
    @patch("agy_runner.github.subprocess.run")
    def test_non_transient_errors_and_comments_do_not_retry(
        self, mock_run: MagicMock, mock_sleep: MagicMock
    ) -> None:
        gh = GitHubClient(max_retries=2, retry_backoff_seconds=0.5)

        # Non-transient error on read call should fail immediately.
        mock_run.return_value = subprocess.CompletedProcess(
            ["gh"], 1, stdout="", stderr="HTTP 404: Not Found"
        )
        with self.assertRaises(GitHubError):
            gh.list_open_prs_by_label("alice/app", "ai-pr")
        self.assertEqual(mock_run.call_count, 1)
        mock_sleep.assert_not_called()

        # Non-idempotent comment write must NOT retry even on transient reset.
        mock_run.reset_mock()
        mock_run.return_value = subprocess.CompletedProcess(
            ["gh"], 1, stdout="", stderr="read: connection reset by peer"
        )
        with self.assertRaises(GitHubError):
            gh.comment_on_issue("alice/app", 10, "hello")
        self.assertEqual(mock_run.call_count, 1)
        mock_sleep.assert_not_called()

    def test_watcher_logs_warning_instead_of_traceback_on_github_poll_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            repo_cfg = RepoConfig(repo="alice/app", local_path=tmp)
            cfg = RunnerConfig(
                allowed_authors=("alice",),
                repos=(repo_cfg,),
                agy=AgyConfig(skills_dir=tmp),
                data_dir=tmp / "data",
                notify_macos=False,
            )
            gh = MagicMock()
            gh.list_open_prs_by_label.side_effect = GitHubError(
                "connection reset by peer"
            )
            gh.list_labeled_issues.side_effect = GitHubError(
                "connection reset by peer"
            )
            watcher = ParallelWatcher(
                config=cfg,
                gh=gh,
                agy=MagicMock(),
                state_store=StateStore(tmp / "state.json"),
            )
            try:
                with self.assertLogs("agy_runner.watcher", level="WARNING") as cm:
                    watcher.poll_tick()
                self.assertEqual(len(cm.records), 2)
                self.assertTrue(
                    all(
                        rec.levelno == logging.WARNING and rec.exc_info is None
                        for rec in cm.records
                    )
                )
                self.assertTrue(any("Skipped PR poll" in line for line in cm.output))
                self.assertTrue(any("Skipped issue poll" in line for line in cm.output))
            finally:
                watcher.shutdown()


class TestAgyDiagnosticsAndPrompts(unittest.TestCase):
    def test_missing_structured_output_on_empty_response_includes_hint_and_stderr(
        self,
    ) -> None:
        raw = json.dumps(
            {
                "conversation_id": "conv-abc",
                "status": "SUCCESS",
                "response": "",
                "duration_seconds": 90.7,
            }
        )
        with self.assertRaises(AgyRunError) as ctx:
            parse_agy_json_output(
                raw, expect_structured=True, stderr="permission warning on stderr"
            )
        msg = str(ctx.exception)
        self.assertIn("conv=conv-abc", msg)
        self.assertIn("headless mode", msg)
        self.assertIn("transcript.jsonl", msg)
        self.assertIn("permission warning on stderr", msg)

    def test_non_success_status_includes_stderr_preview(self) -> None:
        raw = json.dumps({"status": "FAILED", "error": "boom"})
        with self.assertRaises(AgyRunError) as ctx:
            parse_agy_json_output(raw, stderr="cli stderr detail")
        self.assertIn("FAILED", str(ctx.exception))
        self.assertIn("cli stderr detail", str(ctx.exception))

    def test_display_cwd_uses_last_worktrees_segment(self) -> None:
        path = Path("/Users/alice/worktrees/data/worktrees/alice__app/issue-10")
        self.assertEqual(_display_cwd(path), "alice__app/issue-10")

    def test_parse_agy_json_output_preserves_stderr(self) -> None:
        raw = json.dumps(
            {
                "conversation_id": "conv-stderr",
                "status": "SUCCESS",
                "response": "Done",
                "duration_seconds": 1.2,
            }
        )
        res = parse_agy_json_output(raw, stderr="  warning line  \n")
        self.assertEqual(res.stderr, "warning line")

    def test_agy_result_format_diagnostic_normalizes_status_and_fits_budget(self) -> None:
        missing_status = AgyResult("", None, "conv-1", 1.0, {}, stderr="err")
        diag_empty = missing_status.format_diagnostic("No commits")
        self.assertIn("status=unknown", diag_empty)
        self.assertNotIn("status=UNKNOWN", diag_empty)
        self.assertIn("conv-1/.system_generated/logs/transcript.jsonl", diag_empty)
        self.assertIn("stderr preview: err", diag_empty)

        verbose = AgyResult(
            "R" * 1200, None, "conv-long-12345678", 2.0, {"status": "SUCCESS"}, stderr="E" * 900
        )
        diag_long = verbose.format_diagnostic("Implement step produced no commits for sub-ticket #104")
        self.assertLessEqual(len(diag_long), 1500)
        self.assertIn("Transcript:", diag_long)
        self.assertIn("stderr preview:", diag_long)

    @patch("agy_runner.github.subprocess.run")
    def test_github_get_issue_parses_state_field(self, mock_run: MagicMock) -> None:
        mock_run.return_value = subprocess.CompletedProcess(
            ["gh"],
            0,
            stdout=json.dumps(
                {
                    "number": 16,
                    "title": "Deploy Worker",
                    "body": "Body",
                    "url": "https://github.com/alice/app/issues/16",
                    "author": {"login": "alice"},
                    "labels": [],
                    "comments": [],
                    "state": "CLOSED",
                }
            ),
            stderr="",
        )
        client = GitHubClient(max_retries=0)
        issue = client.get_issue("alice/app", 16)
        self.assertEqual(issue.state, "CLOSED")
        cmd = mock_run.call_args.args[0]
        self.assertIn("state", cmd[cmd.index("--json") + 1].split(","))

    @patch("agy_runner.github.subprocess.run")
    def test_github_get_ref_state_minimal_fields_pr_fallback_and_no_transient_double_retry(
        self, mock_run: MagicMock
    ) -> None:
        client = GitHubClient(max_retries=0)

        # 1. Open issue uses minimal --json title,state (no body/comments)
        mock_run.return_value = subprocess.CompletedProcess(
            ["gh"], 0, stdout=json.dumps({"title": "Deploy Worker", "state": "OPEN"}), stderr=""
        )
        ref = client.get_ref_state("alice/app", 16)
        self.assertFalse(ref.is_resolved)
        self.assertEqual(ref.format_ref(), "#16 (Deploy Worker — OPEN)")
        cmd = mock_run.call_args.args[0]
        self.assertEqual(cmd[cmd.index("--json") + 1], "title,state")

        # 2. Non-transient issue lookup miss falls back to PR lookup (MERGED vs CLOSED unmerged)
        mock_run.reset_mock()
        mock_run.side_effect = [
            subprocess.CompletedProcess(["gh"], 1, stdout="", stderr="Could not resolve to an Issue"),
            subprocess.CompletedProcess(["gh"], 0, stdout=json.dumps({"title": "Merged PR", "state": "MERGED"}), stderr=""),
        ]
        merged_ref = client.get_ref_state("alice/app", 99)
        self.assertTrue(merged_ref.is_resolved)
        self.assertEqual(mock_run.call_count, 2)

        mock_run.reset_mock()
        mock_run.side_effect = [
            subprocess.CompletedProcess(["gh"], 1, stdout="", stderr="Could not resolve to an Issue"),
            subprocess.CompletedProcess(["gh"], 0, stdout=json.dumps({"title": "Closed PR", "state": "CLOSED"}), stderr=""),
        ]
        closed_unmerged = client.get_ref_state("alice/app", 100)
        self.assertFalse(closed_unmerged.is_resolved)
        self.assertEqual(closed_unmerged.format_ref(), "#100 (Closed PR — CLOSED)")

        # 3. Transient timeout or connection reset does NOT fall back to `gh pr view`
        for transient_side_effect in (
            subprocess.TimeoutExpired(["gh"], timeout=30.0),
            subprocess.CompletedProcess(["gh"], 1, stdout="", stderr="HTTP 502: Bad Gateway"),
        ):
            mock_run.reset_mock()
            mock_run.side_effect = [transient_side_effect]
            with self.assertLogs("agy_runner.github", level="WARNING"):
                unverified = client.get_ref_state("alice/app", 101)
            self.assertFalse(unverified.is_resolved)
            self.assertEqual(unverified.state, "UNVERIFIED")
            self.assertEqual(mock_run.call_count, 1)

    @patch("agy_runner.github.subprocess.run")
    def test_update_issue_labels_skips_absent_remove_labels_on_not_found(
        self, mock_run: MagicMock
    ) -> None:
        client = GitHubClient(max_retries=0)

        # 1. Missing label only in `remove` -> inspect current labels and retry with only present ones
        mock_run.side_effect = [
            subprocess.CompletedProcess(
                ["gh"],
                1,
                stdout="",
                stderr="failed to update https://github.com/alice/app/issues/12: 'ai-plan-review' not found",
            ),
            subprocess.CompletedProcess(
                ["gh"],
                0,
                stdout=json.dumps({"labels": [{"name": "AI-Needs-Human"}]}),
                stderr="",
            ),
            subprocess.CompletedProcess(["gh"], 0, stdout="", stderr=""),
        ]
        with self.assertLogs("agy_runner.github", level="WARNING") as cm:
            client.update_issue_labels(
                "alice/app",
                12,
                add=["ai-in-progress"],
                remove=["ai-build", "ai-needs-human", "ai-plan-review", "ai-plan-approved"],
            )
        self.assertEqual(mock_run.call_count, 3)
        retry_cmd = mock_run.call_args_list[2].args[0]
        self.assertEqual(
            retry_cmd,
            [
                "gh",
                "issue",
                "edit",
                "12",
                "--repo",
                "alice/app",
                "--add-label",
                "ai-in-progress",
                "--remove-label",
                "ai-needs-human",
            ],
        )
        self.assertTrue(any("ai-plan-review" in line and "setup-labels" in line for line in cm.output))

        # 2. Remove-only call where none of the labels are present on the issue becomes a clean no-op
        mock_run.reset_mock()
        mock_run.side_effect = [
            subprocess.CompletedProcess(
                ["gh"], 1, stdout="", stderr="failed to update issue: 'ai-plan-review' not found"
            ),
            subprocess.CompletedProcess(
                ["gh"], 0, stdout=json.dumps({"labels": []}), stderr=""
            ),
        ]
        with self.assertLogs("agy_runner.github", level="WARNING"):
            client.update_issue_labels("alice/app", 12, remove=["ai-plan-review", "ai-done"])
        self.assertEqual(mock_run.call_count, 2)

        # 3. Missing `add` label still raises with a `setup-labels` hint
        mock_run.reset_mock()
        mock_run.side_effect = [
            subprocess.CompletedProcess(
                ["gh"], 1, stdout="", stderr="failed to update issue: 'ai-plan-review' not found"
            ),
            subprocess.CompletedProcess(
                ["gh"], 0, stdout=json.dumps({"labels": []}), stderr=""
            ),
            subprocess.CompletedProcess(
                ["gh"], 1, stdout="", stderr="failed to update issue: 'ai-plan-review' not found"
            ),
        ]
        with self.assertLogs("agy_runner.github", level="WARNING"):
            with self.assertRaises(GitHubError) as ctx:
                client.update_issue_labels(
                    "alice/app",
                    12,
                    add=["ai-plan-review"],
                    remove=["ai-plan-approved"],
                )
        self.assertIn("setup-labels", str(ctx.exception))
        self.assertIn("ai-plan-review", str(ctx.exception))

        # 4. Non-label 404 error does NOT trigger fallback issue view
        mock_run.reset_mock()
        mock_run.side_effect = [
            subprocess.CompletedProcess(
                ["gh"], 1, stdout="", stderr="HTTP 404: Not Found"
            )
        ]
        with self.assertRaises(GitHubError):
            client.update_issue_labels("alice/app", 999, add=["ai-in-progress"], remove=["ai-build"])
        self.assertEqual(mock_run.call_count, 1)

    def test_prompts_steer_gh_away_from_command_substitution_and_scope_tmp_by_repo(
        self,
    ) -> None:
        issue = GitHubIssue(
            number=13,
            title="Build App Shell",
            body="Spec body",
            url="https://github.com/alice/app/issues/13",
            author="alice",
            labels=("ai-build",),
        )
        spec_a = build_to_spec_prompt(
            skills_dir=Path("/tmp/skills"), repo="alice/repo-a", issue=issue
        )
        spec_b = build_to_spec_prompt(
            skills_dir=Path("/tmp/skills"), repo="alice/repo-b", issue=issue
        )
        tickets_a = build_to_tickets_prompt(
            skills_dir=Path("/tmp/skills"), repo="alice/repo-a", parent_issue=issue
        )
        tickets_b = build_to_tickets_prompt(
            skills_dir=Path("/tmp/skills"), repo="alice/repo-b", parent_issue=issue
        )
        self.assertIn("/tmp/agy-alice-repo-a-issue-13-spec.md", spec_a)
        self.assertIn("/tmp/agy-alice-repo-b-issue-13-spec.md", spec_b)
        self.assertNotEqual(spec_a, spec_b)
        self.assertIn("$(...)", spec_a)
        self.assertIn("/tmp/agy-alice-repo-a-issue-13-ticket-1.md", tickets_a)
        self.assertIn("/tmp/agy-alice-repo-b-issue-13-ticket-1.md", tickets_b)
        self.assertIn("Do NOT use shell command substitution", tickets_a)
        self.assertIn("Do NOT run mutating `gh api`", tickets_a)

    def test_state_rejects_invalid_statuses_on_deserialization(self) -> None:
        with self.assertRaises(ValueError):
            StackEntry.from_dict(
                {
                    "sub_issue_number": 1,
                    "title": "T",
                    "branch": "b",
                    "base_branch": "main",
                    "pr_number": 5,
                    "pr_url": "https://x/5",
                    "status": "bogus_status",
                }
            )
        with self.assertRaises(ValueError):
            IssueRunState.from_dict(
                {"repo": "alice/app", "parent_issue": 1, "status": "not_real"}
            )


class TestPrettyLogging(unittest.TestCase):
    def test_pretty_formatter_aligns_components_and_multiline_exceptions(self) -> None:
        formatter = PrettyFormatter(use_color=False, include_date=True)
        record = logging.LogRecord(
            name="agy_runner.watcher",
            level=logging.WARNING,
            pathname=__file__,
            lineno=1,
            msg="First line\nSecond line",
            args=(),
            exc_info=None,
        )
        rendered = formatter.format(record)
        lines = rendered.splitlines()
        self.assertEqual(len(lines), 2)
        self.assertIn("WARN   watcher  │ First line", lines[0])
        self.assertTrue(lines[1].endswith("│ Second line"))
        self.assertEqual(lines[0].index("│"), lines[1].index("│"))
        self.assertNotIn("\033[", rendered)

        root = logging.getLogger()
        prev_handlers = list(root.handlers)
        prev_level = root.level
        try:
            buf = io.StringIO()
            setup_logging(verbose=False, stream=buf, use_color=True)
            logging.getLogger("agy_runner.git_ops").info("Synced branch")
            out = buf.getvalue()
            self.assertIn("\033[", out)
            self.assertIn("git     ", out)
            self.assertIn("Synced branch", out)

            buf_plain = io.StringIO()
            setup_logging(verbose=False, stream=buf_plain, use_color=False)
            try:
                raise RuntimeError("boom")
            except RuntimeError:
                logging.getLogger("agy_runner.pipeline").exception("Step failed")
            exc_lines = buf_plain.getvalue().splitlines()
            self.assertGreater(len(exc_lines), 2)
            gutter_col = exc_lines[0].index("│")
            self.assertTrue(all(line.index("│") == gutter_col for line in exc_lines))
        finally:
            root.handlers[:] = prev_handlers
            root.setLevel(prev_level)

    def test_no_color_empty_string_does_not_disable_color(self) -> None:
        tty_stream = MagicMock()
        tty_stream.isatty.return_value = True
        with patch.dict(os.environ, {"NO_COLOR": "", "TERM": "xterm-256color"}, clear=False):
            self.assertTrue(_supports_color(tty_stream))
        with patch.dict(os.environ, {"NO_COLOR": "1", "TERM": "xterm-256color"}, clear=False):
            self.assertFalse(_supports_color(tty_stream))


if __name__ == "__main__":
    unittest.main()
