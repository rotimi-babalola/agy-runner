"""Unit tests for agy-issue-runner."""

from __future__ import annotations

import json
import logging
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from agy_runner.agy import AgyResult, AgyRunError, parse_agy_json_output
from agy_runner.cli import build_parser, main as cli_main
from agy_runner.config import AgyConfig, RepoConfig, RunnerConfig, load_config
from agy_runner.git_ops import (
    _repo_lock,
    checkout_branch,
    ensure_worktree,
    push_branch,
)
from agy_runner.github import GitHubComment, GitHubError, GitHubIssue, GitHubPR
from agy_runner.pipeline import parse_tickets_from_issue_comments, run_issue_pipeline
from agy_runner.pr_chat import handle_pr_comment, matches_chat_trigger
from agy_runner.stack import BOT_MARKER, render_stack_table, upsert_stack_table
from agy_runner.state import IssueRunState, StackEntry, StateStore
from agy_runner.watcher import ParallelWatcher, poll_once


class TestConfig(unittest.TestCase):
    def test_load_valid_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "allowed_authors": ["Alice-Dev"],
                        "repos": [
                            {"repo": "alice/app", "local_path": tmp}
                        ],
                    }
                ),
                encoding="utf-8",
            )
            cfg = load_config(cfg_path)
            self.assertTrue(cfg.is_author_allowed("alice-dev"))
            self.assertFalse(cfg.is_author_allowed("stranger"))
            self.assertEqual(cfg.max_review_rounds, 3)
            self.assertEqual(cfg.min_passing_severity_score, 4)

    def test_rejects_empty_allowed_authors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.json"
            cfg_path.write_text(
                json.dumps(
                    {"allowed_authors": [], "repos": [{"repo": "a/b", "local_path": tmp}]}
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_config(cfg_path)

    def test_max_concurrent_issues_capped_at_three(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for bad_value in (0, 4):
                cfg_path = Path(tmp) / f"bad-{bad_value}.json"
                cfg_path.write_text(
                    json.dumps(
                        {
                            "allowed_authors": ["alice"],
                            "repos": [{"repo": "alice/app", "local_path": tmp}],
                            "max_concurrent_issues": bad_value,
                        }
                    ),
                    encoding="utf-8",
                )
                with self.assertRaises(ValueError):
                    load_config(cfg_path)

            ok_path = Path(tmp) / "ok.json"
            ok_path.write_text(
                json.dumps(
                    {
                        "allowed_authors": ["alice"],
                        "repos": [{"repo": "alice/app", "local_path": tmp}],
                        "max_concurrent_issues": 3,
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(load_config(ok_path).max_concurrent_issues, 3)

    def test_init_and_add_repo_cli(self) -> None:
        root = logging.getLogger()
        prev_handlers = list(root.handlers)
        prev_level = root.level
        try:
            with tempfile.TemporaryDirectory() as tmp:
                cfg_path = Path(tmp) / "config.json"
                rc1 = cli_main(
                    [
                        "--config",
                        str(cfg_path),
                        "init",
                        "--github-user",
                        "alice",
                        "--repo",
                        "alice/repo-one",
                        "--local-path",
                        tmp,
                    ]
                )
                self.assertEqual(rc1, 0)

                rc2 = cli_main(
                    [
                        "--config",
                        str(cfg_path),
                        "add-repo",
                        "--repo",
                        "alice/repo-two",
                        "--local-path",
                        tmp,
                        "--default-branch",
                        "master",
                    ]
                )
                self.assertEqual(rc2, 0)

                # Duplicate repo should be rejected cleanly
                rc_dup = cli_main(
                    [
                        "--config",
                        str(cfg_path),
                        "add-repo",
                        "--repo",
                        "alice/repo-two",
                        "--local-path",
                        tmp,
                    ]
                )
                self.assertEqual(rc_dup, 1)

                cfg = load_config(cfg_path)
                self.assertEqual(len(cfg.repos), 2)
                self.assertEqual(cfg.repos[1].repo, "alice/repo-two")
        finally:
            root.handlers[:] = prev_handlers
            root.setLevel(prev_level)
            self.assertEqual(cfg.repos[1].default_branch, "master")

    def test_verbose_flag_works_before_or_after_subcommand(self) -> None:
        parser = build_parser()
        args_before = parser.parse_args(["-v", "run", "--repo", "a/b", "--issue", "1"])
        args_after = parser.parse_args(["run", "--repo", "a/b", "--issue", "1", "-v"])
        self.assertTrue(args_before.verbose)
        self.assertTrue(args_after.verbose)


class TestAgyParser(unittest.TestCase):
    def test_parses_structured_envelope(self) -> None:
        raw = json.dumps(
            {
                "conversation_id": "conv-123",
                "status": "SUCCESS",
                "response": "Done",
                "duration_seconds": 4.2,
                "structured_output": {"overall_score": 4, "review_markdown": "Looks good"},
            }
        )
        res = parse_agy_json_output(raw, expect_structured=True)
        self.assertEqual(res.conversation_id, "conv-123")
        self.assertEqual(res.structured_output["overall_score"], 4)

    def test_falls_back_to_fenced_json_in_response(self) -> None:
        raw = json.dumps(
            {
                "status": "SUCCESS",
                "response": 'Summary:\n```json\n{"overall_score": 2}\n```',
            }
        )
        res = parse_agy_json_output(raw, expect_structured=True)
        self.assertEqual(res.structured_output["overall_score"], 2)

    def test_raises_on_failed_status(self) -> None:
        raw = json.dumps({"status": "ERROR", "error": "timeout"})
        with self.assertRaises(AgyRunError):
            parse_agy_json_output(raw)


class TestStackTableAndState(unittest.TestCase):
    def test_upsert_stack_table_replaces_in_place(self) -> None:
        stack = [
            StackEntry(101, "Step 1", "ai/issue-10-01", "main", 50, "https://x/50", "ready", 5),
            StackEntry(102, "Step 2", "ai/issue-10-02", "ai/issue-10-01", 51, "https://x/51", "draft", 3),
        ]
        table1 = render_stack_table(parent_issue=10, stack=stack[:1], current_pr_number=50)
        body = upsert_stack_table("Intro text", table1)
        self.assertIn("#50 **(this PR)**", body)

        table2 = render_stack_table(parent_issue=10, stack=stack, current_pr_number=50)
        updated = upsert_stack_table(body, table2)
        self.assertEqual(updated.count("Stacked PRs for #10"), 1)
        self.assertIn("#51", updated)
        self.assertIn("Intro text", updated)

    def test_state_store_roundtrip_and_pr_lookup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = StateStore(Path(tmp) / "state.json")
            state = IssueRunState(
                repo="alice/app",
                parent_issue=10,
                status="ready",
                stack=[
                    StackEntry(11, "First", "b1", "main", 21, "https://x/21", "ready", 4),
                    StackEntry(12, "Second", "b2", "b1", 22, "https://x/22", "ready", 5),
                ],
            )
            store.save_issue(state)

            reloaded = StateStore(Path(tmp) / "state.json")
            found = reloaded.find_stack_for_pr("alice/app", 22)
            self.assertIsNotNone(found)
            found_state, idx = found
            self.assertEqual(found_state.parent_issue, 10)
            self.assertEqual(idx, 1)

            self.assertFalse(reloaded.is_comment_handled("alice/app", "issue:999"))
            reloaded.mark_comment_handled("alice/app", "issue:999")
            self.assertTrue(reloaded.is_comment_handled("alice/app", "issue:999"))


class TestPipelineFlow(unittest.TestCase):
    def _make_config(self, tmp: Path) -> tuple[RunnerConfig, RepoConfig]:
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
        return cfg, repo_cfg

    @patch("agy_runner.pipeline.push_branch")
    @patch("agy_runner.pipeline.has_commits_ahead", return_value=True)
    @patch("agy_runner.pipeline.has_uncommitted_changes", return_value=False)
    @patch("agy_runner.pipeline.checkout_branch")
    @patch("agy_runner.pipeline.ensure_worktree")
    def test_stacked_pr_review_fix_loop_passes_on_round_2(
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

            gh = MagicMock()
            gh.get_issue.return_value = GitHubIssue(
                number=10,
                title="Add exports",
                body="Rough idea",
                url="https://github.com/alice/app/issues/10",
                author="alice",
                labels=("ai-build",),
            )
            gh.create_draft_pr.side_effect = [
                GitHubPR(50, "[1/2] Slice 1", "body", "https://x/50", "ai/issue-10-01-slice-1", "main", True, "OPEN"),
                GitHubPR(51, "[2/2] Slice 2", "body", "https://x/51", "ai/issue-10-02-slice-2", "ai/issue-10-01-slice-1", True, "OPEN"),
            ]
            gh.get_pr.side_effect = lambda _repo, num: GitHubPR(
                num, f"PR {num}", "body", f"https://x/{num}", f"b{num}", "main", True, "OPEN"
            )

            agy = MagicMock()
            agy.run_prompt.side_effect = [
                # 1. to-spec
                AgyResult("spec ok", {"spec_updated": True, "summary": "Spec added"}, "c1", 1.0, {}),
                # 2. to-tickets -> 2 stacked slices
                AgyResult(
                    "tickets ok",
                    {
                        "rationale": "Two vertical slices",
                        "tickets": [
                            {"number": 11, "title": "Slice 1", "slug": "slice-1", "blocked_by": [], "deliverable": "D1"},
                            {"number": 12, "title": "Slice 2", "slug": "slice-2", "blocked_by": [11], "deliverable": "D2"},
                        ],
                    },
                    "c2",
                    1.0,
                    {},
                ),
                # 3. PR #50 implement
                AgyResult("implemented 1", None, "c3", 1.0, {}),
                # 4. PR #50 review round 1 -> score 2/5 (triggers fixer!)
                AgyResult("r1", {"overall_score": 2, "merged_verdict": "Block", "blocking_summary": "Fix X", "review_markdown": "Found [S2]"}, "c4", 1.0, {}),
                # 5. PR #50 fixer
                AgyResult("fixed", None, "c5", 1.0, {}),
                # 6. PR #50 review round 2 -> score 4/5 (passes!)
                AgyResult("r2", {"overall_score": 4, "merged_verdict": "Pass", "blocking_summary": "None", "review_markdown": "Clean"}, "c6", 1.0, {}),
                # 7. PR #51 implement
                AgyResult("implemented 2", None, "c7", 1.0, {}),
                # 8. PR #51 review round 1 -> score 5/5 (passes immediately!)
                AgyResult("r3", {"overall_score": 5, "merged_verdict": "Pass", "blocking_summary": "None", "review_markdown": "Ship it"}, "c8", 1.0, {}),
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
            self.assertEqual(len(result.stack), 2)
            # Second branch must stack on top of first PR's branch
            self.assertEqual(result.stack[0].base_branch, "main")
            self.assertEqual(result.stack[1].base_branch, "ai/issue-10-01-slice-1")
            self.assertEqual(result.stack[0].last_score, 4)
            self.assertEqual(result.stack[1].last_score, 5)
            self.assertEqual(gh.mark_pr_ready.call_count, 2)
            # Confirm 2nd checkout branched off origin/<first-branch>
            self.assertEqual(
                mock_checkout.call_args_list[1].kwargs["base_ref"],
                "origin/ai/issue-10-01-slice-1",
            )
            # Confirm review calls do NOT force --mode plan (which pauses for plan approval)
            for call in agy.run_prompt.call_args_list:
                self.assertNotEqual(call.kwargs.get("mode_override"), "plan")

    def test_pr_comment_ignores_bot_marker_and_non_allowed_author(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            cfg, repo_cfg = self._make_config(tmp)
            store = StateStore(tmp / "state.json")
            gh = MagicMock()
            agy = MagicMock()
            pr = GitHubPR(50, "PR", "body", "https://x/50", "b1", "main", False, "OPEN")

            # Bot's own comment containing /agy should never trigger a reply loop
            bot_comment = GitHubComment(
                id="issue:1",
                author="alice",
                body=f"{BOT_MARKER}\nComment `/agy ...` anytime.",
                created_at="2026-12-18T10:00:00Z",
                url="https://x",
                kind="issue_comment",
            )
            handle_pr_comment(
                config=cfg,
                repo_cfg=repo_cfg,
                pr=pr,
                comment=bot_comment,
                gh=gh,
                agy=agy,
                state_store=store,
            )
            agy.run_prompt.assert_not_called()

            # Untrusted author should be ignored
            other_comment = GitHubComment(
                id="issue:2",
                author="random-user",
                body="/agy delete everything",
                created_at="2026-12-18T10:01:00Z",
                url="https://x",
                kind="issue_comment",
            )
            handle_pr_comment(
                config=cfg,
                repo_cfg=repo_cfg,
                pr=pr,
                comment=other_comment,
                gh=gh,
                agy=agy,
                state_store=store,
            )
            agy.run_prompt.assert_not_called()

    def test_chat_trigger_ignores_urls_and_paths(self) -> None:
        self.assertTrue(matches_chat_trigger("/agy why did you do this?", "/agy"))
        self.assertTrue(matches_chat_trigger("Hey\n/agy: explain line 4", "/agy"))
        self.assertFalse(matches_chat_trigger("See https://example.com/agy/docs", "/agy"))
        self.assertFalse(matches_chat_trigger("Edited foo/agy.py", "/agy"))

    @patch("agy_runner.pipeline.push_branch")
    @patch("agy_runner.pipeline.has_commits_ahead", return_value=True)
    @patch("agy_runner.pipeline.has_uncommitted_changes", return_value=False)
    @patch("agy_runner.pipeline.checkout_existing_remote_branch")
    @patch("agy_runner.pipeline.checkout_branch")
    @patch("agy_runner.pipeline.ensure_worktree")
    def test_resume_finishes_existing_draft_pr_and_builds_remaining_stack(
        self,
        _mock_wt: MagicMock,
        mock_checkout: MagicMock,
        mock_checkout_existing: MagicMock,
        _mock_uncommitted: MagicMock,
        _mock_ahead: MagicMock,
        _mock_push: MagicMock,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            cfg, repo_cfg = self._make_config(tmp)
            store = StateStore(tmp / "state.json")

            # Simulate an older interrupted run where state.json had PR #50 as draft,
            # and tickets are recovered from the parent issue's bot comment.
            store.save_issue(
                IssueRunState(
                    repo="alice/app",
                    parent_issue=10,
                    status="failed",
                    stack=[
                        StackEntry(
                            11,
                            "Slice 1",
                            "ai/issue-10-01-slice-1",
                            "main",
                            50,
                            "https://x/50",
                            "draft",
                        )
                    ],
                )
            )

            bot_summary = (
                f"{BOT_MARKER}\n"
                "Spec updated and split into **2** ordered sub-ticket(s):\n\n"
                "1. #11 — Slice 1\n"
                "2. #12 — Slice 2\n"
            )
            self.assertEqual(
                [t["number"] for t in parse_tickets_from_issue_comments(({"body": bot_summary},))],
                [11, 12],
            )

            gh = MagicMock()
            gh.get_issue.return_value = GitHubIssue(
                number=10,
                title="Add exports",
                body="Full spec",
                url="https://github.com/alice/app/issues/10",
                author="alice",
                labels=("ai-needs-human",),
                comments=({"body": bot_summary},),
            )
            pr50 = GitHubPR(
                50, "[1/2] Slice 1", "body", "https://x/50", "ai/issue-10-01-slice-1", "main", True, "OPEN"
            )
            pr51 = GitHubPR(
                51,
                "[2/2] Slice 2",
                "body",
                "https://x/51",
                "ai/issue-10-02-slice-2",
                "ai/issue-10-01-slice-1",
                True,
                "OPEN",
            )
            gh.get_pr.side_effect = lambda _repo, num: pr50 if num == 50 else pr51
            gh.find_pr_by_head.return_value = None
            gh.create_draft_pr.return_value = pr51

            agy = MagicMock()
            agy.run_prompt.side_effect = [
                # 1. Review existing Draft PR #50 -> passes immediately!
                AgyResult("r1", {"overall_score": 4, "merged_verdict": "Pass", "blocking_summary": "None", "review_markdown": "Clean"}, "c1", 1.0, {}),
                # 2. Implement remaining ticket #12
                AgyResult("impl2", None, "c2", 1.0, {}),
                # 3. Review PR #51 -> passes!
                AgyResult("r2", {"overall_score": 5, "merged_verdict": "Pass", "blocking_summary": "None", "review_markdown": "Ship it"}, "c3", 1.0, {}),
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
            self.assertEqual(len(result.stack), 2)
            # Only 3 agy turns ran (no to-spec, no to-tickets, no re-implement of #11)
            self.assertEqual(agy.run_prompt.call_count, 3)
            mock_checkout_existing.assert_called_once()
            # Ticket #12 branched cleanly off PR #50's branch
            mock_checkout.assert_called_once()
            self.assertEqual(
                mock_checkout.call_args.kwargs["base_ref"],
                "origin/ai/issue-10-01-slice-1",
            )
            self.assertEqual(gh.mark_pr_ready.call_count, 2)

    @patch("agy_runner.pipeline.push_branch")
    @patch("agy_runner.pipeline.has_commits_ahead", return_value=True)
    @patch("agy_runner.pipeline.has_uncommitted_changes", return_value=False)
    @patch("agy_runner.pipeline.checkout_branch")
    @patch("agy_runner.pipeline.ensure_worktree")
    def test_pauses_cleanly_on_unresolved_external_blockers_and_resumes_when_closed(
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

            parent_issue = GitHubIssue(
                number=15,
                title="Release V1",
                body="Spec",
                url="https://github.com/alice/app/issues/15",
                author="alice",
                labels=("ai-build",),
            )
            blocker_16_open = GitHubIssue(
                number=16,
                title="Deploy Worker",
                body="",
                url="https://github.com/alice/app/issues/16",
                author="alice",
                labels=(),
                state="OPEN",
            )
            blocker_17_open = GitHubIssue(
                number=17,
                title="Configure Custom Domain",
                body="",
                url="https://github.com/alice/app/issues/17",
                author="alice",
                labels=(),
                state="OPEN",
            )

            issues_by_num = {
                15: parent_issue,
                16: blocker_16_open,
                17: blocker_17_open,
            }
            gh = MagicMock()
            gh.get_issue.side_effect = lambda _repo, num: issues_by_num[num]
            pr105 = GitHubPR(
                105, "[1/2] Slice 1", "body", "https://x/105", "ai/issue-15-01-slice-1", "main", True, "OPEN"
            )
            pr106 = GitHubPR(
                106, "[2/2] Slice 2", "body", "https://x/106", "ai/issue-15-02-slice-2", "ai/issue-15-01-slice-1", True, "OPEN"
            )
            gh.create_draft_pr.side_effect = [pr105, pr106]
            gh.get_pr.side_effect = lambda _repo, num: pr105 if num == 105 else pr106
            gh.find_pr_by_head.return_value = None

            agy = MagicMock()
            agy.run_prompt.side_effect = [
                # 1. to-spec
                AgyResult("spec ok", {"spec_updated": True, "summary": "Spec"}, "c1", 1.0, {}),
                # 2. to-tickets: slice 2 depends on slice 1 (in-stack) plus external #16, #17
                AgyResult(
                    "tickets ok",
                    {
                        "rationale": "Two slices",
                        "tickets": [
                            {"number": 103, "title": "Slice 1", "slug": "slice-1", "blocked_by": [15], "deliverable": "D1"},
                            {"number": 104, "title": "Slice 2", "slug": "slice-2", "blocked_by": [103, 16, 17], "deliverable": "D2"},
                        ],
                    },
                    "c2",
                    1.0,
                    {},
                ),
                # 3. Slice 1 implement & review
                AgyResult("impl 1", None, "c3", 1.0, {}),
                AgyResult("r1", {"overall_score": 4, "merged_verdict": "Pass", "blocking_summary": "None", "review_markdown": "OK"}, "c4", 1.0, {}),
            ]

            paused = run_issue_pipeline(
                config=cfg,
                repo_cfg=repo_cfg,
                issue_number=15,
                gh=gh,
                agy=agy,
                state_store=store,
            )

            self.assertEqual(paused.status, "needs_human")
            self.assertEqual(len(paused.stack), 1)
            self.assertEqual(paused.stack[0].status, "ready")
            # Slice 2 was never checked out or sent to agy while #16 and #17 were open
            self.assertEqual(agy.run_prompt.call_count, 4)
            self.assertEqual(mock_checkout.call_count, 1)

            pause_comment = gh.comment_on_issue.call_args_list[-1].args[2]
            self.assertIn("#104", pause_comment)
            self.assertIn("#16 (Deploy Worker — OPEN)", pause_comment)
            self.assertIn("#17 (Configure Custom Domain — OPEN)", pause_comment)
            self.assertIn("--resume", pause_comment)
            self.assertIn("### Stacked PRs for #15", pause_comment)

            # Now close #16 and #17 and resume: slice 1 is already ready, slice 2 proceeds!
            issues_by_num[16] = GitHubIssue(
                16, "Deploy Worker", "", "https://github.com/alice/app/issues/16", "alice", (), state="CLOSED"
            )
            issues_by_num[17] = GitHubIssue(
                17, "Configure Custom Domain", "", "https://github.com/alice/app/issues/17", "alice", (), state="CLOSED"
            )
            pr105_ready = GitHubPR(
                105, "[1/2] Slice 1", "body", "https://x/105", "ai/issue-15-01-slice-1", "main", False, "OPEN"
            )
            gh.get_pr.side_effect = lambda _repo, num: pr105_ready if num == 105 else pr106
            agy.run_prompt.side_effect = [
                AgyResult("impl 2", None, "c5", 1.0, {}),
                AgyResult("r2", {"overall_score": 5, "merged_verdict": "Pass", "blocking_summary": "None", "review_markdown": "Clean"}, "c6", 1.0, {}),
            ]

            resumed = run_issue_pipeline(
                config=cfg,
                repo_cfg=repo_cfg,
                issue_number=15,
                gh=gh,
                agy=agy,
                state_store=store,
                resume=True,
            )

            self.assertEqual(resumed.status, "ready")
            self.assertEqual(len(resumed.stack), 2)
            self.assertEqual(resumed.stack[1].sub_issue_number, 104)

    @patch("agy_runner.pipeline.push_branch")
    @patch("agy_runner.pipeline.has_commits_ahead", return_value=True)
    @patch("agy_runner.pipeline.has_uncommitted_changes", return_value=False)
    @patch("agy_runner.pipeline.checkout_branch")
    @patch("agy_runner.pipeline.ensure_worktree")
    def test_external_blocker_falls_back_to_pr_lookup_and_omits_empty_stack_table(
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

            parent_issue = GitHubIssue(
                number=20,
                title="Follow-up",
                body="Spec",
                url="https://github.com/alice/app/issues/20",
                author="alice",
                labels=("ai-build",),
            )
            store.save_issue(
                IssueRunState(
                    repo="alice/app",
                    parent_issue=20,
                    status="needs_human",
                    tickets=[
                        {
                            "number": 21,
                            "title": "Blocked First Slice",
                            "slug": "blocked-first-slice",
                            "blocked_by": ["#99", 100, 101],
                            "deliverable": "D1",
                        }
                    ],
                )
            )

            def _get_issue(_repo: str, num: int) -> GitHubIssue:
                if num == 20:
                    return parent_issue
                # 99, 100, 101 are not issues -> force PR fallback
                raise GitHubError(f"Could not resolve to an Issue: {num}")

            def _get_pr(_repo: str, num: int) -> GitHubPR:
                if num == 99:
                    return GitHubPR(99, "Merged PR", "", "https://x/99", "b99", "main", False, "MERGED")
                if num == 100:
                    return GitHubPR(100, "Open PR", "", "https://x/100", "b100", "main", False, "OPEN")
                raise GitHubError(f"Not found: {num}")

            gh = MagicMock()
            gh.get_issue.side_effect = _get_issue
            gh.get_pr.side_effect = _get_pr
            gh.find_pr_by_head.return_value = None
            agy = MagicMock()

            paused = run_issue_pipeline(
                config=cfg,
                repo_cfg=repo_cfg,
                issue_number=20,
                gh=gh,
                agy=agy,
                state_store=store,
                resume=True,
            )

            self.assertEqual(paused.status, "needs_human")
            self.assertEqual(len(paused.stack), 0)
            agy.run_prompt.assert_not_called()
            mock_checkout.assert_not_called()

            comment = gh.comment_on_issue.call_args.args[2]
            self.assertNotIn("#99", comment)  # merged PR is resolved
            self.assertIn("#100 (Open PR — OPEN)", comment)
            self.assertIn("#101 (UNVERIFIED)", comment)
            self.assertNotIn("### Stacked PRs", comment)

    @patch("agy_runner.pipeline.has_commits_ahead", return_value=False)
    @patch("agy_runner.pipeline.has_uncommitted_changes", return_value=False)
    @patch("agy_runner.pipeline.checkout_branch")
    @patch("agy_runner.pipeline.ensure_worktree")
    def test_no_commits_error_includes_agent_response_and_empty_response_hint(
        self,
        _mock_wt: MagicMock,
        _mock_checkout: MagicMock,
        _mock_uncommitted: MagicMock,
        _mock_ahead: MagicMock,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            cfg, repo_cfg = self._make_config(tmp)

            for case_name, agy_result, expected_fragments in (
                (
                    "with-response",
                    AgyResult(
                        "Cannot proceed because live worker URL is not deployed yet.",
                        None,
                        "conv-resp-1",
                        12.0,
                        {"status": "SUCCESS"},
                        stderr="minor cli warning",
                    ),
                    (
                        "sub-ticket #104",
                        "conv=conv-resp-1",
                        "Agent response preview:",
                        "live worker URL is not deployed yet",
                        "conv-resp-1/.system_generated/logs/transcript.jsonl",
                        "stderr preview: minor cli warning",
                    ),
                ),
                (
                    "empty-response",
                    AgyResult(
                        "",
                        None,
                        "conv-empty-2",
                        5.0,
                        {"status": "SUCCESS"},
                        stderr="tool denied",
                    ),
                    (
                        "sub-ticket #104",
                        "conv=conv-empty-2",
                        "status=SUCCESS",
                        "headless mode",
                        "conv-empty-2/.system_generated/logs/transcript.jsonl",
                        "stderr preview: tool denied",
                    ),
                ),
            ):
                with self.subTest(case=case_name):
                    store = StateStore(tmp / f"state-{case_name}.json")
                    store.save_issue(
                        IssueRunState(
                            repo="alice/app",
                            parent_issue=15,
                            status="running",
                            tickets=[
                                {
                                    "number": 104,
                                    "title": "Substitute live URL",
                                    "slug": "substitute-live-url",
                                    "blocked_by": [],
                                    "deliverable": "D",
                                }
                            ],
                        )
                    )
                    gh = MagicMock()
                    gh.get_issue.return_value = GitHubIssue(
                        15, "Release", "Spec", "https://github.com/alice/app/issues/15", "alice", ("ai-build",)
                    )
                    gh.find_pr_by_head.return_value = None
                    agy = MagicMock()
                    agy.run_prompt.return_value = agy_result

                    with self.assertRaises(RuntimeError) as exc_ctx:
                        run_issue_pipeline(
                            config=cfg,
                            repo_cfg=repo_cfg,
                            issue_number=15,
                            gh=gh,
                            agy=agy,
                            state_store=store,
                            resume=True,
                        )

                    msg = str(exc_ctx.exception)
                    for fragment in expected_fragments:
                        self.assertIn(fragment, msg)
                    gh_comment = gh.comment_on_issue.call_args.args[2]
                    self.assertIn(f"conv={agy_result.conversation_id}", gh_comment)


class TestParallelWatcherAndLocking(unittest.TestCase):
    def test_state_store_concurrent_writes_preserve_all_entries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = StateStore(Path(tmp) / "state.json")

            def worker(idx: int) -> None:
                store.save_issue(
                    IssueRunState(
                        repo=f"alice/repo-{idx}",
                        parent_issue=idx,
                        status="ready",
                    )
                )
                store.mark_comment_handled(f"alice/repo-{idx}", f"issue:{idx}")

            threads = [threading.Thread(target=worker, args=(i,)) for i in range(10)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            reloaded = StateStore(Path(tmp) / "state.json")
            for i in range(10):
                self.assertIsNotNone(reloaded.get_issue(f"alice/repo-{i}", i))
                self.assertTrue(reloaded.is_comment_handled(f"alice/repo-{i}", f"issue:{i}"))

    @patch("agy_runner.watcher.handle_pr_comment")
    @patch("agy_runner.watcher.run_issue_pipeline")
    def test_parallel_repos_and_non_blocking_pr_chat(
        self,
        mock_run_issue: MagicMock,
        mock_handle_chat: MagicMock,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            repos = (
                RepoConfig(repo="alice/repo-a", local_path=tmp),
                RepoConfig(repo="alice/repo-b", local_path=tmp),
                RepoConfig(repo="alice/repo-c", local_path=tmp),
            )
            cfg = RunnerConfig(
                allowed_authors=("alice",),
                repos=repos,
                agy=AgyConfig(skills_dir=tmp),
                data_dir=tmp / "data",
                max_concurrent_issues=2,
                notify_macos=False,
            )
            store = StateStore(tmp / "state.json")

            # Two issue workers must overlap in real time (barrier proves concurrency),
            # while repo-c stays queued because max_concurrent_issues=2, AND PR chat
            # runs immediately while both issues are still blocked!
            two_issues_started = threading.Barrier(2, timeout=5)
            both_issues_running = threading.Event()
            release_issues = threading.Event()
            chat_done = threading.Event()
            started_repos: list[str] = []
            started_lock = threading.Lock()
            worker_errors: list[BaseException] = []

            def fake_run_issue(**kwargs: object) -> None:
                try:
                    repo_cfg = kwargs["repo_cfg"]
                    assert isinstance(repo_cfg, RepoConfig)
                    with started_lock:
                        started_repos.append(repo_cfg.repo)
                        count = len(started_repos)
                    if count <= 2:
                        two_issues_started.wait()
                        both_issues_running.set()
                        release_issues.wait(timeout=5)
                except BaseException as exc:
                    worker_errors.append(exc)
                    raise

            def fake_handle_chat(**_kwargs: object) -> None:
                chat_done.set()

            mock_run_issue.side_effect = fake_run_issue
            mock_handle_chat.side_effect = fake_handle_chat

            gh = MagicMock()
            gh.list_open_prs_by_label.side_effect = lambda repo, _lbl: (
                [GitHubPR(7, "PR 7", "body", "https://x/7", "b1", "main", False, "OPEN")]
                if repo == "alice/repo-a"
                else []
            )
            gh.list_pr_comments.return_value = [
                GitHubComment(
                    id="issue:77",
                    author="alice",
                    body="/agy why did you do this?",
                    created_at="2026-12-19T10:00:00Z",
                    url="https://x",
                    kind="issue_comment",
                )
            ]
            gh.list_labeled_issues.side_effect = lambda repo, _lbl: [
                GitHubIssue(1, "Issue 1", "body", "https://x/1", "alice", ("ai-build",)),
                GitHubIssue(2, "Issue 2", "body", "https://x/2", "alice", ("ai-build",)),
            ]

            watcher = ParallelWatcher(
                config=cfg, gh=gh, agy=MagicMock(), state_store=store
            )
            try:
                watcher.poll_tick()
                # Wait deterministically for BOTH issue workers to overlap AND PR chat to finish.
                self.assertTrue(both_issues_running.wait(timeout=5))
                self.assertTrue(chat_done.wait(timeout=5))
                # A second poll tick while repo-a & repo-b are running must NOT dispatch repo-c
                # or a second issue in repo-a/repo-b.
                watcher.poll_tick()
                self.assertEqual(mock_run_issue.call_count, 2)
                self.assertEqual(set(started_repos), {"alice/repo-a", "alice/repo-b"})

                # Once active workers finish, the next poll tick must pick up queued repo-c!
                release_issues.set()
                watcher.wait_all()
                watcher.poll_tick()
                watcher.wait_all()
                self.assertIn("alice/repo-c", started_repos)
                self.assertEqual(worker_errors, [])
            finally:
                release_issues.set()
                watcher.shutdown()

    @patch("agy_runner.watcher.handle_pr_comment")
    def test_poll_once_drains_multiple_pr_comments_and_serializes_same_stack(
        self, mock_handle_chat: MagicMock
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            repo_cfg = RepoConfig(repo="alice/app", local_path=tmp)
            cfg = RunnerConfig(
                allowed_authors=("alice",),
                repos=(repo_cfg,),
                agy=AgyConfig(skills_dir=tmp),
                data_dir=tmp / "data",
                max_concurrent_issues=1,
                notify_macos=False,
            )
            store = StateStore(tmp / "state.json")
            store.save_issue(
                IssueRunState(
                    repo="alice/app",
                    parent_issue=10,
                    status="ready",
                    stack=[
                        StackEntry(11, "S1", "b1", "main", 50, "https://x/50", "ready", 5),
                        StackEntry(12, "S2", "b2", "b1", 51, "https://x/51", "ready", 5),
                    ],
                )
            )

            active_in_stack = 0
            max_overlap = 0
            overlap_lock = threading.Lock()
            handled_ids: list[str] = []

            def fake_handle_chat(**kwargs: object) -> None:
                nonlocal active_in_stack, max_overlap
                comment = kwargs["comment"]
                assert isinstance(comment, GitHubComment)
                with overlap_lock:
                    active_in_stack += 1
                    max_overlap = max(max_overlap, active_in_stack)
                time.sleep(0.02)
                with overlap_lock:
                    handled_ids.append(comment.id)
                    active_in_stack -= 1

            mock_handle_chat.side_effect = fake_handle_chat

            gh = MagicMock()
            gh.list_labeled_issues.return_value = []
            gh.list_open_prs_by_label.return_value = [
                GitHubPR(50, "PR 50", "body", "https://x/50", "b1", "main", False, "OPEN"),
                GitHubPR(51, "PR 51", "body", "https://x/51", "b2", "b1", False, "OPEN"),
            ]
            gh.list_pr_comments.side_effect = lambda _repo, pr_num: (
                [
                    GitHubComment("issue:1", "alice", "/agy first question", "2026-12-19T10:00:00Z", "https://x", "issue_comment"),
                    GitHubComment("issue:2", "alice", "/agy second question", "2026-12-19T10:01:00Z", "https://x", "issue_comment"),
                ]
                if pr_num == 50
                else [
                    GitHubComment("issue:3", "alice", "/agy sibling PR question", "2026-12-19T10:02:00Z", "https://x", "issue_comment"),
                ]
            )

            poll_once(config=cfg, gh=gh, agy=MagicMock(), state_store=store)
            self.assertEqual(handled_ids, ["issue:1", "issue:2", "issue:3"])
            self.assertEqual(max_overlap, 1)

    def test_pr_chat_real_git_worktree_isolated_from_active_issue_and_restacks(self) -> None:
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

            # Simulate an active issue-10 worktree with stacked branches ai/issue-10-01 and ai/issue-10-02,
            # leaving ai/issue-10-01 checked out in issue-10!
            issue_wt = cfg.data_dir / "worktrees" / "alice__app" / "issue-10"
            ensure_worktree(repo_root=repo, worktree_dir=issue_wt, start_ref="main")
            self.assertIs(_repo_lock(repo), _repo_lock(issue_wt))

            checkout_branch(worktree_dir=issue_wt, branch_name="ai/issue-10-01", base_ref="origin/main")
            (issue_wt / "slice1.txt").write_text("s1\n", encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=issue_wt, check=True)
            subprocess.run(["git", "commit", "-m", "slice 1"], cwd=issue_wt, check=True, capture_output=True)
            push_branch(issue_wt, "ai/issue-10-01")

            checkout_branch(worktree_dir=issue_wt, branch_name="ai/issue-10-02", base_ref="origin/ai/issue-10-01")
            (issue_wt / "slice2.txt").write_text("s2\n", encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=issue_wt, check=True)
            subprocess.run(["git", "commit", "-m", "slice 2"], cwd=issue_wt, check=True, capture_output=True)
            push_branch(issue_wt, "ai/issue-10-02")

            # Check ai/issue-10-01 back out in issue-10 to reproduce the active-branch lock!
            checkout_branch(worktree_dir=issue_wt, branch_name="ai/issue-10-01", base_ref="origin/ai/issue-10-01")

            issue_state = IssueRunState(
                repo="alice/app",
                parent_issue=10,
                status="running",
                worktree_path=str(issue_wt),
                stack=[
                    StackEntry(11, "Slice 1", "ai/issue-10-01", "main", 50, "https://x/50", "draft", 3),
                    StackEntry(12, "Slice 2", "ai/issue-10-02", "ai/issue-10-01", 51, "https://x/51", "draft", None),
                ],
            )
            store.save_issue(issue_state)

            pr50 = GitHubPR(50, "PR 50", "body", "https://x/50", "ai/issue-10-01", "main", True, "OPEN")
            gh = MagicMock()
            agy = MagicMock()

            # 1. While issue-10 is running on ai/issue-10-01, PR chat Q&A must succeed in isolated pr-50
            #    worktree (detached HEAD) without hitting git's "already used by worktree" error,
            #    and must NOT push edits over the live build.
            agy.run_prompt.return_value = AgyResult(
                "ok",
                {"action": "edited", "reply_markdown": "Drafted edit", "commit_summary": "chore: tweak"},
                "c-live",
                1.0,
                {},
            )
            handle_pr_comment(
                config=cfg,
                repo_cfg=repo_cfg,
                pr=pr50,
                comment=GitHubComment("issue:10", "alice", "/agy tweak slice1", "2026-12-19T10:00:00Z", "https://x", "issue_comment"),
                gh=gh,
                agy=agy,
                state_store=store,
            )
            posted_body = gh.comment_on_pr.call_args.args[2]
            self.assertIn("Skipped pushing edits while issue #10 is still running", posted_body)
            self.assertEqual(
                agy.run_prompt.call_args.kwargs["cwd"],
                cfg.data_dir / "worktrees" / "alice__app" / "pr-50",
            )

            # 2. Once issue-10 is ready (even though issue-10 STILL has ai/issue-10-01 checked out!),
            #    PR chat edit in pr-50 must commit, push detached HEAD, and cleanly restack PR #51!
            issue_state.status = "ready"
            store.save_issue(issue_state)

            def fake_edit_prompt(**kwargs: object) -> AgyResult:
                cwd = kwargs["cwd"]
                assert isinstance(cwd, Path)
                (cwd / "slice1.txt").write_text("s1-updated\n", encoding="utf-8")
                return AgyResult(
                    "ok",
                    {"action": "edited", "reply_markdown": "Updated slice1", "commit_summary": "fix: update slice1"},
                    "c-edit",
                    1.0,
                    {},
                )

            agy.run_prompt.side_effect = fake_edit_prompt
            handle_pr_comment(
                config=cfg,
                repo_cfg=repo_cfg,
                pr=pr50,
                comment=GitHubComment("issue:11", "alice", "/agy update slice1", "2026-12-19T10:05:00Z", "https://x", "issue_comment"),
                gh=gh,
                agy=agy,
                state_store=store,
            )
            posted_edit_body = gh.comment_on_pr.call_args.args[2]
            self.assertIn("Restacked PR #51 (`ai/issue-10-02`) cleanly onto `ai/issue-10-01`", posted_edit_body)

            # Confirm remote ai/issue-10-02 now contains the updated slice1.txt from restacking!
            verify_content = subprocess.run(
                ["git", "--git-dir", str(remote), "show", "ai/issue-10-02:slice1.txt"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout
            self.assertEqual(verify_content, "s1-updated\n")

    def test_state_store_read_cache_and_corrupt_file_backup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "state.json"
            store = StateStore(state_path)
            store.mark_comment_handled("alice/app", "issue:1")

            # Repeated reads should hit the stat-validated cache without re-reading disk.
            with patch.object(store, "_read_disk", wraps=store._read_disk) as spy_read:
                self.assertTrue(store.is_comment_handled("alice/app", "issue:1"))
                self.assertFalse(store.is_comment_handled("alice/app", "issue:2"))
                self.assertEqual(spy_read.call_count, 0)

                # External process write (new inode via atomic replace) invalidates cache.
                other_process = StateStore(state_path)
                other_process.mark_comment_handled("alice/app", "issue:2")
                self.assertTrue(store.is_comment_handled("alice/app", "issue:2"))
                self.assertEqual(spy_read.call_count, 1)

            # Corrupt state.json must be backed up before resetting on write.
            state_path.write_text("{not valid json", encoding="utf-8")
            self.assertFalse(store.is_comment_handled("alice/app", "issue:1"))
            store.mark_comment_handled("alice/app", "issue:3")
            backup = state_path.with_suffix(".json.corrupt")
            self.assertTrue(backup.exists())
            self.assertEqual(backup.read_text(encoding="utf-8"), "{not valid json")
            self.assertTrue(StateStore(state_path).is_comment_handled("alice/app", "issue:3"))


if __name__ == "__main__":
    unittest.main()
