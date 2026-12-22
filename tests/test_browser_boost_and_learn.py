"""Unit tests for browser verification hook, adversarial boost loop, and `agy-runner learn`."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from agy_runner.agy import AgyResult
from agy_runner.cli import build_parser
from agy_runner.config import (
    AgyConfig,
    BrowserVerifyConfig,
    RepoConfig,
    RunnerConfig,
    load_config,
)
from agy_runner.github import GitHubComment, GitHubIssue, GitHubPR
from agy_runner.pipeline import run_boost_loop, run_issue_pipeline
from agy_runner.pr_chat import handle_pr_comment, is_boost_command, run_pr_learn
from agy_runner.prompts import build_full_review_prompt, build_implement_prompt
from agy_runner.state import IssueRunState, StackEntry, StateStore


class TestBrowserVerifyConfigAndPrompts(unittest.TestCase):
    def test_load_config_parses_browser_verify_and_boost_rounds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "allowed_authors": ["alice"],
                        "repos": [
                            {
                                "repo": "alice/web",
                                "local_path": tmp,
                                "boost_label": "deep-hunt",
                                "browser_verify": {
                                    "enabled": True,
                                    "url": "http://localhost:5173",
                                    "dev_command": "pnpm dev",
                                    "checks": ["console", "network", "a11y"],
                                },
                            }
                        ],
                        "boost_rounds": 3,
                        "agy": {
                            "phases": {
                                "boost": {"effort": "xhigh"},
                                "learn": {"effort": "medium"},
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            cfg = load_config(cfg_path)
            self.assertEqual(cfg.boost_rounds, 3)
            rc = cfg.repos[0]
            self.assertEqual(rc.boost_label, "deep-hunt")
            self.assertTrue(rc.browser_verify.enabled)
            self.assertEqual(rc.browser_verify.url, "http://localhost:5173")
            self.assertEqual(rc.browser_verify.dev_command, "pnpm dev")
            self.assertEqual(rc.browser_verify.checks, ("console", "network", "a11y"))
            self.assertEqual(cfg.agy.for_phase("boost").effort, "xhigh")
            self.assertEqual(cfg.agy.for_phase("learn").effort, "medium")

    def test_prompts_include_browser_verify_only_when_enabled(self) -> None:
        issue = GitHubIssue(1, "UI", "Body", "https://x/1", "alice", ("ai-build",))
        pr = GitHubPR(10, "UI", "Body", "https://x/10", "b1", "main", True, "OPEN")
        bv_off = BrowserVerifyConfig(enabled=False)
        bv_on = BrowserVerifyConfig(
            enabled=True,
            url="http://localhost:3000",
            dev_command="npm run dev",
            checks=("console", "layout"),
        )

        impl_off = build_implement_prompt(
            skills_dir=Path("/skills"),
            repo="alice/web",
            parent_issue=issue,
            sub_issue_number=2,
            sub_issue_title="Add form",
            branch_name="b1",
            base_branch="main",
            step_index=1,
            total_steps=1,
            browser_verify=bv_off,
        )
        self.assertNotIn("Browser verification", impl_off)

        impl_on = build_implement_prompt(
            skills_dir=Path("/skills"),
            repo="alice/web",
            parent_issue=issue,
            sub_issue_number=2,
            sub_issue_title="Add form",
            branch_name="b1",
            base_branch="main",
            step_index=1,
            total_steps=1,
            browser_verify=bv_on,
        )
        self.assertIn("Browser verification", impl_on)
        self.assertIn("http://localhost:3000", impl_on)
        self.assertIn("npm run dev", impl_on)

        rev_on = build_full_review_prompt(
            skills_dir=Path("/skills"),
            repo="alice/web",
            pr=pr,
            sub_issue_number=2,
            parent_issue_number=1,
            base_ref="origin/main",
            review_round=1,
            browser_verify=bv_on,
        )
        self.assertIn("Browser verification", rev_on)
        self.assertIn("without modifying repository files", rev_on)


class TestBoostLoopAndPrChatTrigger(unittest.TestCase):
    def _make_config(self, tmp: Path, *, boost_rounds: int = 2) -> tuple[RunnerConfig, RepoConfig]:
        repo_cfg = RepoConfig(repo="alice/app", local_path=tmp)
        cfg = RunnerConfig(
            allowed_authors=("alice",),
            repos=(repo_cfg,),
            agy=AgyConfig(skills_dir=tmp),
            data_dir=tmp / "data",
            boost_rounds=boost_rounds,
            notify_macos=False,
        )
        return cfg, repo_cfg

    def test_is_boost_command_matching(self) -> None:
        self.assertTrue(is_boost_command("/agy boost", "/agy"))
        self.assertTrue(is_boost_command("Please run\n/agy boost on this PR", "/agy"))
        self.assertFalse(is_boost_command("/agy why is this boosted?", "/agy"))
        self.assertFalse(is_boost_command("https://example.com/agy boost", "/agy"))

    @patch("agy_runner.pipeline.push_branch")
    @patch("agy_runner.pipeline.ensure_committed")
    def test_boost_loop_fixes_round_1_bug_and_passes_round_2(
        self, mock_commit: MagicMock, mock_push: MagicMock
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            cfg, repo_cfg = self._make_config(tmp, boost_rounds=2)
            pr = GitHubPR(50, "Locking", "body", "https://x/50", "b1", "main", True, "OPEN")
            gh = MagicMock()
            agy = MagicMock()
            agy.run_prompt.side_effect = [
                AgyResult(
                    "broken",
                    {
                        "broken": True,
                        "severity": 1,
                        "repro_summary": "Race condition in state cache",
                        "attack_markdown": "Two threads can interleave cache invalidation.",
                    },
                    "c-atk-1",
                    5.0,
                    {},
                ),
                AgyResult("fixed", None, "c-fix-1", 6.0, {}),
                AgyResult(
                    "clean",
                    {
                        "broken": False,
                        "severity": 5,
                        "repro_summary": "None",
                        "attack_markdown": "Lock ordering holds under concurrent stress.",
                    },
                    "c-atk-2",
                    4.0,
                    {},
                ),
            ]

            passed, pushed_fixes, rounds = run_boost_loop(
                config=cfg,
                repo_cfg=repo_cfg,
                pr=pr,
                worktree_dir=tmp,
                base_ref="origin/main",
                gh=gh,
                agy=agy,
            )

            self.assertTrue(passed)
            self.assertTrue(pushed_fixes)
            self.assertEqual(rounds, 2)
            mock_commit.assert_called_once()
            mock_push.assert_called_once()
            phases = [c.kwargs.get("phase") for c in agy.run_prompt.call_args_list]
            self.assertEqual(phases, ["boost", "fix", "boost"])
            # Second attacker prompt receives the previous round's findings to break the fix
            self.assertIn("interleave cache invalidation", agy.run_prompt.call_args_list[2].kwargs["prompt"])

    @patch("agy_runner.pr_chat.restack_branch", return_value=True)
    @patch("agy_runner.pr_chat._prepare_pr_worktree")
    @patch("agy_runner.pr_chat.run_boost_loop", return_value=(True, True, 2))
    def test_pr_comment_agy_boost_runs_boost_and_restacks_downstream(
        self,
        mock_boost: MagicMock,
        mock_prep: MagicMock,
        mock_restack: MagicMock,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            cfg, repo_cfg = self._make_config(tmp)
            store = StateStore(tmp / "state.json")
            issue_state = IssueRunState(
                repo="alice/app",
                parent_issue=10,
                status="ready",
                stack=[
                    StackEntry(11, "S1", "b1", "main", 50, "https://x/50", "ready", 5),
                    StackEntry(12, "S2", "b2", "b1", 51, "https://x/51", "ready", 5),
                ],
            )
            store.save_issue(issue_state)
            mock_prep.return_value = (tmp, (issue_state, 0), 10, 11)

            pr = GitHubPR(50, "S1", "body", "https://x/50", "b1", "main", False, "OPEN")
            comment = GitHubComment(
                id="issue:77",
                author="alice",
                body="/agy boost",
                created_at="2026-12-22T18:00:00Z",
                url="https://x/c/77",
                kind="issue_comment",
            )
            gh = MagicMock()
            agy = MagicMock()

            handle_pr_comment(
                config=cfg,
                repo_cfg=repo_cfg,
                pr=pr,
                comment=comment,
                gh=gh,
                agy=agy,
                state_store=store,
            )

            mock_boost.assert_called_once()
            mock_restack.assert_called_once_with(
                worktree_dir=tmp, branch_name="b2", onto_branch="b1"
            )
            reply = gh.comment_on_pr.call_args.args[2]
            self.assertIn("Adversarial boost hunt finished", reply)
            self.assertIn("Restacked PR #51", reply)

    @patch("agy_runner.pipeline.push_branch")
    @patch("agy_runner.pipeline.has_commits_ahead", return_value=True)
    @patch("agy_runner.pipeline.has_uncommitted_changes", return_value=False)
    @patch("agy_runner.pipeline.checkout_branch")
    @patch("agy_runner.pipeline.ensure_worktree")
    def test_issue_with_ai_boost_label_runs_boost_after_review(
        self,
        _mock_wt: MagicMock,
        _mock_checkout: MagicMock,
        _mock_uncommitted: MagicMock,
        _mock_ahead: MagicMock,
        _mock_push: MagicMock,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            cfg, repo_cfg = self._make_config(tmp, boost_rounds=1)
            store = StateStore(tmp / "state.json")
            gh = MagicMock()
            gh.get_issue.return_value = GitHubIssue(
                10, "Concurrent queue", "Spec", "https://x/10", "alice", ("ai-build", "ai-boost")
            )
            gh.create_draft_pr.return_value = GitHubPR(
                50, "[1/1] Queue", "body", "https://x/50", "ai/issue-10-01-queue", "main", True, "OPEN"
            )
            gh.get_pr.return_value = GitHubPR(
                50, "[1/1] Queue", "body", "https://x/50", "ai/issue-10-01-queue", "main", True, "OPEN"
            )

            agy = MagicMock()
            agy.run_prompt.side_effect = [
                AgyResult("spec", {"spec_updated": True, "summary": "ok"}, "c1", 1.0, {}),
                AgyResult(
                    "tickets",
                    {
                        "rationale": "One slice",
                        "tickets": [
                            {"number": 11, "title": "Queue", "slug": "queue", "blocked_by": [], "deliverable": "D1"}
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
                    "boost-fail",
                    {
                        "broken": True,
                        "severity": 2,
                        "repro_summary": "Deadlock on double lock",
                        "attack_markdown": "Acquiring lock A then B deadlocks.",
                    },
                    "c-boost",
                    2.0,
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
            self.assertEqual(agy.run_prompt.call_args_list[-1].kwargs.get("phase"), "boost")
            gh.mark_pr_ready.assert_not_called()


class TestPrLearnAndCli(unittest.TestCase):
    @patch("agy_runner.pr_chat._prepare_pr_worktree")
    def test_run_pr_learn_distills_and_writes_rules_file(
        self, mock_prep: MagicMock
    ) -> None:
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
            store = StateStore(tmp / "state.json")
            mock_prep.return_value = (tmp, None, 10, 11)

            gh = MagicMock()
            gh.get_pr.return_value = GitHubPR(
                50, "Add cache", "body", "https://x/50", "b1", "main", False, "MERGED"
            )
            gh.list_pr_comments.return_value = [
                GitHubComment(
                    id="issue:1",
                    author="alice",
                    body="/agy always invalidate cache under the repo lock",
                    created_at="2026-12-22T10:00:00Z",
                    url="https://x/1",
                    kind="issue_comment",
                )
            ]
            agy = MagicMock()
            agy.run_prompt.return_value = AgyResult(
                "learned",
                {
                    "has_learnings": True,
                    "summary": "Captured locking invariant.",
                    "rules_markdown": "- Always invalidate the state cache while holding `_thread_lock`.",
                    "suggested_targets": ["AGENTS.md"],
                },
                "c-learn-1",
                3.0,
                {},
            )

            agents_md = tmp / "AGENTS.md"
            agents_md.write_text("# Repo Rules\n", encoding="utf-8")

            out = run_pr_learn(
                config=cfg,
                repo_cfg=repo_cfg,
                pr_number=50,
                gh=gh,
                agy=agy,
                state_store=store,
                write_path=agents_md,
            )

            self.assertTrue(out["has_learnings"])
            self.assertEqual(out["written_to"], str(agents_md))
            self.assertEqual(agy.run_prompt.call_args.kwargs.get("phase"), "learn")
            content = agents_md.read_text(encoding="utf-8")
            self.assertIn("Learnings from alice/app PR #50", content)
            self.assertIn("_thread_lock", content)

    def test_cli_parses_boost_and_learn_subcommands(self) -> None:
        parser = build_parser()
        boost_args = parser.parse_args(["boost", "--repo", "alice/app", "--pr", "42"])
        self.assertEqual(boost_args.command, "boost")
        self.assertEqual(boost_args.pr, 42)

        learn_args = parser.parse_args(
            ["learn", "--repo", "alice/app", "--pr", "42", "--write", "AGENTS.md"]
        )
        self.assertEqual(learn_args.command, "learn")
        self.assertEqual(learn_args.write, "AGENTS.md")


if __name__ == "__main__":
    unittest.main()
