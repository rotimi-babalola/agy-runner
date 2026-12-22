"""Unit tests for external-blocker pausing, ticket blocker parsing, and no-commit diagnostics."""

from __future__ import annotations

import tempfile
import unittest
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import MagicMock, patch

from agy_runner.agy import AgyResult
from agy_runner.config import AgyConfig, RepoConfig, RunnerConfig
from agy_runner.github import GitHubIssue, GitHubPR, GitHubRefState
from agy_runner.pipeline import (
    _parse_blocker_numbers,
    parse_tickets_from_issue_comments,
    run_issue_pipeline,
)
from agy_runner.stack import BOT_MARKER
from agy_runner.state import IssueRunState, StateStore


class TestPipelineBlockersAndDiagnostics(unittest.TestCase):
    @staticmethod
    def _make_config(tmp: Path) -> tuple[RunnerConfig, RepoConfig]:
        repo_cfg = RepoConfig(repo="alice/app", local_path=tmp / "repo")
        cfg = RunnerConfig(
            allowed_authors=("alice",),
            repos=(repo_cfg,),
            agy=AgyConfig(skills_dir=tmp / "skills"),
            data_dir=tmp / "data",
            max_review_rounds=3,
            min_passing_severity_score=4,
            notify_macos=False,
        )
        return cfg, repo_cfg

    @contextmanager
    def _patched_git(
        self, *, has_commits: bool = True
    ) -> Iterator[dict[str, MagicMock]]:
        with ExitStack() as stack:
            mocks = {
                "ensure_worktree": stack.enter_context(
                    patch("agy_runner.pipeline.ensure_worktree")
                ),
                "checkout_branch": stack.enter_context(
                    patch("agy_runner.pipeline.checkout_branch")
                ),
                "has_uncommitted_changes": stack.enter_context(
                    patch(
                        "agy_runner.pr_gates.has_uncommitted_changes",
                        return_value=False,
                    )
                ),
                "has_commits_ahead": stack.enter_context(
                    patch(
                        "agy_runner.pipeline.has_commits_ahead",
                        return_value=has_commits,
                    )
                ),
                "push_branch": stack.enter_context(
                    patch("agy_runner.pipeline.push_branch")
                ),
            }
            yield mocks

    def test_parse_blocker_numbers_handles_edge_cases_safely(self) -> None:
        self.assertEqual(
            _parse_blocker_numbers(
                [16, "#17", " # 18 ", 16, True, False, 0, -5, "²", "owner/other#99", "", None]
            ),
            [16, 17, 18],
        )
        self.assertEqual(_parse_blocker_numbers("not-a-list"), [])

    def test_parse_tickets_from_issue_comments_preserves_optional_blockers(self) -> None:
        summary = (
            f"{BOT_MARKER}\n"
            "Spec updated and split into **2** ordered sub-ticket(s):\n\n"
            "1. #103 — Slice 1 (API)\n"
            "2. #104 — Slice 2 (UI) (blocked by #103, #16, #17)\n"
        )
        parsed = parse_tickets_from_issue_comments(({"body": summary},))
        self.assertEqual(len(parsed), 2)
        self.assertEqual(parsed[0]["number"], 103)
        self.assertEqual(parsed[0]["title"], "Slice 1 (API)")
        self.assertNotIn("blocked_by", parsed[0])
        self.assertEqual(parsed[1]["number"], 104)
        self.assertEqual(parsed[1]["title"], "Slice 2 (UI)")
        self.assertEqual(parsed[1]["blocked_by"], [103, 16, 17])

    def test_pauses_cleanly_on_unresolved_external_blockers_and_resumes_when_closed(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_str, self._patched_git() as git_mocks:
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
            refs_by_num = {
                16: GitHubRefState(16, "OPEN", title="Deploy Worker", is_resolved=False),
                17: GitHubRefState(
                    17, "OPEN", title="Configure Custom Domain", is_resolved=False
                ),
            }
            pr105 = GitHubPR(
                105,
                "[1/2] Slice 1",
                "body",
                "https://x/105",
                "ai/issue-15-01-slice-1",
                "main",
                True,
                "OPEN",
            )
            pr106 = GitHubPR(
                106,
                "[2/2] Slice 2",
                "body",
                "https://x/106",
                "ai/issue-15-02-slice-2",
                "ai/issue-15-01-slice-1",
                True,
                "OPEN",
            )

            gh = MagicMock()
            gh.get_issue.return_value = parent_issue
            gh.get_ref_state.side_effect = lambda _repo, num: refs_by_num[num]
            gh.create_draft_pr.side_effect = [pr105, pr106]
            gh.get_pr.side_effect = lambda _repo, num: pr105 if num == 105 else pr106
            gh.find_pr_by_head.return_value = None

            agy = MagicMock()
            agy.run_prompt.side_effect = [
                AgyResult(
                    "spec ok", {"spec_updated": True, "summary": "Spec"}, "c1", 1.0, {}
                ),
                AgyResult(
                    "tickets ok",
                    {
                        "rationale": "Two slices",
                        "tickets": [
                            {
                                "number": 103,
                                "title": "Slice 1",
                                "slug": "slice-1",
                                "blocked_by": [15],
                                "deliverable": "D1",
                            },
                            {
                                "number": 104,
                                "title": "Slice 2",
                                "slug": "slice-2",
                                "blocked_by": [103, 16, 17],
                                "deliverable": "D2",
                            },
                        ],
                    },
                    "c2",
                    1.0,
                    {},
                ),
                AgyResult("impl 1", None, "c3", 1.0, {}),
                AgyResult(
                    "r1",
                    {
                        "overall_score": 4,
                        "merged_verdict": "Pass",
                        "blocking_summary": "None",
                        "review_markdown": "OK",
                    },
                    "c4",
                    1.0,
                    {},
                ),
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
            self.assertEqual(agy.run_prompt.call_count, 4)
            self.assertEqual(git_mocks["checkout_branch"].call_count, 1)

            # Summary comment preserves blockers for comment-based recovery
            summary_comment = gh.comment_on_issue.call_args_list[1].args[2]
            self.assertIn("(blocked by #103, #16, #17)", summary_comment)

            pause_comment = gh.comment_on_issue.call_args_list[-1].args[2]
            self.assertIn("#104", pause_comment)
            self.assertIn("#16 (Deploy Worker — OPEN)", pause_comment)
            self.assertIn("#17 (Configure Custom Domain — OPEN)", pause_comment)
            self.assertIn("resolved (closed/merged)", pause_comment)
            self.assertIn("--resume", pause_comment)
            self.assertIn("### Stacked PRs for #15", pause_comment)

            # Close #16 and #17, then resume: slice 1 is ready, slice 2 proceeds.
            refs_by_num[16] = GitHubRefState(
                16, "CLOSED", title="Deploy Worker", is_resolved=True
            )
            refs_by_num[17] = GitHubRefState(
                17, "CLOSED", title="Configure Custom Domain", is_resolved=True
            )
            pr105_ready = GitHubPR(
                105,
                "[1/2] Slice 1",
                "body",
                "https://x/105",
                "ai/issue-15-01-slice-1",
                "main",
                False,
                "OPEN",
            )
            gh.get_pr.side_effect = (
                lambda _repo, num: pr105_ready if num == 105 else pr106
            )
            agy.run_prompt.side_effect = [
                AgyResult("impl 2", None, "c5", 1.0, {}),
                AgyResult(
                    "r2",
                    {
                        "overall_score": 5,
                        "merged_verdict": "Pass",
                        "blocking_summary": "None",
                        "review_markdown": "Clean",
                    },
                    "c6",
                    1.0,
                    {},
                ),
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

    def test_blocked_first_slice_omits_empty_stack_table_and_lists_unresolved_refs(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_str, self._patched_git() as git_mocks:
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

            refs = {
                99: GitHubRefState(99, "MERGED", title="Merged PR", is_resolved=True),
                100: GitHubRefState(100, "OPEN", title="Open PR", is_resolved=False),
                101: GitHubRefState(101, "UNVERIFIED", is_resolved=False),
            }
            gh = MagicMock()
            gh.get_issue.return_value = parent_issue
            gh.get_ref_state.side_effect = lambda _repo, num: refs[num]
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
            git_mocks["checkout_branch"].assert_not_called()

            comment = gh.comment_on_issue.call_args.args[2]
            self.assertNotIn("#99", comment)
            self.assertIn("#100 (Open PR — OPEN)", comment)
            self.assertIn("#101 (UNVERIFIED)", comment)
            self.assertNotIn("### Stacked PRs", comment)

    def test_no_commits_error_includes_diagnostics_and_fences_backticks_safely(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_str, self._patched_git(
            has_commits=False
        ):
            tmp = Path(tmp_str)
            cfg, repo_cfg = self._make_config(tmp)

            cases = (
                (
                    "with-fenced-response",
                    AgyResult(
                        "Cannot proceed:\n```bash\ncurl https://example.com\n```",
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
                        "curl https://example.com",
                        "conv-resp-1/.system_generated/logs/transcript.jsonl",
                        "stderr preview: minor cli warning",
                    ),
                    "````\n",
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
                    "```\n",
                ),
            )

            for case_name, agy_result, expected_fragments, expected_fence in cases:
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
                        15,
                        "Release",
                        "Spec",
                        "https://github.com/alice/app/issues/15",
                        "alice",
                        ("ai-build",),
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
                    self.assertIn(expected_fence, gh_comment)


if __name__ == "__main__":
    unittest.main()
