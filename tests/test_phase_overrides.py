"""Unit tests for per-phase model/effort/mode overrides and read-only worktree guard."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from agy_runner.agy import AgyClient, AgyResult
from agy_runner.config import AgyConfig, PhaseConfig, RepoConfig, RunnerConfig, load_config
from agy_runner.git_ops import ReadOnlyViolationError, guard_readonly_worktree, run_git
from agy_runner.github import GitHubIssue, GitHubPR
from agy_runner.pipeline import run_issue_pipeline


class TestPhaseConfigAndAgyCommand(unittest.TestCase):
    def test_load_config_parses_phase_overrides_and_falls_back(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "allowed_authors": ["alice"],
                        "repos": [{"repo": "alice/app", "local_path": tmp}],
                        "agy": {
                            "model": "  default-model  ",
                            "effort": "medium",
                            "mode": "auto",
                            "phases": {
                                "review": {
                                    "model": "reviewer-model",
                                    "effort": "xhigh",
                                },
                                "spec": {"mode": "plan"},
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )
            cfg = load_config(cfg_path)
            self.assertEqual(cfg.agy.model, "default-model")

            review_cfg = cfg.agy.for_phase("review")
            self.assertEqual(review_cfg.model, "reviewer-model")
            self.assertEqual(review_cfg.effort, "xhigh")
            self.assertEqual(review_cfg.mode, "auto")

            spec_cfg = cfg.agy.for_phase("spec")
            self.assertEqual(spec_cfg.model, "default-model")
            self.assertEqual(spec_cfg.effort, "medium")
            self.assertEqual(spec_cfg.mode, "plan")

            impl_cfg = cfg.agy.for_phase("implement")
            self.assertEqual(impl_cfg.model, "default-model")
            self.assertEqual(impl_cfg.effort, "medium")
            self.assertEqual(impl_cfg.mode, "auto")

    def test_load_config_normalizes_whitespace_model_and_rejects_bad_types(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "blank-model.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "allowed_authors": ["alice"],
                        "repos": [{"repo": "alice/app", "local_path": tmp}],
                        "agy": {"model": "   "},
                    }
                ),
                encoding="utf-8",
            )
            cfg = load_config(cfg_path)
            self.assertIsNone(cfg.agy.model)

        cases = [
            {"agy": {"phases": {"bogus": {"effort": "high"}}}},
            {"agy": {"phases": {"review": {"effort": "turbo"}}}},
            {"agy": {"phases": {"review": {"mode": "yolo"}}}},
            {"agy": {"phases": []}},
            {"agy": {"phases": False}},
            {"agy": {"effort": "extreme"}},
            {"agy": {"mode": "invalid"}},
            {"boost_rounds": True},
            {"boost_rounds": None},
            {"repos_override": [{"repo": "alice/app", "local_path": "TMP", "browser_verify": []}]},
            {"repos_override": [{"repo": "alice/app", "local_path": "TMP", "browser_verify": False}]},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for idx, patch_data in enumerate(cases):
                with self.subTest(case=idx, patch_data=patch_data):
                    payload: dict[str, object] = {
                        "allowed_authors": ["alice"],
                        "repos": [{"repo": "alice/app", "local_path": tmp}],
                    }
                    if "repos_override" in patch_data:
                        repos = [
                            {**entry, "local_path": tmp}
                            for entry in patch_data["repos_override"]  # type: ignore[index]
                        ]
                        payload["repos"] = repos
                    else:
                        payload.update(patch_data)
                    cfg_path = Path(tmp) / f"bad-{idx}.json"
                    cfg_path.write_text(json.dumps(payload), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        load_config(cfg_path)

    @patch("agy_runner.agy.subprocess.run")
    def test_agy_client_applies_phase_overrides_and_falls_back(
        self, mock_run: MagicMock
    ) -> None:
        mock_run.return_value = subprocess.CompletedProcess(
            ["agy"],
            0,
            stdout=json.dumps({"conversation_id": "c-1", "status": "SUCCESS", "response": "ok"}),
            stderr="",
        )
        cfg = AgyConfig(
            model="coder-model",
            effort="high",
            mode="auto",
            phases={
                "review": PhaseConfig(model="critic-model", effort="xhigh", mode="plan"),
            },
        )
        client = AgyClient(cfg)

        with tempfile.TemporaryDirectory() as tmp:
            client.run_prompt(prompt="Review diff", cwd=Path(tmp), phase="review")
            review_cmd = mock_run.call_args_list[0].args[0]
            self.assertEqual(review_cmd[review_cmd.index("--model") + 1], "critic-model")
            self.assertEqual(review_cmd[review_cmd.index("--effort") + 1], "xhigh")
            self.assertEqual(review_cmd[review_cmd.index("--mode") + 1], "plan")

            # Phase without custom config falls back to top-level AgyConfig
            client.run_prompt(prompt="Implement", cwd=Path(tmp), phase="implement")
            impl_cmd = mock_run.call_args_list[1].args[0]
            self.assertEqual(impl_cmd[impl_cmd.index("--model") + 1], "coder-model")
            self.assertEqual(impl_cmd[impl_cmd.index("--effort") + 1], "high")
            self.assertEqual(impl_cmd[impl_cmd.index("--mode") + 1], "auto")


class TestReadOnlyWorktreeGuard(unittest.TestCase):
    def _init_repo(self, repo_dir: Path) -> None:
        run_git(["init"], cwd=repo_dir)
        run_git(["config", "user.email", "test@example.com"], cwd=repo_dir)
        run_git(["config", "user.name", "Test User"], cwd=repo_dir)
        (repo_dir / "app.py").write_text("x = 1\n", encoding="utf-8")
        run_git(["add", "."], cwd=repo_dir)
        run_git(["commit", "-m", "initial"], cwd=repo_dir)

    def test_guard_passes_when_worktree_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            repo_dir = Path(tmp_str)
            self._init_repo(repo_dir)
            with guard_readonly_worktree(repo_dir, phase="review"):
                _ = (repo_dir / "app.py").read_text(encoding="utf-8")

    def test_guard_restores_and_raises_on_untracked_or_modified_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            repo_dir = Path(tmp_str)
            self._init_repo(repo_dir)
            with self.assertRaises(ReadOnlyViolationError) as ctx:
                with guard_readonly_worktree(repo_dir, phase="review"):
                    (repo_dir / "app.py").write_text("x = 2\n", encoding="utf-8")
                    (repo_dir / "stray.txt").write_text("oops\n", encoding="utf-8")

            self.assertIn("review", str(ctx.exception))
            self.assertEqual((repo_dir / "app.py").read_text(encoding="utf-8"), "x = 1\n")
            self.assertFalse((repo_dir / "stray.txt").exists())

    def test_guard_restores_and_raises_on_unexpected_commit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            repo_dir = Path(tmp_str)
            self._init_repo(repo_dir)
            initial_sha = run_git(["rev-parse", "HEAD"], cwd=repo_dir)

            with self.assertRaises(ReadOnlyViolationError) as ctx:
                with guard_readonly_worktree(repo_dir, phase="review"):
                    (repo_dir / "app.py").write_text("x = 99\n", encoding="utf-8")
                    run_git(["add", "app.py"], cwd=repo_dir)
                    run_git(["commit", "-m", "sneaky edit"], cwd=repo_dir)

            self.assertIn("HEAD moved", str(ctx.exception))
            self.assertEqual(run_git(["rev-parse", "HEAD"], cwd=repo_dir), initial_sha)
            self.assertEqual((repo_dir / "app.py").read_text(encoding="utf-8"), "x = 1\n")

    def test_guard_restores_worktree_even_when_inner_call_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            repo_dir = Path(tmp_str)
            self._init_repo(repo_dir)

            with self.assertRaises(RuntimeError):
                with guard_readonly_worktree(repo_dir, phase="review"):
                    (repo_dir / "app.py").write_text("x = 999\n", encoding="utf-8")
                    (repo_dir / "leak.tmp").write_text("dirty\n", encoding="utf-8")
                    raise RuntimeError("simulated timeout")

            self.assertEqual((repo_dir / "app.py").read_text(encoding="utf-8"), "x = 1\n")
            self.assertFalse((repo_dir / "leak.tmp").exists())

    def test_agy_client_guards_each_readonly_attempt_and_restores_before_retry(
        self,
    ) -> None:
        real_run = subprocess.run
        with tempfile.TemporaryDirectory() as tmp_str:
            repo_dir = Path(tmp_str)
            self._init_repo(repo_dir)
            seen_on_attempt_2: list[str] = []
            agy_calls = 0

            def _side_effect(cmd: list[str], *args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
                nonlocal agy_calls
                if cmd and cmd[0] == "git":
                    return real_run(cmd, *args, **kwargs)  # type: ignore[arg-type]
                agy_calls += 1
                if agy_calls == 1:
                    # Attempt 1 mutates a file before timing out
                    (repo_dir / "app.py").write_text("x = 404\n", encoding="utf-8")
                    return subprocess.CompletedProcess(
                        ["agy"],
                        1,
                        stdout="",
                        stderr='AGY_ERROR: {"reason": "print_timeout", "conversation_id": "c-t1"}',
                    )
                if agy_calls == 2:
                    seen_on_attempt_2.append((repo_dir / "app.py").read_text(encoding="utf-8"))
                    return subprocess.CompletedProcess(
                        ["agy"],
                        0,
                        stdout=json.dumps({"conversation_id": "c-t2", "status": "SUCCESS", "response": "ok"}),
                        stderr="",
                    )
                # Attempt 3: succeeding read-only phase mutates a file -> must raise ReadOnlyViolationError
                (repo_dir / "app.py").write_text("x = 777\n", encoding="utf-8")
                return subprocess.CompletedProcess(
                    ["agy"],
                    0,
                    stdout=json.dumps({"conversation_id": "c-dirty", "status": "SUCCESS", "response": "ok"}),
                    stderr="",
                )

            client = AgyClient(AgyConfig())
            with patch("agy_runner.agy.subprocess.run", side_effect=_side_effect):
                res = client.run_prompt(
                    prompt="review",
                    cwd=repo_dir,
                    phase="review",
                    max_timeout_retries=1,
                )
                self.assertEqual(res.conversation_id, "c-t2")
                self.assertEqual(seen_on_attempt_2, ["x = 1\n"])
                self.assertEqual((repo_dir / "app.py").read_text(encoding="utf-8"), "x = 1\n")

                with self.assertRaises(ReadOnlyViolationError):
                    client.run_prompt(prompt="audit", cwd=repo_dir, phase="audit")
                self.assertEqual((repo_dir / "app.py").read_text(encoding="utf-8"), "x = 1\n")


class TestPipelinePhaseWiring(unittest.TestCase):
    @patch("agy_runner.pr_gates.push_branch")
    @patch("agy_runner.pipeline.push_branch")
    @patch("agy_runner.pipeline.has_commits_ahead", return_value=True)
    @patch("agy_runner.pr_gates.has_uncommitted_changes", return_value=False)
    @patch("agy_runner.pipeline.checkout_branch")
    @patch("agy_runner.pipeline.ensure_worktree")
    def test_pipeline_passes_expected_phase_names(
        self,
        _mock_wt: MagicMock,
        _mock_checkout: MagicMock,
        _mock_uncommitted: MagicMock,
        _mock_ahead: MagicMock,
        _mock_push: MagicMock,
        _mock_gate_push: MagicMock,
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
            store = MagicMock()
            store.get_issue.return_value = None

            gh = MagicMock()
            gh.get_issue.return_value = GitHubIssue(
                10, "Feature", "Body", "https://x/10", "alice", ("ai-build",)
            )
            gh.create_draft_pr.return_value = GitHubPR(
                50, "[1/1] Slice 1", "body", "https://x/50", "ai/issue-10-01-slice-1", "main", True, "OPEN"
            )
            gh.get_pr.return_value = GitHubPR(
                50, "[1/1] Slice 1", "body", "https://x/50", "ai/issue-10-01-slice-1", "main", True, "OPEN"
            )

            agy = MagicMock()
            agy.run_prompt.side_effect = [
                AgyResult("spec", {"spec_updated": True, "summary": "ok"}, "c1", 1.0, {}),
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
                    "rev1",
                    {"overall_score": 2, "merged_verdict": "Block", "blocking_summary": "Fix", "review_markdown": "[S2]"},
                    "c4",
                    1.0,
                    {},
                ),
                AgyResult("fix1", None, "c5", 1.0, {}),
                AgyResult(
                    "rev2",
                    {"overall_score": 5, "merged_verdict": "Pass", "blocking_summary": "None", "review_markdown": "Clean"},
                    "c6",
                    1.0,
                    {},
                ),
            ]

            run_issue_pipeline(
                config=cfg,
                repo_cfg=repo_cfg,
                issue_number=10,
                gh=gh,
                agy=agy,
                state_store=store,
            )

            phases = [call.kwargs.get("phase") for call in agy.run_prompt.call_args_list]
            self.assertEqual(phases, ["spec", "tickets", "implement", "review", "fix", "review"])


if __name__ == "__main__":
    unittest.main()
