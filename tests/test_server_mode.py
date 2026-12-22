"""Unit tests for optional `agy --server` integration, resume hints, and doctor checks."""

from __future__ import annotations

import io
import json
import logging
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, patch

from agy_runner.agy import (
    AgyClient,
    AgyResult,
    AgyRunError,
    format_conversation_footer,
    resume_command_for,
)
from agy_runner.cli import main as cli_main
from agy_runner.config import AgyConfig, load_config


class TestServerModeAndResumeHints(unittest.TestCase):
    def test_load_config_reads_use_server_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "allowed_authors": ["alice"],
                        "repos": [{"repo": "alice/app", "local_path": tmp}],
                        "agy": {"use_server": True},
                    }
                ),
                encoding="utf-8",
            )
            cfg = load_config(cfg_path)
            self.assertTrue(cfg.agy.use_server)

    @patch("agy_runner.agy.subprocess.run")
    def test_agy_client_passes_server_flag_only_when_enabled(
        self, mock_run: MagicMock
    ) -> None:
        mock_run.return_value = subprocess.CompletedProcess(
            ["agy"],
            0,
            stdout=json.dumps({"conversation_id": "c-srv-1", "status": "SUCCESS", "response": "ok"}),
            stderr="",
        )
        with tempfile.TemporaryDirectory() as tmp:
            AgyClient(AgyConfig(use_server=False)).run_prompt(prompt="hi", cwd=Path(tmp))
            cmd_off = mock_run.call_args_list[0].args[0]
            self.assertNotIn("--server", cmd_off)

            AgyClient(AgyConfig(use_server=True)).run_prompt(prompt="hi", cwd=Path(tmp))
            cmd_on = mock_run.call_args_list[1].args[0]
            self.assertIn("--server", cmd_on)

    def test_resume_command_and_footer_formatting(self) -> None:
        self.assertIsNone(resume_command_for(None))
        self.assertIsNone(resume_command_for("unknown"))
        self.assertEqual(
            resume_command_for("conv-42", use_server=False),
            "agy --conversation conv-42",
        )
        self.assertEqual(
            resume_command_for("conv-42", use_server=True),
            "agy --server --conversation conv-42",
        )
        self.assertIn(
            "`agy --server --conversation conv-42`",
            format_conversation_footer("conv-42", use_server=True),
        )
        self.assertEqual(
            format_conversation_footer(None),
            "<sub>Antigravity conversation: `n/a`</sub>",
        )

    @patch("agy_runner.agy.subprocess.run")
    def test_nonzero_error_and_diagnostic_include_server_resume_command(
        self, mock_run: MagicMock
    ) -> None:
        mock_run.return_value = subprocess.CompletedProcess(
            ["agy"],
            1,
            stdout=json.dumps(
                {
                    "conversation_id": "conv-srv-err",
                    "status": "ERROR",
                    "error": "tool denied",
                }
            ),
            stderr="",
        )
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(AgyRunError) as ctx:
                AgyClient(AgyConfig(use_server=True)).run_prompt(prompt="hi", cwd=Path(tmp))
        self.assertIn("Resume: `agy --server --conversation conv-srv-err`", str(ctx.exception))

        res = AgyResult("No edits made", None, "conv-srv-2", 1.0, {})
        diag = res.format_diagnostic("No commits", use_server=True)
        self.assertIn("Resume: `agy --server --conversation conv-srv-2`", diag)

    @patch("agy_runner.cli.subprocess.run")
    @patch("agy_runner.cli.shutil.which", return_value="/usr/local/bin/tool")
    def test_doctor_checks_agy_server_status_when_use_server_enabled(
        self, _mock_which: MagicMock, mock_run: MagicMock
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            repo_dir = tmp / "repo"
            (repo_dir / ".git").mkdir(parents=True)
            skills_dir = tmp / "skills"
            for skill in (
                "to-spec",
                "to-tickets",
                "implement",
                "full-code-review",
                "code-review-and-quality",
                "thermo-nuclear-code-quality-review",
            ):
                p = skills_dir / skill / "SKILL.md"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("# skill\n", encoding="utf-8")

            cfg_path = tmp / "config.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "allowed_authors": ["alice"],
                        "repos": [{"repo": "alice/app", "local_path": str(repo_dir)}],
                        "agy": {"use_server": True, "skills_dir": str(skills_dir)},
                    }
                ),
                encoding="utf-8",
            )

            root = logging.getLogger()
            prev_handlers = list(root.handlers)
            prev_level = root.level
            try:
                # 1. Server down -> doctor returns 1 with clear warning
                mock_run.side_effect = [
                    subprocess.CompletedProcess(["gh", "auth", "status"], 0, "", ""),
                    subprocess.CompletedProcess(["agy", "server", "status"], 1, "", "not running"),
                ]
                buf_fail = io.StringIO()
                with redirect_stdout(buf_fail):
                    rc_fail = cli_main(["--config", str(cfg_path), "doctor"])
                self.assertEqual(rc_fail, 1)
                self.assertIn("agy server start", buf_fail.getvalue())

                # 2. Server running -> doctor passes (0)
                mock_run.side_effect = [
                    subprocess.CompletedProcess(["gh", "auth", "status"], 0, "", ""),
                    subprocess.CompletedProcess(["agy", "server", "status"], 0, "running", ""),
                ]
                buf_ok = io.StringIO()
                with redirect_stdout(buf_ok):
                    rc_ok = cli_main(["--config", str(cfg_path), "doctor"])
                self.assertEqual(rc_ok, 0)
                self.assertIn("agy shared server is running", buf_ok.getvalue())
            finally:
                root.handlers[:] = prev_handlers
                root.setLevel(prev_level)


if __name__ == "__main__":
    unittest.main()
