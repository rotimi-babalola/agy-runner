"""Wrapper around the unmodified Antigravity CLI (`agy -p`)."""

from __future__ import annotations

import json
import logging
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import AgyConfig

LOG = logging.getLogger(__name__)


class AgyRunError(RuntimeError):
    """Raised when `agy -p` exits non-zero or returns unusable output."""


@dataclass(frozen=True)
class AgyResult:
    """Normalized output from a single `agy -p --output-format json` turn."""

    response: str
    structured_output: dict[str, Any] | None
    conversation_id: str | None
    duration_seconds: float | None
    raw_envelope: dict[str, Any]
    stderr: str = ""

    @property
    def status(self) -> str:
        """Normalized status from the CLI envelope, or 'unknown' if absent."""
        raw = str(self.raw_envelope.get("status") or "").strip().upper()
        return raw or "unknown"

    def format_diagnostic(
        self,
        headline: str,
        *,
        max_response_chars: int = 700,
        max_stderr_chars: int = 400,
    ) -> str:
        """Format an actionable diagnostic report for an unexpected `agy -p` outcome."""
        conv_id = (self.conversation_id or "").strip() or "unknown"
        parts = [f"{headline} (conv={conv_id})."]
        cleaned_response = self.response.strip()
        transcript = transcript_path_for(self.conversation_id)
        if cleaned_response:
            preview = cleaned_response[:max_response_chars]
            if len(cleaned_response) > max_response_chars:
                preview += "..."
            parts.append(f"Agent response preview:\n{preview}")
            if transcript:
                parts.append(f"Transcript: `{transcript}`")
        else:
            parts.append(format_empty_response_hint(self.status, self.conversation_id))
        stderr_note = _format_stderr_note(self.stderr, max_chars=max_stderr_chars)
        if stderr_note:
            parts.append(stderr_note.lstrip("\n"))
        return "\n".join(parts)


def transcript_path_for(conversation_id: str | None) -> str | None:
    """Return the local `agy -p` transcript path for a conversation ID, if known."""
    cleaned = (conversation_id or "").strip()
    if not cleaned or cleaned == "unknown":
        return None
    return (
        f"~/.gemini/antigravity-cli/brain/{cleaned}"
        "/.system_generated/logs/transcript.jsonl"
    )


def format_empty_response_hint(
    status: str | None, conversation_id: str | None
) -> str:
    """Explain likely causes when `agy -p` exits with an empty response."""
    cleaned_status = (status or "").strip()
    status_label = (
        "unknown"
        if not cleaned_status or cleaned_status.lower() == "unknown"
        else cleaned_status.upper()
    )
    transcript = transcript_path_for(conversation_id)
    transcript_hint = f" Inspect `{transcript}`." if transcript else ""
    return (
        f"Hint: `agy -p` exited with an empty response despite status={status_label}, "
        "which usually means a tool call was denied in headless mode (e.g. a "
        f"command using `$(...)`/heredocs/pipes or an unapproved command).{transcript_hint}"
    )


def _display_cwd(cwd: Path) -> str:
    """Shorten worktree paths for cleaner log lines."""
    parts = cwd.parts
    if "worktrees" in parts:
        idx = len(parts) - 1 - parts[::-1].index("worktrees")
        tail = "/".join(parts[idx + 1 :])
        if tail:
            return tail
    return str(cwd)


def _format_stderr_note(stderr: str, *, max_chars: int = 600) -> str:
    cleaned = stderr.strip()
    if not cleaned:
        return ""
    preview = cleaned[:max_chars] + ("..." if len(cleaned) > max_chars else "")
    return f"\nstderr preview: {preview}"


def parse_agy_json_output(
    stdout: str, expect_structured: bool = False, *, stderr: str = ""
) -> AgyResult:
    """Parse `agy -p --output-format json` stdout, with resilient fallbacks."""
    text = stdout.strip()
    stderr_note = _format_stderr_note(stderr)
    if not text:
        raise AgyRunError(f"`agy -p` produced empty stdout.{stderr_note}")

    # Some environments may emit non-JSON prefix lines before the final JSON object.
    envelope = _extract_json_object(text)
    if envelope is None:
        if expect_structured:
            raise AgyRunError(
                f"Expected JSON output from `agy -p`, got:\n{text[:500]}{stderr_note}"
            )
        return AgyResult(
            response=text,
            structured_output=None,
            conversation_id=None,
            duration_seconds=None,
            raw_envelope={},
            stderr=stderr.strip(),
        )

    status = str(envelope.get("status", "")).upper()
    if status and status not in {"SUCCESS", "OK", "COMPLETED"}:
        raise AgyRunError(
            f"`agy -p` finished with non-success status '{status}': "
            f"{envelope.get('error') or envelope.get('response', '')}{stderr_note}"
        )

    response = str(envelope.get("response") or envelope.get("result") or "")
    structured = envelope.get("structured_output")

    # Fallback: if structured_output wasn't populated separately, try parsing response.
    if structured is None and expect_structured and response:
        parsed = _extract_json_object(response)
        if parsed is not None:
            structured = parsed

    if expect_structured and not isinstance(structured, dict):
        conv_id = str(envelope.get("conversation_id") or "unknown")
        envelope_preview = json.dumps(envelope, ensure_ascii=False)[:600]
        parts = [
            "Expected structured JSON object from `agy -p`, "
            f"but `structured_output` was missing (conv={conv_id})."
        ]
        if not response.strip():
            parts.append(format_empty_response_hint(status, conv_id))
        parts.append(f"Response preview: {response[:400]}")
        parts.append(f"Envelope preview: {envelope_preview}")
        if stderr_note:
            parts.append(stderr_note.lstrip("\n"))
        raise AgyRunError("\n".join(parts))

    return AgyResult(
        response=response,
        structured_output=structured if isinstance(structured, dict) else None,
        conversation_id=envelope.get("conversation_id"),
        duration_seconds=envelope.get("duration_seconds"),
        raw_envelope=envelope,
        stderr=stderr.strip(),
    )


def _extract_json_object(raw: str) -> dict[str, Any] | None:
    """Extract a JSON object from raw text or a ```json fenced block."""
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)
    if fenced:
        try:
            parsed = json.loads(fenced.group(1))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(raw[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    return None


class AgyClient:
    """Executes fresh, isolated `agy -p` sessions directly via subprocess."""

    def __init__(self, config: AgyConfig) -> None:
        self.config = config

    def run_prompt(
        self,
        *,
        prompt: str,
        cwd: Path,
        json_schema: dict[str, Any] | None = None,
        mode_override: str | None = None,
        dry_run: bool = False,
    ) -> AgyResult:
        """Run a single fresh `agy -p` turn in `cwd`."""
        cmd = [
            self.config.binary,
            "-p",
            prompt,
            "--output-format",
            "json",
            "--mode",
            mode_override or self.config.mode,
            "--print-timeout",
            self.config.print_timeout,
        ]
        if self.config.model:
            cmd.extend(["--model", self.config.model])
        if self.config.effort:
            cmd.extend(["--effort", self.config.effort])
        if self.config.sandbox:
            cmd.append("--sandbox")
        if self.config.dangerously_skip_permissions:
            cmd.append("--dangerously-skip-permissions")

        schema_file: Path | None = None
        try:
            if json_schema is not None:
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    suffix=".schema.json",
                    delete=False,
                    encoding="utf-8",
                ) as tmp:
                    json.dump(json_schema, tmp)
                    schema_file = Path(tmp.name)
                cmd.extend(["--json-schema", str(schema_file)])

            LOG.info(
                "Running agy -p in %s (schema=%s)",
                _display_cwd(cwd),
                bool(json_schema),
            )
            if dry_run:
                return AgyResult(
                    response="[dry-run] skipped agy invocation",
                    structured_output=None,
                    conversation_id="dry-run",
                    duration_seconds=0.0,
                    raw_envelope={},
                )

            proc = subprocess.run(
                cmd,
                cwd=str(cwd),
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                raise AgyRunError(
                    f"`agy -p` exited with code {proc.returncode}.\n"
                    f"stderr:\n{proc.stderr.strip()[:1200]}\n"
                    f"stdout:\n{proc.stdout.strip()[:600]}"
                )
            result = parse_agy_json_output(
                proc.stdout,
                expect_structured=json_schema is not None,
                stderr=proc.stderr,
            )
            duration = (
                f"{result.duration_seconds:.1f}s"
                if isinstance(result.duration_seconds, (int, float))
                else "?"
            )
            LOG.info(
                "Completed agy -p in %s (%s, conv=%s)",
                _display_cwd(cwd),
                duration,
                result.conversation_id or "n/a",
            )
            return result
        finally:
            if schema_file and schema_file.exists():
                schema_file.unlink(missing_ok=True)
