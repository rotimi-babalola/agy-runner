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

    def __init__(
        self,
        message: str,
        *,
        exit_code: int | None = None,
        reason: str | None = None,
        conversation_id: str | None = None,
        is_timeout: bool = False,
    ) -> None:
        super().__init__(message)
        self.exit_code = exit_code
        self.reason = reason
        self.conversation_id = conversation_id
        self.is_timeout = is_timeout


@dataclass(frozen=True)
class _AgyErrorMetadata:
    """Structured error metadata extracted from `agy -p` stdout/stderr."""

    conversation_id: str | None
    reason: str | None
    is_timeout: bool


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


def _clean_conversation_id(value: Any) -> str | None:
    cleaned = str(value).strip() if value is not None else ""
    if not cleaned or cleaned == "unknown":
        return None
    return cleaned


def transcript_path_for(conversation_id: str | None) -> str | None:
    """Return the local `agy -p` transcript path for a conversation ID, if known."""
    cleaned = _clean_conversation_id(conversation_id)
    if not cleaned:
        return None
    return (
        f"~/.gemini/antigravity-cli/brain/{cleaned}"
        "/.system_generated/logs/transcript.jsonl"
    )


def _extract_agy_error_payload(stderr: str) -> dict[str, Any] | None:
    """Parse a trailing `AGY_ERROR: {...}` JSON object from `agy -p` stderr, if present."""
    for line in reversed(stderr.splitlines()):
        stripped = line.strip()
        if not stripped.startswith("AGY_ERROR:"):
            continue
        payload_text = stripped[len("AGY_ERROR:") :].strip()
        try:
            parsed = json.loads(payload_text)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _extract_error_metadata(
    *,
    envelope: dict[str, Any] | None,
    stderr: str,
    fallback_status: str | None = None,
    fallback_error_text: str = "",
) -> _AgyErrorMetadata:
    agy_error = _extract_agy_error_payload(stderr)
    conversation_id = _clean_conversation_id(
        envelope.get("conversation_id") if envelope else None
    )
    raw_reason = agy_error.get("reason") if agy_error else None
    reason = str(raw_reason).strip() if raw_reason else None
    raw_status = (
        (agy_error.get("status") if agy_error else None)
        or (envelope.get("status") if envelope else None)
        or fallback_status
    )
    status = str(raw_status).strip().upper() if raw_status else ""
    error_text = str(
        (agy_error.get("short_error") if agy_error else None)
        or (envelope.get("error") if envelope else None)
        or fallback_error_text
    )
    is_timeout = (
        (reason or "").lower() == "print_timeout"
        or status == "DEADLINE_EXCEEDED"
        or "print timeout" in error_text.lower()
        or "print timeout" in stderr.lower()
    )
    return _AgyErrorMetadata(
        conversation_id=conversation_id,
        reason=reason,
        is_timeout=is_timeout,
    )


def _build_nonzero_exit_error(
    returncode: int, stdout: str, stderr: str
) -> AgyRunError:
    """Build a structured `AgyRunError` with transcript hint and timeout classification."""
    cleaned_stdout = stdout.strip()
    cleaned_stderr = stderr.strip()
    envelope = _extract_json_object(cleaned_stdout) if cleaned_stdout else None
    meta = _extract_error_metadata(envelope=envelope, stderr=cleaned_stderr)
    header = (
        f"`agy -p` exited with code {returncode} (conv={meta.conversation_id})."
        if meta.conversation_id
        else f"`agy -p` exited with code {returncode}."
    )
    parts = [header]
    transcript = transcript_path_for(meta.conversation_id)
    if transcript:
        parts.append(f"Transcript: `{transcript}`")
    parts.append(f"stderr:\n{cleaned_stderr[:1200]}")
    parts.append(f"stdout:\n{cleaned_stdout[:600]}")
    return AgyRunError(
        "\n".join(parts),
        exit_code=returncode,
        reason=meta.reason,
        conversation_id=meta.conversation_id,
        is_timeout=meta.is_timeout,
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
        error_text = str(envelope.get("error") or envelope.get("response", ""))
        meta = _extract_error_metadata(
            envelope=envelope,
            stderr=stderr,
            fallback_status=status,
            fallback_error_text=error_text,
        )
        transcript = transcript_path_for(meta.conversation_id)
        transcript_note = f"\nTranscript: `{transcript}`" if transcript else ""
        raise AgyRunError(
            f"`agy -p` finished with non-success status '{status}': "
            f"{error_text}{transcript_note}{stderr_note}",
            reason=meta.reason,
            conversation_id=meta.conversation_id,
            is_timeout=meta.is_timeout,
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
        max_timeout_retries: int = 0,
    ) -> AgyResult:
        """Run a single fresh `agy -p` turn in `cwd`.

        Callers running strictly read-only prompts may set `max_timeout_retries`
        (e.g. `1`) to retry in a fresh session if `agy -p` hits `print_timeout`.
        """
        if max_timeout_retries < 0:
            raise ValueError("`max_timeout_retries` must be >= 0.")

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

            if dry_run:
                LOG.info(
                    "Running agy -p in %s (schema=%s)",
                    _display_cwd(cwd),
                    bool(json_schema),
                )
                return AgyResult(
                    response="[dry-run] skipped agy invocation",
                    structured_output=None,
                    conversation_id="dry-run",
                    duration_seconds=0.0,
                    raw_envelope={},
                )

            total_attempts = max_timeout_retries + 1
            for attempt in range(1, total_attempts + 1):
                attempt_suffix = (
                    f", attempt={attempt}/{total_attempts}"
                    if total_attempts > 1
                    else ""
                )
                LOG.info(
                    "Running agy -p in %s (schema=%s%s)",
                    _display_cwd(cwd),
                    bool(json_schema),
                    attempt_suffix,
                )
                proc = subprocess.run(
                    cmd,
                    cwd=str(cwd),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                try:
                    if proc.returncode != 0:
                        raise _build_nonzero_exit_error(
                            proc.returncode, proc.stdout, proc.stderr
                        )
                    result = parse_agy_json_output(
                        proc.stdout,
                        expect_structured=json_schema is not None,
                        stderr=proc.stderr,
                    )
                except AgyRunError as exc:
                    if exc.is_timeout and attempt < total_attempts:
                        transcript = transcript_path_for(exc.conversation_id)
                        transcript_suffix = (
                            f", transcript={transcript}" if transcript else ""
                        )
                        LOG.warning(
                            "agy -p timed out in %s (attempt %d/%d, conv=%s%s); "
                            "retrying in a fresh session...",
                            _display_cwd(cwd),
                            attempt,
                            total_attempts,
                            exc.conversation_id or "n/a",
                            transcript_suffix,
                        )
                        continue
                    raise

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
            raise AssertionError("unreachable")
        finally:
            if schema_file and schema_file.exists():
                schema_file.unlink(missing_ok=True)
