"""Wrapper around the unmodified Antigravity CLI (`agy -p`)."""

from __future__ import annotations

import json
import logging
import re
import subprocess
import tempfile
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from .config import READONLY_PHASES, AgyConfig, PhaseConfig
from .git_ops import guard_readonly_worktree

LOG = logging.getLogger(__name__)
_STDERR_TIMEOUT_PREFIXES = ("[agy] print timeout", "error: print timeout")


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
    short_error: str | None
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
        binary: str = "agy",
        use_server: bool = False,
    ) -> str:
        """Format an actionable diagnostic report for an unexpected `agy -p` outcome."""
        conv_id = _clean_conversation_id(self.conversation_id) or "unknown"
        parts = [f"{headline} (conv={conv_id})."]
        cleaned_response = self.response.strip()
        transcript = transcript_path_for(self.conversation_id)
        resume_cmd = resume_command_for(
            self.conversation_id, binary=binary, use_server=use_server
        )
        if cleaned_response:
            preview = cleaned_response[:max_response_chars]
            if len(cleaned_response) > max_response_chars:
                preview += "..."
            parts.append(f"Agent response preview:\n{preview}")
            if transcript:
                parts.append(f"Transcript: `{transcript}`")
        else:
            parts.append(format_empty_response_hint(self.status, self.conversation_id))
        if resume_cmd:
            parts.append(f"Resume: `{resume_cmd}`")
        stderr_note = _format_stderr_note(self.stderr, max_chars=max_stderr_chars)
        if stderr_note:
            parts.append(stderr_note.lstrip("\n"))
        return "\n".join(parts)


def _clean_text(value: Any) -> str | None:
    if value is None:
        return None
    cleaned = str(value).strip()
    return cleaned or None


def _clean_conversation_id(value: Any) -> str | None:
    cleaned = _clean_text(value)
    if not cleaned or cleaned.lower() == "unknown":
        return None
    return cleaned


def _truncate_preview(text: str, max_chars: int, *, keep_tail: bool = False) -> str:
    cleaned = text.strip()
    if len(cleaned) <= max_chars:
        return cleaned
    if max_chars <= 3:
        return cleaned[-max_chars:] if keep_tail else cleaned[:max_chars]
    if keep_tail:
        return "..." + cleaned[-(max_chars - 3) :]
    return cleaned[: max_chars - 3] + "..."


def _has_cli_timeout_line(stderr: str) -> bool:
    for line in stderr.splitlines():
        if line.strip().lower().startswith(_STDERR_TIMEOUT_PREFIXES):
            return True
    return False


def transcript_path_for(conversation_id: str | None) -> str | None:
    """Return the local `agy -p` transcript path for a conversation ID, if known."""
    cleaned = _clean_conversation_id(conversation_id)
    if not cleaned:
        return None
    return (
        f"~/.gemini/antigravity-cli/brain/{cleaned}"
        "/.system_generated/logs/transcript.jsonl"
    )


def resume_command_for(
    conversation_id: str | None,
    *,
    binary: str = "agy",
    use_server: bool = False,
) -> str | None:
    """Return a copy-pasteable CLI command to resume `conversation_id`, if known."""
    cleaned = _clean_conversation_id(conversation_id)
    if not cleaned:
        return None
    server_flag = " --server" if use_server else ""
    return f"{binary}{server_flag} --conversation {cleaned}"


def format_conversation_footer(
    conversation_id: str | None,
    *,
    binary: str = "agy",
    use_server: bool = False,
) -> str:
    """Render a compact PR/issue comment footer with conversation ID and resume hint."""
    cleaned = _clean_conversation_id(conversation_id)
    if not cleaned:
        return "<sub>Antigravity conversation: `n/a`</sub>"
    resume_cmd = resume_command_for(cleaned, binary=binary, use_server=use_server)
    return (
        f"<sub>Antigravity conversation: `{cleaned}` "
        f"— resume with `{resume_cmd}`</sub>"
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
        (envelope.get("conversation_id") if envelope else None)
        or (agy_error.get("conversation_id") if agy_error else None)
    )
    reason = _clean_text(agy_error.get("reason") if agy_error else None)
    agy_status = _clean_text(agy_error.get("status") if agy_error else None)
    env_status = _clean_text(envelope.get("status") if envelope else None)
    status = (agy_status or env_status or _clean_text(fallback_status) or "").upper()
    short_error = _clean_text(
        (agy_error.get("short_error") if agy_error else None)
        or (envelope.get("error") if envelope else None)
        or fallback_error_text
    )

    if agy_error is not None and (reason is not None or agy_status is not None):
        is_timeout = (
            (reason or "").lower() == "print_timeout"
            or status == "DEADLINE_EXCEEDED"
        )
    else:
        is_timeout = (
            status == "DEADLINE_EXCEEDED"
            or (short_error is not None and "print timeout" in short_error.lower())
            or _has_cli_timeout_line(stderr)
        )

    return _AgyErrorMetadata(
        conversation_id=conversation_id,
        reason=reason,
        short_error=short_error,
        is_timeout=is_timeout,
    )


def _build_run_error(
    headline: str,
    *,
    meta: _AgyErrorMetadata,
    exit_code: int | None = None,
    detail_lines: list[str] | None = None,
    stderr: str = "",
    stdout: str = "",
    max_stderr_chars: int = 440,
    max_stdout_chars: int = 330,
    max_error_chars: int = 280,
    binary: str = "agy",
    use_server: bool = False,
) -> AgyRunError:
    """Build a structured, budget-safe `AgyRunError` with transcript surfaced first."""
    header = (
        f"{headline} (conv={meta.conversation_id})."
        if meta.conversation_id
        else f"{headline}."
    )
    parts = [header]
    transcript = transcript_path_for(meta.conversation_id)
    if transcript:
        parts.append(f"Transcript: `{transcript}`")
    resume_cmd = resume_command_for(
        meta.conversation_id, binary=binary, use_server=use_server
    )
    if resume_cmd:
        parts.append(f"Resume: `{resume_cmd}`")
    if meta.short_error:
        parts.append(f"Error: {_truncate_preview(meta.short_error, max_error_chars)}")
    if detail_lines:
        parts.extend(detail_lines)

    cleaned_stderr = stderr.strip()
    if cleaned_stderr:
        parts.append(
            f"stderr:\n{_truncate_preview(cleaned_stderr, max_stderr_chars, keep_tail=True)}"
        )
    cleaned_stdout = stdout.strip()
    if cleaned_stdout:
        parts.append(f"stdout:\n{_truncate_preview(cleaned_stdout, max_stdout_chars)}")

    return AgyRunError(
        "\n".join(parts),
        exit_code=exit_code,
        reason=meta.reason,
        conversation_id=meta.conversation_id,
        is_timeout=meta.is_timeout,
    )


def _build_nonzero_exit_error(
    returncode: int,
    stdout: str,
    stderr: str,
    *,
    binary: str = "agy",
    use_server: bool = False,
) -> AgyRunError:
    """Build a structured `AgyRunError` with transcript hint and timeout classification."""
    cleaned_stdout = stdout.strip()
    envelope = _extract_json_object(cleaned_stdout) if cleaned_stdout else None
    meta = _extract_error_metadata(envelope=envelope, stderr=stderr)
    return _build_run_error(
        f"`agy -p` exited with code {returncode}",
        meta=meta,
        exit_code=returncode,
        stderr=stderr,
        stdout=cleaned_stdout,
        binary=binary,
        use_server=use_server,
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
    stdout: str,
    expect_structured: bool = False,
    *,
    stderr: str = "",
    binary: str = "agy",
    use_server: bool = False,
) -> AgyResult:
    """Parse `agy -p --output-format json` stdout, with resilient fallbacks."""
    text = stdout.strip()
    if not text:
        meta = _extract_error_metadata(envelope=None, stderr=stderr)
        raise _build_run_error(
            "`agy -p` produced empty stdout",
            meta=meta,
            stderr=stderr,
            binary=binary,
            use_server=use_server,
        )

    # Some environments may emit non-JSON prefix lines before the final JSON object.
    envelope = _extract_json_object(text)
    if envelope is None:
        if expect_structured:
            meta = _extract_error_metadata(envelope=None, stderr=stderr)
            raise _build_run_error(
                "Expected JSON output from `agy -p`",
                meta=meta,
                stderr=stderr,
                stdout=text,
                binary=binary,
                use_server=use_server,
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
        raise _build_run_error(
            f"`agy -p` finished with non-success status '{status}'",
            meta=meta,
            stderr=stderr,
            binary=binary,
            use_server=use_server,
        )

    conv_id = _clean_conversation_id(envelope.get("conversation_id"))
    response = str(envelope.get("response") or envelope.get("result") or "")
    structured = envelope.get("structured_output")

    # Fallback: if structured_output wasn't populated separately, try parsing response.
    if structured is None and expect_structured and response:
        parsed = _extract_json_object(response)
        if parsed is not None:
            structured = parsed

    if expect_structured and not isinstance(structured, dict):
        meta = _extract_error_metadata(envelope=envelope, stderr=stderr)
        detail_lines: list[str] = []
        if not response.strip():
            detail_lines.append(format_empty_response_hint(status, conv_id))
        else:
            detail_lines.append(
                f"Response preview: {_truncate_preview(response, 350)}"
            )
        envelope_preview = _truncate_preview(
            json.dumps(envelope, ensure_ascii=False), 400
        )
        detail_lines.append(f"Envelope preview: {envelope_preview}")
        raise _build_run_error(
            "Expected structured JSON object from `agy -p`, "
            "but `structured_output` was missing",
            meta=meta,
            detail_lines=detail_lines,
            stderr=stderr,
            max_stderr_chars=350,
            binary=binary,
            use_server=use_server,
        )

    return AgyResult(
        response=response,
        structured_output=structured if isinstance(structured, dict) else None,
        conversation_id=conv_id,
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


@contextmanager
def _temp_schema_file(json_schema: dict[str, Any] | None) -> Iterator[Path | None]:
    """Write an optional JSON schema to a temporary file and always clean it up."""
    if json_schema is None:
        yield None
        return
    schema_file: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".schema.json",
            delete=False,
            encoding="utf-8",
        ) as tmp:
            json.dump(json_schema, tmp)
            schema_file = Path(tmp.name)
        yield schema_file
    finally:
        if schema_file and schema_file.exists():
            schema_file.unlink(missing_ok=True)


class AgyClient:
    """Executes fresh, isolated `agy -p` sessions directly via subprocess."""

    def __init__(self, config: AgyConfig) -> None:
        self.config = config

    def resume_command(self, conversation_id: str | None) -> str | None:
        """Return a resume command bound to this client's binary and `--server` setting."""
        return resume_command_for(
            conversation_id,
            binary=self.config.binary,
            use_server=self.config.use_server,
        )

    def format_footer(self, conversation_id: str | None) -> str:
        """Render a PR/issue comment footer bound to this client's CLI config."""
        return format_conversation_footer(
            conversation_id,
            binary=self.config.binary,
            use_server=self.config.use_server,
        )

    def _build_command(
        self,
        *,
        prompt: str,
        resolved: PhaseConfig,
        schema_file: Path | None = None,
    ) -> list[str]:
        effective_mode = resolved.mode or self.config.mode
        cmd = [
            self.config.binary,
            "-p",
            prompt,
            "--output-format",
            "json",
            "--mode",
            effective_mode,
            "--print-timeout",
            self.config.print_timeout,
        ]
        if resolved.model:
            cmd.extend(["--model", resolved.model])
        if resolved.effort:
            cmd.extend(["--effort", resolved.effort])
        if self.config.sandbox:
            cmd.append("--sandbox")
        if self.config.dangerously_skip_permissions:
            cmd.append("--dangerously-skip-permissions")
        if self.config.use_server:
            cmd.append("--server")
        if schema_file is not None:
            cmd.extend(["--json-schema", str(schema_file)])
        return cmd

    def _run_attempt(
        self,
        cmd: list[str],
        *,
        cwd: Path,
        expect_structured: bool,
        phase: str | None = None,
    ) -> AgyResult:
        guard = (
            guard_readonly_worktree(cwd, phase=phase)
            if phase is not None and phase in READONLY_PHASES
            else nullcontext()
        )
        with guard:
            proc = subprocess.run(
                cmd,
                cwd=str(cwd),
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                raise _build_nonzero_exit_error(
                    proc.returncode,
                    proc.stdout,
                    proc.stderr,
                    binary=self.config.binary,
                    use_server=self.config.use_server,
                )
            return parse_agy_json_output(
                proc.stdout,
                expect_structured=expect_structured,
                stderr=proc.stderr,
                binary=self.config.binary,
                use_server=self.config.use_server,
            )

    def run_prompt(
        self,
        *,
        prompt: str,
        cwd: Path,
        json_schema: dict[str, Any] | None = None,
        phase: str | None = None,
        dry_run: bool = False,
        max_timeout_retries: int = 0,
    ) -> AgyResult:
        """Run a single fresh `agy -p` turn in `cwd`.

        Optional `phase` applies configured `agy.phases.<phase>` overrides and
        automatically wraps each attempt in `guard_readonly_worktree` when
        `phase` is in `READONLY_PHASES`. Callers running strictly read-only
        prompts may set `max_timeout_retries` (e.g. `1`) to retry in a fresh
        session if `agy -p` hits `print_timeout`.
        """
        if isinstance(max_timeout_retries, bool) or max_timeout_retries < 0:
            raise ValueError("`max_timeout_retries` must be a non-negative integer.")

        resolved = self.config.for_phase(phase)
        phase_meta = "".join(
            part
            for part in (
                f", phase={phase}" if phase else "",
                f", model={resolved.model}" if resolved.model else "",
            )
        )

        if dry_run:
            LOG.info(
                "Running agy -p in %s (schema=%s%s)",
                _display_cwd(cwd),
                bool(json_schema),
                phase_meta,
            )
            return AgyResult(
                response="[dry-run] skipped agy invocation",
                structured_output=None,
                conversation_id="dry-run",
                duration_seconds=0.0,
                raw_envelope={},
            )

        total_attempts = max_timeout_retries + 1
        prior_timeout_convs: list[str] = []
        with _temp_schema_file(json_schema) as schema_file:
            cmd = self._build_command(
                prompt=prompt,
                resolved=resolved,
                schema_file=schema_file,
            )
            attempt = 1
            while True:
                attempt_suffix = (
                    f", attempt={attempt}/{total_attempts}"
                    if total_attempts > 1
                    else ""
                )
                LOG.info(
                    "Running agy -p in %s (schema=%s%s%s)",
                    _display_cwd(cwd),
                    bool(json_schema),
                    phase_meta,
                    attempt_suffix,
                )
                try:
                    result = self._run_attempt(
                        cmd,
                        cwd=cwd,
                        expect_structured=json_schema is not None,
                        phase=phase,
                    )
                except AgyRunError as exc:
                    if exc.is_timeout and attempt < total_attempts:
                        if exc.conversation_id:
                            prior_timeout_convs.append(exc.conversation_id)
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
                        attempt += 1
                        continue
                    if exc.is_timeout and attempt > 1:
                        prior_note = (
                            f" Prior timed-out conv(s): {', '.join(prior_timeout_convs)}."
                            if prior_timeout_convs
                            else ""
                        )
                        raise AgyRunError(
                            f"`agy -p` timed out on all {attempt}/{total_attempts} attempts."
                            f"{prior_note}\n{exc}",
                            exit_code=exc.exit_code,
                            reason=exc.reason,
                            conversation_id=exc.conversation_id,
                            is_timeout=True,
                        ) from exc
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
