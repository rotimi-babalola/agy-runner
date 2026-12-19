"""Readable, aligned terminal and file logging for agy-runner."""

from __future__ import annotations

import logging
import os
import sys
from typing import TextIO

_RESET = "\033[0m"
_DIM = "\033[2m"
_CYAN = "\033[36m"
_YELLOW_BOLD = "\033[1;33m"
_RED_BOLD = "\033[1;31m"
_MAGENTA_BOLD = "\033[1;35m"
_BLUE = "\033[34m"

_LEVEL_LABELS: dict[int, tuple[str, str]] = {
    logging.DEBUG: ("DEBUG", _DIM),
    logging.INFO: ("INFO ", _CYAN),
    logging.WARNING: ("WARN ", _YELLOW_BOLD),
    logging.ERROR: ("ERROR", _RED_BOLD),
    logging.CRITICAL: ("CRIT ", _MAGENTA_BOLD),
}

_COMPONENT_ALIASES: dict[str, str] = {
    "git_ops": "git",
    "__main__": "cli",
    "root": "runner",
}

_COMPONENT_WIDTH = 8


def _short_component(logger_name: str) -> str:
    name = logger_name.removeprefix("agy_runner.")
    name = _COMPONENT_ALIASES.get(name, name)
    return name[:_COMPONENT_WIDTH].ljust(_COMPONENT_WIDTH)


def _supports_color(stream: TextIO) -> bool:
    if os.environ.get("NO_COLOR") is not None:
        return False
    if os.environ.get("TERM", "").lower() == "dumb":
        return False
    isatty = getattr(stream, "isatty", None)
    return bool(isatty and isatty())


class PrettyFormatter(logging.Formatter):
    """Aligned, multi-line-safe log formatter with optional ANSI colors."""

    def __init__(
        self,
        *,
        use_color: bool = False,
        include_date: bool = True,
    ) -> None:
        datefmt = "%Y-%m-%d %H:%M:%S" if include_date else "%H:%M:%S"
        super().__init__(datefmt=datefmt)
        self.use_color = use_color
        self.include_date = include_date

    def _paint(self, text: str, ansi: str) -> str:
        if not self.use_color or not ansi:
            return text
        return f"{ansi}{text}{_RESET}"

    def format(self, record: logging.LogRecord) -> str:
        timestamp = self.formatTime(record, self.datefmt)
        level_label, level_color = _LEVEL_LABELS.get(
            record.levelno, (record.levelname[:5].ljust(5), "")
        )
        component = _short_component(record.name)
        message = record.getMessage()

        # Width before the vertical separator: "<timestamp>  <LEVEL>  <component> "
        gutter_width = len(timestamp) + 2 + len(level_label) + 2 + len(component) + 1
        sep = self._paint("│", _DIM)
        cont_prefix = f"{' ' * gutter_width}{sep} "

        header = (
            f"{self._paint(timestamp, _DIM)}  "
            f"{self._paint(level_label, level_color)}  "
            f"{self._paint(component, _BLUE)} "
            f"{sep} "
        )

        lines = message.splitlines() or [""]
        formatted_lines = [f"{header}{lines[0]}"]
        for extra_line in lines[1:]:
            formatted_lines.append(f"{cont_prefix}{extra_line}")

        if record.exc_info and not record.exc_text:
            record.exc_text = self.formatException(record.exc_info)
        if record.exc_text:
            for exc_line in record.exc_text.splitlines():
                formatted_lines.append(
                    f"{cont_prefix}{self._paint(exc_line, _DIM)}"
                )

        if record.stack_info:
            stack_text = self.formatStack(record.stack_info)
            for stack_line in stack_text.splitlines():
                formatted_lines.append(
                    f"{cont_prefix}{self._paint(stack_line, _DIM)}"
                )

        return "\n".join(formatted_lines)


def setup_logging(
    verbose: bool = False,
    *,
    stream: TextIO | None = None,
    use_color: bool | None = None,
) -> None:
    """Configure root logging with `PrettyFormatter`."""
    target = stream if stream is not None else sys.stderr
    color = _supports_color(target) if use_color is None else use_color
    include_date = not bool(getattr(target, "isatty", lambda: False)())

    handler = logging.StreamHandler(target)
    handler.setFormatter(
        PrettyFormatter(use_color=color, include_date=include_date)
    )

    root = logging.getLogger()
    root.setLevel(logging.DEBUG if verbose else logging.INFO)
    root.handlers.clear()
    root.addHandler(handler)
