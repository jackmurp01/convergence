"""Helpers for rendering model output as plain text in terminal panes."""

from __future__ import annotations

import re

_HEADING_PREFIX = re.compile(r"^\s{0,3}#{1,6}\s*")
_BLOCKQUOTE_PREFIX = re.compile(r"^\s*>\s?")
_UNORDERED_LIST_PREFIX = re.compile(r"^(\s*)[*+]\s+")
_TASK_LIST_PREFIX = re.compile(r"^(\s*)-\s*\[( |x|X)\]\s+")
_MARKDOWN_LINK = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
_MARKDOWN_IMAGE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
_INLINE_CODE = re.compile(r"`([^`]+)`")


def to_plain_text(text: str) -> str:
    """Convert common Markdown formatting into plain terminal-friendly text."""
    lines: list[str] = []
    in_code_fence = False

    for raw in text.splitlines():
        line = raw.rstrip("\r")
        stripped = line.strip()

        if stripped.startswith("```"):
            in_code_fence = not in_code_fence
            continue

        if not in_code_fence:
            line = _HEADING_PREFIX.sub("", line)
            line = _BLOCKQUOTE_PREFIX.sub("", line)
            line = _UNORDERED_LIST_PREFIX.sub(r"\1- ", line)
            line = _TASK_LIST_PREFIX.sub(
                lambda m: f"{m.group(1)}- [{'x' if m.group(2).lower() == 'x' else ' '}]",
                line,
            )

        line = _MARKDOWN_IMAGE.sub(lambda m: m.group(1) or m.group(2), line)
        line = _MARKDOWN_LINK.sub(r"\1", line)
        line = _INLINE_CODE.sub(r"\1", line)

        # Strip common emphasis markers that are noisy in terminal panes.
        line = line.replace("**", "")
        line = line.replace("__", "")
        line = line.replace("~~", "")
        line = line.replace("*", "")

        lines.append(line)

    return "\n".join(lines)
