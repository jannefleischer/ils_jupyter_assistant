"""ILS interim solution: show reasoning and tool calls in the chat.

Upstream Jupyternaut drops tool calls and mixes reasoning into the reply text
(see jupyterlab/jupyter-ai#1563, #1682, jupyter-ai-jupyternaut#8). Until there
is a proper chat component, we render both as plain Markdown/HTML:

- reasoning: collapsed ``<details>`` block ("Gedanken")
- tool call: one line with the tool name and its command/arguments
- tool result: collapsed ``<details>`` block with the (truncated) output

The decorations only go into the chat message. The agent's memory
(LangGraph checkpointer) keeps the raw messages, so the model never sees them.
"""

from __future__ import annotations

import json
from typing import Any, Optional

SHOW_REASONING = True
SHOW_TOOLS = True
MAX_OUTPUT_CHARS = 3000
MAX_ARGS_CHARS = 600


def _fence(text: str, lang: str = "") -> str:
    """Wrap text in a code fence that cannot be closed by the text itself."""
    fence = "```"
    while fence in text:
        fence += "`"
    return f"{fence}{lang}\n{text}\n{fence}"


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n… ({len(text) - limit} weitere Zeichen gekürzt)"


def format_tool_call(name: str, args: Any) -> str:
    """One readable line (or block) describing a tool call."""
    if isinstance(args, dict) and set(args) <= {"command", "timeout"} and "command" in args:
        cmd = str(args["command"]).strip()
        if "\n" in cmd or len(cmd) > 120:
            return f"🔧 **{name}**\n\n{_fence(_truncate(cmd, MAX_ARGS_CHARS), 'bash')}\n\n"
        return f"🔧 **{name}**: `{cmd.replace('`', 'ˋ')}`\n\n"
    if not args:
        return f"🔧 **{name}**\n\n"
    try:
        rendered = json.dumps(args, ensure_ascii=False, default=str)
    except TypeError:
        rendered = str(args)
    rendered = _truncate(rendered, MAX_ARGS_CHARS)
    if len(rendered) <= 120 and "\n" not in rendered:
        return f"🔧 **{name}**: `{rendered.replace('`', 'ˋ')}`\n\n"
    return f"🔧 **{name}**\n\n{_fence(rendered, 'json')}\n\n"


def _short_label(name: Optional[str], args: Any) -> str:
    """Short description of a call, used to label its output."""
    if isinstance(args, dict) and "command" in args:
        text = str(args["command"]).strip().splitlines()[0] if str(args["command"]).strip() else ""
    elif args:
        text = json.dumps(args, ensure_ascii=False, default=str)
    else:
        text = name or ""
    text = text if len(text) <= 60 else text[:57] + "…"
    return text.replace("<", "&lt;").replace(">", "&gt;")


def format_tool_result(output: Any, label: Optional[str] = None) -> str:
    """Collapsed block with the tool's output."""
    content = getattr(output, "content", output)
    status = getattr(output, "status", None)
    if isinstance(content, list):
        content = "\n".join(
            b.get("text", "") if isinstance(b, dict) else str(b) for b in content
        )
    text = str(content if content is not None else "").rstrip()
    failed = status == "error" or text.startswith(("Error:", "Command failed"))
    icon = "⚠️" if failed else "↳"
    lines = text.count("\n") + 1 if text else 0
    source = f" von <code>{label}</code>" if label else ""
    if not text:
        return f"{icon} *keine Ausgabe*{source}\n\n"
    summary = f"{icon} Ausgabe{source} ({lines} Zeile{'n' if lines != 1 else ''})"
    body = _fence(_truncate(text, MAX_OUTPUT_CHARS))
    return f"<details><summary>{summary}</summary>\n\n{body}\n\n</details>\n\n"


class ChatStreamFormatter:
    """Turns agent stream events into Markdown chunks for the chat."""

    def __init__(self) -> None:
        self._in_reasoning = False
        self._at_line_start = True
        # tool_call_id -> short label, so outputs of parallel calls can be
        # matched to their command.
        self._labels: dict[str, str] = {}
        self._pending = 0
        self._batch = 0  # calls started since tools were last idle

    def _emit(self, text: str) -> str:
        if text:
            self._at_line_start = text.endswith("\n")
        return text

    def _close_reasoning(self) -> str:
        if not self._in_reasoning:
            return ""
        self._in_reasoning = False
        return self._emit("\n\n</details>\n\n")

    def _block_start(self) -> str:
        """Ensure decorations start on their own paragraph."""
        out = self._close_reasoning()
        if not self._at_line_start:
            out += self._emit("\n\n")
        return out

    def reasoning(self, text: str) -> str:
        if not SHOW_REASONING or not text:
            return ""
        out = ""
        if not self._in_reasoning:
            out += self._block_start()
            out += self._emit("<details><summary>💭 Gedanken</summary>\n\n")
            self._in_reasoning = True
        return out + self._emit(text)

    def text(self, text: str) -> str:
        if not text:
            return ""
        out = self._close_reasoning()
        if out and text.startswith("\n"):
            text = text.lstrip("\n")
        return out + self._emit(text)

    def tool_started(
        self, name: Optional[str], args: Any, call_id: Optional[str] = None
    ) -> str:
        if not SHOW_TOOLS:
            return self._close_reasoning()
        if call_id:
            self._labels[call_id] = _short_label(name, args)
        if self._pending == 0:
            self._batch = 0
        self._pending += 1
        self._batch += 1
        return self._block_start() + self._emit(format_tool_call(name or "tool", args))

    def tool_finished(self, output: Any, call_id: Optional[str] = None) -> str:
        if not SHOW_TOOLS:
            return ""
        # Only label the output when several calls ran in parallel; for a
        # single call the command is right above it.
        label = self._labels.pop(call_id, None) if call_id else None
        if self._batch <= 1:
            label = None
        self._pending = max(0, self._pending - 1)
        return self._block_start() + self._emit(format_tool_result(output, label))

    def finish(self) -> str:
        return self._close_reasoning()
