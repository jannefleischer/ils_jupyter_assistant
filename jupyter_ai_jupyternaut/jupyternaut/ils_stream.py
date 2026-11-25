"""ILS interim solution: show reasoning and tool calls in the chat.

Upstream Jupyternaut drops tool calls and mixes reasoning into the reply text
(see jupyterlab/jupyter-ai#1563, #1682, jupyter-ai-jupyternaut#8). Until there
is a proper chat component, we render both as plain Markdown/HTML:

- reasoning: expanded ``<details>`` block ("Gedanken")
- tool call: one line with the tool name and its command/arguments
- tool result: expanded ``<details>`` block with the (truncated) output

The decorations only go into the chat message. The agent's memory
(LangGraph checkpointer) keeps the raw messages, so the model never sees them.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from typing import Any, AsyncIterator, Optional

SHOW_REASONING = True
SHOW_TOOLS = True
# Show reasoning and tool output expanded (`<details open>`); users can
# still collapse them.
EXPANDED = True
_DETAILS = "<details open>" if EXPANDED else "<details>"
MAX_OUTPUT_CHARS = 3000
MAX_ARGS_CHARS = 600
# Seconds between chat updates while streaming. Every update re-renders the
# whole message in the browser (Markdown, highlighting, code toolbars), so
# per-token updates make long turns jitter and lag behind.
FLUSH_INTERVAL = 0.25

# Fence opener/closer at the start of a line (CommonMark: up to 3 spaces).
_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
# Tags that would break the <details> structure we wrap reasoning in.
_STRUCT_TAG_RE = re.compile(r"<(?=/?(?:details|summary)\b)", re.IGNORECASE)
_STRUCT_TAG_MAXLEN = len("</summary")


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
    return f"{_DETAILS}<summary>{summary}</summary>\n\n{body}\n\n</details>\n\n"


class _FenceTracker:
    """Follows code fences in streamed Markdown, so a block can be closed
    before we insert our own decorations."""

    def __init__(self) -> None:
        self.fence: Optional[str] = None  # open fence, e.g. "```"
        self._line = ""

    def feed(self, text: str) -> None:
        *done, self._line = (self._line + text).split("\n")
        for line in done:
            m = _FENCE_RE.match(line)
            if not m:
                continue
            marker = m.group(1)
            if self.fence is None:
                self.fence = marker
            elif marker[0] == self.fence[0] and len(marker) >= len(self.fence) \
                    and not line.strip()[len(marker):]:
                self.fence = None

    def close(self) -> str:
        """Text that ends an open fence (empty if none is open)."""
        out = ""
        if self.fence is not None:
            out = ("" if self._line == "" else "\n") + self.fence + "\n"
            self.fence = None
        self._line = ""
        return out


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
        self._fences = _FenceTracker()
        # Reasoning tail held back because it may be the start of a
        # <details>/<summary> tag split across two deltas.
        self._hold = ""

    def _emit(self, text: str) -> str:
        if text:
            self._at_line_start = text.endswith("\n")
        return text

    def _free_text(self, text: str) -> str:
        """Model-written text (reasoning or answer): track its fences."""
        self._fences.feed(text)
        return self._emit(text)

    def _escape_reasoning(self, text: str, final: bool = False) -> str:
        """Neutralise <details>/<summary> tags in reasoning outside code
        fences; they would close or nest our wrapper."""
        text = self._hold + text
        self._hold = ""
        if not final:
            cut = text.rfind("<")
            tail = text[cut:] if cut != -1 else ""
            if tail and len(tail) < _STRUCT_TAG_MAXLEN and not any(
                c in tail for c in " >\n"
            ):
                self._hold, text = tail, text[:cut]
        out = []
        for line in text.splitlines(keepends=True):
            if self._fences.fence is None:
                line = _STRUCT_TAG_RE.sub("&lt;", line)
            out.append(self._free_text(line))
        return "".join(out)

    def _close_reasoning(self) -> str:
        if not self._in_reasoning:
            return ""
        self._in_reasoning = False
        out = self._escape_reasoning("", final=True)
        out += self._emit(self._fences.close())
        return out + self._emit("\n\n</details>\n\n")

    def _block_start(self) -> str:
        """Ensure decorations start on their own paragraph."""
        out = self._close_reasoning()
        out += self._emit(self._fences.close())
        if not self._at_line_start:
            out += self._emit("\n\n")
        return out

    def reasoning(self, text: str) -> str:
        if not SHOW_REASONING or not text:
            return ""
        out = ""
        if not self._in_reasoning:
            out += self._block_start()
            out += self._emit(f"{_DETAILS}<summary>💭 Gedanken</summary>\n\n")
            self._in_reasoning = True
        return out + self._escape_reasoning(text)

    def text(self, text: str) -> str:
        if not text:
            return ""
        out = self._close_reasoning()
        if out and text.startswith("\n"):
            text = text.lstrip("\n")
        return out + self._free_text(text)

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
        """Close everything still open (reasoning block, code fence)."""
        return self._close_reasoning() + self._emit(self._fences.close())


async def finish_on_error(
    chunks: AsyncIterator[str], fmt: ChatStreamFormatter
) -> AsyncIterator[str]:
    """Pass chunks through; if the source fails, first emit whatever closes
    the open reasoning block / code fence, so the partial reply (which stays
    in the chat) remains well-formed Markdown."""
    try:
        async for chunk in chunks:
            yield chunk
    except Exception:
        closing = fmt.finish()
        if closing:
            yield closing
        raise


async def coalesce(
    chunks: AsyncIterator[str], interval: float = FLUSH_INTERVAL
) -> AsyncIterator[str]:
    """Merge stream chunks so the chat is updated at most every `interval`
    seconds. Pending text is also flushed when the source goes quiet (e.g.
    while a tool runs), so nothing waits for the next event to appear."""
    it = chunks.__aiter__()
    buf: list[str] = []
    last = 0.0
    nxt: Optional[asyncio.Future] = None
    try:
        while True:
            if nxt is None:
                nxt = asyncio.ensure_future(it.__anext__())
            timeout = None
            if buf:
                timeout = max(0.0, interval - (time.monotonic() - last))
            done, _ = await asyncio.wait({nxt}, timeout=timeout)
            if not done:
                yield "".join(buf)
                buf.clear()
                last = time.monotonic()
                continue
            task, nxt = nxt, None
            try:
                chunk = task.result()
            except StopAsyncIteration:
                break
            except Exception:
                # Deliver what we have before the error propagates.
                if buf:
                    yield "".join(buf)
                    buf.clear()
                raise
            if chunk:
                buf.append(chunk)
            if buf and time.monotonic() - last >= interval:
                yield "".join(buf)
                buf.clear()
                last = time.monotonic()
        if buf:
            yield "".join(buf)
    finally:
        if nxt is not None and not nxt.done():
            nxt.cancel()
            try:
                await nxt
            except BaseException:
                pass
        aclose = getattr(it, "aclose", None)
        if aclose is not None:
            await aclose()
