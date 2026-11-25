"""ILS: keep the agent's context within the model's window.

Upstream Jupyternaut sends every tool result unchanged to the model and keeps
the whole conversation forever (per chat, in the checkpointer). One `grep`
over notebooks (base64 images in single lines) returned 31.8 million
characters and every following request failed with ContextWindowExceeded.

Three layers, cheapest first:

1. `limit_tool_output`: caps every tool result (very long lines and total
   length) before it reaches the model or the memory.
2. `ClearToolUsesEdit`: once the context is half full, older tool results are
   replaced by a placeholder in the request (the memory keeps them).
3. `SummarizationMiddleware` ("compaction"): once the context is ~70 % full,
   older messages are replaced by a summary, also in the memory.
"""

from __future__ import annotations

import json
import os
from typing import Any

from langchain.agents.middleware import (
    ClearToolUsesEdit,
    ContextEditingMiddleware,
    SummarizationMiddleware,
    wrap_tool_call,
)
from langchain.messages import ToolMessage

# Context window of the ILS deployment (vLLM: 196608 tokens, of which 24576
# are reserved for the reply, so input is capped at 172032).
DEFAULT_CONTEXT_TOKENS = int(os.environ.get("ILS_ASSISTANT_CONTEXT_TOKENS", "196608"))
RESERVED_OUTPUT_TOKENS = int(os.environ.get("ILS_ASSISTANT_OUTPUT_TOKENS", "24576"))
# Tool result limits (characters). ~40k chars are ~10k tokens.
MAX_OUTPUT_CHARS = int(os.environ.get("ILS_ASSISTANT_MAX_TOOL_OUTPUT", "40000"))
MAX_LINE_CHARS = 2000
_TAIL_CHARS = 5000


def _cut_lines(text: str) -> tuple[str, int]:
    """Shorten very long lines (base64 images, minified JSON/HTML)."""
    cut = 0
    lines = text.split("\n")
    for i, line in enumerate(lines):
        if len(line) > MAX_LINE_CHARS:
            cut += 1
            lines[i] = (
                line[:MAX_LINE_CHARS]
                + f" … [line shortened, {len(line) - MAX_LINE_CHARS} more characters]"
            )
    return "\n".join(lines), cut


def truncate_text(text: str) -> str:
    """Cap a tool result; says what was removed and how to get less output."""
    text, long_lines = _cut_lines(text)
    notes = []
    if long_lines:
        notes.append(f"{long_lines} very long line(s) were shortened")
    if len(text) > MAX_OUTPUT_CHARS:
        head = text[: MAX_OUTPUT_CHARS - _TAIL_CHARS]
        tail = text[-_TAIL_CHARS:]
        omitted = len(text) - len(head) - len(tail)
        text = f"{head}\n\n… [{omitted} characters omitted] …\n\n{tail}"
        notes.append(f"{omitted} characters were omitted from the middle")
    if notes:
        text += (
            "\n\n[Output truncated: " + "; ".join(notes) + ". Request less output, "
            "e.g. `head -c`, `cut -c1-200`, `grep -o`, `--exclude='*.ipynb'`, "
            "or read a specific cell or line range.]"
        )
    return text


def _limit_content(content: Any) -> Any:
    if isinstance(content, str):
        return truncate_text(content)
    if isinstance(content, list):
        out = []
        for block in content:
            if isinstance(block, str):
                out.append(truncate_text(block))
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                out.append({**block, "text": truncate_text(block["text"])})
            else:
                out.append(block)
        # Non-text blocks (e.g. images from MCP tools) can be huge as well.
        if len(json.dumps(out, default=str)) > 4 * MAX_OUTPUT_CHARS:
            return truncate_text(json.dumps(out, default=str))
        return out
    return content


@wrap_tool_call
async def limit_tool_output(request, handler):
    """Cap the size of every tool result (see module docstring)."""
    result = await handler(request)
    if isinstance(result, ToolMessage):
        limited = _limit_content(result.content)
        if limited is not result.content:
            result = result.model_copy(update={"content": limited})
    return result


def context_tokens(model_args: dict | None) -> int:
    """Context window for this model: Ollama's `num_ctx` if set, else default."""
    num_ctx = (model_args or {}).get("num_ctx")
    try:
        return int(num_ctx) if num_ctx else DEFAULT_CONTEXT_TOKENS
    except (TypeError, ValueError):
        return DEFAULT_CONTEXT_TOKENS


def fixed_prompt_tokens(system_prompt: str, tools: list) -> int:
    """Approximate tokens sent with every request besides the messages: the
    system prompt and the tool schemas (the middleware only counts messages)."""
    from langchain_core.messages import SystemMessage
    from langchain_core.messages.utils import count_tokens_approximately
    from langchain_core.utils.function_calling import convert_to_openai_tool

    schemas = []
    for t in tools:
        try:
            schemas.append(json.dumps(convert_to_openai_tool(t)))
        except Exception:  # noqa: BLE001
            schemas.append(str(getattr(t, "description", "")))
    return count_tokens_approximately(
        [SystemMessage(str(system_prompt)), SystemMessage("".join(schemas))]
    )


def input_budget(model_args: dict | None, fixed_tokens: int = 0) -> int:
    """Tokens available for the conversation messages."""
    window = context_tokens(model_args)
    reserved = min(RESERVED_OUTPUT_TOKENS, window // 4)
    return max(4000, window - reserved - fixed_tokens)


def context_middleware(model, model_args: dict | None, fixed_tokens: int = 0) -> list:
    """Middleware for `create_agent`, in order (outermost first).
    `fixed_tokens`: system prompt + tool schemas (see `fixed_prompt_tokens`)."""
    window = input_budget(model_args, fixed_tokens)
    return [
        limit_tool_output,
        SummarizationMiddleware(
            model=model,
            # The summary call is tagged "nostream" by LangChain, so it
            # does not show up in the chat as a reply.
            trigger=("tokens", int(window * 0.7)),
            keep=("tokens", int(window * 0.2)),
            trim_tokens_to_summarize=int(window * 0.5),
        ),
        ContextEditingMiddleware(
            edits=[
                ClearToolUsesEdit(
                    trigger=int(window * 0.5),
                    keep=4,
                    placeholder="[older tool output removed to save context; "
                    "run the tool again if you need it]",
                )
            ]
        ),
    ]
