"""Tests for the ILS context limits (ils_context.py)."""

from jupyter_ai_jupyternaut.jupyternaut import ils_context
from jupyter_ai_jupyternaut.jupyternaut.ils_context import (
    _limit_content,
    context_tokens,
    truncate_text,
)


def test_short_output_unchanged():
    assert truncate_text("a\nb") == "a\nb"


def test_base64_lines_are_shortened():
    # grep over notebooks: few lines, each megabytes long
    text = ("nb.ipynb:1: " + "A" * 600_000 + "\n") * 50
    out = truncate_text(text)
    assert len(out) <= ils_context.MAX_OUTPUT_CHARS + 1000
    assert "very long line(s) were shortened" in out
    assert "Output truncated" in out


def test_total_length_capped_keeps_head_and_tail():
    text = "\n".join(f"line {i}" for i in range(100_000))
    out = truncate_text(text)
    assert out.startswith("line 0\n")
    assert "line 99999" in out
    assert "characters omitted" in out
    assert len(out) <= ils_context.MAX_OUTPUT_CHARS + 1000


def test_content_blocks():
    blocks = [{"type": "text", "text": "x" * 100_000}, {"type": "image", "url": "u"}]
    out = _limit_content(blocks)
    assert len(out[0]["text"]) < 50_000
    assert out[1] == {"type": "image", "url": "u"}


def test_context_tokens():
    assert context_tokens({"num_ctx": 16384}) == 16384
    assert context_tokens({}) == ils_context.DEFAULT_CONTEXT_TOKENS
    assert context_tokens(None) == ils_context.DEFAULT_CONTEXT_TOKENS


def test_input_budget_subtracts_reply_and_fixed_prompt():
    from jupyter_ai_jupyternaut.jupyternaut.ils_context import input_budget

    full = ils_context.DEFAULT_CONTEXT_TOKENS - ils_context.RESERVED_OUTPUT_TOKENS
    assert input_budget({}) == full
    assert input_budget({}, fixed_tokens=10_000) == full - 10_000
    # small Ollama window: reply reserve capped at a quarter of it
    assert input_budget({"num_ctx": 16384}) == 16384 - 4096
