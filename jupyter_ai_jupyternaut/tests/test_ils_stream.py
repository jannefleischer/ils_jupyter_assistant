"""Tests for the ILS chat stream formatting (ils_stream.py)."""

import asyncio

import pytest

from jupyter_ai_jupyternaut.jupyternaut.ils_stream import (
    ChatStreamFormatter,
    coalesce,
    finish_on_error,
)


def _run(fmt, steps):
    out = []
    for kind, *args in steps:
        out.append(getattr(fmt, kind)(*args))
    out.append(fmt.finish())
    return "".join(out)


def _fence_lines(md):
    return [l for l in md.splitlines() if l.lstrip().startswith("```")]


def test_reasoning_ending_inside_fence_is_closed_before_details():
    md = _run(ChatStreamFormatter(), [
        ("reasoning", "Plan:\n```python\nprint(1)\n"),
        ("tool_started", "bash", {"command": "ls"}, "a"),
    ])
    assert len(_fence_lines(md)) % 2 == 0
    # </details> must come after the fence was closed.
    assert md.index("print(1)\n```\n") < md.index("</details>")


def test_tag_split_across_deltas_is_escaped():
    md = _run(ChatStreamFormatter(), [
        ("reasoning", "I could use <"),
        ("reasoning", "/details> here"),
        ("text", "Antwort"),
    ])
    assert "&lt;/details> here" in md
    assert md.count("</details>") == 1


def test_tags_inside_reasoning_code_are_kept():
    md = _run(ChatStreamFormatter(), [
        ("reasoning", "```html\n<details>x</details>\n```\n"),
        ("text", "ok"),
    ])
    assert "<details>x</details>" in md


def test_other_html_is_untouched():
    md = _run(ChatStreamFormatter(), [("reasoning", "a <b>bold</b> x<y"), ("text", "z")])
    assert "<b>bold</b> x<y" in md


def test_answer_with_open_fence_closed_before_tool():
    md = _run(ChatStreamFormatter(), [
        ("text", "Code:\n```python\nx = 1"),
        ("tool_started", "bash", {"command": "ls"}, "a"),
    ])
    assert len(_fence_lines(md)) % 2 == 0
    assert md.index("x = 1\n```\n") < md.index("🔧")


def test_finish_closes_everything():
    fmt = ChatStreamFormatter()
    md = fmt.reasoning("think\n```\nx") + fmt.finish()
    assert md.rstrip().endswith("</details>")
    assert len(_fence_lines(md)) % 2 == 0


async def _agen(items, delay=0.0, error=None):
    for item in items:
        if delay:
            await asyncio.sleep(delay)
        yield item
    if error:
        raise error


async def _collect(aiter):
    return [c async for c in aiter]


def test_coalesce_merges_fast_chunks():
    chunks = asyncio.run(_collect(coalesce(_agen(list("abcdefgh")), interval=10)))
    # First chunk immediately, the rest merged at the end.
    assert "".join(chunks) == "abcdefgh"
    assert len(chunks) <= 2


def test_coalesce_flushes_when_source_is_quiet():
    async def src():
        yield "a"
        yield "b"
        await asyncio.sleep(0.3)  # e.g. a tool running
        yield "c"

    async def main():
        seen = []
        t0 = asyncio.get_running_loop().time()
        async for c in coalesce(src(), interval=0.05):
            seen.append((c, asyncio.get_running_loop().time() - t0))
        return seen

    seen = asyncio.run(main())
    assert "".join(c for c, _ in seen) == "abc"
    # "b" must not wait for "c".
    b_time = next(t for c, t in seen if "b" in c)
    assert b_time < 0.25


def test_errors_close_blocks_and_propagate():
    fmt = ChatStreamFormatter()

    async def src():
        yield fmt.reasoning("hmm")
        raise RuntimeError("boom")

    got = []

    async def main():
        async for c in coalesce(finish_on_error(src(), fmt), interval=10):
            got.append(c)

    with pytest.raises(RuntimeError):
        asyncio.run(main())
    md = "".join(got)
    assert "hmm" in md and md.rstrip().endswith("</details>")


def test_blocks_are_expanded_by_default():
    md = _run(ChatStreamFormatter(), [
        ("reasoning", "hmm"),
        ("tool_started", "bash", {"command": "ls"}, "a"),
        ("tool_finished", "out", "a"),
    ])
    assert md.count("<details open>") == 2
    assert "<details>" not in md
