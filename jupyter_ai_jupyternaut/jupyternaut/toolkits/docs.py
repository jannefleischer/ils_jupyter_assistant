"""ILS: offline API documentation (search_docs, read_doc).

Reads a SQLite FTS5 database built at image build time from the installed
packages of the kernel environments (Python: pandas, geopandas, numpy,
scipy; R: base/stats and common packages), so the docs match the versions
the user's notebooks run with. Build scripts: jupyterconf/jupyter-ai/
assistant-docs/ in the jupyterhub_stack repository.
"""

from __future__ import annotations

import asyncio
import os
import re
import sqlite3
from typing import Optional

DOCS_DB = os.environ.get(
    "ILS_ASSISTANT_DOCS_DB", "/opt/ils-assistant-docs/docs.sqlite"
)
MAX_DOC_CHARS = 15_000
_WORD = re.compile(r"\w+", re.UNICODE)


def _connect() -> Optional[sqlite3.Connection]:
    if not os.path.exists(DOCS_DB):
        return None
    return sqlite3.connect(f"file:{DOCS_DB}?mode=ro", uri=True)


def _packages(con) -> str:
    rows = con.execute(
        "SELECT package, version, entries FROM packages ORDER BY package"
    ).fetchall()
    return ", ".join(f"{p} {v}" for p, v, _ in rows)


def _fts_query(query: str) -> str:
    words = [w for w in _WORD.findall(query) if len(w) > 1]
    return " OR ".join(f'"{w}"' for w in words)


def _package_filter(package: Optional[str]) -> tuple[str, list]:
    if not package:
        return "", []
    p = package.strip()
    # "R" -> all R packages; "dplyr" or "R:dplyr" -> that package
    if p.lower() == "r":
        return " AND d.package LIKE 'R:%'", []
    return " AND (d.package = ? OR d.package = ?)", [p, f"R:{p.removeprefix('R:')}"]


def _search(query: str, package: Optional[str], limit: int) -> str:
    con = _connect()
    if con is None:
        return "Offline documentation is not available in this environment."
    with con:
        if not query.strip():
            return "Available offline documentation: " + _packages(con)
        where, args = _package_filter(package)
        hits = []
        # 1. Exact or suffix match on the name, e.g. "DataFrame.merge", "lm".
        ident = query.strip()
        if re.fullmatch(r"[\w.:]+", ident):
            hits = con.execute(
                "SELECT d.id, d.package, d.version, d.signature, d.summary FROM docs d "
                "WHERE (d.id = ? OR d.id LIKE ? OR d.name = ?)" + where +
                " ORDER BY length(d.id) LIMIT ?",
                [ident, f"%.{ident}", ident, *args, limit],
            ).fetchall()
        # 2. Full-text search, names weighted highest.
        fts = _fts_query(query)
        if fts and len(hits) < limit:
            known = {h[0] for h in hits}
            rows = con.execute(
                "SELECT d.id, d.package, d.version, d.signature, d.summary "
                "FROM docs_fts f JOIN docs d ON d.rowid = f.rowid "
                "WHERE docs_fts MATCH ?" + where +
                " ORDER BY bm25(docs_fts, 10.0, 4.0, 1.0) LIMIT ?",
                [fts, *args, limit * 2],
            ).fetchall()
            hits += [r for r in rows if r[0] not in known][: limit - len(hits)]
        if not hits:
            return (
                f"No documentation found for {query!r}. Available: "
                + _packages(con)
            )
        lines = [
            f"- {doc_id} ({pkg} {ver})\n  {sig[:200]}\n  {summary[:200]}"
            for doc_id, pkg, ver, sig, summary in hits
        ]
        return (
            "\n".join(lines)
            + "\n\nUse read_doc(id) with one of the ids above for the full page."
        )


def _read(doc_id: str, offset: int) -> str:
    con = _connect()
    if con is None:
        return "Offline documentation is not available in this environment."
    with con:
        row = con.execute(
            "SELECT id, package, version, signature, body FROM docs WHERE id = ?",
            [doc_id.strip()],
        ).fetchone()
        if row is None:
            key = doc_id.strip()
            # "DataFrame.merge" -> "pandas.DataFrame.merge" (dot boundary);
            # "stats::lm" -> "R:stats::lm"
            alts = con.execute(
                "SELECT id FROM docs WHERE id LIKE ? OR id LIKE ? ORDER BY length(id) LIMIT 8",
                [f"%.{key}", f"%:{key}"],
            ).fetchall()
            if len(alts) == 1:
                return _read(alts[0][0], offset)
            if not alts:
                alts = con.execute(
                    "SELECT id FROM docs WHERE name = ? ORDER BY length(id) LIMIT 8",
                    [key.split(".")[-1].split(":")[-1]],
                ).fetchall()
            if alts:
                return "Not found. Did you mean: " + ", ".join(a[0] for a in alts)
            return f"No documentation with id {doc_id!r}. Use search_docs first."
        doc_id, pkg, ver, sig, body = row
        part = body[offset: offset + MAX_DOC_CHARS]
        more = len(body) - offset - len(part)
        tail = (
            f"\n\n[{more} more characters; call read_doc({doc_id!r}, "
            f"offset={offset + len(part)}) to continue]" if more > 0 else ""
        )
        return f"{doc_id} ({pkg} {ver})\n{sig}\n\n{part}{tail}"


async def search_docs(query: str, package: Optional[str] = None, limit: int = 8) -> str:
    """Searches the offline API documentation of the libraries installed for
    the user's kernels (pandas, geopandas, numpy, scipy and R packages such as
    stats, dplyr, ggplot2, sf, terra). The docs match the installed versions.

    Use it to find the right function or to check parameters before writing
    code, instead of guessing. Search by name ("DataFrame.merge", "lm",
    "st_join") or by words ("spatial join nearest", "rolling mean window").

    Args:
        query: Function/class name or keywords. Empty string lists the
            available packages and versions.
        package: Optional filter, e.g. "pandas", "geopandas", "numpy",
            "scipy", "R" (all R packages) or an R package like "dplyr".
        limit: Maximum number of results (default 8).

    Returns:
        Matching entries with id, version, signature and summary.
    """
    return await asyncio.to_thread(_search, query, package, max(1, min(limit, 20)))


async def read_doc(id: str, offset: int = 0) -> str:
    """Returns the full documentation page (signature, parameters, examples)
    for an id found with search_docs, e.g. "pandas.DataFrame.merge" or
    "R:stats::lm".

    Args:
        id: The entry id from search_docs.
        offset: Character offset to continue a long page.

    Returns:
        The documentation text.
    """
    return await asyncio.to_thread(_read, id, max(0, offset))


toolkit = [search_docs, read_doc]
