"""Tests for the ILS offline docs tools (toolkits/docs.py)."""

import asyncio
import sqlite3

import pytest

from jupyter_ai_jupyternaut.jupyternaut.toolkits import docs

ENTRIES = [
    ("pandas.DataFrame.merge", "pandas", "2.2.3", "pandas DataFrame merge join lookup",
     "Merge DataFrame or named Series objects with a database-style join.",
     "Merge DataFrame ...\n\nParameters\n----------\nhow : {'left', 'right'}\n" + "x" * 20000),
    ("geopandas.read_file", "geopandas", "1.2.0", "geopandas read file shapefile",
     "Return a GeoDataFrame from a file or URL.", "Return a GeoDataFrame ..."),
    ("R:stats::lm", "R:stats", "4.5.3", "stats lm linear regression",
     "Fitting Linear Models", "lm is used to fit linear models"),
]


@pytest.fixture
def db(tmp_path, monkeypatch):
    path = tmp_path / "docs.sqlite"
    con = sqlite3.connect(path)
    con.executescript(
        """
        CREATE TABLE docs (rowid INTEGER PRIMARY KEY, id TEXT UNIQUE, package TEXT,
            version TEXT, kind TEXT, name TEXT, signature TEXT, summary TEXT, body TEXT);
        CREATE VIRTUAL TABLE docs_fts USING fts5(names, summary, body, content='',
            tokenize='porter unicode61');
        CREATE TABLE packages (package TEXT PRIMARY KEY, version TEXT, entries INTEGER);
        """
    )
    for doc_id, pkg, ver, names, summary, body in ENTRIES:
        cur = con.execute(
            "INSERT INTO docs (id, package, version, kind, name, signature, summary, body) "
            "VALUES (?,?,?,?,?,?,?,?)",
            (doc_id, pkg, ver, "function", doc_id.split(".")[-1].split(":")[-1],
             doc_id, summary, body),
        )
        con.execute("INSERT INTO docs_fts (rowid, names, summary, body) VALUES (?,?,?,?)",
                    (cur.lastrowid, names, summary, body))
    con.execute("INSERT INTO packages SELECT package, version, count(*) FROM docs GROUP BY package")
    con.commit()
    con.close()
    monkeypatch.setattr(docs, "DOCS_DB", str(path))
    return path


def test_search_by_name_and_words(db):
    assert "pandas.DataFrame.merge" in asyncio.run(docs.search_docs("DataFrame.merge"))
    out = asyncio.run(docs.search_docs("read shapefile"))
    assert out.startswith("- geopandas.read_file")


def test_package_filter(db):
    out = asyncio.run(docs.search_docs("linear", package="R"))
    assert "R:stats::lm" in out and "pandas" not in out.split("Use read_doc")[0]


def test_empty_query_lists_packages(db):
    assert "pandas 2.2.3" in asyncio.run(docs.search_docs(""))


def test_read_doc_suffix_and_paging(db):
    out = asyncio.run(docs.read_doc("DataFrame.merge"))
    assert out.startswith("pandas.DataFrame.merge (pandas 2.2.3)")
    assert "more characters" in out
    rest = asyncio.run(docs.read_doc("pandas.DataFrame.merge", offset=15000))
    assert "more characters" not in rest
    assert asyncio.run(docs.read_doc("stats::lm")).startswith("R:stats::lm")


def test_missing_db(tmp_path, monkeypatch):
    monkeypatch.setattr(docs, "DOCS_DB", str(tmp_path / "nope.sqlite"))
    assert "not available" in asyncio.run(docs.search_docs("x"))
