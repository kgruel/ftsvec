"""Ratchet 3 and note 05 section 7: put and delete are O(doc), and snippet() survives.

Two independent checks. Every statement put/delete runs is traced and its query
plan may not SCAN an index table (the allowlist is empty). And the VM work of
deleting one doc may not grow with the corpus: a control run on main's design
(an FTS5 table with an UNINDEXED doc column) shows the same measurement grows
linearly, so the check has teeth.
"""

from __future__ import annotations

import sqlite3

from ftsvec import Index, search

from .conftest import put_text

SCAN_ALLOWED: set[str] = set()  # shrink-only; starts empty


def _vm_steps(conn: sqlite3.Connection, action) -> int:
    count = 0

    def tick() -> int:
        nonlocal count
        count += 1
        return 0

    conn.set_progress_handler(tick, 1)
    try:
        action()
    finally:
        conn.set_progress_handler(None, 1)
    return count


def _build(docs: int) -> Index:
    ix = Index.ensure_schema(sqlite3.connect(":memory:"))
    for i in range(docs):
        put_text(ix, f"doc-{i:05d}", [f"alpha bravo {i}", f"charlie delta echo {i}", "foxtrot"])
    return ix


def test_no_write_statement_plans_a_scan() -> None:
    ix = _build(50)
    statements: list[str] = []
    ix.conn.set_trace_callback(statements.append)
    put_text(ix, "doc-00007", ["replaced text", "more"])
    put_text(ix, "doc-new", ["new doc"])
    ix.delete("doc-00011")
    ix.conn.set_trace_callback(None)
    assert statements
    scans = []
    for sql in statements:
        if sql.startswith("--") or not sql.lstrip().upper().startswith(("SELECT", "INSERT", "UPDATE", "DELETE")):
            continue
        for row in ix.conn.execute("EXPLAIN QUERY PLAN " + sql):
            detail = row[3]
            if detail.startswith("SCAN") and any(t in detail for t in ("searchidx_",)):
                scans.append((sql, detail))
    assert {d for _s, d in scans} <= SCAN_ALLOWED, scans


def test_deleting_one_doc_does_not_grow_with_the_corpus() -> None:
    small, large = _build(100), _build(3000)
    work_small = _vm_steps(small.conn, lambda: small.delete("doc-00050"))
    work_large = _vm_steps(large.conn, lambda: large.delete("doc-01500"))
    assert work_large < 2 * work_small, (work_small, work_large)


def test_control_unindexed_doc_column_does_scan() -> None:
    """main's content_fts shape: the same measurement grows with the corpus."""

    def build(docs: int) -> sqlite3.Connection:
        conn = sqlite3.connect(":memory:")
        conn.execute("CREATE VIRTUAL TABLE f USING fts5(text, doc UNINDEXED)")
        conn.executemany("INSERT INTO f VALUES (?, ?)", [(f"alpha {i}", f"doc-{i}") for i in range(docs)])
        return conn

    small, large = build(100), build(3000)
    work_small = _vm_steps(small, lambda: small.execute("DELETE FROM f WHERE doc = 'doc-50'"))
    work_large = _vm_steps(large, lambda: large.execute("DELETE FROM f WHERE doc = 'doc-1500'"))
    assert work_large > 10 * work_small


def test_snippets_still_work_after_deletes() -> None:
    """External content keeps snippet(); a contentless table would return NULL."""
    ix = _build(20)
    ix.delete("doc-00003")
    put_text(ix, "doc-00004", ["the lanterns glow over the harbour"])
    hits, _rem = search(ix, "lanterns")
    assert [h.doc for h in hits] == ["doc-00004"]
    assert hits[0].text == "the lanterns glow over the harbour"
    assert [hits[0].text[a:b] for a, b in hits[0].marks] == ["lanterns"]
    ix.conn.execute("INSERT INTO searchidx_fts(searchidx_fts) VALUES ('integrity-check')")
