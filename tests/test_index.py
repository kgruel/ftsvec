"""The index's write and read contracts: whole-doc replace, read-only opens (review fix 3)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from ftsvec import Chunk, Index, SchemaMismatch, Unit, VectorStore, drop, match_units, matches, search
from ftsvec.keys import chunk_key

from .conftest import StubEmbedder, put_text


def _db(tmp_path: Path) -> Path:
    path = tmp_path / "app.db"
    conn = sqlite3.connect(path)
    ix = Index.ensure_schema(conn)
    put_text(ix, "d1", ["alpha bravo", "charlie delta"])
    put_text(ix, "d2", ["alpha echo"])
    ix.embed_missing(VectorStore(tmp_path / "v", StubEmbedder()))
    conn.commit()
    conn.close()
    return path


def test_put_replaces_the_whole_doc(ix: Index) -> None:
    put_text(ix, "d", ["alpha bravo", "charlie"])
    put_text(ix, "d", ["delta"])
    assert matches(ix, "alpha") == set()
    assert matches(ix, "delta") == {"d"}
    assert ix.conn.execute("SELECT count(*) FROM searchidx_units").fetchone()[0] == 1
    assert ix.conn.execute("SELECT count(*) FROM searchidx_chunks").fetchone()[0] == 1


def test_delete_removes_everything_keyed_on_the_doc(ix: Index) -> None:
    put_text(ix, "d", ["alpha"])
    put_text(ix, "e", ["alpha"])
    ix.delete("d")
    ix.delete("missing")
    assert matches(ix, "alpha") == {"e"}
    for table in ("searchidx_units", "searchidx_chunks", "searchidx_docs"):
        assert ix.conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 1
    assert ix.conn.execute("INSERT INTO searchidx_fts(searchidx_fts) VALUES ('integrity-check')").rowcount != 0


def test_unchanged_reput_writes_nothing(ix: Index) -> None:
    put_text(ix, "d", ["alpha", "bravo"])
    before = ix.generation
    changes = ix.conn.total_changes
    put_text(ix, "d", ["alpha", "bravo"])
    assert ix.generation == before
    assert ix.conn.total_changes == changes


def test_generation_is_a_cheap_fingerprint(ix: Index) -> None:
    """The probe the atlas needs to know when to read means again (review fix 11, partial)."""
    g0 = ix.generation
    put_text(ix, "d", ["alpha"])
    g1 = ix.generation
    ix.delete("d")
    assert g0 < g1 < ix.generation


def test_generation_moves_on_a_chunk_only_change(ix: Index) -> None:
    """A chunker change re-puts the same units with other chunks: the atlas must see it."""
    units = [Unit("a", "x")]
    ix.put("d", units, [Chunk("x", ("a",))])
    g = ix.generation
    ix.put("d", units, [Chunk("x", ("a",)), Chunk("y", ("a",))])
    assert ix.generation > g
    g = ix.generation
    ix.put("d", units, [Chunk("x", ("a",), "exchange"), Chunk("y", ("a",))])  # only a kind changed
    assert ix.generation > g


def test_reput_changing_only_chunk_anchors_or_kind_is_written(tmp_path: Path) -> None:
    """Same chunk texts with new anchors or kind: Hit.anchors and Hit.kind must follow (siftd's
    enrichments read the anchors)."""
    store = VectorStore(tmp_path / "v", StubEmbedder())
    ix = Index.ensure_schema(sqlite3.connect(":memory:"))
    units = [Unit("a", "beacon"), Unit("b", "x")]
    ix.put("d", units, [Chunk("beacon x", ("a",), "old")])
    ix.embed_missing(store)
    ix.put("d", units, [Chunk("beacon x", ("a", "b"), "exchange")])
    ix.embed_missing(store)
    for fusion in ("narrow", "rrf"):
        (hit,), _rem = search(ix, "beacon", n=1, store=store, fusion=fusion)
        assert (hit.anchors, hit.kind) == (("a", "b"), "exchange")


def test_units_may_share_an_anchor(ix: Index) -> None:
    """Review fix 4: one response holds thinking and text blocks under one event id."""
    units = [Unit("e1", "thinking about lanterns"), Unit("e1", "lanterns are lit"), Unit("e2", "next")]
    ix.put("d", units, [Chunk("thinking about lanterns lanterns are lit", ("e1",))])
    assert match_units(ix, "d", "lanterns") == ["e1"]
    assert ix.conn.execute("SELECT count(*) FROM searchidx_units WHERE anchor = 'e1'").fetchone()[0] == 2


def test_chunks_store_the_text_key(ix: Index) -> None:
    ix.put("d", [Unit("a", "x")], [Chunk("hello", ("a",), "exchange")])
    assert ix.hashes() == {chunk_key("hello")}


def test_absent_index_reads_empty_and_never_writes(tmp_path: Path) -> None:
    """Review fix 3: Index(conn) probes with SELECT only, and handles absent tables."""
    path = tmp_path / "empty.db"
    sqlite3.connect(path).close()
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    ix = Index(conn)
    assert not ix.present
    assert search(ix, "anything") == ([], search(ix, "anything")[1])
    assert matches(ix, "x") == set() and match_units(ix, "d", "x") == [] and ix.hashes() == set()
    with pytest.raises(RuntimeError, match="ensure_schema"):
        ix.put("d", [], [])
    assert conn.execute("SELECT count(*) FROM sqlite_master").fetchone()[0] == 0


def test_mode_ro_connection_searches_with_scope(tmp_path: Path) -> None:
    """Review fix 3: a mode=ro connection never writes, scope included."""
    path = _db(tmp_path)
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    ix = Index(conn)
    store = VectorStore(tmp_path / "v", StubEmbedder())
    for fusion in ("narrow", "rrf"):
        hits, rem = search(ix, "alpha", scope={"d2"}, store=store, fusion=fusion)
        assert [h.doc for h in hits] == ["d2"] and rem.engine == "hybrid"
    assert matches(ix, "alpha", scope={"d1"}) == {"d1"}
    blank = tmp_path / "blank.db"
    sqlite3.connect(blank).close()
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        Index.ensure_schema(sqlite3.connect(f"file:{blank}?mode=ro", uri=True))


def test_query_only_connection_supports_scope(tmp_path: Path) -> None:
    """Review fix 3: PRAGMA query_only rejects temp tables, so scope must not need one."""
    path = _db(tmp_path)
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA query_only = ON")
    with pytest.raises(sqlite3.OperationalError):
        conn.execute("CREATE TEMP TABLE probe (x)")
    ix = Index(conn)
    store = VectorStore(tmp_path / "v", StubEmbedder())
    for fusion in ("narrow", "rrf"):
        hits, _rem = search(ix, "alpha", scope={"d1"}, store=store, fusion=fusion)
        assert [h.doc for h in hits] == ["d1"]
    hits, _rem = search(ix, "alpha", scope={"d1", "d2"})
    assert {h.doc for h in hits} == {"d1", "d2"}


def test_other_schema_version_is_refused(ix: Index) -> None:
    ix.conn.execute("UPDATE searchidx_meta SET value = '2' WHERE key = 'schema'")
    with pytest.raises(SchemaMismatch):
        Index(ix.conn)


def test_drop_removes_every_table(ix: Index) -> None:
    put_text(ix, "d", ["alpha"])
    drop(ix.conn)
    assert ix.conn.execute("SELECT count(*) FROM sqlite_master WHERE name LIKE 'searchidx%'").fetchone()[0] == 0
    assert not Index(ix.conn).present


def test_index_never_commits(tmp_path: Path) -> None:
    path = tmp_path / "t.db"
    conn = sqlite3.connect(path)
    ix = Index.ensure_schema(conn)
    conn.commit()
    put_text(ix, "d", ["alpha"])
    conn.rollback()
    assert matches(Index(sqlite3.connect(path)), "alpha") == set()
