"""The index's write and read contracts: whole-doc replace, read-only opens (review fix 3)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from ftsvec import (
    Chunk,
    Coverage,
    EmbedderUnavailable,
    Index,
    SchemaMismatch,
    Unit,
    VectorStore,
    doc_vectors,
    drop,
    match_units,
    matches,
    search,
)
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


def test_generation_moves_when_embed_missing_maps_docs(tmp_path: Path) -> None:
    """An atlas that cached doc_vectors before embedding must see the vectors arrive, including
    when an outage stops embed_missing part way and the caller commits what it mapped."""
    embedder = StubEmbedder()
    store = VectorStore(tmp_path / "v", embedder)
    ix = Index.ensure_schema(sqlite3.connect(":memory:"))
    put_text(ix, "a", ["lanterns over water"])
    g = ix.generation
    assert doc_vectors(ix, store).ids == []
    ix.embed_missing(store)
    assert doc_vectors(ix, store).ids == ["a"] and ix.generation > g
    g = ix.generation
    ix.embed_missing(store)  # nothing left to map
    assert ix.generation == g
    for i in range(300):  # two batches of docs (256 a batch)
        put_text(ix, f"b{i:03d}", [f"text {i}"])
    for i in range(256):  # the first batch's texts are already in the store; the second batch must embed
        store.add([f"text {i}"], embedder.vector(f"text {i}")[None, :])
    g = ix.generation
    embedder.unavailable = True
    with pytest.raises(EmbedderUnavailable):
        ix.embed_missing(store)
    assert ix.generation > g and len(doc_vectors(ix, store).ids) == 257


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


def test_coverage_is_a_read_only_probe(tmp_path: Path) -> None:
    """siftd's embeddings_stale doctor check and `embed --status` read coverage on a mode=ro
    connection: the probe must neither embed nor write, to the index or the store."""
    path = _db(tmp_path)
    writer = sqlite3.connect(path)
    put_text(Index(writer), "d3", ["new, not yet embedded"])
    Index(writer).put("no-chunks", [Unit("u", "keyword only")], [])
    writer.commit()
    embedder = StubEmbedder()
    store = VectorStore(tmp_path / "v", embedder)
    space = store.dir / "space.sqlite"
    before = (space.read_bytes(), store.holders())
    ix = Index(sqlite3.connect(f"file:{path}?mode=ro", uri=True))
    assert ix.coverage(store) == Coverage(docs=4, vectored=2, embedded=0, reused=0)
    assert ix.coverage(VectorStore(tmp_path / "other", StubEmbedder("other"))).vectored == 0
    assert Index(sqlite3.connect(":memory:")).coverage(store) == Coverage(0, 0, 0, 0)
    assert embedder.calls == 0 and (space.read_bytes(), store.holders()) == before
    assert not (tmp_path / "other").exists()
    assert search(ix, "embedded", n=5, store=store)[1].unvectored == 4 - 2
    Index(writer).embed_missing(store)
    writer.commit()
    assert ix.coverage(store).vectored == 3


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


def _tables(conn: sqlite3.Connection) -> set[str]:
    return {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE name LIKE 'searchidx%'")}


def test_ensure_schema_then_rollback_leaves_a_whole_index(tmp_path: Path) -> None:
    """Python's sqlite3 runs CREATE outside a transaction, so each table committed on its own and
    the meta insert waited for the caller: a rollback left tables with no meta, and every later
    open raised SchemaMismatch. The schema now lands as one unit."""
    path = tmp_path / "t.db"
    conn = sqlite3.connect(path)
    ix = Index.ensure_schema(conn)
    put_text(ix, "d", ["alpha"])
    conn.rollback()
    other = Index(sqlite3.connect(path))
    assert other.present and other.holder == ix.holder and other.generation == 0
    assert Index.ensure_schema(sqlite3.connect(path)).holder == ix.holder


def test_ensure_schema_inside_a_transaction_is_part_of_it(tmp_path: Path) -> None:
    path = tmp_path / "t.db"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE app (x)")
    conn.execute("INSERT INTO app VALUES (1)")  # the caller's transaction is open
    Index.ensure_schema(conn)
    conn.rollback()
    assert _tables(conn) == set() and not Index(sqlite3.connect(path)).present


def _deny(action: int, name: str):
    def authorizer(code, arg1, *_rest):
        return sqlite3.SQLITE_DENY if code == action and arg1 == name else sqlite3.SQLITE_OK

    return authorizer


def test_a_failed_ensure_schema_leaves_nothing(tmp_path: Path) -> None:
    """A statement failing halfway (here: refused by an authorizer) undoes the ones before it."""
    conn = sqlite3.connect(tmp_path / "t.db")
    conn.set_authorizer(_deny(sqlite3.SQLITE_CREATE_TABLE, "searchidx_vrows"))
    with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
        Index.ensure_schema(conn)
    conn.set_authorizer(None)
    assert _tables(conn) == set() and not conn.in_transaction
    assert Index.ensure_schema(conn).present


def test_a_failed_drop_leaves_the_index_whole(tmp_path: Path) -> None:
    conn = sqlite3.connect(tmp_path / "t.db")
    put_text(Index.ensure_schema(conn), "d", ["alpha"])
    conn.commit()
    before = _tables(conn)
    conn.set_authorizer(_deny(sqlite3.SQLITE_DROP_TABLE, "searchidx_docs"))
    with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
        drop(conn)
    conn.set_authorizer(None)
    assert _tables(conn) == before and matches(Index(conn), "alpha") == {"d"}
