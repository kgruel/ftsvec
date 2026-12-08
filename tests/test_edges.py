"""Non-state-machine edge cases: DDL atomicity, binary crash recovery, locking, validation, and scale boundaries."""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np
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
from ftsvec.rank import mmr
from ftsvec.store import HEADER, MAGIC, header

from .conftest import DIM, StubEmbedder, put_text


def _tables(conn: sqlite3.Connection) -> set[str]:
    return {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE name LIKE 'searchidx%'")}


def _deny(action: int, name: str):
    return lambda code, arg1, *_r: sqlite3.SQLITE_DENY if code == action and arg1 == name else sqlite3.SQLITE_OK


def _vecs(n: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=(n, DIM)).astype(np.float32)


# --- Index DDL atomicity, read-only / query_only, schema mismatch, drop ---


def test_absent_index_readonly_and_query_only(tmp_path: Path) -> None:
    empty_path = tmp_path / "empty.db"
    sqlite3.connect(empty_path).close()
    ro_empty = sqlite3.connect(f"file:{empty_path}?mode=ro", uri=True)
    ix = Index(ro_empty)
    store = VectorStore(tmp_path / "v", StubEmbedder())
    assert not ix.present and ix.generation == 0 and ix.hashes() == set()
    assert search(ix, "x")[0] == [] and matches(ix, "x") == set() and match_units(ix, "d", "x") == []
    assert ix.coverage(store) == Coverage(0, 0, 0, 0) and doc_vectors(ix, store).ids == []
    assert not (tmp_path / "v").exists()  # read probes never create store dir
    with pytest.raises(RuntimeError, match="ensure_schema"):
        ix.put("d", [], [])
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        Index.ensure_schema(ro_empty)
    assert ro_empty.execute("SELECT count(*) FROM sqlite_master").fetchone()[0] == 0

    # PRAGMA query_only forbids temp tables; scope must work without them
    db_path = tmp_path / "app.db"
    w = sqlite3.connect(db_path)
    wix = Index.ensure_schema(w)
    put_text(wix, "d1", ["alpha bravo"])
    put_text(wix, "d2", ["alpha echo"])
    wix.embed_missing(store)
    w.commit()
    qo = sqlite3.connect(db_path)
    qo.execute("PRAGMA query_only = ON")
    with pytest.raises(sqlite3.OperationalError):
        qo.execute("CREATE TEMP TABLE probe (x)")
    for fusion in ("narrow", "rrf"):
        assert [h.doc for h in search(Index(qo), "alpha", scope={"d1"}, store=store, fusion=fusion)[0]] == ["d1"]


def test_schema_mismatch_drop_neutrality_and_never_commits(tmp_path: Path) -> None:
    path = tmp_path / "t.db"
    conn = sqlite3.connect(path)
    ix = Index.ensure_schema(conn)
    assert not any("ftsvec" in name for name in _tables(conn))
    conn.commit()
    put_text(ix, "d", ["alpha"])
    conn.rollback()
    assert matches(Index(sqlite3.connect(path)), "alpha") == set()

    conn.execute("UPDATE searchidx_meta SET value = '2' WHERE key = 'schema'")
    with pytest.raises(SchemaMismatch):
        Index(conn)
    drop(conn)
    assert _tables(conn) == set() and not Index(conn).present


def test_ddl_savepoint_atomicity(tmp_path: Path) -> None:
    # Outside a caller transaction, ensure_schema lands whole even if later writes roll back
    p1 = tmp_path / "a.db"
    c1 = sqlite3.connect(p1)
    ix = Index.ensure_schema(c1)
    put_text(ix, "d", ["alpha"])
    c1.rollback()
    other = Index(sqlite3.connect(p1))
    assert other.present and other.holder == ix.holder and other.generation == 0

    # Inside a caller transaction, ensure_schema rolls back with it
    p2 = tmp_path / "b.db"
    c2 = sqlite3.connect(p2)
    c2.execute("CREATE TABLE app (x)")
    c2.execute("INSERT INTO app VALUES (1)")
    Index.ensure_schema(c2)
    c2.rollback()
    assert _tables(c2) == set() and not Index(sqlite3.connect(p2)).present

    # Mid-DDL failures roll back cleanly via savepoint
    c3 = sqlite3.connect(tmp_path / "c.db")
    c3.set_authorizer(_deny(sqlite3.SQLITE_CREATE_TABLE, "searchidx_vrows"))
    with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
        Index.ensure_schema(c3)
    c3.set_authorizer(None)
    assert _tables(c3) == set() and not c3.in_transaction
    put_text(Index.ensure_schema(c3), "d", ["alpha"])
    c3.commit()
    before = _tables(c3)
    c3.set_authorizer(_deny(sqlite3.SQLITE_DROP_TABLE, "searchidx_docs"))
    with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
        drop(c3)
    c3.set_authorizer(None)
    assert _tables(c3) == before and matches(Index(c3), "alpha") == {"d"}


# --- VectorStore binary format, crash recovery, locking, header/meta errors ---


def test_store_dim_identity_format_and_header_errors(tmp_path: Path) -> None:
    store = VectorStore(tmp_path / "v", StubEmbedder("one"))
    store.add(["a"], _vecs(1))
    assert all(b"ftsvec" not in p.read_bytes().lower() for p in store.dir.rglob("*"))
    with pytest.raises(ValueError, match="dimension"):
        store.add(["b"], np.ones((1, DIM + 1), np.float32))
    # Corrupt vector file header raises
    vpath = store.dir / "vectors.0.f32"
    orig = vpath.read_bytes()
    vpath.write_bytes(b"BADMAGIC" + orig[8:])
    with pytest.raises(ValueError, match="header"):
        store._snapshot()
    vpath.write_bytes(orig)
    # Meta identity / format mismatch raises
    c = sqlite3.connect(store.dir / "space.sqlite")
    c.execute("UPDATE meta SET value = '99' WHERE key = 'format'")
    c.commit()
    with pytest.raises(ValueError, match="store format"):
        store._snapshot()
    c.execute("UPDATE meta SET value = '1' WHERE key = 'format'")
    c.execute("UPDATE meta SET value = 'two' WHERE key = 'identity'")
    c.commit()
    with pytest.raises(ValueError, match="another vector space"):
        store._snapshot()


@pytest.mark.parametrize("left", [b"", MAGIC[:5], header(DIM * 2, 0), header(DIM * 2, 0) + b"\x01" * (DIM * 8)])
def test_store_crash_recovery_tail_and_first_commit(store: VectorStore, left: bytes) -> None:
    # Crash before first commit (meta rows=0, dim=0 with corrupt file)
    store.add(["seed"], _vecs(1))
    c = sqlite3.connect(store.dir / "space.sqlite")
    c.execute("DELETE FROM vec")
    c.execute("UPDATE meta SET value = '0' WHERE key IN ('rows', 'dim')")
    c.commit()
    c.close()
    (store.dir / "vectors.0.f32").write_bytes(left)
    raw = _vecs(2, 3)
    assert store.add(["a", "b"], raw) == 2
    # Uncommitted tail: reader ignores without truncating; next writer truncates under lock
    path = store.dir / "vectors.0.f32"
    with open(path, "ab") as fh:
        fh.write(b"\xff" * (DIM * 4 * 2 + 7))
    torn = path.stat().st_size
    snap = store._snapshot()
    assert snap is not None and snap.matrix.shape == (2, DIM) and path.stat().st_size == torn
    assert store.add(["c"], _vecs(1, 5)) == 1 and path.stat().st_size == HEADER + 3 * DIM * 4


def test_store_compact_locking_rollback_newer_file_and_erasure(tmp_path: Path, embedder: StubEmbedder) -> None:
    store = VectorStore(tmp_path / "v", embedder)
    kept = Index.ensure_schema(sqlite3.connect(tmp_path / "kept.db"))
    embedder.overrides["secret text"] = np.full(DIM, 7.25, np.float32)
    put_text(kept, "a", ["kept text"])
    put_text(kept, "s", ["secret text"])
    kept.embed_missing(store)
    kept.conn.commit()
    # Rolled-back index stays registered until forgotten
    c_gone = sqlite3.connect(tmp_path / "gone.db")
    c_gone.execute("BEGIN")
    gone = Index.ensure_schema(c_gone)
    put_text(gone, "b", ["gone text"])
    gone.embed_missing(store)
    c_gone.rollback()
    assert not Index(c_gone).present and store.holders() == {kept.holder, gone.holder}
    with pytest.raises(ValueError, match=str(gone.holder)):
        store.compact(kept)
    store.forget(gone.holder or "")

    # Compact holds write lock while reading hashes(), leaves newer vector files alone, and erases dropped bytes
    put_text(kept, "s", [])
    kept.conn.commit()
    later = store._path(2)
    later.write_bytes(b"newer compaction file")
    tried: list[str] = []

    class _Probe:
        holder, present, conn = kept.holder, kept.present, kept.conn

        def hashes(self) -> set[bytes]:
            other = sqlite3.connect(store.dir / "space.sqlite", timeout=0.05, isolation_level=None)
            try:
                other.execute("BEGIN IMMEDIATE")
            except sqlite3.OperationalError as e:
                tried.append(str(e))
            finally:
                other.close()
            return kept.hashes()

    assert store.compact(_Probe()) == 2  # type: ignore[arg-type]
    assert tried == ["database is locked"] and later.exists() and not store._path(0).exists()
    secret = (np.full(DIM, 7.25, np.float32) / np.linalg.norm(np.full(DIM, 7.25, np.float32))).tobytes()
    assert not any(secret in p.read_bytes() for p in store.dir.glob("vectors.*"))


# --- Validation, error propagation, snippet exhaustion, scale boundaries, hash-seed ---


def test_validation_and_error_propagation(tmp_path: Path) -> None:
    class _Bug(StubEmbedder):
        def embed(self, texts, role):
            if role == "query":
                raise RuntimeError("bug")
            return super().embed(texts, role)

    ix = Index.ensure_schema(sqlite3.connect(":memory:"))
    store = VectorStore(tmp_path / "v", _Bug())
    put_text(ix, "a", ["beacon"])
    ix.embed_missing(store)
    with pytest.raises(ValueError):
        search(ix, "x", n=0)
    with pytest.raises(ValueError):
        search(ix, "x", fusion="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_texts"):
        ix.embed_missing(store, max_texts=-1)
    with pytest.raises(RuntimeError, match="bug"):
        search(ix, "beacon", store=store)
    assert EmbedderUnavailable.__mro__[1] is Exception


def test_snippet_elision_and_sentinel_exhaustion(ix: Index) -> None:
    put_text(ix, "long", ["filler " * 100 + "beacon " + "filler " * 100])
    (hit,), _ = search(ix, "beacon")
    assert hit.text.startswith("...") and hit.text.endswith("...")
    assert [hit.text[a:b] for a, b in hit.marks] == ["beacon"]

    every = "".join(map(chr, (*range(1, 9), *range(14, 32), *range(0xE000, 0xF900), *range(0xF0000, 0xFFFFE))))
    put_text(ix, "long", [f"beacon {every}"])
    (hit,), _ = search(ix, "beacon")
    assert hit.marks == () and hit.text.startswith("beacon ")


def test_deepening_paging_and_mmr_horizon(tmp_path: Path) -> None:
    # Crowded narrow pool deepens by replay without reordering or raising scores
    emb = StubEmbedder()
    store = VectorStore(tmp_path / "v", emb)
    ix = Index.ensure_schema(sqlite3.connect(":memory:"))
    e = np.eye(DIM, dtype=np.float32)
    emb.overrides["beacon"] = e[0]
    a_chunks = [Chunk(f"beacon a{i}", (f"a{i}",)) for i in range(8)]
    for i, c in enumerate(a_chunks):
        emb.overrides[c.text] = 0.8 * e[0] + 0.6 * e[1] + 0.01 * e[i + 5]
    emb.overrides |= {"beacon b": 0.79 * e[0] + 0.61 * e[1], "beacon d": 0.7 * e[0] - 0.714 * e[1]}
    ix.put("a", [Unit(c.anchors[0], c.text) for c in a_chunks], a_chunks)
    for doc in ("b", "d"):
        ix.put(doc, [Unit(doc, f"beacon {doc}")], [Chunk(f"beacon {doc}", (doc,))])
    ix.embed_missing(store)
    hits = search(ix, "beacon", n=3, store=store)[0]
    assert [h.doc for h in hits] == ["a", "b", "d"] and hits[2].score == hits[1].score < hits[0].score

    # MMR horizon stops duplicate selections after `want`
    e4 = np.eye(4, dtype=np.float32)
    picks, order = mmr(
        np.array([0.9, 0.9, 0.9, 0.3, 0.29], np.float32),
        np.stack([e4[0], e4[0], e4[1], e4[1], e4[2]]),
        np.array(["A", "A", "A", "B", "C"]),
        2,
    )
    assert [i for i, _ in picks] == [0, 3] and order == [0, 1, 3]

    # Keyword recall pages past one doc filling the 50-unit first page
    ix2 = Index.ensure_schema(sqlite3.connect(":memory:"))
    ix2.put("big", [Unit(f"u{i}", "beacon beacon") for i in range(80)], [])
    for i in range(6):
        put_text(ix2, f"s{i}", ["beacon diluted among many other filler words"])
    assert [h.doc for h in search(ix2, "beacon", n=5)[0]] == ["big", "s0", "s1", "s2", "s3"]


def test_results_ignore_hash_seed(tmp_path: Path) -> None:
    probe = (
        f"import json, sqlite3, sys; sys.path.insert(0, {str(Path(__file__).parent)!r}); "
        "from conftest import StubEmbedder, put_text; from ftsvec import Index, VectorStore, search, doc_vectors; "
        "ix = Index.ensure_schema(sqlite3.connect(':memory:')); "
        f"st = VectorStore(__import__('pathlib').Path({str(tmp_path)!r}) / sys.argv[1], StubEmbedder()); "
        "[put_text(ix, f'd{i}', [f'alpha bravo {i % 3}', f'charlie {i}']) for i in range(12)]; "
        "ix.embed_missing(st); "
        "s = lambda r: repr(([(h.doc, h.score, h.anchor, h.anchors, sorted(h.via)) for h in r[0]], r[1])); "
        "dv = doc_vectors(ix, st); "
        "print(json.dumps([s(search(ix, 'alpha', n=6)), s(search(ix, 'alpha', n=6, store=st)), "
        "s(search(ix, 'alpha', n=6, store=st, fusion='rrf')), dv.ids, dv.vectors.tobytes().hex()]))"
    )
    outs = {
        subprocess.run(
            [sys.executable, "-c", probe, f"s{i}"],
            env={k: v for k, v in os.environ.items() if k != "PYTHONHASHSEED"} | {"PYTHONHASHSEED": seed},
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for i, seed in enumerate(("0", "1", "4242", "random"))
    }
    assert len(outs) == 1
