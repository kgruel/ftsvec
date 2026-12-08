"""A read sees one snapshot, however a writer interleaves with it.

siftd and stream-archiver read through ``mode=ro`` connections to WAL databases that
another process writes. A search runs several statements; without a read transaction
each one sees the latest commit, so a writer committing between two of them tore the
search (KeyError on a doc ord, None from a chunk lookup), and a compaction landing
between the store snapshot and the row-map read made every doc look unvectored.

Each test injects the writer's commit just before the j-th SELECT a read runs (a trace
callback on the reader's connection, so the interleaving is exact, not timed), for every
j, and compares the read with the same read on an undisturbed copy.
"""

from __future__ import annotations

import shutil
import sqlite3
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from ftsvec import Index, VectorStore, doc_vectors, match_units, matches, search

from .conftest import DIM, StubEmbedder, put_text

READS: dict[str, Callable[[Index, VectorStore], object]] = {
    "keyword": lambda ix, st: search(ix, "beacon harbour", n=5),
    "narrow": lambda ix, st: search(ix, "beacon harbour", n=5, store=st),
    "rrf": lambda ix, st: search(ix, "beacon harbour", n=5, store=st, fusion="rrf"),
    "doc_vectors": lambda ix, st: _plain(doc_vectors(ix, st)),
    "match_units": lambda ix, st: match_units(ix, "d3", "beacon harbour"),
    # the rewrite hands d3's old ord to d5: a torn read returned a doc outside the scope
    "matches": lambda ix, st: matches(ix, "beacon harbour", scope={"d3"}),
}


def _plain(dv) -> tuple:
    return dv.ids, dv.vectors.tobytes(), dv.chunks.tolist()


def _build(root: Path) -> tuple[Path, VectorStore]:
    root.mkdir(parents=True)
    store = VectorStore(root / "vectors", StubEmbedder())
    path = root / "app.db"
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode = WAL")
    ix = Index.ensure_schema(conn)
    for i in range(8):
        put_text(ix, f"d{i}", [f"beacon harbour {i}", f"lantern light {i}"])
    ix.embed_missing(store)
    conn.commit()
    conn.close()
    store.add(["an orphan text no index holds"], np.ones((1, DIM), np.float32))
    return path, store


def _rewrite(path: Path, store: VectorStore) -> None:
    """Delete every doc and put it back after a new one: every doc ord and unit id changes."""
    conn = sqlite3.connect(path)
    ix = Index(conn)
    for i in range(8):
        ix.delete(f"d{i}")
    put_text(ix, "a-new", ["beacon harbour new"])
    for i in reversed(range(8)):
        put_text(ix, f"d{i}", [f"other words {i}", f"beacon harbour again {i}"])
    conn.commit()
    conn.close()


def _compact(path: Path, store: VectorStore) -> None:
    """Compact the store (the orphan row goes, the epoch moves) and remap the index to the new epoch."""
    conn = sqlite3.connect(path)
    ix = Index(conn)
    assert store.compact(ix) == 1
    assert ix.embed_missing(store).embedded == 0
    conn.commit()
    conn.close()


def _selects(conn: sqlite3.Connection, read: Callable[[], object]) -> int:
    seen: list[str] = []
    conn.set_trace_callback(seen.append)
    try:
        read()
    finally:
        conn.set_trace_callback(None)
    return sum(s.lstrip().upper().startswith("SELECT") for s in seen)


def _interleaved(tmp_path: Path, name: str, writer, j: int) -> tuple[object, object]:
    """The read with ``writer`` committing just before its j-th SELECT, and the same read undisturbed."""
    root = tmp_path / f"{name}-{j}"
    path, store = _build(root / "a")
    shutil.copytree(root / "a", root / "b")
    calm = Index(sqlite3.connect(f"file:{root / 'b' / 'app.db'}?mode=ro", uri=True))
    before = READS[name](calm, VectorStore(root / "b" / "vectors", StubEmbedder()))

    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    ix = Index(conn)
    count = 0

    def trace(sql: str) -> None:
        nonlocal count
        if sql.lstrip().upper().startswith("SELECT"):
            if count == j:
                writer(path, store)
            count += 1

    conn.set_trace_callback(trace)
    try:
        got = READS[name](ix, store)
    finally:
        conn.set_trace_callback(None)
    return got, before


def _injection_points(tmp_path: Path, name: str) -> range:
    path, store = _build(tmp_path / f"{name}-count")
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    ix = Index(conn)
    return range(_selects(conn, lambda: READS[name](ix, store)))


@pytest.mark.parametrize("name", sorted(READS))
def test_a_writer_committing_mid_read_changes_nothing_it_returns(tmp_path: Path, name: str) -> None:
    """After the read's first SELECT, a committed rewrite of every doc is invisible to it."""
    points = _injection_points(tmp_path, name)
    assert len(points) >= 2
    for j in points:
        if j == 0:
            continue  # before the first read the snapshot is not yet taken: the read sees the write
        got, before = _interleaved(tmp_path, name, _rewrite, j)
        assert got == before, (name, j)


@pytest.mark.parametrize("name", sorted(READS))
def test_a_compaction_mid_read_never_hides_vectors(tmp_path: Path, name: str) -> None:
    """The index's row maps are read before the store snapshot is taken, so a compaction and remap
    landing anywhere in a read leave every doc vectored: the old epoch maps forward."""
    for j in _injection_points(tmp_path, name):
        got, before = _interleaved(tmp_path, name, _compact, j)
        assert got == before, (name, j)
