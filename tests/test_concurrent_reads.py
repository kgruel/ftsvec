"""A read sees one snapshot, however a writer interleaves with it.

siftd and stream-archiver read through ``mode=ro`` connections to WAL databases that
another process writes. A search runs several statements; without a read transaction
each one sees the latest commit, so a writer committing between two of them tore the
search (KeyError on a doc ord, None from a chunk lookup), and a compaction landing
between the store snapshot and the row-map read made every doc look unvectored.

The index snapshot and the store are two databases, so a compaction can still land
between a read pinning its index snapshot and reading the store. Rows it moved must stay
reachable, through its move map or, once that map is deleted, by text key. Rows it
dropped belonged to docs deleted or changed after the snapshot was pinned; the read must
then start again on fresh snapshots rather than show such a doc without vectors.

Most tests inject the writer's commit just before the j-th SELECT a read runs (a trace
callback on the reader's connection, so the interleaving is exact, not timed), for every
j, and compare the read with the same read on an undisturbed copy. The last runs readers
in other processes against a writer that adds, deletes and compacts.
"""

from __future__ import annotations

import multiprocessing
import shutil
import sqlite3
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from ftsvec import CompactionContention, Index, Remainder, VectorStore, doc_vectors, match_units, matches, search

from .conftest import DIM, StubEmbedder, put_text

READS: dict[str, Callable[[Index, VectorStore], object]] = {
    "keyword": lambda ix, st: search(ix, "beacon harbour", n=5),
    "narrow": lambda ix, st: search(ix, "beacon harbour", n=5, store=st),
    "rrf": lambda ix, st: search(ix, "beacon harbour", n=5, store=st, fusion="rrf"),
    "doc_vectors": lambda ix, st: _plain(doc_vectors(ix, st)),
    "coverage": lambda ix, st: ix.coverage(st),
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


def _compact_past(path: Path, store: VectorStore) -> None:
    """Compact, remap, and compact again. Once remapped, no committed index holds rows of epoch 0,
    so the second compaction deletes the move map from epoch 0: the map a read that pinned its
    snapshot before the first compaction would follow."""
    _compact(path, store)
    store.add(["another orphan text"], np.ones((1, DIM), np.float32))
    conn = sqlite3.connect(path)
    assert store.compact(Index(conn)) == 1
    conn.close()


def _delete_and_compact(path: Path, store: VectorStore) -> None:
    """Delete d3, commit, compact: d3's vector goes with the orphan."""
    conn = sqlite3.connect(path)
    ix = Index(conn)
    ix.delete("d3")
    conn.commit()
    assert store.compact(ix) == 2
    conn.close()


def _is_select(sql: str) -> bool:
    return sql.lstrip().upper().startswith("SELECT")


def _calm(root: Path, name: str) -> tuple[object, int]:
    """The read on its own copy with no writer about, and how many SELECTs it ran."""
    conn = sqlite3.connect(f"file:{root / 'app.db'}?mode=ro", uri=True)
    ix = Index(conn)
    seen: list[str] = []
    conn.set_trace_callback(seen.append)
    try:
        return READS[name](ix, VectorStore(root / "vectors", StubEmbedder())), sum(map(_is_select, seen))
    finally:
        conn.close()


def _interleaved(root: Path, name: str, writer, j: int) -> object:
    """The read with ``writer`` committing just before its j-th SELECT."""
    path, store = root / "app.db", VectorStore(root / "vectors", StubEmbedder())
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    ix = Index(conn)
    count = 0

    def trace(sql: str) -> None:
        nonlocal count
        if _is_select(sql):
            if count == j:
                writer(path, store)
            count += 1

    conn.set_trace_callback(trace)
    try:
        return READS[name](ix, store)
    finally:
        conn.close()


def _runs(tmp_path: Path, name: str, writer) -> tuple[object, object, list[object]]:
    """The read undisturbed, before ``writer`` and after it, and the read with ``writer``
    committing just before its j-th SELECT, for every j (the list's j-th entry)."""
    template, calm = tmp_path / "template", tmp_path / "calm"
    _build(template)
    shutil.copytree(template, calm)
    before, selects = _calm(calm, name)
    writer(calm / "app.db", VectorStore(calm / "vectors", StubEmbedder()))
    after, _ = _calm(calm, name)
    got = []
    for j in range(selects):
        shutil.copytree(template, tmp_path / f"at-{j}")
        got.append(_interleaved(tmp_path / f"at-{j}", name, writer, j))
    return before, after, got


@pytest.mark.parametrize("name", sorted(READS))
def test_a_writer_committing_mid_read_changes_nothing_it_returns(tmp_path: Path, name: str) -> None:
    """After the read's first SELECT, a committed rewrite of every doc is invisible to it."""
    before, _after, got = _runs(tmp_path, name, _rewrite)
    assert len(got) >= 2
    for j, read in enumerate(got):
        if j == 0:
            continue  # before the first read the snapshot is not yet taken: the read sees the write
        assert read == before, (name, j)


@pytest.mark.parametrize("name", sorted(READS))
def test_a_compaction_mid_read_never_hides_vectors(tmp_path: Path, name: str) -> None:
    """The index's row maps are read before the store snapshot is taken, so a compaction and remap
    landing anywhere in a read leave every doc vectored: the old epoch maps forward."""
    before, _after, got = _runs(tmp_path, name, _compact)
    for j, read in enumerate(got):
        assert read == before, (name, j)


@pytest.mark.parametrize("name", sorted(READS))
def test_a_read_whose_move_map_was_deleted_still_finds_its_vectors(tmp_path: Path, name: str) -> None:
    """compact deletes the move maps no committed index needs (they would pile up, one per
    compaction), but a read that pinned its snapshot earlier may need one. Its vectors are all
    still in the store, so the read must find them, wherever the compactions land: a missing
    map hid every doc, and the search fell back to keyword only."""
    before, after, got = _runs(tmp_path, name, _compact_past)
    assert after == before
    for j, read in enumerate(got):
        assert read == before, (name, j)


@pytest.mark.parametrize("name", sorted(READS))
def test_a_read_whose_vectors_were_compacted_away_reads_again(tmp_path: Path, name: str) -> None:
    """A read that pinned its snapshot while d3 existed, overtaken by d3's deletion and a compaction
    that drops d3's vectors: that snapshot can no longer be resolved. The read returns what it
    would before the write or after it, never d3 without its vectors."""
    before, after, got = _runs(tmp_path, name, _delete_and_compact)
    for j, read in enumerate(got):
        assert read in (before, after), (name, j)


def test_a_read_in_the_callers_transaction_keeps_vectors_whose_move_map_was_deleted(tmp_path: Path) -> None:
    """A caller's own read transaction holds one snapshot across its reads, however old. Compactions
    since it was pinned moved its rows and deleted the map from its epoch; the rows are found by
    text key, so it keeps every vector."""
    path, store = _build(tmp_path / "db")
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    ix = Index(conn)
    conn.execute("BEGIN")
    before = READS["narrow"](ix, store), READS["coverage"](ix, store)
    _compact_past(path, store)
    assert (READS["narrow"](ix, store), READS["coverage"](ix, store)) == before
    conn.rollback()


def test_a_read_in_the_callers_transaction_counts_vectors_compacted_away_as_unvectored(tmp_path: Path) -> None:
    """The stated exception: a doc deleted after the caller's snapshot was pinned, and its vectors
    compacted away, is still in that snapshot but has no vectors any more. The read cannot start
    again on a fresh snapshot, so it counts that doc as unvectored, as for a forgotten holder."""
    path, store = _build(tmp_path / "db")
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    ix = Index(conn)
    conn.execute("BEGIN")
    assert search(ix, "beacon", n=8, store=store)[1] == Remainder("hybrid", None, 0, False)
    _delete_and_compact(path, store)
    hits, rem = search(ix, "beacon", n=8, store=store)
    assert rem == Remainder("hybrid", None, 1, False)
    assert {h.doc: h.via for h in hits}["d3"] == {"keyword"}
    conn.rollback()
    hits, rem = search(ix, "beacon", n=8, store=store)
    assert rem == Remainder("hybrid", None, 0, False) and "d3" not in {h.doc for h in hits}


def _overtaking(path: Path, store: VectorStore) -> Callable[[str], None]:
    """A trace callback for a reader's connection: just before each read of the row maps (after
    the read pinned its snapshot, before it reads the store), delete one more doc and compact its
    vector away."""
    left = [f"d{i}" for i in range(8)]

    def trace(sql: str) -> None:
        if _is_select(sql) and "searchidx_vrows" in sql and left:
            conn = sqlite3.connect(path)
            ix = Index(conn)
            ix.delete(left.pop())
            conn.commit()
            assert store.compact(ix) >= 1
            conn.close()

    return trace


def test_a_read_overtaken_on_every_attempt_raises(tmp_path: Path) -> None:
    """When compactions keep dropping vectors of the read's snapshot before it can read the store,
    the read starts again a few times and then raises CompactionContention, rather than return
    those docs as unvectored or fall back to keyword search."""
    path, store = _build(tmp_path / "db")
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    ix = Index(conn)
    conn.set_trace_callback(_overtaking(path, store))
    with pytest.raises(CompactionContention, match="compactions keep dropping vectors"):
        search(ix, "beacon", n=8, store=store)


def test_store_pin_exhausted_by_moving_vector_files_raises_compaction_contention(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When compactions move the vectors file away on every pin attempt, _pin raises CompactionContention."""
    path, store = _build(tmp_path / "db")
    monkeypatch.setattr(store, "_path", lambda epoch: tmp_path / f"missing.{epoch}.f32")
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        with pytest.raises(CompactionContention, match="vectors file keeps moving"):
            search(Index(conn), "beacon", n=8, store=store)
    finally:
        conn.close()


def test_a_read_in_the_callers_transaction_never_starts_again(tmp_path: Path) -> None:
    """Starting again would find the caller's snapshot unchanged, so a read in the caller's
    transaction resolves what it can, once, even with a compaction landing inside it."""
    path, store = _build(tmp_path / "db")
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    ix = Index(conn)
    conn.execute("BEGIN")
    assert ix.coverage(store).vectored == 8
    conn.set_trace_callback(_overtaking(path, store))
    assert search(ix, "beacon", n=8, store=store)[1] == Remainder("hybrid", None, 1, False)
    conn.set_trace_callback(None)
    conn.rollback()
    assert ix.coverage(store).vectored == 7


# -- readers in other processes ------------------------------------------------------------------

_ROUNDS = 40


def _searching(db: str, root: str, ready, stop, out) -> None:
    """Hybrid searches on a ``mode=ro`` connection until ``stop``. Every doc the writer commits has
    vectors, so every search must be hybrid with nothing unvectored and every hit found by vector.
    Reports how many searches ran, or the first that broke that."""
    try:
        store = VectorStore(Path(root), StubEmbedder())
        ix = Index(sqlite3.connect(f"file:{db}?mode=ro", uri=True))
        runs = 0
        while True:
            for fusion in ("narrow", "rrf"):
                hits, rem = search(ix, "beacon", n=5, store=store, fusion=fusion)
                vectored = all("vector" in h.via for h in hits) and "keep" in {h.doc for h in hits}
                if rem != Remainder("hybrid", None, 0, False) or not vectored:
                    out.put(("lost vectors", fusion, repr(rem), [(h.doc, sorted(h.via)) for h in hits]))
                    return
                runs += 1
            if runs == 2:
                ready.wait()
            elif stop.is_set():
                break
        out.put(("ok", runs))
    except BaseException as e:
        out.put(("raised", repr(e)))


def test_readers_in_other_processes_never_lose_vectors_to_a_compaction(tmp_path: Path) -> None:
    """Each round puts a doc with its vectors (one commit), deletes the previous one, and compacts.
    embed_missing remaps every doc to the store's current epoch, so each compaction also deletes
    the previous move map. Readers pin index snapshots throughout; none may see a doc lose its
    vectors, whether its rows were moved (map deleted) or dropped (the doc deleted since)."""
    db = tmp_path / "app.db"
    store = VectorStore(tmp_path / "vectors", StubEmbedder())
    conn = sqlite3.connect(db)
    conn.execute("PRAGMA journal_mode = WAL")
    ix = Index.ensure_schema(conn)
    put_text(ix, "keep", ["beacon steady harbour"])
    ix.embed_missing(store)
    conn.commit()

    ctx = multiprocessing.get_context("spawn")
    ready, stop, out = ctx.Barrier(3), ctx.Event(), ctx.Queue()
    readers = [ctx.Process(target=_searching, args=(str(db), str(store.dir.parent), ready, stop, out)) for _ in "ab"]
    for p in readers:
        p.start()
    compactions = 0
    try:
        ready.wait(timeout=60)
        for i in range(_ROUNDS):
            put_text(ix, f"temp-{i}", [f"beacon transient {i}"])
            ix.embed_missing(store)
            conn.commit()
            if i:
                ix.delete(f"temp-{i - 1}")
                conn.commit()
                compactions += store.compact(ix) > 0
    finally:
        stop.set()
        ready.abort()
        reports = [out.get(timeout=60) for _ in readers]
        for p in readers:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()
        conn.close()
    assert compactions == _ROUNDS - 1
    assert [r[0] for r in reports] == ["ok", "ok"], reports
