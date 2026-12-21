from __future__ import annotations

import multiprocessing
import shutil
import sqlite3
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from ftsvec import CompactionContention, Index, Remainder, VectorStore, doc_vectors, match_units, matches, search
from ftsvec import vectors as vectors_mod

from .conftest import DIM, StubEmbedder, put_text

READS: dict[str, Callable[[Index, VectorStore], object]] = {
    "keyword": lambda ix, st: search(ix, "beacon harbour", n=5),
    "narrow": lambda ix, st: search(ix, "beacon harbour", n=5, store=st),
    "rrf": lambda ix, st: search(ix, "beacon harbour", n=5, store=st, fusion="rrf"),
    "doc_vectors": lambda ix, st: _plain(doc_vectors(ix, st)),
    "coverage": lambda ix, st: ix.coverage(st),
    "match_units": lambda ix, st: match_units(ix, "d3", "beacon harbour"),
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
    conn = sqlite3.connect(path)
    ix = Index(conn)
    assert store.compact(ix) == 1
    assert ix.embed_missing(store).embedded == 0
    conn.commit()
    conn.close()


def _compact_past(path: Path, store: VectorStore) -> None:
    _compact(path, store)
    store.add(["another orphan text"], np.ones((1, DIM), np.float32))
    conn = sqlite3.connect(path)
    assert store.compact(Index(conn)) == 1
    conn.close()


def _delete_and_compact(path: Path, store: VectorStore) -> None:
    conn = sqlite3.connect(path)
    ix = Index(conn)
    ix.delete("d3")
    conn.commit()
    assert store.compact(ix) == 2
    conn.close()


def _is_select(sql: str) -> bool:
    return sql.lstrip().upper().startswith("SELECT")


def _calm(root: Path, name: str) -> tuple[object, int]:
    conn = sqlite3.connect(f"file:{root / 'app.db'}?mode=ro", uri=True)
    ix = Index(conn)
    seen: list[str] = []
    conn.set_trace_callback(seen.append)
    try:
        return READS[name](ix, VectorStore(root / "vectors", StubEmbedder())), sum(map(_is_select, seen))
    finally:
        conn.close()


def _interleaved(root: Path, name: str, writer, j: int) -> object:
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
    before, _after, got = _runs(tmp_path, name, _rewrite)
    assert len(got) >= 2
    _committed_before_the_snapshot, *after_the_snapshot = got
    for j, read in enumerate(after_the_snapshot, start=1):
        assert read == before, (name, j)


@pytest.mark.parametrize("name", sorted(READS))
def test_a_compaction_mid_read_never_hides_vectors(tmp_path: Path, name: str) -> None:
    before, _after, got = _runs(tmp_path, name, _compact)
    for j, read in enumerate(got):
        assert read == before, (name, j)


@pytest.mark.parametrize("name", sorted(READS))
def test_a_read_whose_move_map_was_deleted_still_finds_its_vectors(tmp_path: Path, name: str) -> None:
    before, after, got = _runs(tmp_path, name, _compact_past)
    assert after == before
    for j, read in enumerate(got):
        assert read == before, (name, j)


@pytest.mark.parametrize("name", sorted(READS))
def test_a_read_whose_vectors_were_compacted_away_reads_again(tmp_path: Path, name: str) -> None:
    before, after, got = _runs(tmp_path, name, _delete_and_compact)
    for j, read in enumerate(got):
        assert read in (before, after), (name, j)


def test_a_read_in_the_callers_transaction_keeps_vectors_whose_move_map_was_deleted(tmp_path: Path) -> None:
    path, store = _build(tmp_path / "db")
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    ix = Index(conn)
    conn.execute("BEGIN")
    before = READS["narrow"](ix, store), READS["coverage"](ix, store)
    _compact_past(path, store)
    assert (READS["narrow"](ix, store), READS["coverage"](ix, store)) == before
    conn.rollback()


def _move_maps(store: VectorStore) -> list[int]:
    conn = sqlite3.connect(store._db)
    try:
        return [epoch for (epoch,) in conn.execute("SELECT epoch FROM fwd ORDER BY epoch")]
    finally:
        conn.close()


def test_compact_keeps_the_move_maps_an_index_needs_and_reads_place_rows_by_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, store = _build(tmp_path / "db")
    conn = sqlite3.connect(path)
    ix = Index(conn)
    before, first = _plain(doc_vectors(ix, store)), store._epoch()
    assert store.compact(ix) == 1
    store.add(["another orphan text"], np.ones((1, DIM), np.float32))
    assert store.compact(ix) == 1
    assert _move_maps(store) == [first, first + 1]

    by_key: list[int] = []
    rows_by_key = vectors_mod._rows_by_key

    def spy(index, at, doc, ords):
        by_key.append(len(doc))
        return rows_by_key(index, at, doc, ords)

    monkeypatch.setattr(vectors_mod, "_rows_by_key", spy)
    assert _plain(doc_vectors(ix, store)) == before
    assert by_key == []

    assert ix.embed_missing(store).embedded == 0
    conn.commit()
    store.add(["a third orphan text"], np.ones((1, DIM), np.float32))
    assert store.compact(ix) == 1
    assert _move_maps(store) == [first + 2]
    conn.close()


def test_a_store_writer_commits_while_a_read_reads_the_row_maps(tmp_path: Path) -> None:
    path, store = _build(tmp_path / "db")
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    ix = Index(conn)
    before = _plain(doc_vectors(ix, store))
    outcome: list[str] = []

    def trace(sql: str) -> None:
        if _is_select(sql) and "searchidx_vrows" in sql and not outcome:
            try:
                store.add(["a text added mid-read"], np.ones((1, DIM), np.float32))
                outcome.append("committed")
            except sqlite3.OperationalError as exc:
                outcome.append(str(exc))

    conn.set_trace_callback(trace)
    assert _plain(doc_vectors(ix, store)) == before
    assert outcome == ["committed"]
    conn.close()


def test_a_read_in_the_callers_transaction_counts_vectors_compacted_away_as_unvectored(tmp_path: Path) -> None:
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
    path, store = _build(tmp_path / "db")
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    ix = Index(conn)
    conn.set_trace_callback(_overtaking(path, store))
    with pytest.raises(CompactionContention, match="compactions keep dropping vectors"):
        search(ix, "beacon", n=8, store=store)


def test_store_pin_exhausted_by_moving_vector_files_raises_compaction_contention(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, store = _build(tmp_path / "db")
    monkeypatch.setattr(store, "_path", lambda epoch: tmp_path / f"missing.{epoch}.f32")
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        with pytest.raises(CompactionContention, match="vectors file keeps moving"):
            search(Index(conn), "beacon", n=8, store=store)
    finally:
        conn.close()


def test_a_read_in_the_callers_transaction_never_starts_again(tmp_path: Path) -> None:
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


_ROUNDS = 40


def _searching(db: str, root: str, ready, stop, out) -> None:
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
