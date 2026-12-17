"""Where an index meets a vector store: the row map, ``embed_missing``, vector top-k, doc means.

The index keeps, per (doc, space), the store row of each of the doc's chunks
(``searchidx_vrows``: int32 rows in chunk order, and the store epoch they were
read at). A doc gets a row map only when every one of its chunks has a vector.

A read resolves those row maps against the store in ``resolved``: the index
snapshot is pinned first and the store read after it, in one store transaction.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from ftsvec.index import reading
from ftsvec.rank import _top_k
from ftsvec.types import CompactionContention, Coverage

if TYPE_CHECKING:
    from ftsvec.index import Index
    from ftsvec.store import Pinned, Snapshot, VectorStore

_DOC_BATCH = 256
_EMBED_BATCH = 64
_GATHER_SHARE = 0.15
_READ_ATTEMPTS = 5


@dataclass(frozen=True)
class Layout:
    """An index's vectored chunks in one space, in canonical ``(doc, chunk ord)`` order."""

    doc_ord: np.ndarray
    chunk_ord: np.ndarray
    matrix_row: np.ndarray


class _RowMaps(NamedTuple):
    doc_ord: np.ndarray
    chunk_ord: np.ndarray
    stored_row: np.ndarray
    epoch: np.ndarray
    docs: int


class DocVectors(NamedTuple):
    """Per-doc unit-norm mean vectors, ids in sorted order, with each doc's vectored chunk count."""

    ids: list[str]
    vectors: np.ndarray
    chunks: np.ndarray


def scope_ords(conn, scope: Collection[str] | None) -> np.ndarray | None:
    """The doc ords of ``scope`` (ids the index lacks are ignored); None means every doc."""
    if scope is None:
        return None
    rows = conn.execute(
        "SELECT ord FROM searchidx_docs WHERE doc IN (SELECT value FROM json_each(?))", (json.dumps(sorted(scope)),)
    )
    return np.array(sorted(r[0] for r in rows), dtype=np.int64)


@contextmanager
def resolved(index: Index, store: VectorStore) -> Iterator[tuple[Snapshot, Layout] | None]:
    """Pin the index snapshot for the ``with`` block and resolve its row maps against the store:
    ``(snap, layout)``, or None when the store holds no rows.

    The index snapshot is pinned first (see ``reading``) and the store read after it, in one
    store transaction, so the store is never older than the row maps. A compaction can still
    land in between. Rows it moved are found through its move map, or by text key once that map
    is deleted (``_layout``). Rows it dropped belonged to docs deleted or changed since the
    snapshot was pinned, which no commit ever showed without vectors: when the store's epoch
    moved after the pin and some doc's vectors are gone, the read starts again on fresh
    snapshots, and raises ``CompactionContention`` if compactions keep overtaking it. A read inside the
    caller's transaction cannot start again; there, as for an index whose holder was forgotten
    before a compaction, a doc whose vectors are gone counts as unvectored.
    """
    for _attempt in range(_READ_ATTEMPTS):
        before = store._epoch()
        with reading(index.conn) as began:
            epoch, got, lost = _layout(index, store)
            if not (lost and began and epoch != before):
                yield got
                return
    raise CompactionContention(
        f"{store.dir}: compactions keep dropping vectors this read's index snapshot holds before it can"
        " read them; is a compaction looping?"
    )


def _layout(index: Index, store: VectorStore) -> tuple[int, tuple[Snapshot, Layout] | None, int]:
    """Read the row maps and resolve them in one store snapshot: ``(epoch, (snap, layout), lost)``.

    Call it inside ``reading(index.conn)``. Rows of older epochs map forward through the
    store's move maps. A row the maps cannot place (its map deleted, or the row dropped) is
    looked up by its text key in the same snapshot. ``lost`` counts the docs some of whose
    vectors the store no longer has; they are left out (complete docs only).
    """
    maps = _read_row_maps(index.conn, store.space)
    with store._pinned() as at:
        if at is None or at.snap is None:
            return (0 if at is None else at.epoch), None, maps.docs
        snap, row = at.snap, _place(index, at, at.snap, maps)
    lost = np.unique(maps.doc_ord[(row < 0) | (row >= snap.matrix.shape[0])])
    keep = ~np.isin(maps.doc_ord, lost)
    return snap.epoch, (snap, Layout(maps.doc_ord[keep], maps.chunk_ord[keep], row[keep])), len(lost)


def _read_row_maps(conn, space: str) -> _RowMaps:
    rows = conn.execute(
        "SELECT v.doc, v.epoch, v.rows FROM searchidx_docs d"
        " JOIN searchidx_vrows v ON v.doc = d.ord AND v.space = ? ORDER BY d.doc",
        (space,),
    ).fetchall()
    lengths = np.fromiter((len(r[2]) // 4 for r in rows), dtype=np.int64, count=len(rows))
    starts = np.cumsum(lengths) - lengths
    return _RowMaps(
        doc_ord=np.repeat(np.fromiter((r[0] for r in rows), dtype=np.int64, count=len(rows)), lengths),
        chunk_ord=np.arange(int(lengths.sum()), dtype=np.int64) - np.repeat(starts, lengths),
        stored_row=np.frombuffer(b"".join(r[2] for r in rows), dtype="<i4").astype(np.int64),
        epoch=np.repeat(np.fromiter((r[1] for r in rows), dtype=np.int64, count=len(rows)), lengths),
        docs=len(rows),
    )


def _place(index: Index, at: Pinned, snap: Snapshot, maps: _RowMaps) -> np.ndarray:
    row, epochs = maps.stored_row.copy(), maps.epoch
    for epoch in np.unique(epochs[epochs != snap.epoch]):
        on = epochs == epoch
        moved = at.forward(int(epoch)) if epoch < snap.epoch else None
        if moved is None:
            row[on] = -1
        else:
            row[on] = np.where(row[on] < len(moved), moved[np.minimum(row[on], len(moved) - 1)], -1)
    stray = np.flatnonzero((row < 0) | (row >= snap.matrix.shape[0]))
    if len(stray):
        row[stray] = _rows_by_key(index, at, maps.doc_ord[stray], maps.chunk_ord[stray])
    return row


def _rows_by_key(index: Index, at: Pinned, doc: np.ndarray, ords: np.ndarray) -> np.ndarray:
    """The rows of chunks ``(doc, ord)`` found by their text keys in ``at`` (-1 when the store lacks one)."""
    keys = {
        (d, o): sha
        for d, o, sha in index.conn.execute(
            "SELECT doc, ord, sha FROM searchidx_chunks WHERE doc IN (SELECT value FROM json_each(?))",
            (json.dumps(np.unique(doc).tolist()),),
        )
    }
    found = at.rows_for(set(keys.values()))
    return np.fromiter(
        (found.get(keys.get((d, o), b""), -1) for d, o in zip(doc.tolist(), ords.tolist(), strict=True)),
        dtype=np.int64,
        count=len(doc),
    )


def vector_top(snap: Snapshot, lay: Layout, query: np.ndarray, k: int, among: np.ndarray | None):
    """Layout positions of the ``k`` best chunks (cosine, then canonical order), and their scores."""
    picked = np.arange(len(lay.doc_ord)) if among is None else np.flatnonzero(np.isin(lay.doc_ord, among))
    if len(picked) <= _GATHER_SHARE * snap.matrix.shape[0]:
        scores = snap.matrix[lay.matrix_row[picked]] @ query
    else:
        scores = (snap.matrix @ query)[lay.matrix_row[picked]]
    top = _top_k(scores, k)
    return picked[top], scores[top]


def embed_missing(index: Index, store: VectorStore, *, max_texts: int | None = None) -> Coverage:
    if max_texts is not None and max_texts < 0:
        raise ValueError(f"max_texts must be at least 0, got {max_texts}")
    conn = index.conn
    assert index.holder is not None
    store._register(index.holder)
    current = store._epoch()
    todo = [
        r[0]
        for r in conn.execute(
            "SELECT d.ord FROM searchidx_docs d LEFT JOIN searchidx_vrows v ON v.doc = d.ord AND v.space = ?"
            " WHERE (v.doc IS NULL OR v.epoch <> ?) AND EXISTS (SELECT 1 FROM searchidx_chunks c WHERE c.doc = d.ord)"
            " ORDER BY d.doc",
            (store.space, current),
        )
    ]
    budget = max_texts
    embedded, reused = 0, set()
    bump_in_open_transaction = False
    for i in range(0, len(todo), _DOC_BATCH):
        batch = todo[i : i + _DOC_BATCH]
        chunks = conn.execute(
            "SELECT doc, sha, text FROM searchidx_chunks WHERE doc IN (SELECT value FROM json_each(?)) ORDER BY doc, ord",
            (json.dumps(batch),),
        ).fetchall()
        epoch, found = store._rows_for({r[1] for r in chunks})
        reused.update(found)
        missing = list({r[1]: r[2] for r in chunks if r[1] not in found}.items())
        if budget is not None:
            missing, budget = missing[:budget], budget - min(budget, len(missing))
        for j in range(0, len(missing), _EMBED_BATCH):
            texts = [text for _sha, text in missing[j : j + _EMBED_BATCH]]
            store.add(texts, store.embedder.embed(texts, "document"))
            embedded += len(texts)
        if missing:
            epoch, found = store._rows_for({r[1] for r in chunks})
        by_doc: dict[int, list[int | None]] = {}
        for doc, sha, _text in chunks:
            by_doc.setdefault(doc, []).append(found.get(sha))
        maps = [
            (doc, store.space, epoch, np.array(rows, dtype="<i4").tobytes())
            for doc, rows in by_doc.items()
            if None not in rows
        ]
        stale = [(doc, store.space) for doc, rows in by_doc.items() if None in rows]
        if stale:
            conn.executemany("DELETE FROM searchidx_vrows WHERE doc = ? AND space = ?", stale)
        if maps:
            conn.executemany(
                "INSERT OR REPLACE INTO searchidx_vrows (doc, space, epoch, rows) VALUES (?, ?, ?, ?)", maps
            )
            if not bump_in_open_transaction:
                index._bump()
            bump_in_open_transaction = conn.in_transaction
    vectored = conn.execute("SELECT COUNT(*) FROM searchidx_vrows WHERE space = ?", (store.space,)).fetchone()[0]
    docs = conn.execute("SELECT COUNT(*) FROM searchidx_docs").fetchone()[0]
    return Coverage(docs=docs, vectored=vectored, embedded=embedded, reused=len(reused))


def coverage(index: Index, store: VectorStore) -> Coverage:
    if not index.present:
        return Coverage(docs=0, vectored=0, embedded=0, reused=0)
    with resolved(index, store) as got:
        docs = index.conn.execute("SELECT COUNT(*) FROM searchidx_docs").fetchone()[0]
        vectored = 0 if got is None else len(np.unique(got[1].doc_ord))
    return Coverage(docs=docs, vectored=vectored, embedded=0, reused=0)


_MEAN_BLOCK = 1024


def doc_vectors(
    index: Index, store: VectorStore, docs: Collection[str] | None = None, *, kinds: Collection[str] | None = None
) -> DocVectors:
    """Each doc's mean vector: the mean of its chunks of ``kinds`` (of all its chunks when it has none
    of them, or when ``kinds`` is None), normalised, float32. ``chunks`` counts all its vectored
    chunks. Docs with no vectors are absent.
    """
    empty = DocVectors([], np.empty((0, 0), dtype=np.float32), np.empty(0, dtype=np.int64))
    if not index.present:
        return empty
    with resolved(index, store) as got:
        return empty if got is None else _doc_vectors(index, *got, docs, kinds)


def _doc_vectors(
    index: Index, snap: Snapshot, lay: Layout, docs: Collection[str] | None, kinds: Collection[str] | None
) -> DocVectors:
    among = scope_ords(index.conn, docs)
    picked = np.arange(len(lay.doc_ord)) if among is None else np.flatnonzero(np.isin(lay.doc_ord, among))
    doc, row = lay.doc_ord[picked], lay.matrix_row[picked]
    if kinds is None:
        typed = np.ones(len(picked), dtype=bool)
    else:
        keys = [
            (r[0] << 32) | r[1]
            for r in index.conn.execute(
                "SELECT doc, ord FROM searchidx_chunks WHERE kind IN (SELECT value FROM json_each(?))",
                (json.dumps(sorted(kinds)),),
            )
        ]
        typed = np.isin((doc << 32) | lay.chunk_ord[picked], np.array(keys, dtype=np.int64))
    owners, starts, counts = np.unique(doc, return_index=True, return_counts=True)
    order = np.argsort(starts, kind="stable")
    owners, starts, counts = owners[order], starts[order], counts[order]
    names = dict(
        index.conn.execute(
            "SELECT ord, doc FROM searchidx_docs WHERE ord IN (SELECT value FROM json_each(?))",
            (json.dumps(owners.tolist()),),
        ).fetchall()
    )
    out = np.empty((len(owners), snap.dim), dtype=np.float32)
    for b in range(0, len(owners), _MEAN_BLOCK):
        lo, hi = (
            starts[b],
            starts[min(b + _MEAN_BLOCK, len(owners)) - 1] + counts[min(b + _MEAN_BLOCK, len(owners)) - 1],
        )
        block_starts = starts[b : b + _MEAN_BLOCK] - lo
        rows = np.asarray(snap.matrix[row[lo:hi]], dtype=np.float64)
        block_typed = typed[lo:hi]
        everything = np.add.reduceat(rows, block_starts)
        of_type = np.add.reduceat(rows * block_typed[:, None], block_starts)
        n_typed = np.add.reduceat(block_typed.astype(np.int64), block_starts)
        total = np.where(n_typed[:, None] > 0, of_type, everything)
        norms = np.linalg.norm(total, axis=1, keepdims=True)
        out[b : b + _MEAN_BLOCK] = (total / np.where(norms > 0, norms, 1.0)).astype(np.float32)
    return DocVectors([names[int(o)] for o in owners], out, counts.astype(np.int64))
