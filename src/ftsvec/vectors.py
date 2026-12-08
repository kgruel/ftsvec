"""Where an index meets a vector store: the row map, ``embed_missing``, vector top-k, doc means.

The index keeps, per (doc, space), the store row of each of the doc's chunks
(``searchidx_vrows``: int32 rows in chunk order, and the store epoch they were
read at). A doc gets a row map only when every one of its chunks has a vector.
"""

from __future__ import annotations

import json
from collections.abc import Collection
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from ftsvec.index import reading
from ftsvec.rank import _top_k
from ftsvec.types import Coverage

if TYPE_CHECKING:
    from ftsvec.index import Index
    from ftsvec.store import Snapshot, VectorStore

_DOC_BATCH = 256
_EMBED_BATCH = 64
#: Below this share of the store's rows, score only the selected rows (gather);
#: above it, score every row and pick (siftd's _MASK_SCOPE_SHARE, same measurement).
_GATHER_SHARE = 0.15


@dataclass(frozen=True)
class Layout:
    """An index's vectored chunks in one space, in canonical ``(doc, chunk ord)`` order."""

    doc: np.ndarray  # doc ord of each chunk
    ord: np.ndarray  # chunk ord within its doc
    row: np.ndarray  # row in the snapshot's matrix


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


def layout(index: Index, store: VectorStore, snap: Snapshot) -> Layout:
    """Read the row map, mapping rows of older epochs forward through the store's compaction maps.

    Call it inside ``reading(index.conn)`` with ``snap`` taken after entering: the row
    maps are then never of a newer epoch than ``snap``, which would read as lost.
    """
    rows = index.conn.execute(
        "SELECT v.doc, v.epoch, v.rows FROM searchidx_docs d"
        " JOIN searchidx_vrows v ON v.doc = d.ord AND v.space = ? ORDER BY d.doc",
        (store.space,),
    ).fetchall()
    lengths = np.fromiter((len(r[2]) // 4 for r in rows), dtype=np.int64, count=len(rows))
    starts = np.cumsum(lengths) - lengths
    doc = np.repeat(np.fromiter((r[0] for r in rows), dtype=np.int64, count=len(rows)), lengths)
    ords = np.arange(int(lengths.sum()), dtype=np.int64) - np.repeat(starts, lengths)
    row = np.frombuffer(b"".join(r[2] for r in rows), dtype="<i4").astype(np.int64)
    epochs = np.repeat(np.fromiter((r[1] for r in rows), dtype=np.int64, count=len(rows)), lengths)
    for epoch in np.unique(epochs[epochs != snap.epoch]):
        at = epochs == epoch
        moved = store._forward(int(epoch), snap.epoch) if epoch < snap.epoch else None
        if moved is None:
            row[at] = -1
        else:
            row[at] = np.where(row[at] < len(moved), moved[np.minimum(row[at], len(moved) - 1)], -1)
    # A doc whose rows did not all survive (its holder was forgotten before a compaction)
    # is unvectored until embed_missing maps it again: complete docs only.
    lost = np.unique(doc[(row < 0) | (row >= snap.matrix.shape[0])])
    keep = ~np.isin(doc, lost)
    return Layout(doc=doc[keep], ord=ords[keep], row=row[keep])


def vector_top(snap: Snapshot, lay: Layout, query: np.ndarray, k: int, among: np.ndarray | None):
    """Layout positions of the ``k`` best chunks (cosine, then canonical order), and their scores."""
    picked = np.arange(len(lay.doc)) if among is None else np.flatnonzero(np.isin(lay.doc, among))
    if len(picked) <= _GATHER_SHARE * snap.matrix.shape[0]:
        scores = snap.matrix[lay.row[picked]] @ query
    else:
        scores = (snap.matrix @ query)[lay.row[picked]]
    top = _top_k(scores, k)
    return picked[top], scores[top]


def embed_missing(index: Index, store: VectorStore, *, max_texts: int | None = None) -> Coverage:
    if max_texts is not None and max_texts < 0:
        raise ValueError(f"max_texts must be at least 0, got {max_texts}")
    conn = index.conn
    assert index.holder is not None
    store._register(index.holder)
    current = store._rows_for(())[0]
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
        if maps:
            conn.executemany(
                "INSERT OR REPLACE INTO searchidx_vrows (doc, space, epoch, rows) VALUES (?, ?, ?, ?)", maps
            )
            index._bump()  # per batch: a run an outage stops part way has still changed what doc_vectors reads
    vectored = conn.execute("SELECT COUNT(*) FROM searchidx_vrows WHERE space = ?", (store.space,)).fetchone()[0]
    docs = conn.execute("SELECT COUNT(*) FROM searchidx_docs").fetchone()[0]
    return Coverage(docs=docs, vectored=vectored, embedded=embedded, reused=len(reused))


def coverage(index: Index, store: VectorStore) -> Coverage:
    if not index.present:
        return Coverage(docs=0, vectored=0, embedded=0, reused=0)
    with reading(index.conn):
        docs = index.conn.execute("SELECT COUNT(*) FROM searchidx_docs").fetchone()[0]
        snap = store._snapshot()
        vectored = 0 if snap is None else len(np.unique(layout(index, store, snap).doc))
    return Coverage(docs=docs, vectored=vectored, embedded=0, reused=0)


_MEAN_BLOCK = 1024


def doc_vectors(
    index: Index, store: VectorStore, docs: Collection[str] | None = None, *, kinds: Collection[str] | None = None
) -> DocVectors:
    """Each doc's mean vector: the mean of its chunks of ``kinds`` (of all its chunks when it has none
    of them, or when ``kinds`` is None), normalised, float32. ``chunks`` counts all its vectored
    chunks. Docs with no vectors are absent. The block arithmetic follows siftd's
    ``storage/embeddings.py::conversation_vectors`` at 692be278.
    """
    empty = DocVectors([], np.empty((0, 0), dtype=np.float32), np.empty(0, dtype=np.int64))
    if not index.present:
        return empty
    with reading(index.conn):
        snap = store._snapshot()
        return empty if snap is None else _doc_vectors(index, store, snap, docs, kinds)


def _doc_vectors(
    index: Index, store: VectorStore, snap: Snapshot, docs: Collection[str] | None, kinds: Collection[str] | None
) -> DocVectors:
    lay = layout(index, store, snap)
    among = scope_ords(index.conn, docs)
    picked = np.arange(len(lay.doc)) if among is None else np.flatnonzero(np.isin(lay.doc, among))
    doc, row = lay.doc[picked], lay.row[picked]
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
        typed = np.isin((doc << 32) | lay.ord[picked], np.array(keys, dtype=np.int64))
    owners, starts, counts = np.unique(doc, return_index=True, return_counts=True)
    order = np.argsort(starts, kind="stable")  # keep canonical (doc-name) order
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
