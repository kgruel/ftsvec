"""Adopt a siftd database and its embeddings index into a library index, re-embedding nothing.

A prototype of the step siftd's adoption would run once. It reads siftd's own
tables with plain SQL (no siftd import), read-only:

- units: ``content_fts`` rows of each conversation in rowid order (siftd's
  chronological order), one ``Unit(event_id, text)`` each. A response holding a
  thinking and a text block gives two units with one anchor.
- chunks: ``embeddings.db`` ``chunks`` of each conversation in rowid order, as
  ``Chunk(text, source_ids, chunk_type)``.
- vectors: the stored ``embedding`` blobs, added to the store as they are. The
  store normalizes them exactly as siftd's loader does, so the store's matrix is
  bit-identical to the one siftd scores. That is checked against siftd's own
  ``embeddings.vectors.f32`` sidecar, which holds the normalized rows. (Adopting
  from the sidecar instead would normalize twice, which moves about one row in
  twenty by a unit in the last place.)

Every chunk text then has a vector, so ``embed_missing`` maps every doc with zero
embed calls; an embedder that refuses document calls proves it.
"""

from __future__ import annotations

import json
import sqlite3
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import ftsvec
from ftsvec.keys import chunk_key

SIDECAR_HEADER = 48
SIDECAR_ROW = np.dtype([("rowid", "<i8"), ("id", "S32")])


class StoredVectors:
    """The parity embedder: no model. A search's query vector is set before it runs."""

    def __init__(self, identity: str) -> None:
        self.identity = identity
        self.query: np.ndarray | None = None

    def embed(self, texts: Sequence[str], role: ftsvec.Role) -> np.ndarray:
        if role == "document":
            raise AssertionError(f"adoption asked to embed {len(texts)} document texts")
        assert self.query is not None and len(texts) == 1
        return self.query[None, :]


@dataclass
class Adopted:
    index: ftsvec.Index
    store: ftsvec.VectorStore
    embedder: StoredVectors
    coverage: ftsvec.Coverage
    #: chunk id -> (conversation id, chunk ord within it)
    chunk_at: dict[str, tuple[str, int]] = field(default_factory=dict)
    #: chunk id -> siftd's stored (raw) vector
    vectors: dict[str, np.ndarray] = field(default_factory=dict)
    #: (conversation id, event id) -> the ords of the conversation's chunks covering it
    covers: dict[tuple[str, str], list[int]] = field(default_factory=dict)
    #: (conversation id, event id) -> the library unit id of its first unit
    unit_of: dict[tuple[str, str], int] = field(default_factory=dict)
    #: chunk id -> the chunk whose vector the store keeps for its text, for chunks whose
    #: text came earlier with a different stored vector. The store keys a vector on its
    #: text (content addressing), so these chunks score by the earlier chunk's vector.
    reassigned: dict[str, str] = field(default_factory=dict)
    sidecar_rows_checked: int = 0


def _ro(path: Path, *, immutable: bool = False) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{path}?mode=ro{'&immutable=1' if immutable else ''}", uri=True)


def adopt(siftd_db: Path, embed_db: Path, index_db: Path, store_root: Path) -> Adopted:
    econ = _ro(embed_db)
    meta = dict(econ.execute("SELECT key, value FROM index_meta"))
    embedder = StoredVectors(f"{meta['backend']}|{meta['model']}|{meta['dimension']}")
    store = ftsvec.VectorStore(store_root, embedder)
    adopted = Adopted(None, store, embedder, None)  # type: ignore[arg-type]

    chunks: dict[str, list[ftsvec.Chunk]] = defaultdict(list)
    texts, blobs, rowids, ids = [], [], [], []
    for rowid, cid, conv, kind, text, blob, source_ids in econ.execute(
        "SELECT rowid, id, conversation_id, chunk_type, text, embedding, source_ids FROM chunks"
        " WHERE embedding IS NOT NULL ORDER BY rowid"
    ):
        anchors = tuple(json.loads(source_ids or "[]"))
        for anchor in anchors:
            adopted.covers.setdefault((conv, anchor), []).append(len(chunks[conv]))
        adopted.chunk_at[cid] = (conv, len(chunks[conv]))
        chunks[conv].append(ftsvec.Chunk(text, anchors, kind))
        texts.append(text)
        blobs.append(blob)
        rowids.append(rowid)
        ids.append(cid)
    econ.close()
    matrix = np.frombuffer(b"".join(blobs), dtype=np.float32).reshape(len(blobs), int(meta["dimension"]))
    adopted.vectors = dict(zip(ids, matrix, strict=True))
    for i in range(0, len(texts), 4096):
        store.add(texts[i : i + 4096], matrix[i : i + 4096])
    keys = [chunk_key(t) for t in texts]
    first: dict[bytes, int] = {}
    for i, key in enumerate(keys):
        if first.setdefault(key, i) != i and not np.array_equal(matrix[first[key]], matrix[i]):
            adopted.reassigned[ids[i]] = ids[first[key]]
    adopted.sidecar_rows_checked = _check_sidecar(embed_db, store, keys, rowids, ids, adopted.reassigned)

    sconn = _ro(siftd_db, immutable=True)  # a frozen snapshot: nothing changes it
    units: dict[str, list[ftsvec.Unit]] = defaultdict(list)
    for conv, event, text in sconn.execute(
        "SELECT conversation_id, event_id, text_content FROM content_fts ORDER BY rowid"
    ):
        units[conv].append(ftsvec.Unit(event, text))
    sconn.close()

    conn = sqlite3.connect(index_db)
    ix = ftsvec.Index.ensure_schema(conn)
    for doc in sorted(set(units) | set(chunks)):
        ix.put(doc, units.get(doc, []), chunks.get(doc, []))
    adopted.coverage = ix.embed_missing(store)
    conn.commit()
    adopted.index = ix
    for unit, doc, anchor in conn.execute(
        "SELECT u.id, d.doc, u.anchor FROM searchidx_units u JOIN searchidx_docs d ON d.ord = u.doc ORDER BY u.id"
    ):
        adopted.unit_of.setdefault((doc, anchor), unit)
    return adopted


def _check_sidecar(embed_db: Path, store: ftsvec.VectorStore, keys, rowids, ids, reassigned) -> int:
    """Each chunk's row in siftd's sidecar equals the store's row for its text, bit for bit.

    Returns how many rows were compared (every chunk but the reassigned ones).
    """
    snap = store._snapshot()
    assert snap is not None
    side = np.memmap(embed_db.with_name(f"{embed_db.stem}.vectors.f32"), dtype="<f4", mode="r", offset=SIDECAR_HEADER)
    side = side.reshape(-1, snap.dim)
    rows = np.memmap(embed_db.with_name(f"{embed_db.stem}.vectors.rows"), dtype=SIDECAR_ROW, mode="r", offset=48)
    pos = np.searchsorted(rows["rowid"], np.asarray(rowids, dtype=np.int64))
    assert np.array_equal(rows["id"][pos], np.array([i.encode() for i in ids], dtype="S32"))
    _epoch, at = store._rows_for(set(keys))
    keep = np.array([cid not in reassigned for cid in ids])
    store_rows = np.array([at[k] for k in keys], dtype=np.int64)
    assert np.array_equal(np.asarray(snap.matrix[store_rows[keep]]), np.asarray(side[pos[keep]]))
    return int(keep.sum())
