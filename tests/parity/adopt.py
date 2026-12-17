from __future__ import annotations

import json
import sqlite3
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import ftsvec
from ftsvec.keys import chunk_key

SIDECAR_HEADER = 48
SIDECAR_ROW = np.dtype([("rowid", "<i8"), ("id", "S32")])


class StoredVectors:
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
    chunk_at: dict[str, tuple[str, int]]
    vectors: dict[str, np.ndarray]
    covers: dict[tuple[str, str], list[int]]
    unit_of: dict[tuple[str, str], int]
    reassigned: dict[str, str]
    sidecar_rows_checked: int


def _ro(path: Path, *, immutable: bool = False) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{path}?mode=ro{'&immutable=1' if immutable else ''}", uri=True)


def adopt(siftd_db: Path, embed_db: Path, index_db: Path, store_root: Path) -> Adopted:
    econ = _ro(embed_db)
    meta = dict(econ.execute("SELECT key, value FROM index_meta"))
    embedder = StoredVectors(f"{meta['backend']}|{meta['model']}|{meta['dimension']}")
    store = ftsvec.VectorStore(store_root, embedder)

    chunks: dict[str, list[ftsvec.Chunk]] = defaultdict(list)
    chunk_at: dict[str, tuple[str, int]] = {}
    covers: dict[tuple[str, str], list[int]] = {}
    texts, blobs, rowids, ids = [], [], [], []
    for rowid, cid, conv, kind, text, blob, source_ids in econ.execute(
        "SELECT rowid, id, conversation_id, chunk_type, text, embedding, source_ids FROM chunks"
        " WHERE embedding IS NOT NULL ORDER BY rowid"
    ):
        anchors = tuple(json.loads(source_ids or "[]"))
        for anchor in anchors:
            covers.setdefault((conv, anchor), []).append(len(chunks[conv]))
        chunk_at[cid] = (conv, len(chunks[conv]))
        chunks[conv].append(ftsvec.Chunk(text, anchors, kind))
        texts.append(text)
        blobs.append(blob)
        rowids.append(rowid)
        ids.append(cid)
    econ.close()
    unnormalized = np.frombuffer(b"".join(blobs), dtype=np.float32).reshape(len(blobs), int(meta["dimension"]))
    for i in range(0, len(texts), 4096):
        store.add(texts[i : i + 4096], unnormalized[i : i + 4096])
    keys = [chunk_key(t) for t in texts]
    first: dict[bytes, int] = {}
    reassigned: dict[str, str] = {}
    for i, key in enumerate(keys):
        if first.setdefault(key, i) != i and not np.array_equal(unnormalized[first[key]], unnormalized[i]):
            reassigned[ids[i]] = ids[first[key]]
    sidecar_rows_checked = _check_sidecar(embed_db, store, keys, rowids, ids, reassigned)

    sconn = _ro(siftd_db, immutable=True)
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
    coverage = ix.embed_missing(store)
    conn.commit()
    unit_of: dict[tuple[str, str], int] = {}
    for unit, doc, anchor in conn.execute(
        "SELECT u.id, d.doc, u.anchor FROM searchidx_units u JOIN searchidx_docs d ON d.ord = u.doc ORDER BY u.id"
    ):
        unit_of.setdefault((doc, anchor), unit)
    return Adopted(
        index=ix,
        store=store,
        embedder=embedder,
        coverage=coverage,
        chunk_at=chunk_at,
        vectors=dict(zip(ids, unnormalized, strict=True)),
        covers=covers,
        unit_of=unit_of,
        reassigned=reassigned,
        sidecar_rows_checked=sidecar_rows_checked,
    )


def _check_sidecar(embed_db: Path, store: ftsvec.VectorStore, keys, rowids, ids, reassigned) -> int:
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
