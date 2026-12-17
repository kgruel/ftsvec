from __future__ import annotations

import json
import os
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
from siftd.api.search import (
    _RRF_LAMBDA,
    _RRF_POOL,
    _build_vector_list,
    fts5_search_content,
    hybrid_search,
    open_embeddings_db,
    search_similar,
)
from siftd.search import MAX_MMR_CANDIDATES, resolve_candidates
from siftd.storage.fts import fts5_recall_details
from siftd.storage.sqlite import open_database


class StoredVector:
    def __init__(self, name: str, model: str, dimension: int, vector: list[float]) -> None:
        self.name, self.model, self.dimension = name, model, dimension
        self.vector = vector

    def embed_query(self, text: str) -> list[float]:
        return self.vector


def _chunk(r) -> dict:
    breakdown = r.breakdown
    return {
        "conversation_id": r.conversation_id,
        "score": float(r.score),
        "chunk_id": r.chunk_id,
        "chunk_type": r.chunk_type,
        "source_ids": list(r.source_ids or []),
        "event_id": r.event_id,
        "match_event_id": r.match_event_id,
        "vector_rank": getattr(breakdown, "vector_rank", None),
        "keyword_rank": getattr(breakdown, "keyword_rank", None),
    }


def main(job_path: str, out_path: str) -> None:
    job = json.loads(Path(job_path).read_text())
    db = Path(job["siftd_db"])
    embed_db = Path(job["embed_db"])
    econn = sqlite3.connect(f"file:{embed_db}?mode=ro", uri=True)
    meta = dict(econn.execute("SELECT key, value FROM index_meta"))
    blobs = {}
    for q in job["queries"]:
        row = econn.execute("SELECT embedding FROM chunks WHERE id = ?", (q["vector_of"],)).fetchone()
        blobs[q["vector_of"]] = np.frombuffer(row[0], dtype=np.float32).tolist()
    econn.close()

    out = []
    for q in job["queries"]:
        vec = blobs[q["vector_of"]]
        backend = StoredVector(meta["backend"], meta["model"], int(meta["dimension"]), vec)
        for fusion in job["fusions"]:
            os.environ["SIFTD_HYBRID_STRATEGY"] = fusion
            timings = []
            for _ in range(3):
                t0 = time.perf_counter()
                results = hybrid_search(
                    q["q"],
                    db_path=db,
                    embed_db=embed_db,
                    n=q["n"],
                    mode="hybrid",
                    exclude_active=False,
                    include_derivative=True,
                    workspace=q.get("workspace"),
                    embed_backend=backend,
                )
                timings.append(time.perf_counter() - t0)
            elapsed = min(timings)
            record = {
                "id": q["id"],
                "fusion": fusion,
                "ms": elapsed * 1000,
                "results": [_chunk(r) for r in results],
            }
            record["inputs"] = _inputs(q, fusion, vec, db, embed_db)
            out.append(record)
    Path(out_path).write_text(json.dumps(out))


def _inputs(q: dict, fusion: str, vec: list[float], db: Path, embed_db: Path) -> dict:
    """Mirrors siftd's ``api/search.py::_narrow_then_rank`` narrowing and ``hybrid_search`` scoping."""
    scope = resolve_candidates(db, workspace=q.get("workspace"), exclude_active=False, include_derivative=True)
    conn = open_database(db, read_only=True)
    econn = open_embeddings_db(embed_db, read_only=True)
    try:
        n = q["n"]
        if fusion == "narrow":
            recall = fts5_recall_details(conn, q["q"], limit=40)
            narrowed = scope
            if recall.conversation_ids:
                found = set(recall.conversation_ids)
                narrowed = found if scope is None else (found & scope or scope)
            pool = search_similar(econn, vec, limit=3 * n, conversation_ids=narrowed)
            within, tied = _recall_within(conn, recall.fts_query, scope, max(40, n))
            base = set(within) or scope
            first_pool = search_similar(econn, vec, limit=3 * n, conversation_ids=base)
            first = _build_vector_list(econn, vec, base, search_limit=3 * n, mmr_limit=n, **_VECTOR_ARGS, db_path=db)
            depth = 3 * n
            while True:
                deep = search_similar(econn, vec, limit=depth, conversation_ids=base)
                if len({r["conversation_id"] for r in deep}) >= n or len(deep) < depth:
                    break
                depth *= 4
            return {
                "scope": None if scope is None else sorted(scope),
                "recall": recall.conversation_ids,
                "mode": recall.mode,
                "narrowed": None if narrowed is None else sorted(narrowed),
                "pool": _rows(pool),
                "within": within,
                "tied_at_cut": tied,
                "first_pool": _rows(first_pool),
                "first": _rows(first),
                "deep": _rows(deep),
                "deep_depth": depth,
            }
        vector = _build_vector_list(
            econn,
            vec,
            scope,
            search_limit=_RRF_POOL,
            mmr_limit=_RRF_POOL,
            **(_VECTOR_ARGS | {"lambda_": _RRF_LAMBDA}),
            db_path=db,
        )
        deep = {}
        for depth in (max(_RRF_POOL, 3 * n) * 4**k for k in range(3)):
            lists = (
                _rows(search_similar(econn, vec, limit=depth, conversation_ids=scope)),
                _keyword(conn, q, depth, scope),
            )
            deep[depth] = lists
            if len(lists[0]) < depth and len(lists[1]) < depth:
                break
        return {
            "scope": None if scope is None else sorted(scope),
            "vector": _rows(vector),
            "keyword": _keyword(conn, q, max(_RRF_POOL, n), scope),
            "deep": deep,
        }
    finally:
        conn.close()
        econn.close()


_VECTOR_ARGS = {
    "use_mmr": True,
    "lambda_": 0.7,
    "mmr_cap": MAX_MMR_CANDIDATES,
    "recency": False,
    "recency_half_life": 30.0,
    "recency_max_boost": 1.15,
}


def _rows(results: list[dict]) -> list:
    return [[r["chunk_id"], r["conversation_id"], float(r["score"])] for r in results]


def _keyword(conn, q: dict, depth: int, scope: set[str] | None) -> list:
    hits = fts5_search_content(conn, q["q"], limit=depth, conversation_ids=scope)
    return [
        [h["conversation_id"], h["event_id"], float(h["rank"])]
        for h in hits
        if scope is None or h["conversation_id"] in scope
    ]


def _recall_within(conn, fts_query: str | None, scope: set[str] | None, want: int) -> tuple[list[str], list[str]]:
    if fts_query is None:
        return [], []
    best: dict[str, float] = {}
    cut = None
    rows = conn.execute(
        "SELECT conversation_id, rank FROM content_fts WHERE content_fts MATCH ? ORDER BY rank", (fts_query,)
    )
    for cid, rank in rows:
        if scope is not None and cid not in scope:
            continue
        if cut is not None and rank > cut:
            break
        if cid not in best:
            best[cid] = rank
            if len(best) == want:
                cut = rank
    tied = sorted(c for c, r in best.items() if r == cut) if cut is not None else []
    return list(best)[:want], tied


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
