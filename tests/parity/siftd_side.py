"""The siftd side of the parity lane. Runs under a Python with siftd installed.

Usage: ``python -I siftd_side.py <job.json> <out.json>``.

The job names siftd's database, an embeddings index (a copy), and the queries.
Each query is a keyword string plus the id of a stored chunk whose vector is the
query vector: there is no embedder here, so siftd's search is called below it, with
a backend whose ``embed_query`` returns that stored vector. Nothing is written
anywhere but ``out.json``.

For every query and fusion it records siftd's engine result (``hybrid_search``)
and the inputs that result was computed from, so the library side can replay
siftd's lists through its own fusion code and say exactly where a difference
comes from:

- narrow: the keyword recall (ordered conversation ids and mode) and the vector
  pool (``search_similar`` over the narrowed set, in siftd's order);
- rrf: the 300-deep vector list and the keyword list.

Where the library departs from siftd by design (its recall is taken within the
scope and is ``max(40, n)`` wide; it continues past siftd's list until it holds
``n`` docs), this side also computes, from siftd's own tables and functions, what
the library's rule should give, so the judge never takes the library's word for it:

- narrow: the recall under the library's rule (``within``, plus the conversations
  tied at its cut), siftd's own narrow engine over that set (``first``, from the
  pool ``first_pool``), and ``search_similar`` over it deepened fourfold until it
  covers ``n`` conversations (``deep``);
- rrf: both lists at depths 300, 1,200 and 4,800 (``deep``), cut short once both
  lists run out.
"""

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
    """An embedding backend whose query vector is a stored chunk's vector."""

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
            for _ in range(3):  # best of three, as the library side is timed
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
    """The lists siftd's engine fused for this query, recomputed by the same functions.

    The narrowing mirrors ``api/search.py::_narrow_then_rank`` and the scoping
    ``hybrid_search``; the library side replays these lists through its own fusion
    and must reproduce siftd's result, which also checks this reconstruction.
    """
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
    """The library's recall rule on siftd's own FTS table: conversations in scope ordered by
    their best row's rank, the first ``want`` of them, and every conversation whose best rank
    equals the last one's (either side may take any of those at the cut). siftd chose the
    query form (AND, or its OR fallback); the library's rule for that is the same."""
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
