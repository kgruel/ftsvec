"""Ranking: the canonical top-k, MMR for ``narrow``, reciprocal-rank fusion for ``rrf``.

The constants are benchmark results, not knobs. ``_top_k`` breaks ties on the
row index, and callers lay rows out in canonical ``(doc, chunk ord)`` order so that
the tie-break never depends on insertion history. ``mmr`` is a vectorized
maximal-marginal-relevance loop, and ``rrf`` fuses plain ``(doc, ...)`` tuples.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

# Provenance: _top_k is lifted verbatim from siftd src/siftd/storage/embeddings.py at 692be278.
# mmr is siftd's search.py::mmr_rerank vectorized, and rrf is its api/search.py::_fuse_hybrid
# over plain tuples. The constants below are siftd's bench results.
RECALL = 40  # narrow: keyword docs that bound the vector search (siftd presets.py NARROW_RECALL_DEFAULT)
LAMBDA = 0.7  # narrow: MMR relevance weight (lambda=1 cost 0.034-0.042 composite in siftd's bench)
POOL = 300  # rrf: depth of each ranked list (siftd api/search.py _RRF_POOL)
K_KW = 20  # rrf: keyword-list damping (_RRF_K_KW)
K_VEC = 20  # rrf: vector-list damping (_RRF_K_VEC)
W_KW = 1.0  # rrf: keyword-list weight (_RRF_W_KW)
OR_BELOW = 10  # keyword: fall back to OR when AND finds fewer docs (siftd fts.py min_and_hits)


def _top_k(scores: np.ndarray, limit: int) -> np.ndarray:
    """Indices of the top ``limit`` scored rows, ordered ``(-score, row index)``.

    Canonical so that every scope path agrees: the winners are exactly "the
    ``limit`` highest scores, ties broken by ascending row index". ``argpartition``
    alone does not give that — it is unstable at the k-th value, so two candidate
    arrays holding the same scores in different order (a gather and a full-matrix
    mask) could keep different members of a tie group. The partition still does
    the O(n) work; only the boundary group is expanded and stably re-sorted.

    Masked rows (``-inf``; a cosine never is) are never returned, in either
    branch: a limit larger than the number of unmasked rows means *all* unmasked
    rows, not "the k-th value is a mask boundary" (that bug returned nothing).
    """
    n = len(scores)
    k = min(limit, n)
    if k <= 0:
        return np.empty(0, dtype=np.intp)
    if n <= k:
        order = np.argsort(-scores, kind="stable")
        return order[scores[order] > float("-inf")]
    partitioned = np.argpartition(-scores, k)[:k]
    kth = scores[partitioned].min()
    if kth == float("-inf"):
        # Fewer than k unmasked rows: keep every one of them, canonically.
        pool = np.flatnonzero(scores > float("-inf"))
    else:
        # Rows above the boundary (all must be kept) plus the whole tie group at
        # it, in ascending row order; the stable sort then decides only within the
        # group.
        pool = np.concatenate([np.flatnonzero(scores > kth), np.flatnonzero(scores == kth)])
        pool.sort()
    return pool[np.argsort(-scores[pool], kind="stable")][:k]


def mmr(
    scores: np.ndarray,
    vectors: np.ndarray,
    docs: np.ndarray,
    want: int,
    lam: float = LAMBDA,
    replay: Sequence[int] = (),
) -> tuple[list[tuple[int, float]], list[int]]:
    """Greedy MMR over a candidate pool until ``want`` distinct docs are chosen.

    A candidate whose doc is already chosen carries penalty 1.0; any other carries
    its largest cosine to anything chosen so far (never below 0). For the first
    ``want`` selections, the whole horizon, such duplicates are still chosen in
    turn and shape later penalties; only a doc's first pick is
    returned. After that only candidates of new docs remain, so the loop runs at most
    ``2 * want`` times however crowded the pool. Ties go to the earliest candidate.
    The arithmetic is float32.

    ``replay`` is a selection order to take first, as given: a deeper pool continues
    where a shallower one ran out, so deepening only ever appends. Returns
    ``(candidate index, MMR score at selection)`` per doc, and the whole selection order.
    """
    m = len(scores)
    relevance = np.float32(lam) * scores.astype(np.float32)
    penalty = np.zeros(m, dtype=np.float32)
    remaining = np.ones(m, dtype=bool)
    _uniq, doc_of = np.unique(docs, return_inverse=True)
    taken = np.zeros(len(_uniq), dtype=bool)
    out: list[tuple[int, float]] = []
    order: list[int] = []
    while len(out) < want:
        if len(order) >= want:  # past the horizon: new docs only
            remaining &= ~taken[doc_of]
        if not remaining.any():
            break
        effective = np.where(taken[doc_of], 1.0, penalty.astype(np.float64))
        score = relevance - ((1 - lam) * effective).astype(np.float32)
        score[~remaining] = -np.inf
        best = replay[len(order)] if len(order) < len(replay) else int(np.argmax(score))
        if not taken[doc_of[best]]:
            out.append((best, float(score[best])))
            taken[doc_of[best]] = True
        remaining[best] = False
        order.append(best)
        if len(order) < want:
            np.maximum(penalty, vectors @ vectors[best], out=penalty)
        else:  # the pool is mostly spent: update only what can still be chosen
            alive = np.flatnonzero(remaining & ~taken[doc_of])
            penalty[alive] = np.maximum(penalty[alive], vectors[alive] @ vectors[best])
    return out, order


@dataclass
class Item:
    """One member of the fusion universe: a chunk, or a keyword unit no chunk covers."""

    doc: int
    chunk: int | None
    unit: int | None = None
    anchor: str | None = None
    vector_rank: int | None = None
    keyword_rank: int | None = None

    def fused(self) -> float:
        fused = 0.0
        if self.vector_rank is not None:
            fused += 1.0 / (K_VEC + self.vector_rank)
        if self.keyword_rank is not None:
            fused += W_KW / (K_KW + self.keyword_rank)
        return fused


def rrf(
    vector: Sequence[tuple[int, int]],
    keyword: Sequence[tuple[int, int, str]],
    covering: Callable[[int, str], Sequence[int]],
    name: Callable[[int], str],
    want: int,
) -> list[Item]:
    """Fuse ``vector`` ``(doc, chunk)`` and ``keyword`` ``(doc, unit, anchor)`` lists, best first.

    A keyword unit lends its rank to every chunk of its doc whose anchors include its
    anchor; a unit no chunk covers enters on its own, one entrant per (doc, anchor).
    The fused order is ``-score``, then doc, then chunks before entrants, then chunk
    ord or unit. The best item of each doc stands for it; returns ``want`` docs.
    """
    items: dict[tuple, Item] = {}
    for rank, (doc, chunk) in enumerate(vector, 1):
        items[(doc, 0, chunk)] = Item(doc, chunk, vector_rank=rank)
    for rank, (doc, unit, anchor) in enumerate(keyword, 1):
        chunks = covering(doc, anchor)
        for chunk in chunks:
            item = items.setdefault((doc, 0, chunk), Item(doc, chunk))
            if item.keyword_rank is None or rank < item.keyword_rank:
                item.keyword_rank, item.unit, item.anchor = rank, unit, anchor
        if not chunks:
            items.setdefault((doc, 1, anchor), Item(doc, None, unit, anchor, keyword_rank=rank))
    ordered = sorted(
        items.values(),
        key=lambda it: (-it.fused(), name(it.doc), it.chunk is None, it.chunk if it.chunk is not None else it.unit),
    )
    out: list[Item] = []
    seen: set[int] = set()
    for item in ordered:
        if item.doc not in seen:
            seen.add(item.doc)
            out.append(item)
            if len(out) == want:
                break
    return out
