"""``search``, ``matches`` and ``match_units``: keyword search, vector search, and their fusion."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Collection
from dataclasses import dataclass
from itertools import chain, islice

import numpy as np

from ftsvec import query as grammar
from ftsvec.index import Index, reading
from ftsvec.rank import OR_BELOW, POOL, RECALL, mmr, rrf
from ftsvec.store import VectorStore
from ftsvec.types import EmbedderUnavailable, Fusion, Hit, Remainder, Via
from ftsvec.vectors import resolved, scope_ords, vector_top

_SNIPPET_TOKENS = 64
#: Sentinel candidates for snippet(): C0 controls, then the private use areas. The
#: first three that occur in none of the snippeted texts are used, so a literal
#: ">>>" in a transcript can never be mistaken for a mark. Texts holding every
#: candidate get snippets without marks (a one-character mark never equals "").
_SENTINELS = (range(1, 9), range(14, 32), range(0xE000, 0xF900), range(0xF0000, 0xFFFFE))


@dataclass(frozen=True)
class _KeywordDoc:
    doc: int
    unit: int
    anchor: str
    rank: float


@dataclass
class _Pick:
    doc: int
    score: float
    via: frozenset[Via]
    chunk: int | None = None
    unit: int | None = None
    anchor: str | None = None
    cosine: float | None = None


def _via(vector: bool, keyword: bool) -> frozenset[Via]:
    parts: list[Via] = []
    if vector:
        parts.append("vector")
    if keyword:
        parts.append("keyword")
    return frozenset(parts)


def _in(column: str, among: np.ndarray | None) -> tuple[str, tuple]:
    if among is None:
        return "", ()
    return f" AND {column} IN (SELECT value FROM json_each(?))", (json.dumps(among.tolist()),)


def _unit_hits(conn: sqlite3.Connection, match: str, among: np.ndarray | None, limit: int) -> list[tuple]:
    """``(unit, doc, anchor, rank)`` best first; ties by doc name then unit order."""
    clause, params = _in("u.doc", among)
    return conn.execute(
        "SELECT u.id, u.doc, u.anchor, searchidx_fts.rank FROM searchidx_fts"
        " CROSS JOIN searchidx_units u ON u.id = searchidx_fts.rowid"
        " CROSS JOIN searchidx_docs d ON d.ord = u.doc"
        f" WHERE searchidx_fts MATCH ?{clause} ORDER BY searchidx_fts.rank, d.doc, u.id LIMIT ?",
        (match, *params, limit),
    ).fetchall()


def _doc_recall(conn: sqlite3.Connection, match: str, among: np.ndarray | None, want: int) -> list[_KeywordDoc]:
    """The ``want`` best docs by their best unit, paging (as siftd's recall does) until enough."""
    page = max(want * 4, 50)
    while True:
        rows = _unit_hits(conn, match, among, page)
        seen: dict[int, _KeywordDoc] = {}
        for unit, doc, anchor, rank in rows:
            if doc not in seen:
                seen[doc] = _KeywordDoc(doc, unit, anchor, rank)
                if len(seen) == want:
                    return list(seen.values())
        if len(rows) < page:
            return list(seen.values())
        page *= 4


def _keyword_docs(conn, q: str, among: np.ndarray | None, want: int) -> tuple[list[_KeywordDoc], str | None, bool]:
    """AND first; OR when AND finds fewer than 10 docs in the whole index. Returns (docs, match used, or_fallback).

    Which form runs is decided on the whole index, never on the scope or on how many
    docs were asked for, so narrowing a scope can never turn an AND search into a
    broader OR one, and a search's first hits do not change with ``n``.
    """
    every = grammar.parse_query(q)
    if every is None:
        return [], None, False
    docs = _doc_recall(conn, every, among, want)
    anyof = grammar.any_form(q)
    if anyof is None or anyof == every or len(docs) >= OR_BELOW:
        return docs, every, False
    if (among is not None or want < OR_BELOW) and len(_doc_recall(conn, every, None, OR_BELOW)) >= OR_BELOW:
        return docs, every, False
    return _doc_recall(conn, anyof, among, want), anyof, True


# Lifted verbatim from siftd src/siftd/api/search.py at 692be278.
def _normalize_fts_score(rank: float) -> float:
    """Map a bm25 rank to a bounded (0,1) score, monotone-increasing with quality.

    FTS5 ranks are negative and more-negative = better; ``abs(rank)/(1+abs(rank))``
    is bounded and rises with ``|rank|``, so the best (most-negative) hit carries
    the max score. This inverts v1's ``1/(1+abs(rank))``, which ranked the weakest
    match highest."""
    a = abs(rank)
    return a / (1.0 + a)


def _snippets(conn, match: str | None, units: list[int]) -> dict[int, tuple[str, tuple[tuple[int, int], ...]]]:
    """Each unit's snippet as plain text plus ``(start, end)`` character offsets of its marks."""
    if not units or match is None:
        return {}
    ids = json.dumps(sorted(set(units)))
    used: set[str] = set()
    for (text,) in conn.execute(
        "SELECT text FROM searchidx_units WHERE id IN (SELECT value FROM json_each(?))", (ids,)
    ):
        used.update(text)
    free = list(islice((c for c in map(chr, chain.from_iterable(_SENTINELS)) if c not in used), 3))
    opener, closer, elided = free if len(free) == 3 else ("", "", "...")  # every sentinel in use: no marks
    rows = conn.execute(
        "SELECT rowid, snippet(searchidx_fts, 0, ?, ?, ?, ?) FROM searchidx_fts"
        " WHERE searchidx_fts MATCH ? AND rowid IN (SELECT value FROM json_each(?))",
        (opener, closer, elided, _SNIPPET_TOKENS, match, ids),
    ).fetchall()
    out = {}
    for unit, raw in rows:
        text: list[str] = []
        marks: list[tuple[int, int]] = []
        pos, start = 0, 0
        for ch in raw:
            if ch == opener:
                start = pos
            elif ch == closer:
                marks.append((start, pos))
            elif ch == elided:
                text.append("...")
                pos += 3
            else:
                text.append(ch)
                pos += 1
        out[unit] = ("".join(text), tuple(marks))
    return out


def _covered_unit(conn, match: str | None, doc: int, anchors: tuple[str, ...]) -> tuple[int | None, str | None]:
    """The best matching unit of ``doc`` among those a chunk covers, as ``(unit, anchor)``.

    A narrow hit pairs the doc's best keyword unit with the chunk MMR chose, and in a
    long doc they can be different turns. A hit's anchor is always one of its
    chunk's anchors, so the unit is taken from what the chunk covers; ``(None,
    None)`` when it covers none that matches (the hit then shows the chunk).
    """
    if match is None:
        return None, None
    lo, hi = conn.execute("SELECT MIN(id), MAX(id) FROM searchidx_units WHERE doc = ?", (doc,)).fetchone()
    row = conn.execute(
        "SELECT u.id, u.anchor FROM searchidx_fts CROSS JOIN searchidx_units u ON u.id = searchidx_fts.rowid"
        " WHERE searchidx_fts MATCH ? AND searchidx_fts.rowid BETWEEN ? AND ? AND u.doc = ?"
        " AND u.anchor IN (SELECT value FROM json_each(?)) ORDER BY searchidx_fts.rank, u.id LIMIT 1",
        (match, lo, hi, doc, json.dumps(anchors)),
    ).fetchone()
    return (row[0], row[1]) if row else (None, None)


def _hits(conn, picks: list[_Pick], match: str | None) -> list[Hit]:
    docs = json.dumps(sorted({p.doc for p in picks}))
    names = dict(
        conn.execute("SELECT ord, doc FROM searchidx_docs WHERE ord IN (SELECT value FROM json_each(?))", (docs,))
    )
    chunks = {}
    for p in picks:
        if p.chunk is not None:
            anchors, kind, text = conn.execute(
                "SELECT anchors, kind, text FROM searchidx_chunks WHERE doc = ? AND ord = ?", (p.doc, p.chunk)
            ).fetchone()
            chunks[(p.doc, p.chunk)] = (tuple(json.loads(anchors)), kind, text)
            if p.anchor is not None and p.anchor not in chunks[(p.doc, p.chunk)][0]:
                p.unit, p.anchor = _covered_unit(conn, match, p.doc, chunks[(p.doc, p.chunk)][0])
    snippets = _snippets(conn, match, [p.unit for p in picks if p.unit is not None])
    out = []
    for p in picks:
        anchors, kind, text = chunks[(p.doc, p.chunk)] if p.chunk is not None else ((), "", "")
        marks: tuple[tuple[int, int], ...] = ()
        if p.unit is not None:
            text, marks = snippets[p.unit]
        anchor = p.anchor if p.anchor is not None else (anchors[0] if anchors else "")
        out.append(
            Hit(
                names[p.doc],
                p.score,
                anchor,
                anchors if p.chunk is not None else (anchor,),
                kind,
                text,
                marks,
                p.via,
                p.cosine,
            )
        )
    return out


def _query_vector(store: VectorStore, q: str, dim: int) -> np.ndarray:
    vec = np.asarray(store.embedder.embed([q], "query"), dtype=np.float32)
    if vec.shape != (1, dim):
        raise ValueError(f"embedder returned {vec.shape} for one query; the store is {dim}-dimensional")
    with np.errstate(over="ignore"):  # an overflowing length raises below
        norm = np.linalg.norm(vec[0])
    if not (np.isfinite(vec).all() and np.isfinite(norm)):
        raise ValueError("embedder returned a query vector that is not finite or whose length overflows float32")
    return vec[0] / norm if norm > 0 else np.zeros(dim, dtype=np.float32)  # zero scores everywhere, as siftd


def search(
    index: Index,
    q: str,
    *,
    n: int = 10,
    scope: Collection[str] | None = None,
    store: VectorStore | None = None,
    fusion: Fusion = "narrow",
) -> tuple[list[Hit], Remainder]:
    """The ``n`` best docs for ``q`` within ``scope``, one hit per doc, and what the list could not cover.

    ``store=None`` searches by keyword only. ``scope=None`` is every doc; an empty
    scope is no doc. Only ``EmbedderUnavailable`` degrades a hybrid search to keyword.
    A search that compactions keep overtaking raises ``CompactionContention`` (see ``resolved``).
    """
    if n < 1:
        raise ValueError("n must be at least 1")
    if fusion not in ("narrow", "rrf"):
        raise ValueError(f"unknown fusion {fusion!r}")
    if not index.present:
        return [], Remainder("keyword", "no-store" if store is None else "no-vectors", 0, False)
    if store is None:
        with reading(index.conn):
            return _search(index, q, n, scope, None, None, fusion)
    with resolved(index, store) as vectors:
        return _search(index, q, n, scope, store, vectors, fusion)


def _search(index, q, n, scope, store, vectors, fusion) -> tuple[list[Hit], Remainder]:
    """``search`` inside one index snapshot, with ``vectors`` (the store's ``(snap, layout)``)
    resolved against it (see ``resolved``)."""
    conn = index.conn
    among = scope_ords(conn, scope)
    in_scope = len(among) if among is not None else conn.execute("SELECT COUNT(*) FROM searchidx_docs").fetchone()[0]

    reason = "no-store" if store is None else None
    snap, lay = vectors if vectors is not None else (None, None)
    vec = None
    if store is not None:
        if snap is None or lay is None or len(lay.doc) == 0:
            reason = "no-vectors"
        elif in_scope == 0:  # the same empty list, without paying to embed a query nothing is ranked by
            return [], Remainder("hybrid", None, 0, fusion == "narrow" and _keyword_docs(conn, q, among, n)[2])
        else:
            try:
                vec = _query_vector(store, q, snap.dim)
            except EmbedderUnavailable:
                reason = "embedder-unavailable"
    if reason is not None or snap is None or lay is None or vec is None:
        found, match, or_fallback = _keyword_docs(conn, q, among, n)
        picks = [
            _Pick(d.doc, _normalize_fts_score(d.rank), _via(False, True), unit=d.unit, anchor=d.anchor)
            for d in found[:n]
        ]
        return _hits(conn, picks, match), Remainder("keyword", reason, in_scope, or_fallback)

    vectored = np.unique(lay.doc)
    unvectored = in_scope - (len(vectored) if among is None else int(np.isin(vectored, among).sum()))
    if fusion == "narrow":
        picks, match, or_fallback = _narrow(conn, q, n, among, snap, lay, vec, vectored)
    else:
        picks, match, or_fallback = _rrf(conn, q, n, among, snap, lay, vec, vectored)
    return _hits(conn, picks, match), Remainder("hybrid", None, unvectored, or_fallback)


def _narrow(conn, q, n, among, snap, lay, vec, vectored):
    """Keyword recall bounds the vector search; MMR orders it; unvectored recalled docs follow.

    The vector pool is ``3n`` chunks (siftd's). When MMR runs out of pool before it
    has ``n`` docs (a few long docs can fill it), the pool deepens fourfold and MMR
    continues from where it stopped, so deepening only appends to what the ``3n``
    pool chose. With no keyword doc in scope the vector search runs over the whole
    scope (siftd's ``api/search.py:1696`` fallback).

    A hit's score is its MMR score at selection, capped at the score of the hit
    before it. Within one pool MMR scores never rise, so the cap changes nothing
    there; a deeper pool can hold a more diverse candidate whose MMR score beats the
    shallower pool's last pick, and the cap keeps the list's scores falling.
    """
    found, match, or_fallback = _keyword_docs(conn, q, among, max(RECALL, n))
    by_doc = {d.doc: d for d in found}
    narrowed = np.array(sorted(by_doc), dtype=np.int64) if found else among
    depth = 3 * n
    order: list[int] = []
    while True:
        # A deeper pool starts with the shallower one: the top-k is canonical.
        positions, scores = vector_top(snap, lay, vec, depth, narrowed)
        vectors = np.asarray(snap.matrix[lay.row[positions]], dtype=np.float32)
        chosen, order = mmr(scores, vectors, lay.doc[positions], n, replay=order)
        if len(chosen) >= n or len(positions) < depth:
            break
        depth *= 4
    picks = []
    ceiling = float("inf")
    for i, score in chosen:
        doc = int(lay.doc[positions[i]])
        kw = by_doc.get(doc)
        ceiling = min(ceiling, score)
        picks.append(
            _Pick(
                doc,
                ceiling,
                _via(True, kw is not None),
                chunk=int(lay.ord[positions[i]]),
                unit=kw.unit if kw else None,
                anchor=kw.anchor if kw else None,
                cosine=float(scores[i]),
            )
        )
    have = set(vectored.tolist())
    tail = [d for d in found if d.doc not in have]
    for i, d in enumerate(tail[: n - len(picks)], 1):
        picks.append(_Pick(d.doc, -1.0 - i, _via(False, True), unit=d.unit, anchor=d.anchor))
    return picks, match, or_fallback


def _rrf(conn, q, n, among, snap, lay, vec, vectored):
    """Reciprocal-rank fusion of the vector list and the (AND) keyword unit list.

    Each list is ``max(300, 3n)`` deep (siftd's pool, scaled with ``n``) and deepens
    until the fusion holds ``n`` docs or both lists run out. A deeper fusion is a new
    fusion: docs a shallower one held can reorder, unlike narrow's deepening.
    """
    match = grammar.parse_query(q)
    have = set(vectored.tolist())
    depth = max(POOL, 3 * n)
    while True:
        positions, scores = vector_top(snap, lay, vec, depth, among)
        vector = [(int(lay.doc[p]), int(lay.ord[p])) for p in positions]
        keyword = [(r[1], r[0], r[2]) for r in _unit_hits(conn, match, among, depth)] if match else []
        kw_docs = sorted({doc for doc, _u, _a in keyword if doc in have})
        covers: dict[tuple[int, str], list[int]] = {}
        for doc, ord_, anchors in conn.execute(
            "SELECT doc, ord, anchors FROM searchidx_chunks WHERE doc IN (SELECT value FROM json_each(?))",
            (json.dumps(kw_docs),),
        ):
            for anchor in json.loads(anchors):
                covers.setdefault((doc, anchor), []).append(ord_)
        docs = json.dumps(sorted({d for d, _c in vector} | {d for d, _u, _a in keyword}))
        names = dict(
            conn.execute("SELECT ord, doc FROM searchidx_docs WHERE ord IN (SELECT value FROM json_each(?))", (docs,))
        )
        fused = rrf(vector, keyword, lambda d, a: covers.get((d, a), ()), names.__getitem__, n)
        if len(fused) >= n or (len(vector) < depth and len(keyword) < depth):
            break
        depth *= 4
    picks = []
    for item in fused:
        via = _via(item.vector_rank is not None, item.keyword_rank is not None)
        cosine = float(scores[item.vector_rank - 1]) if item.vector_rank is not None else None
        picks.append(
            _Pick(item.doc, item.fused(), via, chunk=item.chunk, unit=item.unit, anchor=item.anchor, cosine=cosine)
        )
    return picks, match, False


def matches(index: Index, q: str, *, scope: Collection[str] | None = None) -> set[str]:
    """Every doc with a unit holding all of ``q``'s terms (strict AND, no fallback), within ``scope``."""
    every = grammar.parse_query(q)
    if every is None or not index.present:
        return set()
    with reading(index.conn):  # the scope's ords and the match must see one commit
        among = scope_ords(index.conn, scope)
        clause, params = _in("u.doc", among)
        return {
            r[0]
            for r in index.conn.execute(
                "SELECT DISTINCT d.doc FROM searchidx_fts CROSS JOIN searchidx_units u ON u.id = searchidx_fts.rowid"
                f" CROSS JOIN searchidx_docs d ON d.ord = u.doc WHERE searchidx_fts MATCH ?{clause}",
                (every, *params),
            )
        }


def match_units(index: Index, doc: str, phrase: str) -> list[str]:
    """The anchors of ``doc``'s units that match ``phrase`` as one FTS5 phrase, in unit order, each once.

    Matching goes through the index's tokenizer, so "the harbour" matches "the harbours".
    """
    literal = grammar.phrase(phrase)
    if literal is None or not index.present:
        return []
    conn = index.conn
    with reading(conn):
        row = conn.execute("SELECT ord FROM searchidx_docs WHERE doc = ?", (doc,)).fetchone()
        if row is None:
            return []
        lo, hi = conn.execute("SELECT MIN(id), MAX(id) FROM searchidx_units WHERE doc = ?", (row[0],)).fetchone()
        if lo is None:
            return []
        anchors = conn.execute(
            "SELECT u.anchor FROM searchidx_fts CROSS JOIN searchidx_units u ON u.id = searchidx_fts.rowid"
            " WHERE searchidx_fts MATCH ? AND searchidx_fts.rowid BETWEEN ? AND ? AND u.doc = ? ORDER BY u.id",
            (literal, lo, hi, row[0]),
        )
        return list(dict.fromkeys(r[0] for r in anchors))
