"""search(), matches() and match_units(): review fixes 4, 5, 6, 8 and 9."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pytest

import ftsvec
from ftsvec import Chunk, Index, Unit, VectorStore, match_units, matches, search

from .conftest import DIM, StubEmbedder, put_text

FUSIONS = ("narrow", "rrf")


def _setup(tmp_path: Path) -> tuple[Index, VectorStore, StubEmbedder]:
    embedder = StubEmbedder()
    return Index.ensure_schema(sqlite3.connect(":memory:")), VectorStore(tmp_path / "v", embedder), embedder


# --- Fix 5: Hit fields, marks as character offsets, collision-safe extraction -------------


def test_hit_carries_the_chunk_anchors_and_kind(tmp_path: Path) -> None:
    ix, store, _e = _setup(tmp_path)
    units = [Unit("e1", "where is the beacon"), Unit("e2", "on the hill"), Unit("e3", "thanks")]
    ix.put(
        "d", units, [Chunk("where is the beacon\n\non the hill", ("e1", "e2"), "exchange"), Chunk("thanks", ("e3",))]
    )
    ix.embed_missing(store)
    for fusion in FUSIONS:
        (hit,), _rem = search(ix, "beacon", n=1, store=store, fusion=fusion)
        assert (hit.anchor, hit.anchors, hit.kind, hit.via) == ("e1", ("e1", "e2"), "exchange", {"keyword", "vector"})
        assert hit.text == "where is the beacon" and [hit.text[a:b] for a, b in hit.marks] == ["beacon"]
    (hit,), _rem = search(ix, "beacon", n=1)
    assert (hit.anchor, hit.anchors, hit.kind, hit.via) == ("e1", ("e1",), "", {"keyword"})


def test_vector_only_hit_carries_its_chunk_text(tmp_path: Path) -> None:
    ix, store, embedder = _setup(tmp_path)
    embedder.overrides["lanterns over water"] = embedder.vector("glow")
    ix.put("d", [Unit("a", "lanterns over water")], [Chunk("lanterns over water", ("a",), "exchange")])
    ix.embed_missing(store)
    for fusion in FUSIONS:
        (hit,), _rem = search(ix, "glow", n=1, store=store, fusion=fusion)
        assert hit.via == {"vector"} and hit.text == "lanterns over water" and hit.marks == ()
        assert (hit.anchor, hit.anchors, hit.kind) == ("a", ("a",), "exchange")


def test_marks_are_character_offsets(ix: Index) -> None:
    put_text(ix, "d", ["naïve café → the Café crème, émigré beacons"])
    (hit,), _rem = search(ix, "cafe beacon")
    assert [hit.text[a:b] for a, b in hit.marks] == ["café", "Café", "beacons"]


@pytest.mark.parametrize(
    "text",
    [
        ">>> print('<<<beacon>>>') <<< ... >>>",
        "\x01\x02\x03 beacon \x04\x05",  # the first sentinel candidates appear in the text
        "ab beacon  >>> <<<",
    ],
)
def test_literal_delimiters_never_become_marks(ix: Index, text: str) -> None:
    """Review fix 5: transcript code holds literal >>> and <<< (siftd's snippet delimiters)."""
    put_text(ix, "d", [text])
    (hit,), _rem = search(ix, "beacon")
    assert hit.text == text
    assert [hit.text[a:b] for a, b in hit.marks] == ["beacon"]


def test_long_units_are_elided_with_dots(ix: Index) -> None:
    put_text(ix, "d", ["filler " * 100 + "beacon " + "filler " * 100])
    (hit,), _rem = search(ix, "beacon")
    assert hit.text.startswith("...") and hit.text.endswith("...")
    assert len(hit.text.split()) <= 66
    assert [hit.text[a:b] for a, b in hit.marks] == ["beacon"]


def test_or_fallback_marks_each_term(ix: Index) -> None:
    put_text(ix, "a", ["only harbour here"])
    put_text(ix, "b", ["only beacon here"])
    hits, rem = search(ix, "harbour beacon")
    assert rem.or_fallback
    assert {h.doc: [h.text[a:b] for a, b in h.marks] for h in hits} == {"a": ["harbour"], "b": ["beacon"]}


# --- Fix 4: units sharing an anchor; the RRF bridge -------------------------------------


def test_rrf_bridges_a_duplicate_anchor_unit_to_its_chunk(tmp_path: Path) -> None:
    ix, store, embedder = _setup(tmp_path)
    units = [Unit("e1", "thinking quietly"), Unit("e1", "the beacon is lit"), Unit("e2", "next question")]
    chunks = [
        Chunk("thinking quietly the beacon is lit", ("e1",)),
        Chunk("next question", ("e2",)),
        Chunk("tool: ls", ("t9",)),
    ]
    embedder.overrides |= {c.text: np.eye(DIM, dtype=np.float32)[i + 3] for i, c in enumerate(chunks)}
    ix.put("d", units, chunks)
    ix.embed_missing(store)
    (hit,), _rem = search(ix, "beacon", n=1, store=store, fusion="rrf")
    assert (hit.anchor, hit.anchors, hit.via) == ("e1", ("e1",), {"keyword", "vector"})
    assert hit.text == "the beacon is lit"


def test_unit_no_chunk_covers_enters_rrf_on_its_own(tmp_path: Path) -> None:
    ix, store, embedder = _setup(tmp_path)
    e = np.eye(DIM, dtype=np.float32)
    embedder.overrides |= {"beacon": e[0], "x": e[1] + 0.5 * e[0], "close": e[0]}
    ix.put("d", [Unit("u1", "a beacon"), Unit("u2", "x")], [Chunk("x", ("u2",))])
    ix.put("near", [Unit("n", "close")], [Chunk("close", ("n",))])  # pushes d's chunk to vector rank 2
    ix.embed_missing(store)
    hits, _rem = search(ix, "beacon", n=2, store=store, fusion="rrf")
    hit = next(h for h in hits if h.doc == "d")
    assert (hit.anchor, hit.anchors, hit.via, hit.kind, hit.text) == ("u1", ("u1",), {"keyword"}, "", "a beacon")


# --- Fix 6: match_units and parse_query ---------------------------------------------------


def test_match_units_in_unit_order(ix: Index) -> None:
    put_text(ix, "other", ["the red beacon", "red beacon"])
    units = [
        Unit("e1", "a red beacon"),
        Unit("e2", "no match"),
        Unit("e1", "red beacon again"),
        Unit("e3", "red, beacon!"),
    ]
    units += [Unit("e4", "beacon red"), Unit("e0", "Red Beacons")]
    ix.put("d", units, [])
    assert match_units(ix, "d", "red beacon") == ["e1", "e3", "e0"]  # chronological, each anchor once
    assert match_units(ix, "d", '"red" OR beacon') == []  # operators are inert: the phrase is "red OR beacon"
    ix.put("e", [Unit("x", "red or beacon")], [])
    assert match_units(ix, "e", '"red" OR beacon') == ["x"]
    assert match_units(ix, "d", "...") == [] and match_units(ix, "missing", "red") == []
    assert ftsvec.parse_query("red beac*") == '"red" "beac"*'


def test_matches_is_strict_and(ix: Index) -> None:
    put_text(ix, "a", ["red beacon"])
    put_text(ix, "b", ["red", "beacon"])  # terms in different units
    put_text(ix, "c", ["red"])
    assert matches(ix, "red beacon") == {"a"}
    assert matches(ix, "red bea*") == {"a"}
    assert matches(ix, "") == set()


# --- Fix 8: recall and pool scale with n; the zero-keyword-hit branch -------------------


def test_narrow_returns_more_than_forty(tmp_path: Path) -> None:
    """ui/sieve asks for n=200 (ui/lib/corpus.ts:320); a fixed recall of 40 would cap the list."""
    ix, store, _e = _setup(tmp_path)
    for i in range(120):
        put_text(ix, f"d{i:03d}", [f"beacon number {i}"])
    ix.embed_missing(store)
    for fusion in FUSIONS:
        hits, _rem = search(ix, "beacon", n=100, store=store, fusion=fusion)
        assert len(hits) == 100 and len({h.doc for h in hits}) == 100


def test_narrow_without_keyword_hits_searches_vectors_in_scope(tmp_path: Path) -> None:
    ix, store, embedder = _setup(tmp_path)
    for i in range(5):
        put_text(ix, f"d{i}", [f"harbour lights {i}"])
    embedder.overrides["glow"] = embedder.vector("harbour")
    ix.embed_missing(store)
    hits, rem = search(ix, "glow", n=3, store=store, scope={"d1", "d2", "d3", "d4"})
    assert (
        len(hits) == 3 and all(h.via == {"vector"} for h in hits) and {h.doc for h in hits} <= {"d1", "d2", "d3", "d4"}
    )
    assert rem.engine == "hybrid" and not rem.or_fallback


def test_narrow_appends_unvectored_recalled_docs(tmp_path: Path) -> None:
    ix, store, _e = _setup(tmp_path)
    put_text(ix, "a", ["beacon one"])
    ix.embed_missing(store)
    put_text(ix, "b", ["beacon two"])
    put_text(ix, "c", ["beacon three"])
    hits, rem = search(ix, "beacon", n=5, store=store)
    assert [h.doc for h in hits] == ["a", "b", "c"] and rem.unvectored == 2
    assert [h.score for h in hits][1:] == [-2.0, -3.0] and hits[1].via == {"keyword"}


def _crowded_pool(tmp_path: Path) -> tuple[Index, VectorStore]:
    """Doc a's eight chunks and b's one fill narrow's 9-chunk pool for n=3; d (diverse) is deeper."""
    ix, store, embedder = _setup(tmp_path)
    e = np.eye(DIM, dtype=np.float32)
    embedder.overrides["beacon"] = e[0]
    near = 0.8 * e[0] + 0.6 * e[1]
    a = [Chunk(f"beacon a{i}", (f"a{i}",)) for i in range(8)]
    embedder.overrides |= {c.text: near + 0.01 * e[i + 5] for i, c in enumerate(a)}
    embedder.overrides |= {"beacon b": 0.79 * e[0] + 0.61 * e[1], "beacon d": 0.7 * e[0] - 0.714 * e[1]}
    ix.put("a", [Unit(c.anchors[0], c.text) for c in a], a)
    for doc in ("b", "d"):
        ix.put(doc, [Unit(doc, f"beacon {doc}")], [Chunk(f"beacon {doc}", (doc,))])
    ix.embed_missing(store)
    return ix, store


def test_narrow_deepening_only_appends(tmp_path: Path) -> None:
    """When the 3n pool holds fewer than n docs, the deeper pool continues MMR where the 3n pool
    stopped. Restarting MMR over the deeper pool would put d (diverse, from the deeper pool) before
    b, reordering what siftd's 3n pool returns; the parity lane depends on siftd's list staying a prefix."""
    ix, store = _crowded_pool(tmp_path)
    # The 9-chunk pool is a's eight chunks and b's one: it answers [a, b] and runs out.
    assert [h.doc for h in search(ix, "beacon", n=3, store=store)[0]] == ["a", "b", "d"]


def test_narrow_scores_never_rise_after_deepening(tmp_path: Path) -> None:
    """d's MMR score from the deeper pool (0.45) beats b's from the shallow one (0.25): d is more
    diverse. Hit.score orders the list, so d's score is capped at b's; the shallow pool's scores
    stay MMR's own."""
    ix, store = _crowded_pool(tmp_path)
    hits, _rem = search(ix, "beacon", n=3, store=store)
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True), scores
    assert scores[2] == scores[1] < scores[0]


def test_mmr_past_the_horizon_takes_only_new_docs() -> None:
    """A pool crowded by one doc must not make MMR walk all of that doc's chunks (the frozen
    corpus's n=100 searches took 15 s that way). siftd's rule holds for the first `want`
    selections; after that only new docs are candidates."""
    from ftsvec.rank import mmr

    rng = np.random.default_rng(0)
    crowd = np.eye(DIM, dtype=np.float32)[0] + 0.05 * rng.normal(size=(1990, DIM)).astype(np.float32)
    others = rng.normal(size=(10, DIM)).astype(np.float32)
    vectors = np.vstack([crowd, others])
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    scores = np.concatenate([np.full(1990, 0.9), np.full(10, 0.5)]).astype(np.float32)
    docs = np.array(["a"] * 1990 + [f"o{i}" for i in range(10)])
    picks, order = mmr(scores, vectors, docs, 5)
    assert [docs[i] for i, _s in picks][0] == "a" and len(picks) == 5
    assert len(order) <= 10
    assert [i for i, _s in mmr(scores, vectors, docs, 5, replay=order)[0]] == [i for i, _s in picks]


# --- Fix 9: ties break on (doc, chunk ord), never on insertion history ---------------------


@pytest.mark.parametrize("order", [["b", "a", "c"], ["c", "b", "a"], ["a", "c", "b"]])
def test_ties_break_on_doc_name(tmp_path: Path, order: list[str]) -> None:
    ix, store, _e = _setup(tmp_path)
    for doc in order:
        put_text(ix, doc, ["the same beacon text"])
    ix.embed_missing(store)
    for fusion in FUSIONS:
        assert [h.doc for h in search(ix, "beacon", n=3, store=store, fusion=fusion)[0]] == ["a", "b", "c"]
    assert [h.doc for h in search(ix, "beacon", n=3)[0]] == ["a", "b", "c"]


# --- Odds and ends -----------------------------------------------------------------------


def test_n_must_be_positive(ix: Index) -> None:
    with pytest.raises(ValueError):
        search(ix, "x", n=0)
    with pytest.raises(ValueError):
        search(ix, "x", fusion="semantic")  # type: ignore[arg-type]


def test_empty_scope_finds_nothing(tmp_path: Path) -> None:
    ix, store, _e = _setup(tmp_path)
    put_text(ix, "a", ["beacon"])
    ix.embed_missing(store)
    for st in (None, store):
        hits, rem = search(ix, "beacon", scope=set(), store=st)
        assert hits == [] and rem.unvectored == 0


def test_query_without_words(tmp_path: Path) -> None:
    ix, store, _e = _setup(tmp_path)
    put_text(ix, "a", ["beacon"])
    ix.embed_missing(store)
    assert search(ix, '"" !!')[0] == []
    assert [h.via for h in search(ix, "!!", store=store, fusion="rrf")[0]] == [{"vector"}]


def test_rrf_lists_are_at_least_three_n_deep(tmp_path: Path) -> None:
    """Review fix 8: with n=150 the vector list reaches rank 450, past siftd's fixed 300."""
    ix, store, embedder = _setup(tmp_path)
    e = np.eye(DIM, dtype=np.float32)
    embedder.overrides["beacon"] = e[0]
    for i in range(500):
        text = f"doc {i} beacon" if 300 <= i < 450 else f"doc {i}"
        angle = (i + 1) / 1000
        embedder.overrides[text] = np.cos(angle) * e[0] + np.sin(angle) * e[1]
        put_text(ix, f"v{i:03d}", [text])
    ix.embed_missing(store)
    hits, _rem = search(ix, "beacon", n=150, store=store, fusion="rrf")
    by_doc = {h.doc: h for h in hits}
    assert by_doc["v300"].via == {"vector", "keyword"}  # vector rank 301 is inside the list
