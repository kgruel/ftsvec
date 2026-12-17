"""Public claims checked against the code: each test pairs a documented claim with a property
that exercises it, so a docstring cannot promise what the code does not keep.

The scope of ``or_fallback``, the stale-handle error, ROADMAP.md NOW-6, and what the docs say of a
handle kept across a rebuild and of ``Coverage.reused``.
"""

from __future__ import annotations

import sqlite3
import tempfile
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import ftsvec
from ftsvec import Chunk, Index, Unit, VectorStore, match_units, search, window
from ftsvec.types import Remainder
from ftsvec.window import estimate_tokens

from .conftest import StubEmbedder

S = settings(max_examples=40, deadline=None)
WORDS = ("harbour", "beacon", "lantern", "flour", "keeper")


def _said(obj: object) -> str:
    """The docstring as one line, so a claim can be found across its line breaks."""
    return " ".join((obj.__doc__ or "").split())


@S
@given(
    docs=st.lists(st.lists(st.sampled_from(WORDS), min_size=1, max_size=3).map(" ".join), min_size=1, max_size=6),
    q=st.lists(st.sampled_from(WORDS), min_size=2, max_size=3).map(" ".join),
)
def test_or_fallback_is_never_set_by_a_hybrid_rrf_search(docs: list[str], q: str) -> None:
    """The claim, scoped: a hybrid RRF search never sets ``or_fallback``. A keyword-only one can."""
    with tempfile.TemporaryDirectory() as d:
        ix = Index.ensure_schema(sqlite3.connect(":memory:"))
        for i, text in enumerate(docs):
            ix.put(f"d{i}", [Unit("u", text)], [Chunk(text, ("u",))])
        store = VectorStore(Path(d) / "v", StubEmbedder())
        ix.embed_missing(store)
        _hits, rem = search(ix, q, store=store, fusion="rrf")
        assert rem.engine == "hybrid" and not rem.or_fallback
    assert "A hybrid RRF search never sets this" in _said(Remainder)


def test_a_keyword_only_rrf_search_can_set_or_fallback() -> None:
    ix = Index.ensure_schema(sqlite3.connect(":memory:"))
    ix.put("a", [Unit("u", "harbour")], [])
    ix.put("b", [Unit("u", "flour")], [])
    assert search(ix, "harbour flour", fusion="rrf")[1].or_fallback


@S
@given(
    units=st.lists(st.text(alphabet="abc .\n", max_size=1800), min_size=1, max_size=5),
    target=st.integers(8, 64),
    extra=st.integers(0, 64),
    overlap=st.integers(0, 16),
)
def test_window_keeps_a_unit_of_at_most_max_whole(units: list[str], target: int, extra: int, overlap: int) -> None:
    """The claim, scoped: ``max`` bounds the units left whole, not the pieces of a split one."""
    top = target + extra
    chunks = window([Unit(f"u{i}", t) for i, t in enumerate(units)], target=target, max=top, overlap=overlap)
    for i, text in enumerate(units):
        if text.strip() and estimate_tokens(text) <= top:
            assert any(text in c.text and f"u{i}" in c.anchors for c in chunks)
    assert "never over" not in _said(window)


def test_window_can_make_a_piece_over_max() -> None:
    """Why ``never over max`` is not the claim: carry-over onto a sentence just under ``max``."""
    long = "x" * 1532 + "."
    text = " ".join(["Short one."] * 30 + [long, long])
    assert max(estimate_tokens(c.text) for c in window([Unit("u", text)])) > 384


@S
@given(base=st.sampled_from(WORDS), lead=st.sampled_from(("the", "an old")))
def test_match_units_matches_through_the_tokenizer(base: str, lead: str) -> None:
    """The claim, scoped: the phrase matches as FTS5 sees it, so an inflected form matches."""
    ix = Index.ensure_schema(sqlite3.connect(":memory:"))
    ix.put("d", [Unit("plain", f"{lead} {base}"), Unit("plural", f"{lead} {base}s"), Unit("other", "nothing")], [])
    assert match_units(ix, "d", f"{lead} {base}") == ["plain", "plural"]
    assert "literally" not in _said(match_units)


def test_a_stale_handle_says_what_it_saw() -> None:
    conn = sqlite3.connect(":memory:")
    early = Index(conn)
    Index.ensure_schema(conn)
    for write in (lambda: early.put("x", [Unit("u", "harbour")], []), lambda: early.delete("x")):
        with pytest.raises(RuntimeError, match=r"saw no index when it was built.*new Index\(conn\)"):
            write()
    with pytest.raises(RuntimeError, match=r"ensure_schema"):
        Index(sqlite3.connect(":memory:")).put("x", [], [])
    assert ftsvec.Index(conn).present


@S
@given(
    docs=st.lists(
        st.lists(st.tuples(st.sampled_from(WORDS), st.lists(st.sampled_from(("a", "b")), max_size=2)), max_size=3),
        min_size=1,
        max_size=5,
    ),
    q=st.sampled_from(WORDS),
    fusion=st.sampled_from(("narrow", "rrf")),
)
def test_a_hit_anchor_is_one_of_its_anchors_when_the_chunk_has_one(
    docs: list[list[tuple[str, list[str]]]], q: str, fusion: str
) -> None:
    """The claim, scoped (ROADMAP.md NOW-6): ``anchor in anchors`` whenever the chunk has an
    anchor; a chunk put with ``anchors=()`` gives ``anchor == ""``."""
    with tempfile.TemporaryDirectory() as d:
        ix = Index.ensure_schema(sqlite3.connect(":memory:"))
        for i, chunks in enumerate(docs):
            units = [Unit("a", " ".join(w for w, _ in chunks) or "empty"), Unit("b", "keeper")]
            ix.put(f"d{i}", units, [Chunk(w, tuple(dict.fromkeys(a))) for w, a in chunks])
        store = VectorStore(Path(d) / "v", StubEmbedder())
        ix.embed_missing(store)
        for h in search(ix, q, store=store, fusion=fusion)[0]:  # type: ignore[arg-type]
            assert h.anchor in h.anchors if h.anchors else h.anchor == "", h
    assert "always one of" not in _said(ftsvec.Hit)


def test_a_handle_kept_across_a_rebuild_writes_and_names_the_old_holder(tmp_path: Path) -> None:
    """What DESIGN.md "Caveats" says of a handle kept across ``drop`` and ``ensure_schema``."""
    conn = sqlite3.connect(":memory:")
    kept = Index.ensure_schema(conn)
    ftsvec.drop(conn)
    new = Index.ensure_schema(conn)
    assert kept.present and kept.holder != new.holder
    kept.put("x", [Unit("u", "harbour")], [Chunk("harbour", ("u",))])
    assert ftsvec.matches(Index(conn), "harbour") == {"x"}
    store = VectorStore(tmp_path / "v", StubEmbedder())
    kept.embed_missing(store)
    assert store.holders() == {kept.holder}
    with pytest.raises(ValueError, match="missing"):
        store.compact(Index(conn))


@S
@given(texts=st.lists(st.sampled_from(WORDS), min_size=1, max_size=8), batch=st.integers(1, 4))
def test_reused_counts_texts_an_earlier_batch_of_the_call_embedded(texts: list[str], batch: int) -> None:
    """``Coverage.reused`` on a fresh store: the distinct texts found stored when their batch looked,
    which are those an earlier batch embedded, so a text read in two batches is in both counts."""
    from ftsvec import vectors as vectors_mod

    old_batch, vectors_mod._DOC_BATCH = vectors_mod._DOC_BATCH, batch
    try:
        with tempfile.TemporaryDirectory() as d:
            ix = Index.ensure_schema(sqlite3.connect(":memory:"))
            for i, text in enumerate(texts):
                ix.put(f"d{i:02d}", [Unit("u", text)], [Chunk(text, ("u",))])
            cov = ix.embed_missing(VectorStore(Path(d) / "v", StubEmbedder()))
        batches = [set(texts[i : i + batch]) for i in range(0, len(texts), batch)]
        later = {t for j, b in enumerate(batches) for t in b if any(t in e for e in batches[:j])}
        assert (cov.embedded, cov.reused) == (len(set(texts)), len(later))
    finally:
        vectors_mod._DOC_BATCH = old_batch
