"""Public claims checked against the code: each test pairs a documented claim with a property
that exercises it, so a docstring cannot promise what the code does not keep.

ROADMAP.md NOW-3, NOW-5 and NOW-6 (the ``window`` and ``match_units`` parts).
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


@pytest.mark.xfail(strict=True, reason="ROADMAP NOW-3: the docstring says RRF never sets or_fallback")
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


@pytest.mark.xfail(strict=True, reason="ROADMAP NOW-6: window's docstring says chunks are never over max")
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


@pytest.mark.xfail(strict=True, reason="ROADMAP NOW-6: match_units' docstring says 'literally'")
@S
@given(base=st.sampled_from(WORDS), lead=st.sampled_from(("the", "an old")))
def test_match_units_matches_through_the_tokenizer(base: str, lead: str) -> None:
    """The claim, scoped: the phrase matches as FTS5 sees it, so an inflected form matches."""
    ix = Index.ensure_schema(sqlite3.connect(":memory:"))
    ix.put("d", [Unit("plain", f"{lead} {base}"), Unit("plural", f"{lead} {base}s"), Unit("other", "nothing")], [])
    assert match_units(ix, "d", f"{lead} {base}") == ["plain", "plural"]
    assert "literally" not in _said(match_units)


@pytest.mark.xfail(strict=True, reason="ROADMAP NOW-5: a stale handle's write error says there is no index")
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
