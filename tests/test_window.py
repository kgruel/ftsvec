"""window(): the helper that groups units into chunks."""

from __future__ import annotations

from ftsvec import Chunk, Unit, window
from ftsvec.window import estimate_tokens


def test_small_units_share_a_window() -> None:
    units = [Unit("a", "one two"), Unit("b", "three four")]
    assert window(units) == [Chunk("one two\n\nthree four", ("a", "b"))]


def test_windows_close_at_target() -> None:
    units = [Unit(str(i), "x" * 400) for i in range(6)]  # 100 estimated tokens each
    chunks = window(units, target=256, max=384)
    assert [c.anchors for c in chunks] == [("0", "1"), ("2", "3"), ("4", "5")]
    assert all(estimate_tokens(c.text) <= 384 for c in chunks)


def test_oversized_unit_splits_and_every_piece_names_it() -> None:
    long = ". ".join(f"sentence number {i} with some words" for i in range(200))
    chunks = window([Unit("big", long)], target=64, max=96, overlap=8)
    assert len(chunks) > 1
    assert all(c.anchors == ("big",) for c in chunks)
    assert all(estimate_tokens(c.text) <= 96 for c in chunks)


def test_units_sharing_an_anchor_are_named_once() -> None:
    """A response's thinking and text blocks are two units with one anchor (review fix 4)."""
    chunks = window([Unit("e1", "thinking about it"), Unit("e1", "the answer"), Unit("e2", "next prompt")])
    assert chunks == [Chunk("thinking about it\n\nthe answer\n\nnext prompt", ("e1", "e2"))]


def test_empty() -> None:
    assert window([]) == []


def test_blank_units_are_skipped() -> None:
    """They have nothing to embed; a whitespace-only chunk was embedded and stored."""
    assert window([Unit("u0", ""), Unit("u1", "   \n")]) == []
    assert window([Unit("u0", " "), Unit("u1", "words"), Unit("u2", "")]) == [Chunk("words", ("u1",))]
