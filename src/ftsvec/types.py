"""The value types of the public API."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol

if TYPE_CHECKING:
    import numpy as np

Role = Literal["document", "query"]
Fusion = Literal["narrow", "rrf"]
Via = Literal["keyword", "vector"]


class Embedder(Protocol):
    """What the caller supplies to turn text into vectors.

    ``identity`` names the DOCUMENT vector space: everything that changes a
    document vector (kind, endpoint, model, document prefix or input type,
    dimensions). Two embedders with the same identity must produce
    interchangeable document vectors; the store keys its directory on it.
    """

    identity: str

    def embed(self, texts: Sequence[str], role: Role) -> np.ndarray:
        """Return an ``(len(texts), dim)`` float32 array."""
        ...


class EmbedderUnavailable(Exception):
    """A transient failure (network, 429, 5xx, weights absent).

    The only failure ``search()`` degrades on; every other exception propagates.
    """


class CompactionContention(Exception):
    """Compactions kept overtaking a read before it could resolve its snapshot."""


@dataclass(frozen=True, slots=True)
class Unit:
    """A keyword-indexed piece of a document. Several units of one doc may share an anchor."""

    anchor: str
    text: str


@dataclass(frozen=True, slots=True)
class Chunk:
    """An embedded piece of a document; ``anchors`` names the units it covers."""

    text: str
    anchors: tuple[str, ...]
    kind: str = ""


@dataclass(frozen=True, slots=True)
class Coverage:
    """What ``embed_missing`` left: docs in the index, docs with vectors, texts embedded now, and
    texts reused (found stored when their 256-doc batch looked, an earlier batch's embeds included)."""

    docs: int
    vectored: int
    embedded: int
    reused: int


@dataclass(frozen=True, slots=True)
class Hit:
    """One document in a result list.

    ``score`` orders this one list (it never rises along it) and means nothing across
    lists. ``anchors``/``kind`` come from the hit's chunk; a hit with no chunk (found
    by keyword only) has ``anchors == (anchor,)`` and ``kind == ""``. ``anchor`` is
    one of ``anchors`` whenever the chunk has an anchor: the best keyword unit's anchor
    among those the chunk covers, else the chunk's first anchor. A chunk put with
    ``anchors=()`` gives ``anchor == ""`` and ``anchors == ()``. ``text``/``marks`` come from that same
    keyword unit (a snippet; ``marks`` are ``(start, end)`` character offsets into
    ``text``); a hit with no keyword unit carries its chunk's text and no marks.
    ``via`` says how the doc was found, which a chunk with no matching unit does
    not change. ``cosine`` is the chunk's cosine to the query when ``"vector"`` is
    in ``via``, else None. Unlike ``score`` it means the same in every list and
    fusion, so a host can hold a similarity threshold against it (an RRF score is
    a fused rank, below 0.1).
    """

    doc: str
    score: float
    anchor: str
    anchors: tuple[str, ...]
    kind: str
    text: str
    marks: tuple[tuple[int, int], ...]
    via: frozenset[Via]
    cosine: float | None


@dataclass(frozen=True, slots=True)
class Remainder:
    """What a result list could not cover. Location claims, never verdicts.

    ``engine`` is what actually ran; ``reason`` says why it was keyword-only.
    ``unvectored`` counts the docs in scope this search could reach only by keyword:
    those with no vectors in the store's space, or every doc in scope when ``engine``
    is ``"keyword"``. ``or_fallback`` says the keyword side matched any term rather
    than all: AND found fewer than 10 docs in the whole index, whatever ``n`` and
    the scope. A hybrid RRF search never sets this; its keyword list is AND only.
    A keyword-only search (no store, or degraded) can, whatever ``fusion`` says.
    """

    engine: Literal["hybrid", "keyword"]
    reason: Literal["no-store", "embedder-unavailable", "no-vectors"] | None
    unvectored: int
    or_fallback: bool
