"""Shared fixtures: an in-memory index, a deterministic stub embedder, a small corpus."""

from __future__ import annotations

import hashlib
import random
import sqlite3
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from ftsvec import EmbedderUnavailable, Index, Unit, VectorStore, window

DIM = 32


class StubEmbedder:
    """Bag of words hashed into DIM buckets with sha256 (never Python's hash), plus overrides.

    Texts that share words get a positive cosine. ``overrides`` pins a text to a vector;
    ``unavailable`` makes every call raise EmbedderUnavailable. ``calls`` counts texts.
    """

    def __init__(self, identity: str = "stub|bow|v1|32") -> None:
        self.identity = identity
        self.overrides: dict[str, np.ndarray] = {}
        self.unavailable = False
        self.calls = 0
        self.batches: list[list[str]] = []

    def vector(self, text: str) -> np.ndarray:
        if text in self.overrides:
            return np.asarray(self.overrides[text], dtype=np.float32)
        out = np.zeros(DIM, dtype=np.float32)
        for word in text.lower().split():
            digest = hashlib.sha256(word.encode()).digest()
            out[digest[0] % DIM] += 1.0 + digest[1] / 255.0
        if not out.any():
            out[0] = 1.0
        return out

    def embed(self, texts: Sequence[str], role: str) -> np.ndarray:
        if self.unavailable:
            raise EmbedderUnavailable("stub is down")
        self.calls += len(texts)
        self.batches.append(list(texts))
        return np.stack([self.vector(t) for t in texts]) if texts else np.zeros((0, DIM), np.float32)


@pytest.fixture
def conn() -> sqlite3.Connection:
    return sqlite3.connect(":memory:")


@pytest.fixture
def ix(conn: sqlite3.Connection) -> Index:
    return Index.ensure_schema(conn)


@pytest.fixture
def embedder() -> StubEmbedder:
    return StubEmbedder()


@pytest.fixture
def store(tmp_path: Path, embedder: StubEmbedder) -> VectorStore:
    return VectorStore(tmp_path / "vectors", embedder)


def put_text(ix: Index, doc: str, texts: Sequence[str], *, kind: str = "") -> list[Unit]:
    """Put a doc whose units are ``texts`` (anchors ``<doc>#<i>``), windowed into chunks."""
    units = [Unit(f"{doc}#{i}", t) for i, t in enumerate(texts)]
    chunks = window(units)
    if kind:
        from dataclasses import replace

        chunks = [replace(c, kind=kind) for c in chunks]
    ix.put(doc, units, chunks)
    return units


WORDS = (
    "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar "
    "papa quebec romeo sierra tango uniform victor whiskey xray yankee zulu"
).split()


def corpus(seed: int, docs: int = 40, units: int = 4, words: int = 6) -> dict[str, list[str]]:
    """A deterministic random corpus: doc id -> unit texts."""
    rng = random.Random(seed)
    return {
        f"doc-{i:03d}": [" ".join(rng.choice(WORDS) for _ in range(words)) for _ in range(units)] for i in range(docs)
    }


def load(ix: Index, docs: dict[str, list[str]]) -> None:
    for doc, texts in docs.items():
        put_text(ix, doc, texts)
