"""doc_vectors(): review fix 11 (partial alignment with siftd's atlas)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np

from ftsvec import Chunk, Index, Unit, VectorStore, doc_vectors

from .conftest import StubEmbedder


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def test_means_with_kind_fallback_and_counts(tmp_path: Path) -> None:
    embedder = StubEmbedder()
    store = VectorStore(tmp_path / "v", embedder)
    ix = Index.ensure_schema(sqlite3.connect(":memory:"))
    u = [Unit("a", "x")]
    ix.put(
        "b-doc",
        u,
        [
            Chunk("one two", ("a",), "exchange"),
            Chunk("tool summary", ("t",), "tool"),
            Chunk("three", ("a",), "exchange"),
        ],
    )
    ix.put("a-doc", u, [Chunk("only tools here", ("t",), "tool"), Chunk("more tools", ("t",), "tool")])
    ix.put("c-doc", u, [])  # no chunks: absent
    ix.embed_missing(store)
    dv = doc_vectors(ix, store, kinds={"exchange"})
    assert dv.ids == ["a-doc", "b-doc"]
    assert dv.chunks.tolist() == [2, 3]
    v = {t: _unit(embedder.vector(t)) for t in ("one two", "three", "only tools here", "more tools", "tool summary")}
    np.testing.assert_allclose(dv.vectors[1], _unit(v["one two"] + v["three"]), rtol=1e-5)  # exchange chunks only
    np.testing.assert_allclose(dv.vectors[0], _unit(v["only tools here"] + v["more tools"]), rtol=1e-5)  # fallback
    every = doc_vectors(ix, store)
    np.testing.assert_allclose(every.vectors[1], _unit(v["one two"] + v["three"] + v["tool summary"]), rtol=1e-5)
    assert np.allclose(np.linalg.norm(every.vectors, axis=1), 1.0)
    assert every.vectors.dtype == np.float32
    some = doc_vectors(ix, store, {"b-doc", "missing"})
    assert some.ids == ["b-doc"]
    ids, vectors, chunks = some  # unpacks like a tuple
    assert len(ids) == len(vectors) == len(chunks) == 1


def test_empty_store(tmp_path: Path) -> None:
    ix = Index.ensure_schema(sqlite3.connect(":memory:"))
    dv = doc_vectors(ix, VectorStore(tmp_path / "v", StubEmbedder()))
    assert dv.ids == [] and dv.vectors.shape[0] == 0
