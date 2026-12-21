"""A row map names the store that numbered it by that store's epoch (DESIGN.md "Caveats").

A new store draws its first epoch at random, so a map read at another store, or at a store that was
emptied or replaced since, is at an epoch the store never had: reads place its rows by text key and
``embed_missing`` maps it again. Stores made at epoch 0 keep working.
"""

from __future__ import annotations

import shutil
import sqlite3
from pathlib import Path

import numpy as np
import pytest

import ftsvec.store as store_mod
from ftsvec import Chunk, Coverage, Index, Unit, VectorStore, doc_vectors, search

from .conftest import StubEmbedder

TEXTS = {"alpha": "alpha", "beta": "beta", "gamma": "gamma"}


def _index(path: Path, docs: dict[str, str]) -> Index:
    ix = Index.ensure_schema(sqlite3.connect(path))
    for doc, text in docs.items():
        ix.put(doc, [Unit("u", text)], [Chunk(text, ("u",))])
    ix.conn.commit()
    return ix


def _unit(embedder: StubEmbedder, text: str) -> list[float]:
    v = embedder.vector(text)
    return (v / np.linalg.norm(v)).tolist()


def _by_doc(ix: Index, store: VectorStore) -> dict[str, list[float]]:
    dv = doc_vectors(ix, store)
    return {doc: dv.vectors[i].tolist() for i, doc in enumerate(dv.ids)}


def _same(got: dict[str, list[float]], want: dict[str, list[float]]) -> bool:
    return got.keys() == want.keys() and all(np.allclose(got[d], want[d], atol=1e-6) for d in want)


def test_a_new_store_draws_a_positive_62_bit_first_epoch(tmp_path: Path) -> None:
    epochs = set()
    for i in range(8):
        store = VectorStore(tmp_path / f"v{i}", StubEmbedder())
        assert store._epoch() == 0  # no store yet, and reading made none
        store.forget("nobody")
        epochs.add(store._epoch())
        assert store._path(store._epoch()).name == f"vectors.{store._epoch()}.f32"
    assert len(epochs) == 8 and all(1 <= e <= 2**62 for e in epochs)


def test_a_lost_root_is_embedded_again(tmp_path: Path, embedder: StubEmbedder) -> None:
    ix = _index(tmp_path / "ix.db", TEXTS)
    store = VectorStore(tmp_path / "vectors", embedder)
    assert ix.embed_missing(store) == Coverage(3, 3, 3, 0)
    ix.conn.commit()
    shutil.rmtree(tmp_path / "vectors")
    assert ix.coverage(store) == Coverage(3, 0, 0, 0)
    assert search(ix, "alpha", store=store)[1].reason == "no-vectors"

    assert ix.embed_missing(store) == Coverage(3, 3, 3, 0)
    ix.conn.commit()
    assert ix.coverage(store) == Coverage(3, 3, 0, 0)
    assert _same(_by_doc(ix, store), {doc: _unit(embedder, text) for doc, text in TEXTS.items()})
    hits, rem = search(ix, "alpha", store=store)
    assert rem.engine == "hybrid" and rem.reason is None and hits[0].doc == "alpha"


def test_an_index_moved_to_another_root_reads_that_roots_rows(tmp_path: Path, embedder: StubEmbedder) -> None:
    root_a, root_b = VectorStore(tmp_path / "a", embedder), VectorStore(tmp_path / "b", embedder)
    other = _index(tmp_path / "other.db", {"b1": "delta", "b2": "gamma", "b3": "beta"})
    other.embed_missing(root_b)  # root_b numbers delta, gamma, beta as rows 0, 1, 2
    ix = _index(tmp_path / "ix.db", TEXTS)
    ix.embed_missing(root_a)  # root_a numbers alpha, beta, gamma as rows 0, 1, 2
    ix.conn.commit()
    assert root_a._epoch() != root_b._epoch()

    want = {doc: _unit(embedder, text) for doc, text in TEXTS.items()}
    assert _same(_by_doc(ix, root_b), {doc: want[doc] for doc in ("beta", "gamma")})  # by text key
    assert ix.coverage(root_b) == Coverage(3, 2, 0, 0)

    embedder.batches.clear()
    assert ix.embed_missing(root_b) == Coverage(3, 3, 1, 2)
    ix.conn.commit()
    assert embedder.batches == [["alpha"]]
    assert _same(_by_doc(ix, root_b), want) and _same(_by_doc(ix, root_a), want)
    assert _same(_by_doc(other, root_b), {"b1": _unit(embedder, "delta"), "b2": want["gamma"], "b3": want["beta"]})


def test_a_store_made_at_epoch_0_keeps_working(
    tmp_path: Path, embedder: StubEmbedder, monkeypatch: pytest.MonkeyPatch
) -> None:
    legacy = VectorStore(tmp_path / "legacy", embedder)
    ix = _index(tmp_path / "ix.db", TEXTS)
    with monkeypatch.context() as m:
        m.setattr(store_mod, "_first_epoch", lambda: 0)
        ix.embed_missing(legacy)
    ix.conn.commit()
    assert legacy._epoch() == 0 and legacy._path(0).exists()
    want = {doc: _unit(embedder, text) for doc, text in TEXTS.items()}

    ix.put("delta", [Unit("u", "delta")], [Chunk("delta", ("u",))])
    ix.delete("alpha")
    assert ix.embed_missing(legacy) == Coverage(3, 3, 1, 0)
    ix.conn.commit()
    assert legacy._epoch() == 0 and legacy.compact(ix) == 1 and legacy._epoch() == 1
    want = {"beta": want["beta"], "gamma": want["gamma"], "delta": _unit(embedder, "delta")}
    assert _same(_by_doc(ix, legacy), want) and ix.coverage(legacy) == Coverage(3, 3, 0, 0)

    fresh = VectorStore(tmp_path / "fresh", embedder)
    assert ix.embed_missing(fresh) == Coverage(3, 3, 3, 0) and fresh._epoch() > 1
    ix.conn.commit()
    assert _same(_by_doc(ix, fresh), want) and _same(_by_doc(ix, legacy), want)
