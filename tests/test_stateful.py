from __future__ import annotations

import shutil
import sqlite3
import tempfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, precondition, rule

import ftsvec
from ftsvec import Chunk, Coverage, EmbedderUnavailable, Index, Remainder, Unit, VectorStore
from ftsvec import vectors as vectors_mod
from ftsvec.keys import chunk_key
from ftsvec.store import _normalize_rows_in_place

from .conftest import StubEmbedder

VOCAB = ("alpha", "bravo", "charlie", "delta", "echo", "foxtrot")
DOCS = tuple(f"d{i:02d}" for i in range(10))
ANCHORS, KINDS = ("u0", "u1", "u2"), ("", "exchange", "tool")

st_doc, st_idx = st.sampled_from(DOCS), st.sampled_from((0, 1))
st_text = st.lists(st.sampled_from(VOCAB), min_size=1, max_size=4).map(" ".join)
st_units = st.lists(st.builds(Unit, st.sampled_from(ANCHORS), st_text), min_size=1, max_size=3)
_st_anchors = st.lists(st.sampled_from(ANCHORS), min_size=1, max_size=2, unique=True).map(tuple)
_st_chunk = st.builds(Chunk, st_text, _st_anchors, st.sampled_from(KINDS))
st_chunks = st.lists(_st_chunk, min_size=0, max_size=3)
st_query = st.one_of(
    st.sampled_from(VOCAB),
    st.tuples(st.sampled_from(VOCAB), st.sampled_from(VOCAB)).map(lambda p: f"{p[0]} {p[1]}"),
    st.sampled_from(VOCAB).map(lambda w: f"{w[:3]}*"),
    st.just("nomatch"),
)


class _FlakyEmbedder(StubEmbedder):
    def __init__(self) -> None:
        super().__init__()
        self.fail_after: int | None = None
        self._ok_calls = 0

    def embed(self, texts: Sequence[str], role: str) -> np.ndarray:
        if self.fail_after is not None and self._ok_calls >= self.fail_after:
            raise EmbedderUnavailable("mid-batch outage")
        out = super().embed(texts, role)
        if self.fail_after is not None:
            self._ok_calls += 1
        return out


def _unit_vec(v: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float32).reshape(1, -1).copy()
    _normalize_rows_in_place(arr)
    return arr[0]


def _chunk_sig(chunks: Sequence[Chunk]) -> list[tuple[str, bytes, tuple[str, ...], str]]:
    return [(c.kind, chunk_key(c.text), c.anchors, c.text) for c in chunks]


class FtsvecStateMachine(RuleBasedStateMachine):
    def __init__(self) -> None:
        super().__init__()
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.embedder = _FlakyEmbedder()
        self.roots = [VectorStore(self.root / name, self.embedder) for name in ("vectors-a", "vectors-b")]
        self.active, self.store = 0, self.roots[0]
        self.db_paths = [self.root / "ix0.db", self.root / "ix1.db"]
        self.conns: list[sqlite3.Connection] = []
        self.ixs: list[Index] = []
        for p in self.db_paths:
            c = sqlite3.connect(p)
            c.execute("PRAGMA journal_mode = WAL")
            c.execute("PRAGMA synchronous = OFF")
            self.ixs.append(Index.ensure_schema(c))
            c.commit()
            self.conns.append(c)

        self.docs: list[dict[str, tuple[list[Unit], list[Chunk]]]] = [{}, {}]
        self.gen, self.vrows = [0, 0], [{}, {}]
        self.stored: dict[bytes, np.ndarray] = {}
        self.holders: set[int] = set()
        self.epoch: int | None = None
        self.parked: list[tuple[dict[bytes, np.ndarray], set[int], int | None]] = [({}, set(), None), ({}, set(), None)]
        self.pinned: tuple[sqlite3.Connection, Index, set[bytes], tuple, Coverage] | None = None

    def teardown(self) -> None:
        try:
            self._assert_nuke_and_ro("alpha bravo", 5, None)
        finally:
            self._unpin()
            for c in self.conns:
                c.close()
            self._tmp.cleanup()

    def _unpin(self) -> None:
        if self.pinned is not None:
            self.pinned[0].close()
            self.pinned = None

    def _adopt_epoch(self) -> None:
        """A new store draws its first epoch: learn it from the write that created the store."""
        if self.epoch is None:
            self.epoch = self.store._epoch()
            assert self.epoch > 0

    def _vectored_docs(self, k: int) -> set[str]:
        return {
            d
            for d in self.vrows[k]
            if d in self.docs[k]
            and self.docs[k][d][1]
            and all(chunk_key(c.text) in self.stored for c in self.docs[k][d][1])
        }

    def _vrows_in_db(self, k: int) -> set[str]:
        q = "SELECT d.doc FROM searchidx_docs d JOIN searchidx_vrows v ON v.doc = d.ord AND v.space = ?"
        return {r[0] for r in self.conns[k].execute(q, (self.store.space,))}

    def _todo_docs(self, k: int) -> list[str]:
        return [
            d
            for d in sorted(self.docs[k])
            if self.docs[k][d][1] and (d not in self.vrows[k] or self.vrows[k][d] != self.epoch)
        ]

    def _unstored_shas(self, k: int) -> set[bytes]:
        return {chunk_key(c.text) for d in self._todo_docs(k) for c in self.docs[k][d][1]} - self.stored.keys()

    def _apply_put(self, k: int, doc: str, units: list[Unit], chunks: list[Chunk]) -> None:
        ix, conn = self.ixs[k], self.conns[k]
        old = self.docs[k].get(doc)
        same_u = old is not None and [(u.anchor, u.text) for u in old[0]] == [(u.anchor, u.text) for u in units]
        same_c = old is not None and _chunk_sig(old[1]) == _chunk_sig(chunks)
        changes_before = conn.total_changes
        ix.put(doc, units, chunks)
        conn.commit()
        if same_u and same_c:
            assert conn.total_changes == changes_before
        else:
            self.gen[k] += 1
        if not same_c:
            self.vrows[k].pop(doc, None)
        self.docs[k][doc] = (units, chunks)
        assert ix.generation == self.gen[k] and self._vrows_in_db(k) == set(self.vrows[k])

    def _record_stored(self, batches_before: int) -> list[str]:
        new_texts = [t for b in self.embedder.batches[batches_before:] for t in b]
        for t in new_texts:
            key = chunk_key(t)
            assert key not in self.stored
            self.stored[key] = _unit_vec(self.embedder.vector(t))
        return new_texts

    def _sync_mapped(self, k: int, todo: list[str]) -> None:
        mapped_any = False
        for d in todo:
            if all(chunk_key(c.text) in self.stored for c in self.docs[k][d][1]):
                self.vrows[k][d] = self.epoch
                mapped_any = True
            else:
                self.vrows[k].pop(d, None)
        if mapped_any:
            self.gen[k] += 1

    @initialize(
        d0=st.dictionaries(st_doc, st.tuples(st_units, st.lists(_st_chunk, min_size=1, max_size=3)), max_size=3),
        d1=st.dictionaries(st_doc, st.tuples(st_units, st.lists(_st_chunk, min_size=1, max_size=3)), max_size=2),
    )
    def seed_indexes(self, d0: dict, d1: dict) -> None:
        for k, mapping in ((0, d0), (1, d1)):
            for doc, (units, chunks) in mapping.items():
                self._apply_put(k, doc, units, chunks)

    @rule(k=st_idx, doc=st_doc, units=st_units, chunks=st_chunks)
    def put_doc(self, k: int, doc: str, units: list[Unit], chunks: list[Chunk]) -> None:
        self._apply_put(k, doc, units, chunks)

    @precondition(lambda self: bool(self.docs[0]) or bool(self.docs[1]))
    @rule(
        k=st_idx,
        pick=st.integers(0, 20),
        mode=st.sampled_from(("same", "units", "chunks")),
        units=st_units,
        chunks=st_chunks,
    )
    def reput_existing(self, k: int, pick: int, mode: str, units: list[Unit], chunks: list[Chunk]) -> None:
        if not self.docs[k]:
            k = 1 - k
        doc = sorted(self.docs[k])[pick % len(self.docs[k])]
        old_u, old_c = self.docs[k][doc]
        had_vrow = doc in self.vrows[k]
        new_u = list(old_u) if mode != "units" else units
        new_c = list(old_c) if mode != "chunks" else chunks
        self._apply_put(k, doc, new_u, new_c)
        if mode != "chunks":
            assert (doc in self.vrows[k]) == had_vrow

    @rule(k=st_idx, doc=st_doc, pick=st.integers(0, 20), existing=st.booleans())
    def delete_doc(self, k: int, doc: str, pick: int, existing: bool) -> None:
        if existing and self.docs[k]:
            doc = sorted(self.docs[k])[pick % len(self.docs[k])]
        existed = doc in self.docs[k]
        self.ixs[k].delete(doc)
        self.conns[k].commit()
        if existed:
            del self.docs[k][doc]
            self.vrows[k].pop(doc, None)
            self.gen[k] += 1
        assert self.ixs[k].generation == self.gen[k]

    @rule(k=st_idx, max_texts=st.sampled_from((None, None, 0, 1, 2)))
    def embed_missing(self, k: int, max_texts: int | None) -> None:
        self.holders.add(k)
        todo = self._todo_docs(k)
        todo_shas = {chunk_key(c.text) for d in todo for c in self.docs[k][d][1]}
        missing_shas = todo_shas - self.stored.keys()
        want_embed = len(missing_shas) if max_texts is None else min(max_texts, len(missing_shas))
        calls_before, batches_before = self.embedder.calls, len(self.embedder.batches)
        cov = self.ixs[k].embed_missing(self.store, max_texts=max_texts)
        self.conns[k].commit()
        self._adopt_epoch()
        new_texts = self._record_stored(batches_before)
        assert len(new_texts) == self.embedder.calls - calls_before == cov.embedded == want_embed
        assert cov.reused == len(todo_shas & self.stored.keys() - {chunk_key(t) for t in new_texts})
        assert cov.docs == len(self.docs[k])
        self._sync_mapped(k, todo)
        assert cov.vectored == len(self._vectored_docs(k)) and self.ixs[k].generation == self.gen[k]

    @precondition(lambda self: len(self._unstored_shas(0)) >= 2 or len(self._unstored_shas(1)) >= 2)
    @rule(k=st_idx)
    def embed_missing_outage_recovers(self, k: int) -> None:
        if len(self._unstored_shas(k)) < 2:
            k = 1 - k
        self.holders.add(k)
        todo = self._todo_docs(k)
        batches_before, old_batch = len(self.embedder.batches), vectors_mod._EMBED_BATCH
        vectors_mod._EMBED_BATCH, self.embedder.fail_after, self.embedder._ok_calls = 1, 1, 0
        try:
            with pytest.raises(EmbedderUnavailable):
                self.ixs[k].embed_missing(self.store)
        finally:
            vectors_mod._EMBED_BATCH, self.embedder.fail_after = old_batch, None
        self._adopt_epoch()
        paid = self._record_stored(batches_before)
        assert len(paid) == 1
        batches_retry = len(self.embedder.batches)
        cov = self.ixs[k].embed_missing(self.store)
        self.conns[k].commit()
        assert paid[0] not in self._record_stored(batches_retry)
        self._sync_mapped(k, todo)
        assert cov.vectored == len(self._vectored_docs(k))

    @precondition(lambda self: bool(self.stored))
    @rule()
    def compact_store(self) -> None:
        if len(self.holders) == 2:
            with pytest.raises(ValueError, match="missing"):
                self.store.compact(self.ixs[0])
            assert self.store._epoch() == self.epoch
        live = [self.ixs[i] for i in sorted(self.holders)]
        keep = {chunk_key(c.text) for i in self.holders for _, chs in self.docs[i].values() for c in chs}
        dropped = self.store.compact(*live)
        assert dropped == len(set(self.stored) - keep)
        if dropped:
            self.epoch += 1
            self.stored = {k: v for k, v in self.stored.items() if k in keep}
        assert self.store._epoch() == self.epoch

    @precondition(lambda self: self.epoch is not None)
    @rule()
    def lose_store_root(self) -> None:
        """The root is deleted under both indexes. The next write makes a new store there, whose epoch
        no row map holds, so embed_missing embeds again what the maps point at."""
        self._unpin()
        shutil.rmtree(self.store.dir.parent)
        self.stored, self.holders, self.epoch = {}, set(), None

    @rule()
    def use_other_root(self) -> None:
        """Both indexes move to another root of the same identity, which numbers its rows its own way.
        Row maps from this root are at an epoch the other never had, so reads place them by text key."""
        self._unpin()
        self.parked[self.active] = (self.stored, self.holders, self.epoch)
        self.active = 1 - self.active
        self.store = self.roots[self.active]
        self.stored, self.holders, self.epoch = self.parked[self.active]

    @precondition(lambda self: bool(self.holders))
    @rule(pick=st.integers(0, 1))
    def forget_holder(self, pick: int) -> None:
        k = sorted(self.holders)[pick % len(self.holders)]
        assert self.ixs[k].holder is not None
        self.store.forget(self.ixs[k].holder)
        self.holders.remove(k)

    @precondition(lambda self: self.pinned is None and bool(self._vectored_docs(0)))
    @rule()
    def pin_ro_snapshot(self) -> None:
        conn = sqlite3.connect(f"file:{self.db_paths[0]}?mode=ro", uri=True)
        conn.execute("BEGIN")
        ro_ix = Index(conn)
        shas = {chunk_key(c.text) for d in self._vectored_docs(0) for c in self.docs[0][d][1]}
        self.pinned = (
            conn,
            ro_ix,
            shas,
            ftsvec.search(ro_ix, "alpha bravo", n=5, store=self.store, fusion="rrf"),
            ro_ix.coverage(self.store),
        )

    @rule(
        k=st_idx,
        q=st_query,
        n=st.integers(1, 10),
        scope=st.one_of(st.none(), st.sets(st_doc, max_size=5)),
        fusion=st.sampled_from(("narrow", "rrf")),
    )
    def check_queries(self, k: int, q: str, n: int, scope: set[str] | None, fusion: ftsvec.Fusion) -> None:
        if not self._vectored_docs(k) and self._vectored_docs(1 - k):
            k = 1 - k
        ix = self.ixs[k]
        if scope is not None:
            assert ftsvec.matches(ix, q, scope=scope) == ftsvec.matches(ix, q) & scope
        in_scope = set(self.docs[k]) if scope is None else (set(self.docs[k]) & scope)
        vectored, whole_or = self._vectored_docs(k), ftsvec.search(ix, q, n=10)[1].or_fallback

        kw_hits, kw_rem = ftsvec.search(ix, q, n=n, scope=scope)
        assert kw_rem == Remainder("keyword", "no-store", len(in_scope), whole_or)
        self._assert_hits(k, kw_hits, n, scope, q)

        hyb_hits, hyb_rem = ftsvec.search(ix, q, n=n, scope=scope, store=self.store, fusion=fusion)
        self._assert_hits(k, hyb_hits, n, scope, q)
        if not vectored:
            assert (hyb_hits, hyb_rem) == (kw_hits, Remainder("keyword", "no-vectors", len(in_scope), whole_or))
        else:
            exp_or = whole_or if fusion == "narrow" else False
            assert hyb_rem == Remainder("hybrid", None, len(in_scope - vectored), exp_or)
            self.embedder.unavailable = True
            try:
                deg = ftsvec.search(ix, q, n=n, scope=scope, store=self.store, fusion=fusion)
            finally:
                self.embedder.unavailable = False
            assert deg == (
                ([], Remainder("hybrid", None, 0, exp_or))
                if not in_scope
                else (kw_hits, Remainder("keyword", "embedder-unavailable", len(in_scope), whole_or))
            )

        dv, want_ids = ftsvec.doc_vectors(ix, self.store, docs=scope), sorted(vectored & in_scope)
        assert dv.ids == want_ids and dv.chunks.tolist() == [len(self.docs[k][d][1]) for d in want_ids]
        if want_ids:
            assert np.allclose(np.linalg.norm(dv.vectors, axis=1), 1.0, atol=1e-5)
        if self.docs[k]:
            mu = ftsvec.match_units(ix, next(iter(self.docs[k])), q.replace("*", ""))
            assert len(mu) == len(set(mu))

    def _assert_hits(self, k: int, hits: list, n: int, scope: set[str] | None, q: str) -> None:
        doc_names, scores = [h.doc for h in hits], [h.score for h in hits]
        assert len(hits) <= n and len(doc_names) == len(set(doc_names)) and scores == sorted(scores, reverse=True)
        assert scope is None or set(doc_names) <= scope
        qv = _unit_vec(self.embedder.vector(q))
        for h in hits:
            assert h.anchor in h.anchors and all(h.text[a:b] for a, b in h.marks)
            if "vector" in h.via:
                assert h.cosine is not None
                cos = [
                    float(self.stored[chunk_key(c.text)] @ qv)
                    for c in self.docs[k][h.doc][1]
                    if c.anchors == h.anchors and c.kind == h.kind
                ]
                assert any(abs(h.cosine - c) < 1e-5 for c in cos)
            else:
                assert h.cosine is None

    def _assert_ix_equal(self, a: Index, b: Index, q: str, n: int, scope: set[str] | None) -> None:
        assert a.coverage(self.store) == b.coverage(self.store)
        assert ftsvec.matches(a, q, scope=scope) == ftsvec.matches(b, q, scope=scope)
        for st_arg, fusion in ((None, "narrow"), (self.store, "narrow"), (self.store, "rrf")):
            assert ftsvec.search(a, q, n=n, scope=scope, store=st_arg, fusion=fusion) == ftsvec.search(
                b, q, n=n, scope=scope, store=st_arg, fusion=fusion
            )
        for kinds in (None, {"exchange"}):
            dva, dvb = ftsvec.doc_vectors(a, self.store, kinds=kinds), ftsvec.doc_vectors(b, self.store, kinds=kinds)
            assert dva.ids == dvb.ids and np.array_equal(dva.chunks, dvb.chunks)
            assert np.array_equal(dva.vectors, dvb.vectors)

    def _assert_nuke_and_ro(self, q: str, n: int, scope: set[str] | None) -> None:
        ix0 = self.ixs[0]
        ro_conn = sqlite3.connect(f"file:{self.db_paths[0]}?mode=ro", uri=True)
        try:
            self._assert_ix_equal(ix0, Index(ro_conn), q, n, scope)
        finally:
            ro_conn.close()
        fresh = Index.ensure_schema(sqlite3.connect(":memory:"))
        vectored = self._vectored_docs(0)
        for d in sorted(vectored):
            fresh.put(d, *self.docs[0][d])
        if vectored:
            cov = fresh.embed_missing(self.store, max_texts=0)
            assert cov.embedded == 0 and cov.vectored == len(vectored) and fresh.holder is not None
            self.store.forget(fresh.holder)
        for d in sorted(set(self.docs[0]) - vectored):
            fresh.put(d, *self.docs[0][d])
        self._assert_ix_equal(ix0, fresh, q, n, scope)
        fresh.conn.close()

    @invariant()
    def verify_invariants(self) -> None:
        assert self.store.holders() == {self.ixs[i].holder for i in self.holders}
        for k in (0, 1):
            ix = self.ixs[k]
            assert ix.generation == self.gen[k]
            assert ix.hashes() == {chunk_key(c.text) for _, chs in self.docs[k].values() for c in chs}
            assert ix.coverage(self.store) == Coverage(len(self.docs[k]), len(self._vectored_docs(k)), 0, 0)
            assert self._vrows_in_db(k) == set(self.vrows[k])
            ix.conn.execute("INSERT INTO searchidx_fts(searchidx_fts) VALUES ('integrity-check')")
        if self.pinned is not None:
            _conn, ro_ix, vec_shas, res, cov = self.pinned
            if vec_shas <= self.stored.keys():
                assert ro_ix.coverage(self.store) == cov
                assert ftsvec.search(ro_ix, "alpha bravo", n=5, store=self.store, fusion="rrf") == res


TestFtsvecStateful = FtsvecStateMachine.TestCase
TestFtsvecStateful.settings = settings(max_examples=40, stateful_step_count=20, deadline=None)
