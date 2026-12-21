from __future__ import annotations

import base64
import hashlib
import os
import sqlite3
import struct
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from ftsvec import (
    Chunk,
    EmbedderUnavailable,
    Index,
    Unit,
    VectorStore,
    doc_vectors,
    matches,
    parse_query,
    search,
    window,
)
from ftsvec import store as store_mod
from ftsvec import vectors as vectors_mod
from ftsvec.keys import chunk_key, space_id
from ftsvec.query import any_form, phrase, terms
from ftsvec.rank import K_KW, K_VEC, OR_BELOW, W_KW, _top_k, mmr, rrf
from ftsvec.search import _keyword_docs, _normalize_fts_score
from ftsvec.store import FORMAT, HEADER, MAGIC, _normalize_rows_in_place, header
from ftsvec.vectors import resolved, scope_ords, vector_top
from ftsvec.window import estimate_tokens

from .conftest import DIM, StubEmbedder, put_text

S = settings(max_examples=30, deadline=None)
S_FAST = settings(max_examples=80, deadline=None)

_FTS = sqlite3.connect(":memory:")
_FTS.execute("CREATE VIRTUAL TABLE t USING fts5(x, tokenize='porter unicode61 remove_diacritics 2')")
_FTS.execute("INSERT INTO t VALUES ('hello world of words with \"quotes\" and NEAR OR NOT operators')")

_ADV = '" * a b OR AND NOT NEAR ( ) { } : ^ - + _ é \u0301 1 \U0001f600 ＡＢ'.split() + [" ", "\0", "\x01", "\n"]
st_adv = st.one_of(st.text(max_size=60), st.lists(st.sampled_from(_ADV), max_size=20).map("".join))
st_word = st.from_regex(r"[bcdfghklmnprtv]{4,8}", fullmatch=True)
_st_doc_id = st.sampled_from([f"d{i:02d}" for i in range(10)])
_st_chunk_txt = st.lists(st.sampled_from(("alpha", "bravo", "charlie", "delta", "echo")), min_size=1, max_size=3).map(
    " ".join
)
_st_snip = st.lists(st.sampled_from((">>>", "<<<", "...", "\x01", "\x02", "\x1f", "\ue000", "x", " ")), max_size=8).map(
    "".join
)


@S_FAST
@given(q=st_adv)
def test_total_query_grammar(q: str) -> None:
    p, a, ph, t = parse_query(q), any_form(q), phrase(q), terms(q)
    assert (p is None) == (a is None) == (len(t) == 0)
    for form in (p, a, ph):
        if form is not None:
            _FTS.execute("SELECT count(*) FROM t WHERE t MATCH ?", (form,)).fetchone()


@S
@given(w1=st_word, w2=st_word)
def test_query_phrase_prefix_and_inert_operators(w1: str, w2: str) -> None:
    ix = Index.ensure_schema(sqlite3.connect(":memory:"))
    for doc, txt in (("both", f"{w1} {w2}"), ("rev", f"{w2} {w1}"), ("one", w1), ("op", f"{w1} or {w2}")):
        ix.put(doc, [Unit("u", txt)], [])
    assert "both" in matches(ix, f"{w1} {w2}") and "op" in matches(ix, f"{w1} OR {w2}")
    assert "both" in matches(ix, f'"{w1[:3]}"*') and "both" in matches(ix, f"{w1[:3]}*")
    if w1 != w2 and not w1.startswith(w2[:4]) and not w2.startswith(w1[:4]):
        assert "one" not in matches(ix, f"{w1} {w2}") and matches(ix, f'"{w1} {w2}"') == {"both"}


@S_FAST
@given(
    r1=st.floats(-1e3, -1e-3, allow_nan=False, allow_infinity=False),
    delta=st.floats(1e-3, 1e3, allow_nan=False, allow_infinity=False),
)
def test_normalize_fts_score_monotone(r1: float, delta: float) -> None:
    r2 = min(0.0, r1 + delta)
    if r2 > r1:
        assert 0.0 <= _normalize_fts_score(r2) < _normalize_fts_score(r1) < 1.0


@S_FAST
@given(
    vals=st.lists(st.sampled_from((-np.inf, 0.0, 0.5, 0.5, 1.0)), max_size=50),
    limit=st.one_of(st.integers(0, 10), st.integers(0, 60)),
)
def test_top_k_matches_naive_sort(vals: list[float], limit: int) -> None:
    arr = np.array(vals, dtype=np.float32)
    want = sorted((i for i, v in enumerate(arr) if v > float("-inf")), key=lambda i: (-float(arr[i]), i))[:limit]
    assert _top_k(arr, limit).tolist() == want


@S
@given(m=st.integers(1, 24), want=st.integers(1, 8), seed=st.integers(0, 10_000))
def test_mmr_invariants(m: int, want: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    docs = np.array([f"d{int(x)}" for x in rng.integers(0, max(1, m // 3), size=m)])
    scores = rng.choice(np.array([0.1, 0.4, 0.4, 0.7, 0.9], dtype=np.float32), size=m)
    vecs = rng.normal(size=(m, 8)).astype(np.float32)
    _normalize_rows_in_place(vecs)
    picks, order = mmr(scores, vecs, docs, want)
    picked_docs = [docs[i] for i, _s in picks]
    assert len(picked_docs) == len(set(picked_docs)) == min(want, len(set(docs)))
    assert picks[0][0] == int(np.argmax(scores)) and len(order) <= 2 * want
    assert mmr(scores, vecs, docs, want, replay=order)[0] == picks


@S
@given(
    vec_pairs=st.lists(st.tuples(st.integers(0, 6), st.integers(0, 2)), unique=True, max_size=15),
    kw_triples=st.lists(
        st.tuples(st.integers(0, 6), st.integers(0, 3), st.sampled_from(("a0", "a1", "a2"))),
        unique_by=lambda t: (t[0], t[1]),
        max_size=15,
    ),
    want=st.integers(1, 8),
)
def test_rrf_invariants(vec_pairs: list[tuple[int, int]], kw_triples: list[tuple[int, int, str]], want: int) -> None:
    cov = lambda _d, a: (0,) if a == "a0" else ((1,) if a == "a1" else ())  # noqa: E731
    out = rrf(vec_pairs, kw_triples, cov, lambda d: f"d{d}", want)
    assert len(out) <= want and len({it.doc for it in out}) == len(out)
    scores = [it.fused() for it in out]
    assert scores == sorted(scores, reverse=True)
    for it in out:
        want_s = (1.0 / (K_VEC + it.vector_rank) if it.vector_rank else 0.0) + (
            W_KW / (K_KW + it.keyword_rank) if it.keyword_rank else 0.0
        )
        assert it.fused() == pytest.approx(want_s)


_st_unit_txt = st.one_of(
    st.sampled_from(("", "   ", "\n\t")),
    st.lists(st.from_regex(r"[a-z]{2,8}", fullmatch=True), min_size=1, max_size=45).map(
        lambda ws: ". ".join(" ".join(ws[i : i + 5]) for i in range(0, len(ws), 5))
    ),
)


@S
@given(
    unit_specs=st.lists(st.tuples(st.sampled_from(("a0", "a1", "a2", "a3")), _st_unit_txt), max_size=12),
    target=st.integers(12, 40),
    extra_max=st.integers(4, 24),
    overlap=st.integers(4, 10),
)
def test_window_properties(unit_specs: list[tuple[str, str]], target: int, extra_max: int, overlap: int) -> None:
    max_t, ov = target + extra_max, min(overlap, target // 2)
    units = [Unit(a, t) for a, t in unit_specs]
    chunks = window(units, target=target, max=max_t, overlap=ov)
    assert chunks == window(units, target=target, max=max_t, overlap=ov)
    non_blank = [u for u in units if u.text.strip()]
    assert bool(chunks) == bool(non_blank)
    for c in chunks:
        assert c.text and c.text == c.text.strip() and len(c.anchors) == len(set(c.anchors)) >= 1
        assert estimate_tokens(c.text) <= max_t
    emitted = {w.strip(".") for c in chunks for w in c.text.split()}
    for u in non_blank:
        assert any(u.anchor in c.anchors for c in chunks) and all(w.strip(".") in emitted for w in u.text.split())
    split = window([Unit("big", " ".join(f"w{i:03d}" for i in range(60)))], target=20, max=30, overlap=6)
    assert len(split) >= 2 and all(c.anchors == ("big",) for c in split)
    assert all(set(a.text.split()) & set(b.text.split()) for a, b in zip(split, split[1:]))


@S
@given(
    doc_specs=st.dictionaries(
        _st_doc_id,
        st.lists(st.tuples(_st_chunk_txt, st.sampled_from(("", "exchange", "tool"))), min_size=0, max_size=4),
        min_size=1,
        max_size=8,
    ),
    kinds=st.one_of(st.none(), st.sets(st.sampled_from(("", "exchange", "tool")), max_size=2)),
    subset=st.one_of(st.none(), st.sets(st.one_of(_st_doc_id, st.just("missing")), max_size=5)),
)
def test_doc_vectors_differential_oracle(doc_specs: dict, kinds: set[str] | None, subset: set[str] | None) -> None:
    old_block, vectors_mod._MEAN_BLOCK = vectors_mod._MEAN_BLOCK, 2
    try:
        with tempfile.TemporaryDirectory() as d:
            emb = StubEmbedder()
            store = VectorStore(Path(d) / "v", emb)
            ix = Index.ensure_schema(sqlite3.connect(":memory:"))
            for doc, cs in doc_specs.items():
                ix.put(doc, [Unit("a", "x")], [Chunk(txt, ("a",), k) for txt, k in cs])
            ix.embed_missing(store)
            dv = doc_vectors(ix, store, docs=subset, kinds=kinds)
            want = sorted(doc for doc, cs in doc_specs.items() if cs and (subset is None or doc in subset))
            assert dv.ids == want and dv.chunks.tolist() == [len(doc_specs[doc]) for doc in want]
            assert dv.vectors.dtype == np.float32
            for doc, got_vec in zip(dv.ids, dv.vectors, strict=True):
                cs = doc_specs[doc]
                chosen = [txt for txt, k in cs if kinds is None or k in kinds] or [txt for txt, _k in cs]
                rows = np.stack([emb.vector(txt) for txt in chosen]).astype(np.float32)
                _normalize_rows_in_place(rows)
                total = rows.astype(np.float64).sum(axis=0)
                norm = np.linalg.norm(total)
                want_v = (total / (norm if norm > 0 else 1.0)).astype(np.float32)
                np.testing.assert_allclose(got_vec, want_v, rtol=1e-5, atol=1e-6)
                if norm > 0:
                    assert abs(float(np.linalg.norm(got_vec)) - 1.0) < 1e-5
    finally:
        vectors_mod._MEAN_BLOCK = old_block


@S
@given(n_both=st.integers(0, 12), n=st.integers(1, 12), scope_k=st.integers(0, 5))
def test_or_fallback_whole_index_law(n_both: int, n: int, scope_k: int) -> None:
    with tempfile.TemporaryDirectory() as d:
        store = VectorStore(Path(d) / "v", StubEmbedder())
        ix = Index.ensure_schema(sqlite3.connect(":memory:"))
        for i in range(n_both):
            put_text(ix, f"both-{i:02d}", [f"alpha beta {i}"])
        for i in range(5):
            put_text(ix, f"one-{i:02d}", [f"alpha only {i}"])
        ix.embed_missing(store)
        scope = set(([f"both-{i:02d}" for i in range(n_both)] + [f"one-{i:02d}" for i in range(5)])[:scope_k])
        want_or = n_both < OR_BELOW
        for sc in (None, scope):
            assert search(ix, "alpha beta", n=n, scope=sc)[1].or_fallback == want_or
            assert search(ix, "alpha beta", n=n, scope=sc, store=store, fusion="narrow")[1].or_fallback == want_or
            assert search(ix, "alpha beta", n=n, scope=sc, store=store, fusion="rrf")[1].or_fallback is False


@S
@given(seed=st.integers(0, 500), neg_cos=st.booleans(), n1=st.integers(1, 5), extra_n=st.integers(1, 5))
def test_metamorphic_search_laws(seed: int, neg_cos: bool, n1: int, extra_n: int) -> None:
    rng, words = np.random.default_rng(seed), ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot"]
    with tempfile.TemporaryDirectory() as d:
        emb = StubEmbedder()
        store = VectorStore(Path(d) / "v", emb)
        ix = Index.ensure_schema(sqlite3.connect(":memory:"))
        ids = [f"d{i:02d}" for i in range(14)]
        for doc in ids:
            put_text(ix, doc, [" ".join(rng.choice(words, size=4).tolist())])
        ix.embed_missing(store)
        q, n2 = words[seed % len(words)], n1 + extra_n
        kw1, kw2 = search(ix, q, n=n1)[0], search(ix, q, n=n2)[0]
        assert kw1 == kw2[: len(kw1)]

        s, t = set(ids[:5]), set(ids[:10])
        assert matches(ix, q, scope=s) == matches(ix, q, scope=t) & s
        for st_arg, fusion in ((None, "narrow"), (store, "narrow"), (store, "rrf")):
            assert search(ix, q, n=n1, scope=set(ids), store=st_arg, fusion=fusion) == search(
                ix, q, n=n1, store=st_arg, fusion=fusion
            )
            rs = search(ix, q, n=n2, scope=s, store=st_arg, fusion=fusion)[0]
            rt = search(ix, q, n=n2, scope=t, store=st_arg, fusion=fusion)[0]
            assert {h.doc for h in rs} <= s
            s_kw = bool(_keyword_docs(ix.conn, q, scope_ords(ix.conn, s), 40)[0])
            t_kw = bool(_keyword_docs(ix.conn, q, scope_ords(ix.conn, t), 40)[0])
            if not (fusion == "narrow" and st_arg is not None and not s_kw and t_kw):
                assert len(rs) <= len(rt)
            if st_arg is not None:
                no_kw = search(ix, "nomatch", n=n2, scope=s, store=store, fusion=fusion)[0]
                assert {h.doc for h in no_kw} <= s
                emb.unavailable = True
                try:
                    deg_hits, deg_rem = search(ix, q, n=n1, scope=s, store=store, fusion=fusion)
                finally:
                    emb.unavailable = False
                kw_s, kw_rem = search(ix, q, n=n1, scope=s)
                assert deg_hits == kw_s and deg_rem == kw_rem.__class__(
                    "keyword", "embedder-unavailable", len(s), kw_rem.or_fallback
                )

        qv = emb.vector(q) / np.linalg.norm(emb.vector(q))
        snap = store._snapshot()
        assert snap is not None
        pos = int((snap.matrix @ qv > 0).sum())
        if pos >= 2 and matches(ix, q):
            with resolved(ix, store) as got:
                assert got is not None
                before = [int(got[1].doc_ord[p]) for p in vector_top(*got, qv, pos, None)[0]]
            irrel, ones = "unrelated quiet zulu", np.ones(DIM, np.float32)
            emb.overrides[irrel] = -qv if neg_cos else (ones - (ones @ qv) * qv)
            put_text(ix, "zz-irrel", [irrel])
            ix.embed_missing(store)
            with resolved(ix, store) as got:
                assert got is not None
                assert [int(got[1].doc_ord[p]) for p in vector_top(*got, qv, pos, None)[0]] == before
            for fusion in ("narrow", "rrf"):
                assert "zz-irrel" not in {h.doc for h in search(ix, q, n=min(n1, pos), store=store, fusion=fusion)[0]}


@S
@given(pre=_st_snip, post=_st_snip)
def test_snippet_sentinel_collision_resistance(pre: str, post: str) -> None:
    ix = Index.ensure_schema(sqlite3.connect(":memory:"))
    text = f"{pre} beacon {post}"
    put_text(ix, "d", [text])
    (hit,), _ = search(ix, "beacon")
    assert hit.text == text and [hit.text[a:b] for a, b in hit.marks] == ["beacon"]


@S_FAST
@given(a=st.text(max_size=40), b=st.text(max_size=40), dim=st.integers(1, 4096), epoch=st.integers(0, 10_000))
def test_keys_and_header_invariants(a: str, b: str, dim: int, epoch: int) -> None:
    sa, sb, ka, kb = space_id(a), space_id(b), chunk_key(a), chunk_key(b)
    assert len(sa) == 26 and sa == sa.lower() == space_id(a) and len(ka) == 32 and ka == chunk_key(a)
    assert sa == base64.b32encode(hashlib.sha256(b"vecstore/space/v1\0" + a.encode()).digest()).decode().lower()[:26]
    assert ka == hashlib.sha256(b"vecstore/chunk/v1\0" + a.encode()).digest()
    if a != b:
        assert sa != sb and ka != kb
    hdr = header(dim, epoch)
    assert len(hdr) == HEADER and hdr[:8] == MAGIC and struct.unpack("<IIQ", hdr[8:24]) == (FORMAT, dim, epoch)


@S
@given(
    b1=st.lists(st.sampled_from(("a", "b", "c", "d", "e")), min_size=1, max_size=6),
    b2=st.lists(st.sampled_from(("a", "b", "c", "d", "e", "f")), min_size=1, max_size=6),
    seed=st.integers(0, 10_000),
)
def test_store_add_dedup_and_first_vector_wins(b1: list[str], b2: list[str], seed: int) -> None:
    rng = np.random.default_rng(seed)
    v1 = rng.normal(size=(len(b1), DIM)).astype(np.float32) + 0.1
    v2 = rng.normal(size=(len(b2), DIM)).astype(np.float32) + 0.1
    with tempfile.TemporaryDirectory() as d:
        store = VectorStore(Path(d) / "v", StubEmbedder())
        assert store.add(b1, v1) == len(set(b1))
        assert store.add(b2, v2) == len(set(b2) - set(b1))
        snap = store._snapshot()
        assert snap is not None and snap.matrix.shape == (len(set(b1) | set(b2)), DIM)
        assert np.allclose(np.linalg.norm(snap.matrix, axis=1), 1.0, atol=1e-6)
        first_vec: dict[str, np.ndarray] = {}
        for t, vec in [*zip(b1, v1, strict=True), *zip(b2, v2, strict=True)]:
            if t not in first_vec:
                row = vec.reshape(1, -1).copy()
                _normalize_rows_in_place(row)
                first_vec[t] = row[0]
        _ep, rows = store._rows_for([chunk_key(t) for t in first_vec])
        for t, expected in first_vec.items():
            np.testing.assert_array_equal(snap.matrix[rows[chunk_key(t)]], expected)


def _files(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


_TEXTS = ("a", "b", "c", "d", "e", "")


@S
@given(
    held=st.lists(st.sampled_from(_TEXTS), max_size=6),
    kept=st.sets(st.sampled_from(_TEXTS)),
    asked=st.lists(st.sampled_from(_TEXTS), max_size=12),
)
def test_store_missing_is_the_distinct_texts_without_a_vector_in_first_seen_order(
    held: list[str], kept: set[str], asked: list[str]
) -> None:
    with tempfile.TemporaryDirectory() as d:
        embedder = StubEmbedder()
        store = VectorStore(Path(d) / "v", embedder)

        def check(stored: set[str]) -> None:
            before = _files(Path(d))
            got = store.missing(t for t in asked)  # one pass over any iterable
            assert got == [t for t in dict.fromkeys(asked) if t not in stored]
            assert _files(Path(d)) == before and embedder.calls == 0

        check(set())
        assert not (Path(d) / "v").exists()
        store.add(held, np.stack([embedder.vector(t) for t in held]) if held else np.zeros((0, DIM), np.float32))
        check(set(held))
        ix = Index.ensure_schema(sqlite3.connect(":memory:"))
        for t in kept:
            ix.put(f"doc {t}", [Unit("u", t or "x")], [Chunk(t, ("u",))])
        store.compact(ix)
        check(set(held) & kept)


def test_store_missing_reads_past_one_lookup_batch_and_checks_the_space(tmp_path: Path) -> None:
    embedder = StubEmbedder()
    store = VectorStore(tmp_path / "v", embedder)
    texts = [f"text {i}" for i in range(1200)]
    store.add(texts[::2], np.stack([embedder.vector(t) for t in texts[::2]]))
    assert store.missing(reversed(texts)) == texts[::-2]
    assert store.missing([]) == [] and store.missing(texts[::2] * 2) == []
    c = sqlite3.connect(store.dir / "space.sqlite")
    c.execute("UPDATE meta SET value = 'two' WHERE key = 'identity'")
    c.commit()
    c.close()
    with pytest.raises(ValueError, match="another vector space"):
        store.missing(["text 1"])


@S
@given(
    n_docs=st.integers(1, 5),
    budget=st.integers(0, 3),
)
def test_embed_missing_coverage_matches_probe_after_forget_compact(n_docs: int, budget: int) -> None:
    with tempfile.TemporaryDirectory() as d:
        store = VectorStore(Path(d) / "v", StubEmbedder())
        ix = Index.ensure_schema(sqlite3.connect(":memory:"))
        for i in range(n_docs):
            put_text(ix, f"d{i}", [f"unique text {i}"])
        ix.embed_missing(store)
        assert ix.holder is not None
        store.forget(ix.holder)
        assert store.compact() == n_docs
        cov = ix.embed_missing(store, max_texts=budget)
        assert cov.vectored == ix.coverage(store).vectored == min(n_docs, budget)


@S
@given(n_docs=st.integers(1, 9), batch=st.integers(1, 4), dropped=st.integers(0, 2))
def test_embed_missing_moves_generation_at_most_once_per_call(n_docs: int, batch: int, dropped: int) -> None:
    old_batch, vectors_mod._DOC_BATCH = vectors_mod._DOC_BATCH, batch
    try:
        with tempfile.TemporaryDirectory() as d:
            store = VectorStore(Path(d) / "v", StubEmbedder())
            ix = Index.ensure_schema(sqlite3.connect(":memory:"))
            for i in range(n_docs + dropped):
                put_text(ix, f"d{i}", [f"unique text {i}"])
            g = ix.generation
            ix.embed_missing(store)
            assert ix.generation == g + 1
            for i in range(n_docs, n_docs + dropped):
                ix.delete(f"d{i}")
            ix.conn.commit()
            assert store.compact(ix) == dropped
            g = ix.generation
            cov = ix.embed_missing(store)
            assert (cov.embedded, cov.vectored) == (0, n_docs)
            assert ix.generation == g + (1 if dropped else 0)
    finally:
        vectors_mod._DOC_BATCH = old_batch


_WRITER_MODES = {"default": {}, "autocommit": {"autocommit": True}, "isolation_level=None": {"isolation_level": None}}


@pytest.mark.parametrize("mode", list(_WRITER_MODES))
@S
@given(n_docs=st.integers(2, 9), batch=st.integers(1, 4), outage=st.none() | st.integers(0, 8))
def test_an_outside_reader_never_sees_two_reads_under_one_generation(
    mode: str, n_docs: int, batch: int, outage: int | None
) -> None:
    old_batch, vectors_mod._DOC_BATCH = vectors_mod._DOC_BATCH, batch
    try:
        with tempfile.TemporaryDirectory() as d:
            writer = sqlite3.connect(Path(d) / "ix.db", **_WRITER_MODES[mode])
            writer.execute("PRAGMA synchronous = OFF")
            reader = sqlite3.connect(Path(d) / "ix.db", autocommit=True)
            ix = Index.ensure_schema(writer)
            for i in range(n_docs):
                put_text(ix, f"d{i}", [f"unique text {i}"])
            writer.commit()
            reads: dict[int, set[frozenset[str]]] = {}

            def look() -> None:
                seen = Index(reader)
                reads.setdefault(seen.generation, set()).add(frozenset(doc_vectors(seen, store).ids))

            class Watched(StubEmbedder):
                def embed(self, texts, role):
                    look()
                    if len(self.batches) == outage:
                        raise EmbedderUnavailable("outage")
                    return super().embed(texts, role)

            store = VectorStore(Path(d) / "v", Watched())
            look()
            try:
                ix.embed_missing(store)
            except EmbedderUnavailable:
                assert outage is not None
            writer.commit()
            look()
            assert {g: len(r) for g, r in reads.items()} == dict.fromkeys(reads, 1), reads
            reader.close()
            writer.close()
    finally:
        vectors_mod._DOC_BATCH = old_batch


def test_embed_missing_bumps_again_after_its_transaction_is_committed_under_it(tmp_path: Path) -> None:
    old_batch, vectors_mod._DOC_BATCH = vectors_mod._DOC_BATCH, 1
    try:
        writer = sqlite3.connect(tmp_path / "ix.db", isolation_level=None)
        reader = sqlite3.connect(tmp_path / "ix.db", autocommit=True)
        ix = Index.ensure_schema(writer)
        for i in range(2):
            put_text(ix, f"d{i}", [f"unique text {i}"])
        reads: dict[int, set[frozenset[str]]] = {}

        def look() -> None:
            seen = Index(reader)
            reads.setdefault(seen.generation, set()).add(frozenset(doc_vectors(seen, store).ids))

        class CommitsTheIndex(StubEmbedder):
            def embed(self, texts, role):
                if len(self.batches) == 1:
                    writer.execute("COMMIT")
                    look()
                return super().embed(texts, role)

        store = VectorStore(tmp_path / "v", CommitsTheIndex())
        writer.execute("BEGIN")
        ix.embed_missing(store)
        look()
        assert {g: len(r) for g, r in reads.items()} == dict.fromkeys(reads, 1), reads
        reader.close()
        writer.close()
    finally:
        vectors_mod._DOC_BATCH = old_batch


def test_overflow_and_bad_vectors_rejected(tmp_path: Path) -> None:
    emb = StubEmbedder()
    store = VectorStore(tmp_path / "v", emb)
    for bad in (
        *(np.full((1, DIM), x, np.float32) for x in (np.nan, np.inf, 0.0, 1e38, 1e-30)),
        np.ones((2, DIM), np.float32),
        np.ones((1, 0), np.float32),
    ):
        with pytest.raises(ValueError):
            store.add(["a"], bad)
    assert store._snapshot() is None
    ix = Index.ensure_schema(sqlite3.connect(":memory:"))
    put_text(ix, "a", ["beacon"])
    ix.embed_missing(store)
    for bad_q in (np.nan, np.inf, 1e38):
        emb.overrides["beacon"] = np.full(DIM, bad_q, np.float32)
        with pytest.raises(ValueError, match="query vector"):
            search(ix, "beacon", store=store)
    emb.overrides["glow"] = np.zeros(DIM, np.float32)
    hits, rem = search(ix, "glow", store=store, fusion="rrf")
    assert [h.doc for h in hits] == ["a"] and rem.engine == "hybrid"


@S
@given(depth=st.integers(0, 3), write=st.sampled_from(("add", "forget", "embed_missing")))
def test_a_store_write_makes_the_directories_it_created_durable(depth: int, write: str) -> None:
    events: list[tuple[str, object]] = []
    real_fsync, real_sqlite3 = store_mod._fsync_dir, store_mod.sqlite3

    def connect(*args, **kwargs) -> sqlite3.Connection:
        conn = real_sqlite3.connect(*args, **kwargs)
        conn.set_trace_callback(lambda sql: events.append(("sql", sql)))
        return conn

    store_mod._fsync_dir = lambda path: (events.append(("fsync", Path(path))), real_fsync(path))[1]
    store_mod.sqlite3 = SimpleNamespace(connect=connect)
    try:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).joinpath(*[f"r{i}" for i in range(depth)])
            store = VectorStore(root, StubEmbedder())
            created = [store.dir, *list(store.dir.parents)[:depth]]
            if write == "add":
                store.add(["harbour"], StubEmbedder().embed(["harbour"], "document"))
            elif write == "forget":
                store.forget("nobody")
            else:
                ix = Index.ensure_schema(sqlite3.connect(":memory:"))
                put_text(ix, "d", ["harbour"])
                ix.embed_missing(store)
            first_commit = events.index(("sql", "COMMIT"))
            assert {*created, created[-1].parent} <= {p for kind, p in events[:first_commit] if kind == "fsync"}
            events.clear()
            store.forget("nobody")
            assert [p for kind, p in events if kind == "fsync"] == []
    finally:
        store_mod._fsync_dir, store_mod.sqlite3 = real_fsync, real_sqlite3


def _tree(base: Path) -> list[tuple[str, bool]]:
    return sorted((p.relative_to(base).as_posix(), p.is_dir()) for p in base.rglob("*"))


@S
@given(depth=st.integers(1, 4), dirs=st.integers(0, 4), file_next=st.booleans())
def test_make_dirs_fails_and_creates_as_mkdir_p_does(depth: int, dirs: int, file_next: bool) -> None:
    dirs = min(dirs, depth)
    outcomes = []
    with tempfile.TemporaryDirectory() as d:
        for twin in ("ours", "makedirs"):
            base = Path(d) / twin
            parts = [base.joinpath(*[f"p{i}" for i in range(n + 1)]) for n in range(depth)]
            base.mkdir()
            for part in parts[:dirs]:
                part.mkdir()
            if file_next and dirs < depth:
                parts[dirs].write_text("not a directory")
            make = store_mod._make_dirs if twin == "ours" else lambda p: os.makedirs(p, exist_ok=True)
            try:
                make(parts[-1])
                raised = None
            except OSError as exc:
                raised = type(exc)
            outcomes.append((raised, _tree(base)))
    assert outcomes[0] == outcomes[1]
