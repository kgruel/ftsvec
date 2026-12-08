"""The design's six laws, as property tests over seeded random corpora and a deterministic stub.

Two laws are narrower than the design states them. Each narrowing is pinned by a
counterexample test below, so the exception is a location claim, not a gap:

* Irrelevance fails under MMR diversity when no doc in scope holds a query term
  (narrow's fallback runs MMR over the whole scope), and under RRF when a relevant
  doc has no vectors (its keyword rank can sit below the irrelevant doc's vector rank).
* Filter monotonicity's size clause fails for narrow when the smaller scope holds no
  keyword doc and the larger one does (narrow's zero-hit fallback, siftd's behavior).
"""

from __future__ import annotations

import json
import os
import random
import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ftsvec import Chunk, EmbedderUnavailable, Index, Unit, VectorStore, matches, search
from ftsvec.keys import chunk_key
from ftsvec.vectors import layout, vector_top

from .conftest import DIM, WORDS, StubEmbedder, corpus, load, put_text

FUSIONS = ("narrow", "rrf")
SEEDS = range(6)


def _hybrid(tmp_path: Path, seed: int, docs: int = 40) -> tuple[Index, VectorStore, StubEmbedder, dict]:
    embedder = StubEmbedder()
    store = VectorStore(tmp_path / f"v{seed}", embedder)
    ix = Index.ensure_schema(sqlite3.connect(":memory:"))
    texts = corpus(seed, docs=docs)
    load(ix, texts)
    ix.embed_missing(store)
    return ix, store, embedder, texts


def _queries(seed: int) -> list[str]:
    rng = random.Random(seed)
    return [
        rng.choice(WORDS),
        f"{rng.choice(WORDS)} {rng.choice(WORDS)}",
        f"{rng.choice(WORDS)[:3]}*",
        "nothingmatches",
    ]


# --- Irrelevance ------------------------------------------------------------------


def _with_irrelevant(ix: Index, embedder: StubEmbedder, q: str, cosine: float) -> str:
    text = "quiet unrelated words"
    assert all(w not in q for w in text.split())
    qv = embedder.vector(q)
    qv = qv / np.linalg.norm(qv)
    if cosine < 0:
        embedder.overrides[text] = -qv
    else:  # orthogonal to the query
        other = np.ones(DIM, np.float32)
        other -= (other @ qv) * qv
        embedder.overrides[text] = other
    put_text(ix, "zz-irrelevant", [text])
    return "zz-irrelevant"


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("cosine", [-1.0, 0.0])
def test_irrelevance(tmp_path: Path, seed: int, cosine: float) -> None:
    ix, store, embedder, texts = _hybrid(tmp_path, seed)
    q = random.Random(seed).choice(WORDS)
    snap = store._snapshot()
    assert snap is not None
    qv = embedder.vector(q) / np.linalg.norm(embedder.vector(q))

    def top(k: int) -> list[tuple[str, int]]:
        lay = layout(ix, store, snap)
        names = dict(ix.conn.execute("SELECT ord, doc FROM searchidx_docs"))
        positions, _ = vector_top(snap, lay, qv, k, None)
        return [(names[int(lay.doc[p])], int(lay.ord[p])) for p in positions]

    positive = int((snap.matrix @ qv > 0).sum())
    before = {k: top(k) for k in range(1, positive + 1)}
    doc = _with_irrelevant(ix, embedder, q, cosine)
    ix.embed_missing(store)
    snap = store._snapshot()
    assert snap is not None
    assert {k: top(k) for k in range(1, positive + 1)} == before

    relevant = {d for d, units in texts.items() if any(q in u.split() for u in units)}
    relevant |= {d for d, units in texts.items() if embedder.vector("\n\n".join(units)) @ qv > 0}
    assert len(relevant) >= 5
    for n in (1, 3, 5, len(relevant)):
        assert doc not in {h.doc for h in search(ix, q, n=n)[0]}
        for fusion in FUSIONS:
            assert doc not in {h.doc for h in search(ix, q, n=n, store=store, fusion=fusion)[0]}, (fusion, n)


def test_irrelevance_exception_mmr_over_whole_scope(tmp_path: Path) -> None:
    """No doc holds the query term, so narrow runs MMR over the scope; diversity lifts an orthogonal doc
    above a relevant near-duplicate of the first pick."""
    embedder = StubEmbedder()
    store = VectorStore(tmp_path / "v", embedder)
    ix = Index.ensure_schema(sqlite3.connect(":memory:"))
    q = "beacon"
    e = np.eye(DIM, dtype=np.float32)
    embedder.overrides |= {q: e[0], "first": e[0] + 0.1 * e[1], "dup": e[0] + 3 * e[1], "dup ": e[0] + 3 * e[1]}
    embedder.overrides["orthogonal"] = e[5]
    put_text(ix, "a", ["first"])
    put_text(ix, "b", ["dup"])
    put_text(ix, "c", ["dup "])
    put_text(ix, "x", ["orthogonal"])
    ix.embed_missing(store)
    hits, _ = search(ix, q, n=3, store=store)
    assert [h.doc for h in hits] == ["a", "b", "x"]  # c is relevant (cosine > 0) but loses to x


def test_irrelevance_exception_rrf_unvectored(tmp_path: Path) -> None:
    """A relevant doc without vectors enters RRF on its keyword rank alone, which can sit below the
    irrelevant doc's vector rank."""
    embedder = StubEmbedder()
    store = VectorStore(tmp_path / "v", embedder)
    ix = Index.ensure_schema(sqlite3.connect(":memory:"))
    q = "beacon"
    for i in range(3):
        put_text(ix, f"v{i}", [f"beacon light {i}"])
    embedder.overrides["quiet unrelated words"] = -embedder.vector(q)
    put_text(ix, "x", ["quiet unrelated words"])
    ix.embed_missing(store)
    for i in range(6):
        put_text(ix, f"k{i}", ["beacon " + "filler " * (i + 5)])  # relevant, never embedded
    hits, rem = search(ix, q, n=9, store=store, fusion="rrf")
    assert rem.unvectored == 6
    assert [h.doc for h in hits][3:5] == ["k0", "x"]  # x (cosine -1) outranks k1..k5


# --- Filter monotonicity -------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_filter_monotonicity(tmp_path: Path, seed: int) -> None:
    ix, store, _embedder, texts = _hybrid(tmp_path, seed)
    rng = random.Random(seed)
    ids = sorted(texts)
    for q in _queries(seed):
        for _ in range(4):
            t = set(rng.sample(ids, rng.randint(1, len(ids))))
            s = set(rng.sample(sorted(t), rng.randint(0, len(t))))
            assert matches(ix, q, scope=s) == matches(ix, q, scope=t) & s
            for n in (1, 5, 30):
                for fusion in (None, *FUSIONS):
                    st = None if fusion is None else store
                    kw = dict(n=n, store=st, fusion=fusion or "narrow")
                    rs, rt = search(ix, q, scope=s, **kw)[0], search(ix, q, scope=t, **kw)[0]
                    assert {h.doc for h in rs} <= s
                    if fusion == "narrow" and not matches_any(ix, q, s) and matches_any(ix, q, t):
                        continue  # the stated exception; see test_monotonicity_exception_narrow_zero_hit
                    assert len(rs) <= len(rt), (q, fusion, n, len(rs), len(rt))
        for fusion in (None, *FUSIONS):
            kw = dict(n=10, store=None if fusion is None else store, fusion=fusion or "narrow")
            assert search(ix, q, scope=set(ids), **kw) == search(ix, q, **kw)


def matches_any(ix: Index, q: str, scope: set[str]) -> bool:
    """Whether narrow's keyword recall (AND, or OR when it falls back) finds a doc in ``scope``."""
    from ftsvec.search import _keyword_docs
    from ftsvec.vectors import scope_ords

    return bool(_keyword_docs(ix.conn, q, scope_ords(ix.conn, scope), 40)[0])


def test_monotonicity_exception_narrow_zero_hit(tmp_path: Path) -> None:
    embedder = StubEmbedder()
    store = VectorStore(tmp_path / "v", embedder)
    ix = Index.ensure_schema(sqlite3.connect(":memory:"))
    for i in range(5):
        put_text(ix, f"d{i}", [f"harbour lights {i}"])
    put_text(ix, "hit", ["the one beacon"])
    ix.embed_missing(store)
    s = {f"d{i}" for i in range(5)}
    small = search(ix, "beacon", n=5, scope=s, store=store)[0]
    large = search(ix, "beacon", n=5, scope=s | {"hit"}, store=store)[0]
    assert len(small) == 5 and [h.doc for h in large] == ["hit"]


def _crowded(tmp_path: Path, long_docs: int, short_have_term: bool) -> tuple[Index, VectorStore, StubEmbedder]:
    """``long_docs`` docs of 40 chunks each that sit at cosine ~1 to "beacon", and 12 one-chunk docs
    further away."""
    embedder = StubEmbedder()
    store = VectorStore(tmp_path / "v", embedder)
    ix = Index.ensure_schema(sqlite3.connect(":memory:"))
    from ftsvec import Chunk, Unit

    for d in range(long_docs):
        units = [Unit(f"{i}", f"beacon {d} {i}") for i in range(40)]
        ix.put(f"long{d}", units, [Chunk(u.text, (u.anchor,)) for u in units])
        for u in units:
            embedder.overrides[u.text] = embedder.vector("beacon") + 0.01 * embedder.vector(u.text)
    for d in range(12):
        text = f"beacon harbour lights lanterns {d}" if short_have_term else f"harbour lights lanterns {d}"
        embedder.overrides[text] = embedder.vector("harbour lights lanterns") + 0.2 * embedder.vector("beacon")
        put_text(ix, f"short{d:02d}", [text])
    ix.embed_missing(store)
    return ix, store, embedder


def _first_pool_docs(ix: Index, store: VectorStore, embedder: StubEmbedder, k: int) -> int:
    snap = store._snapshot()
    assert snap is not None
    lay = layout(ix, store, snap)
    qv = embedder.vector("beacon") / np.linalg.norm(embedder.vector("beacon"))
    positions, _ = vector_top(snap, lay, qv, k, None)
    return len(set(lay.doc[positions].tolist()))


def test_narrow_pool_deepens_past_crowding_docs(tmp_path: Path) -> None:
    """Review fix 8's intent: a pool of 3n chunks held by a few long docs must not cut the list short."""
    ix, store, embedder = _crowded(tmp_path, long_docs=3, short_have_term=True)
    assert _first_pool_docs(ix, store, embedder, 3 * 15) == 3  # siftd's pool would hold 3 docs
    hits, _ = search(ix, "beacon", n=15, store=store)
    assert len(hits) == 15 and all(h.via == {"vector", "keyword"} for h in hits)


def test_rrf_pool_deepens_past_crowding_docs(tmp_path: Path) -> None:
    ix, store, embedder = _crowded(tmp_path, long_docs=8, short_have_term=False)
    assert _first_pool_docs(ix, store, embedder, 300) == 8  # 320 long chunks fill both 300-deep lists
    hits, _ = search(ix, "beacon", n=15, store=store, fusion="rrf")
    assert len(hits) == 15
    assert sum(h.doc.startswith("short") for h in hits) == 7


# --- Scores order every list ---------------------------------------------------------


def _falls(hits: list) -> bool:
    return all(a.score >= b.score for a, b in zip(hits, hits[1:]))


@pytest.mark.parametrize("seed", SEEDS)
def test_scores_never_rise_along_a_list(tmp_path: Path, seed: int) -> None:
    """Hit.score orders its one list: keyword-only, narrow and rrf alike (a host sorts or
    thresholds on it)."""
    ix, store, _embedder, _texts = _hybrid(tmp_path, seed)
    for q in _queries(seed):
        for n in (1, 5, 30):
            assert _falls(search(ix, q, n=n)[0]), (q, n)
            for fusion in FUSIONS:
                assert _falls(search(ix, q, n=n, store=store, fusion=fusion)[0]), (q, n, fusion)


def test_scores_never_rise_on_crowded_pools(tmp_path: Path) -> None:
    """The same law where both fusions deepen their pools."""
    for i, (long_docs, short_have_term) in enumerate(((3, True), (8, False))):
        ix, store, _embedder = _crowded(tmp_path / str(i), long_docs, short_have_term)
        for fusion in FUSIONS:
            for n in (5, 15):
                assert _falls(search(ix, "beacon", n=n, store=store, fusion=fusion)[0]), (fusion, n)


@pytest.mark.parametrize("seed", SEEDS)
def test_a_hit_anchor_is_one_of_its_anchors(tmp_path: Path, seed: int) -> None:
    """A host reads both: siftd marks the matched turn from ``anchor`` and enriches exchanges
    from ``anchors``. Docs here have one chunk per unit, so the doc's best keyword unit and the
    chunk a fusion chose are often different turns."""
    embedder = StubEmbedder()
    store = VectorStore(tmp_path / "v", embedder)
    ix = Index.ensure_schema(sqlite3.connect(":memory:"))
    for doc, texts in corpus(seed, units=6).items():
        units = [Unit(f"{doc}#{i}", t) for i, t in enumerate(texts)]
        ix.put(doc, units, [Chunk(u.text, (u.anchor,)) for u in units])
    ix.embed_missing(store)
    for q in _queries(seed):
        for n in (1, 5, 30):
            for st, fusion in ((None, "narrow"), (store, "narrow"), (store, "rrf")):
                for hit in search(ix, q, n=n, store=st, fusion=fusion)[0]:  # type: ignore[arg-type]
                    assert hit.anchor in hit.anchors, (q, n, fusion, hit)
                    assert all(hit.text[a:b] for a, b in hit.marks)


@pytest.mark.parametrize("seed", SEEDS)
def test_a_vector_hit_carries_its_chunk_cosine(tmp_path: Path, seed: int) -> None:
    """A host's similarity threshold (siftd's ``--threshold`` and first-mention gate) reads a
    chunk's cosine, not ``score``: an RRF score is a fused rank below 0.1, a narrow one an MMR
    score. ``cosine`` is the hit's chunk's cosine whenever the doc was found by vector, the
    same number in every fusion, and None otherwise."""
    embedder = StubEmbedder()
    store = VectorStore(tmp_path / "v", embedder)
    ix = Index.ensure_schema(sqlite3.connect(":memory:"))
    text_of = {}
    for doc, texts in corpus(seed, units=6).items():
        units = [Unit(f"{doc}#{i}", t) for i, t in enumerate(texts)]
        ix.put(doc, units, [Chunk(u.text, (u.anchor,)) for u in units])
        text_of |= {u.anchor: u.text for u in units}
    ix.embed_missing(store)

    def unit(v: np.ndarray) -> np.ndarray:
        return v / np.linalg.norm(v)

    seen = 0
    for q in _queries(seed):
        qv = unit(embedder.vector(q))
        assert all(h.cosine is None for h in search(ix, q, n=30)[0])
        for fusion in FUSIONS:
            for hit in search(ix, q, n=30, store=store, fusion=fusion)[0]:
                if "vector" not in hit.via:
                    assert hit.cosine is None, (q, fusion, hit)
                    continue
                (anchor,) = hit.anchors
                assert hit.cosine == pytest.approx(float(unit(embedder.vector(text_of[anchor])) @ qv), abs=1e-6)
                seen += 1
    assert seen


# --- Degradation ---------------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_degradation(tmp_path: Path, seed: int) -> None:
    ix, store, embedder, texts = _hybrid(tmp_path, seed)
    rng = random.Random(seed)
    scope = set(rng.sample(sorted(texts), 25))
    empty = VectorStore(tmp_path / "empty", StubEmbedder("other|space"))
    unembedded = VectorStore(tmp_path / f"v{seed}", StubEmbedder("third|space"))
    unembedded.add(["unrelated"], np.ones((1, DIM), np.float32))
    for q in _queries(seed):
        for sc in (None, scope):
            in_scope = len(texts) if sc is None else len(sc)
            for fusion in FUSIONS:
                keyword, rem = search(ix, q, n=7, scope=sc)
                assert rem.engine == "keyword" and rem.reason == "no-store" and rem.unvectored == in_scope
                embedder.unavailable = True
                down = search(ix, q, n=7, scope=sc, store=store, fusion=fusion)
                embedder.unavailable = False
                assert down == (keyword, rem.__class__("keyword", "embedder-unavailable", in_scope, rem.or_fallback))
                for no_vectors in (empty, unembedded):
                    got = search(ix, q, n=7, scope=sc, store=no_vectors, fusion=fusion)
                    assert got == (keyword, rem.__class__("keyword", "no-vectors", in_scope, rem.or_fallback))
                hybrid = search(ix, q, n=7, scope=sc, store=store, fusion=fusion)[1]
                assert hybrid.engine == "hybrid" and hybrid.reason is None and hybrid.unvectored == 0


def test_unvectored_is_exact(tmp_path: Path) -> None:
    embedder = StubEmbedder()
    store = VectorStore(tmp_path / "v", embedder)
    ix = Index.ensure_schema(sqlite3.connect(":memory:"))
    for i in range(10):
        put_text(ix, f"d{i}", [f"alpha {i}"])
    ix.embed_missing(store, max_texts=4)
    hits, rem = search(ix, "alpha", n=10, store=store)
    assert rem.unvectored == 6 and len(hits) == 10
    assert search(ix, "alpha", scope={"d0", "d9"}, store=store)[1].unvectored == 1
    calls = embedder.calls
    with pytest.raises(ValueError, match="max_texts"):
        ix.embed_missing(store, max_texts=-1)  # it sliced missing[:-1]: all but one text
    assert embedder.calls == calls
    assert ix.embed_missing(store, max_texts=0).embedded == 0 and embedder.calls == calls


def test_only_embedder_unavailable_degrades(tmp_path: Path) -> None:
    class Broken(StubEmbedder):
        def embed(self, texts, role):
            if role == "query":
                raise RuntimeError("a bug, not an outage")
            return super().embed(texts, role)

    store = VectorStore(tmp_path / "v", Broken())
    ix = Index.ensure_schema(sqlite3.connect(":memory:"))
    put_text(ix, "d", ["alpha"])
    ix.embed_missing(store)
    with pytest.raises(RuntimeError, match="a bug"):
        search(ix, "alpha", store=store)
    assert EmbedderUnavailable.__mro__[1] is Exception


# --- Determinism and cache transparency ---------------------------------------------


def _dump(ix: Index, store: VectorStore) -> dict:
    """Everything the index holds, by content: doc ords, unit ids and store rows are addresses, not content."""
    snap = store._snapshot()
    conn = ix.conn
    out: dict = {}
    for ord_, doc in conn.execute("SELECT ord, doc FROM searchidx_docs ORDER BY doc"):
        units = conn.execute("SELECT anchor, text FROM searchidx_units WHERE doc = ? ORDER BY id", (ord_,)).fetchall()
        chunks = conn.execute(
            "SELECT ord, kind, hex(sha), anchors, text FROM searchidx_chunks WHERE doc = ? ORDER BY ord", (ord_,)
        ).fetchall()
        vrows = conn.execute("SELECT space, rows FROM searchidx_vrows WHERE doc = ?", (ord_,)).fetchall()
        vecs = [
            (space, [snap.matrix[r].tobytes().hex() for r in np.frombuffer(rows, "<i4")])
            for space, rows in vrows
            if snap is not None
        ]
        out[doc] = (units, chunks, vecs)
    meta = dict(conn.execute("SELECT key, value FROM searchidx_meta WHERE key NOT IN ('holder', 'generation')"))
    return {"docs": out, "meta": meta}


def _results(ix: Index, store: VectorStore, seed: int) -> list:
    out = []
    for q in _queries(seed):
        out.append(search(ix, q, n=8))
        for fusion in FUSIONS:
            out.append(search(ix, q, n=8, store=store, fusion=fusion))
    return out


@pytest.mark.parametrize("seed", SEEDS)
def test_history_independence(tmp_path: Path, seed: int) -> None:
    final = corpus(seed, docs=30)
    rng = random.Random(seed)

    def build(name: str, shuffle: bool) -> tuple[Index, VectorStore]:
        store = VectorStore(tmp_path / name, StubEmbedder())
        ix = Index.ensure_schema(sqlite3.connect(":memory:"))
        order = sorted(final)
        if shuffle:
            rng.shuffle(order)
            for doc in order[:10]:  # junk that is later replaced or deleted
                put_text(ix, doc, ["stale text " + doc])
                ix.embed_missing(store)
            for i in range(5):
                put_text(ix, f"gone-{i}", ["temporary words"])
            ix.embed_missing(store)
            for i in range(5):
                ix.delete(f"gone-{i}")
        for doc in order:
            put_text(ix, doc, final[doc])
            if shuffle and rng.random() < 0.3:
                ix.embed_missing(store)
        ix.embed_missing(store)
        return ix, store

    a, sa = build("a", shuffle=False)
    b, sb = build("b", shuffle=True)
    assert _dump(a, sa) == _dump(b, sb)
    assert _results(a, sa, seed) == _results(b, sb, seed)


_PROBE = """
import json, sqlite3, sys
sys.path.insert(0, {tests!r})
from conftest import StubEmbedder, corpus, load
from ftsvec import Index, VectorStore, search, doc_vectors
store = VectorStore(__import__("pathlib").Path({root!r}), StubEmbedder())
ix = Index.ensure_schema(sqlite3.connect(":memory:"))
load(ix, corpus(3, docs=30))
ix.embed_missing(store)
def show(result):  # a frozenset's repr follows string hashes, so print via sorted
    hits, rem = result
    return repr(([(h.doc, h.score, h.anchor, h.anchors, h.kind, h.text, h.marks, sorted(h.via)) for h in hits], rem))
out = []
for q in ["alpha", "bravo charlie", "del*", "zulu", "nothing"]:
    for fusion in ("narrow", "rrf"):
        out.append(show(search(ix, q, n=8, store=store, fusion=fusion)))
    out.append(show(search(ix, q, n=8)))
dv = doc_vectors(ix, store)
out.append(repr((dv.ids, dv.vectors.tobytes().hex(), dv.chunks.tolist())))
print(json.dumps(out))
"""


def test_results_ignore_hash_seed(tmp_path: Path) -> None:
    outputs = set()
    for i, seed in enumerate(("0", "1", "2", "3", "4242", "random", "random", "random")):
        code = _PROBE.format(tests=str(Path(__file__).parent), root=str(tmp_path / f"s{i}"))
        env = {k: v for k, v in os.environ.items() if k != "PYTHONHASHSEED"} | {"PYTHONHASHSEED": seed}
        done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
        outputs.add(done.stdout)
    assert len(outputs) == 1


# --- Content addressing ----------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_unchanged_reput_makes_no_embed_calls(tmp_path: Path, seed: int) -> None:
    ix, store, embedder, texts = _hybrid(tmp_path, seed)
    calls = embedder.calls
    for doc, units in texts.items():
        put_text(ix, doc, units)
    cov = ix.embed_missing(store)
    assert embedder.calls == calls and cov.embedded == 0


def test_chunker_change_keeps_vectors_whose_text_did_not_change(tmp_path: Path) -> None:
    """Note 05 section 7: vectors key on (chunk text, embedder identity), never on the chunker."""
    from ftsvec import Chunk, Unit

    embedder = StubEmbedder()
    store = VectorStore(tmp_path / "v", embedder)
    ix = Index.ensure_schema(sqlite3.connect(":memory:"))
    units = [Unit(f"u{i}", f"exchange number {i}") for i in range(4)]
    t = [u.text for u in units]
    old = [Chunk(t[0], ("u0",)), Chunk(f"{t[1]}\n\n{t[2]}", ("u1", "u2")), Chunk(t[3], ("u3",))]
    new = [Chunk(t[0], ("u0",)), Chunk(t[1], ("u1",)), Chunk(t[2], ("u2",)), Chunk(t[3], ("u3",))]
    ix.put("d", units, old)
    ix.embed_missing(store)
    before = embedder.calls
    ix.put("d", units, new)  # a new chunker: same units, different grouping
    cov = ix.embed_missing(store)
    assert embedder.calls - before == 2 == cov.embedded  # only u1 and u2 alone are new texts
    assert embedder.batches[-1] == [t[1], t[2]]
    assert cov.reused == 2  # u0 and u3 kept their vectors

    other = VectorStore(tmp_path / "v", StubEmbedder("stub|bow|v1|32|prefix=passage:"))
    assert other.space != store.space  # another input prefix is another space
    assert other._rows_for([chunk_key(t[0])])[1] == {}


def test_dump_helper_sees_content(tmp_path: Path) -> None:
    ix, store, _e, _t = _hybrid(tmp_path, 0, docs=3)
    assert json.dumps(_dump(ix, store), default=str)
