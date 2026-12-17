from __future__ import annotations

import dataclasses
import json
import os
import random
import re
import shutil
import sqlite3
import statistics
import subprocess
import tempfile
import time
from collections import Counter
from collections.abc import Hashable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest

import ftsvec
from ftsvec import query as grammar
from ftsvec.rank import POOL, RECALL, mmr, rrf
from ftsvec.search import _keyword_docs, _unit_hits
from ftsvec.vectors import resolved, scope_ords, vector_top

from .adopt import Adopted, adopt

SIFTD_SRC = os.environ.get("SIFTD_SRC")
FROZEN = os.environ.get("FROZEN")
SIFTD_PYTHON = os.environ.get("SIFTD_PYTHON")

pytestmark = pytest.mark.skipif(not (SIFTD_SRC and FROZEN), reason="parity lane: set SIFTD_SRC and FROZEN")

SIDE = Path(__file__).resolve().parent / "siftd_side.py"
BLAS_THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
SEED = 20261207
NARROW_TOL = 1e-6
#: A float32 cosine is one GEMV row. siftd computes it over its sidecar file (dead rows
#: included), the library over its deduplicated store: the same row lands at another
#: offset, and multithreaded BLAS splits the two matrices differently, rounding a row
#: by a unit or two in the last place (measured: up to 1.8e-7; rarer with
#: OPENBLAS_NUM_THREADS=1). Within this tolerance two cosines are a tie whose order may differ.
COSINE_TOL = 1e-6
#: FTS5 reads its one-row config table by SCAN on a connection's first use.
SCANNED = re.compile(r"^SCAN (main\.)?searchidx_(?!fts_config\b)\w+")
WORKSPACES = ("stream-archiver", "gruel.network", "rei-tools", "idp-eval", "margins")


@dataclass
class Lane:
    scratch: Path
    adopted: Adopted
    queries: list[dict]
    siftd: dict[tuple[int, str], dict]
    report: dict = field(default_factory=dict)


def _queries(embed_db: Path, siftd_db: Path) -> list[dict]:
    rng = random.Random(SEED)
    econ = sqlite3.connect(f"file:{embed_db}?mode=ro", uri=True)
    chunks = econ.execute("SELECT id, conversation_id, text FROM chunks WHERE chunk_type = 'exchange' ORDER BY id")
    chunks = chunks.fetchall()
    econ.close()
    sconn = sqlite3.connect(f"file:{siftd_db}?mode=ro&immutable=1", uri=True)
    in_workspace = {
        ws: {
            r[0]
            for r in sconn.execute(
                "SELECT c.id FROM conversations c JOIN workspaces w ON w.id = c.workspace_id"
                " WHERE w.path LIKE ? OR w.git_remote LIKE ?",
                (f"%{ws}%", f"%{ws}%"),
            )
        }
        for ws in WORKSPACES
    }
    sconn.close()

    def words_of(text: str) -> list[str]:
        return sorted({w.lower() for w in re.findall(r"[A-Za-z]{4,}", text)})

    out: list[dict] = []

    def add(cid: str, text: str, n: int, k: int, **extra) -> bool:
        words = words_of(text)
        if len(words) < k:
            return False
        out.append({"id": len(out), "q": " ".join(rng.sample(words, k)), "vector_of": cid, "n": n, **extra})
        return True

    pool = list(chunks)
    rng.shuffle(pool)
    it = iter(pool)
    for n, count in ((10, 200), (25, 40), (100, 10)):
        made = 0
        while made < count:
            cid, _conv, text = next(it)
            made += add(cid, text, n, 1 + made % 3, kind=f"n={n}")
    for _ in range(10):
        cid, _conv, _text = next(it)
        out.append({"id": len(out), "q": "zqxjv", "vector_of": cid, "n": 10, "kind": "no-keyword-hit"})
    for i in range(40):
        ws = WORKSPACES[i % len(WORKSPACES)]
        candidates = [c for c in chunks if c[1] in in_workspace[ws]]
        while True:
            cid, _conv, text = rng.choice(candidates)
            if add(cid, text, 10, 1 + i % 3, kind="scoped", workspace=ws):
                break
    made = 0
    while made < 40:
        cid, conv, _text = next(it)
        _other, other_conv, other_text = next(it)
        if other_conv != conv:
            made += add(cid, other_text, 10, 1 + made % 3, kind="disagree")
    return out


@pytest.fixture(scope="module")
def lane():
    if not SIFTD_PYTHON:
        pytest.skip("SIFTD_PYTHON names no Python with siftd installed (./dev parity builds one)")
    frozen = Path(FROZEN or "") / "data"
    before = _frozen_state(frozen)
    scratch = Path(tempfile.mkdtemp(prefix="ftsvec-parity-", dir=os.environ.get("PARITY_SCRATCH")))
    try:
        for name in ("embeddings.db", "embeddings.vectors.f32", "embeddings.vectors.rows"):
            shutil.copyfile(frozen / name, scratch / name)
        # siftd's read-only opens of a WAL database create -wal/-shm files beside it.
        siftd_db = scratch / "siftd.db"
        try:
            os.link(frozen / "siftd.db", siftd_db)
        except OSError:
            shutil.copyfile(frozen / "siftd.db", siftd_db)
        t0 = time.perf_counter()
        adopted = adopt(siftd_db, scratch / "embeddings.db", scratch / "index.db", scratch / "vectors")
        adopt_s = time.perf_counter() - t0
        queries = _queries(scratch / "embeddings.db", siftd_db)
        siftd, siftd_s = _run_siftd(scratch, siftd_db, queries)
        lane = Lane(scratch, adopted, queries, siftd)
        lane.report["adoption"] = {
            "seconds": round(adopt_s, 2),
            "coverage": dataclasses.asdict(adopted.coverage),
            "sidecar_rows_checked": adopted.sidecar_rows_checked,
            "reassigned_chunks": len(adopted.reassigned),
        }
        lane.report["siftd_side_seconds"] = round(siftd_s, 2)
        yield lane
        path = Path(os.environ.get("PARITY_REPORT") or Path(tempfile.gettempdir()) / "ftsvec-parity-report.json")
        path.write_text(json.dumps(lane.report, indent=2, default=str))
        print(f"\nparity report: {path}")
        assert _frozen_state(frozen) == before, "FROZEN/data changed during the lane"
    finally:
        if not os.environ.get("PARITY_KEEP"):
            shutil.rmtree(scratch, ignore_errors=True)


def _frozen_state(frozen: Path) -> list[tuple[str, int, int]]:
    return sorted((p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in frozen.iterdir())


def _run_siftd(scratch: Path, siftd_db: Path, queries: list[dict]) -> tuple[dict, float]:
    home = scratch / "home"
    env = {"PATH": os.environ.get("PATH", ""), "HOME": str(home), "TZ": "UTC"}
    env |= {k: os.environ[k] for k in BLAS_THREADS if k in os.environ}
    for name in ("data", "config", "state", "cache"):
        (home / name).mkdir(parents=True)
        env[f"XDG_{name.upper()}_HOME"] = str(home / name)
    job = {
        "siftd_db": str(siftd_db),
        "embed_db": str(scratch / "embeddings.db"),
        "queries": queries,
        "fusions": ["narrow", "rrf"],
    }
    (scratch / "job.json").write_text(json.dumps(job))
    t0 = time.perf_counter()
    subprocess.run(
        [SIFTD_PYTHON or "", "-I", str(SIDE), str(scratch / "job.json"), str(scratch / "siftd.json")],
        env=env,
        check=True,
    )
    elapsed = time.perf_counter() - t0
    out = json.loads((scratch / "siftd.json").read_text())
    return {(r["id"], r["fusion"]): r for r in out}, elapsed


Ranked = list[tuple[Hashable, float]]


def _by_conversation(results: list[dict]) -> Ranked:
    seen: dict[str, float] = {}
    for r in results:
        seen.setdefault(r["conversation_id"], r["score"])
    return list(seen.items())


def _same(a: Ranked, b: Ranked, tol: float) -> bool:
    return len(a) == len(b) and all(x[0] == y[0] and abs(x[1] - y[1]) <= tol for x, y in zip(a, b, strict=True))


def _tie_difference(a: Ranked, b: Ranked, tol: float = 0.0) -> str | None:
    if len(a) != len(b):
        return f"lengths {len(a)} and {len(b)}"
    for i, (x, y) in enumerate(zip(a, b, strict=True)):
        if abs(x[1] - y[1]) > tol:
            return f"scores differ at {i}: {x} vs {y}"
    i = 0
    while i < len(a):
        j = i + 1
        while j < len(a) and abs(a[j][1] - a[i][1]) <= tol:
            j += 1
        if j < len(a) and Counter(x[0] for x in a[i:j]) != Counter(x[0] for x in b[i:j]):
            return f"members differ in the run {i}..{j - 1} at score {a[i][1]}"
        i = j
    return None


def _query_vector(raw: np.ndarray) -> np.ndarray:
    return raw / np.linalg.norm(raw)


def _unit_rows(block: np.ndarray) -> np.ndarray:
    return block / np.where((n := np.linalg.norm(block, axis=1, keepdims=True)) == 0, 1, n)


@dataclass
class Verdict:
    kind: str
    detail: str = ""


class _Unexplained(Exception):
    pass


class Judge:
    def __init__(self, lane: Lane) -> None:
        self.lane = lane
        self.a = lane.adopted
        self.conn = self.a.index.conn
        with resolved(self.a.index, self.a.store) as got:
            assert got is not None
            self.snap, self.lay = got
        self.names = dict(self.conn.execute("SELECT ord, doc FROM searchidx_docs"))

    def _siftd_mmr_vectors(self, chunk_ids: Sequence[str]) -> np.ndarray:
        as_siftd_loads_them = _unit_rows(np.stack([self.a.vectors[c] for c in chunk_ids]))
        renormalized_as_siftd_mmr_does = _unit_rows(as_siftd_loads_them)
        return renormalized_as_siftd_mmr_does

    def _first_n_selections(self, scores, vectors, docs, n: int, replay: Sequence[int] = ()) -> Ranked:
        picks, order = mmr(np.asarray(scores, np.float32), vectors, np.asarray(docs), n, replay=replay)
        within = set(order[:n])
        return [(docs[i], s) for i, s in picks if i in within]

    def _vector_difference(self, own: Ranked, theirs: Ranked, qv: np.ndarray) -> tuple[str, str]:
        if own == theirs:
            return "same", ""
        if not _tie_difference(own, theirs):
            return "ties", ""
        if not _tie_difference(own, theirs, COSINE_TOL):
            return "rounding", ""
        moved = {self.a.chunk_at[c]: k for c, k in self.a.reassigned.items()}
        for key, x in own:
            if key in moved and abs(x - float(qv @ _query_vector(self.a.vectors[moved[key]]))) > COSINE_TOL:
                return "unexplained", f"{key} does not score by its text's kept vector"
        a = [p for p in own if p[0] not in moved]
        b = [p for p in theirs if p[0] not in moved]
        m = min(len(a), len(b))
        if len(a) == len(own) and len(b) == len(theirs):
            return "unexplained", _tie_difference(own, theirs, COSINE_TOL) or ""
        if why := _tie_difference(a[:m], b[:m], COSINE_TOL):
            return "unexplained", f"with the reassigned chunks set aside: {why}"
        if a[:m] == b[:m]:
            return "content-addressed", ""
        return ("ties" if not _tie_difference(a[:m], b[:m]) else "rounding") + "+content-addressed", ""

    def _replay(self, rows: list, n: int) -> Ranked:
        order = sorted(range(len(rows)), key=lambda i: rows[i][0], reverse=True)
        return self._first_n_selections(
            [rows[i][2] for i in order],
            self._siftd_mmr_vectors([rows[i][0] for i in order]),
            [rows[i][1] for i in order],
            n,
        )

    def _continue(self, rows: list, n: int, qv: np.ndarray) -> Ranked:
        keyed = []
        for c, conv, x in rows:
            kept = self.a.reassigned.get(c)
            score = float(qv @ _query_vector(self.a.vectors[kept])) if kept else x
            keyed.append((-score, self.a.chunk_at[c], kept or c, conv))
        keyed.sort()
        scores = np.array([-k[0] for k in keyed], np.float32)
        vectors = self._siftd_mmr_vectors([k[2] for k in keyed])
        docs = np.array([k[3] for k in keyed])
        depth, order = 3 * n, []
        while True:
            chosen, order = mmr(scores[:depth], vectors[:depth], docs[:depth], n, replay=order)
            if len(chosen) >= n or len(scores[:depth]) < depth:
                break
            depth *= 4
        out, ceiling = [], float("inf")
        for i, x in chosen:
            ceiling = min(ceiling, x)
            out.append((str(docs[i]), ceiling))
        return out

    def _covering(self, doc: str, anchor: str) -> list[int]:
        return self.a.covers.get((doc, anchor), [])

    def _lists(self, qv: np.ndarray, among, match, depth: int) -> tuple[Ranked, list[tuple]]:
        positions, scores = vector_top(self.snap, self.lay, qv, depth, among)
        v = [
            ((self.names[int(self.lay.doc_ord[p])], int(self.lay.chunk_ord[p])), float(x))
            for p, x in zip(positions, scores)
        ]
        return v, (_unit_hits(self.conn, match, among, depth) if match else [])

    def narrow(self, q: dict, s: Ranked, f: Ranked, inputs: dict) -> Verdict:
        n = q["n"]
        qv = _query_vector(self.a.vectors[q["vector_of"]])
        try:
            self._mmr_reproduces_siftd_pool(inputs["pool"], s, n)
            mine, reasons = self._recall_follows_rule(q, inputs, n)
            self._siftd_narrow_over_our_recall(inputs, n)
            reasons += self._pool_is_siftds(qv, mine, n, inputs)
            self._continuation_gives_list(f, inputs, n, qv)
        except _Unexplained as e:
            return Verdict("unexplained", str(e))
        if len(f) > len(s):
            reasons.append("extended")
        prefix_same = _same(f[: len(s)], s, NARROW_TOL)
        return _verdict(reasons, f"{len(s)} -> {len(f)} docs", extension_explains=prefix_same)

    def _mmr_reproduces_siftd_pool(self, pool: list, s: Ranked, n: int) -> None:
        if why := _tie_difference(self._replay(pool, n), s, NARROW_TOL):
            raise _Unexplained(f"the library's MMR over siftd's pool does not reproduce siftd: {why}")

    def _recall_follows_rule(self, q: dict, inputs: dict, n: int) -> tuple[set[str] | None, list[str]]:
        among = scope_ords(self.conn, inputs["scope"])
        found, _match, _or = _keyword_docs(self.conn, q["q"], among, max(RECALL, n))
        ours = [self.names[d.doc] for d in found]
        if (set(ours) ^ set(inputs["within"])) - set(inputs["tied_at_cut"]):
            raise _Unexplained("the library's recall is not its rule applied to siftd's FTS table")
        mine = set(ours) or (set(inputs["scope"]) if inputs["scope"] is not None else None)
        theirs = None if inputs["narrowed"] is None else set(inputs["narrowed"])
        reasons: list[str] = []
        if mine != theirs:
            if n > RECALL:
                reasons.append("recall-scales")
            if inputs["scope"] is not None:
                reasons.append("scoped-recall")
            if not reasons:
                if mine is None or theirs is None or (mine ^ theirs) - set(inputs["tied_at_cut"]):
                    raise _Unexplained(f"narrowed sets differ: {len(mine or ())} vs {len(theirs or ())}")
                reasons.append("ties")
        return mine, reasons

    def _siftd_narrow_over_our_recall(self, inputs: dict, n: int) -> None:
        first = _by_conversation([{"conversation_id": conv, "score": x} for _c, conv, x in inputs["first"]])
        if why := _tie_difference(self._replay(inputs["first_pool"], n), first, NARROW_TOL):
            raise _Unexplained(f"siftd's narrow over the library's recall is not the library's MMR: {why}")

    def _pool_is_siftds(self, qv: np.ndarray, mine: set[str] | None, n: int, inputs: dict) -> list[str]:
        narrowed = scope_ords(self.conn, mine) if mine is not None else None
        depth = 3 * n
        while True:
            positions, scores = vector_top(self.snap, self.lay, qv, depth, narrowed)
            if len(np.unique(self.lay.doc_ord[positions])) >= n or len(positions) < depth:
                break
            depth *= 4
        if depth != inputs["deep_depth"]:
            raise _Unexplained(f"pools deepen to {depth} here and {inputs['deep_depth']} in siftd")
        own = [
            ((self.names[int(self.lay.doc_ord[p])], int(self.lay.chunk_ord[p])), float(x))
            for p, x in zip(positions, scores)
        ]
        kind, why = self._vector_difference(own, [(self.a.chunk_at[c], x) for c, _conv, x in inputs["deep"]], qv)
        if kind == "unexplained":
            raise _Unexplained(f"the vector pools differ: {why}")
        return [k for k in kind.split("+") if k != "same"]

    def _continuation_gives_list(self, f: Ranked, inputs: dict, n: int, qv: np.ndarray) -> None:
        if why := _tie_difference(f, self._continue(inputs["deep"], n, qv), NARROW_TOL):
            raise _Unexplained(f"the library's MMR over siftd's deep pool does not give its list: {why}")

    def rrf(self, q: dict, s: Ranked, f: Ranked, inputs: dict) -> Verdict:
        n = q["n"]
        among = scope_ords(self.conn, inputs["scope"])
        match = grammar.parse_query(q["q"])
        qv = _query_vector(self.a.vectors[q["vector_of"]])
        base = max(POOL, 3 * n)
        try:
            self._fusion_reproduces_siftd(inputs, s, n)
            own_v, own_k = self._lists(qv, among, match, base)
            reasons = self._lists_match_siftd(own_v, own_k, inputs, qv)
            depth, own_v, own_k = self._fused_until_full(f, own_v, own_k, base, qv, among, match, n)
            if depth > base:
                reasons += self._deeper_lists_are_siftds(depth, own_v, own_k, inputs, f, s, n, qv, reasons)
        except _Unexplained as e:
            return Verdict("unexplained", str(e))
        return _verdict(reasons, f"lists {base} -> {depth} deep", extension_explains=True)

    def _fusion_reproduces_siftd(self, inputs: dict, s: Ranked, n: int) -> None:
        vector = [self.a.chunk_at[c] for c, _conv, _x in inputs["vector"]]
        keyword = [(conv, self.a.unit_of[(conv, eid)], eid) for conv, eid, _r in inputs["keyword"]]
        replayed = [(it.doc, it.fused()) for it in rrf(vector, keyword, self._covering, lambda d: d, n)]
        if why := _tie_difference(replayed, s):
            raise _Unexplained(f"the library's fusion of siftd's lists does not reproduce siftd: {why}")

    def _lists_match_siftd(self, own_v: Ranked, own_k: list[tuple], inputs: dict, qv: np.ndarray) -> list[str]:
        kind, why = self._vector_difference(own_v, [(self.a.chunk_at[c], x) for c, _conv, x in inputs["vector"]], qv)
        if kind == "unexplained":
            raise _Unexplained(f"the vector lists differ: {why}")
        reasons = kind.split("+")
        own_kw = [((self.names[d], anchor), rank) for _u, d, anchor, rank in own_k]
        theirs_kw = [((conv, eid), r) for conv, eid, r in inputs["keyword"]]
        if own_kw != theirs_kw:
            if why := _tie_difference(own_kw, theirs_kw):
                raise _Unexplained(f"the keyword lists differ beyond tie order: {why}")
            reasons.append("ties")
        return reasons

    def _fused_until_full(
        self, f: Ranked, own_v: Ranked, own_k: list[tuple], depth: int, qv: np.ndarray, among, match, n: int
    ) -> tuple[int, Ranked, list[tuple]]:
        while True:
            mine = rrf(
                [k for k, _x in own_v], [(self.names[d], u, a) for u, d, a, _r in own_k], self._covering, lambda d: d, n
            )
            if len(mine) >= n or (len(own_v) < depth and len(own_k) < depth):
                break
            depth *= 4
            deeper_v, own_k = self._lists(qv, among, match, depth)
            assert deeper_v[: len(own_v)] == own_v, "a deeper vector list must extend the shallower one"
            own_v = deeper_v
        if not _same(f, [(it.doc, it.fused()) for it in mine], 0.0):
            raise _Unexplained("the library's result is not its own fusion of its lists")
        return depth, own_v, own_k

    def _deeper_lists_are_siftds(
        self,
        depth: int,
        own_v: Ranked,
        own_k: list[tuple],
        inputs: dict,
        f: Ranked,
        s: Ranked,
        n: int,
        qv: np.ndarray,
        reasons: list[str],
    ) -> list[str]:
        if len(s) >= n and reasons == ["same"]:
            raise _Unexplained("the library deepened lists whose fusion siftd filled")
        deep = inputs["deep"].get(str(depth))
        if deep is None:
            raise _Unexplained(f"siftd's lists were not taken {depth} deep")
        their_v, their_k = deep
        kind, why = self._vector_difference(own_v, [(self.a.chunk_at[c], x) for c, _conv, x in their_v], qv)
        if kind == "unexplained":
            raise _Unexplained(f"the {depth}-deep vector lists differ: {why}")
        own_kw = [((self.names[d], anchor), rank) for _u, d, anchor, rank in own_k]
        if why := _tie_difference(own_kw, [((conv, eid), r) for conv, eid, r in their_k]):
            raise _Unexplained(f"the {depth}-deep keyword lists differ beyond tie order: {why}")
        fused = rrf(
            [self.a.chunk_at[c] for c, _conv, _x in their_v],
            [(conv, self.a.unit_of[(conv, eid)], eid) for conv, eid, _r in their_k],
            self._covering,
            lambda d: d,
            n,
        )
        if why := _tie_difference(f, [(it.doc, it.fused()) for it in fused]):
            raise _Unexplained(f"fusing siftd's {depth}-deep lists does not give the library's: {why}")
        return [*kind.split("+"), "extended"]


KINDS = ("ties", "rounding", "content-addressed", "recall-scales", "scoped-recall", "extended")


def _verdict(reasons: list[str], detail: str, *, extension_explains: bool = False) -> Verdict:
    parts = [k for k in KINDS if k in reasons]
    if parts == [] or (parts == ["extended"] and not extension_explains):
        parts.insert(0, "ties")
    return Verdict("+".join(parts), detail)


def _search(lane: Lane, q: dict, fusion: ftsvec.Fusion) -> tuple[list[ftsvec.Hit], ftsvec.Remainder, float]:
    a = lane.adopted
    a.embedder.query = a.vectors[q["vector_of"]]
    scope = lane.siftd[(q["id"], fusion)]["inputs"]["scope"]
    t0 = time.perf_counter()
    hits, rem = ftsvec.search(a.index, q["q"], n=q["n"], scope=scope, store=a.store, fusion=fusion)
    return hits, rem, (time.perf_counter() - t0) * 1000


def _classify(judge: Judge, q: dict, fusion: str, siftd: dict, hits: list[ftsvec.Hit]) -> Verdict:
    s = _by_conversation(siftd["results"])
    f = [(h.doc, h.score) for h in hits]
    tol = NARROW_TOL if fusion == "narrow" else 0.0
    if _same(f, s, tol):
        return Verdict("identical")
    if fusion == "narrow":
        return judge.narrow(q, s, f, siftd["inputs"])
    return judge.rrf(q, s, f, siftd["inputs"])


def _ms(values: list[float]) -> dict:
    values = sorted(values)
    return {
        "p50": round(statistics.median(values), 2),
        "p95": round(values[int(0.95 * (len(values) - 1))], 2),
        "max": round(values[-1], 2),
    }


def test_adoption_embeds_nothing(lane: Lane) -> None:
    cov = lane.adopted.coverage
    docs = lane.adopted.index.conn.execute("SELECT COUNT(*) FROM searchidx_docs").fetchone()[0]
    assert cov.embedded == 0
    assert cov.docs == docs == cov.vectored == 834
    assert lane.adopted.sidecar_rows_checked > 17_000


def test_search_matches_siftd(lane: Lane) -> None:
    judge = Judge(lane)
    counts: Counter[tuple[str, str]] = Counter()
    examples: dict[str, list] = {}
    unexplained = []
    for q in lane.queries:
        for fusion in ("narrow", "rrf"):
            siftd = lane.siftd[(q["id"], fusion)]
            hits, rem, _elapsed = _search(lane, q, fusion)
            assert rem.engine == "hybrid" and rem.unvectored == 0
            verdict = _classify(judge, q, fusion, siftd, hits)
            counts[(fusion, verdict.kind)] += 1
            sample = {
                "q": q["q"],
                "kind": q["kind"],
                "n": q["n"],
                "detail": verdict.detail,
                "siftd": [(d[-8:], round(x, 6)) for d, x in _by_conversation(siftd["results"])],
                "ftsvec": [(h.doc[-8:], round(h.score, 6)) for h in hits],
            }
            examples.setdefault(f"{fusion}/{verdict.kind}", [])
            if len(examples[f"{fusion}/{verdict.kind}"]) < 3:
                examples[f"{fusion}/{verdict.kind}"].append(sample)
            if verdict.kind == "unexplained":
                unexplained.append((fusion, sample))
    lane.report["queries"] = len(lane.queries)
    lane.report["by_kind"] = dict(Counter(q["kind"] for q in lane.queries))
    lane.report["verdicts"] = {f"{f}/{k}": c for (f, k), c in sorted(counts.items())}
    lane.report["examples"] = examples
    for fusion in ("narrow", "rrf"):
        assert sum(c for (f, _k), c in counts.items() if f == fusion) >= 200
    assert not unexplained, unexplained[:5]


def test_search_latency(lane: Lane) -> None:
    for q in lane.queries:
        _search(lane, q, "narrow")
    ours: dict[tuple[str, str], list[float]] = {}
    theirs: dict[tuple[str, str], list[float]] = {}
    for q in lane.queries:
        for fusion in ("narrow", "rrf"):
            mine = min(_search(lane, q, fusion)[2] for _ in range(3))
            for key in ((fusion, "all"), (fusion, q["kind"])):
                ours.setdefault(key, []).append(mine)
                theirs.setdefault(key, []).append(lane.siftd[(q["id"], fusion)]["ms"])
    lane.report["search_ms"] = {
        "library": {f"{f}/{k}": _ms(v) for (f, k), v in ours.items()},
        "siftd_hybrid_search": {f"{f}/{k}": _ms(v) for (f, k), v in theirs.items()},
        "load_average": os.getloadavg(),
        "cpus": os.cpu_count(),
        "blas_threads": {k: os.environ.get(k) for k in BLAS_THREADS},
    }


def test_deleting_a_doc_does_not_scan_and_snippets_survive(lane: Lane) -> None:
    copy = lane.scratch / "delete.db"
    shutil.copyfile(lane.scratch / "index.db", copy)
    conn = sqlite3.connect(copy, isolation_level=None)
    ix = ftsvec.Index(conn)
    docs = [r[0] for r in conn.execute("SELECT doc FROM searchidx_docs ORDER BY doc")]
    victims = random.Random(SEED).sample(docs, 100)
    statements: list[str] = []
    timings = []
    for i, doc in enumerate(victims):
        conn.execute("BEGIN")
        if i == 0:
            conn.set_trace_callback(statements.append)
        t0 = time.perf_counter()
        ix.delete(doc)
        timings.append((time.perf_counter() - t0) * 1000)
        conn.set_trace_callback(None)
        conn.execute("COMMIT")
    scans = [
        (sql, row[3])
        for sql in statements
        if sql.lstrip().upper().startswith(("SELECT", "INSERT", "UPDATE", "DELETE"))
        for row in conn.execute("EXPLAIN QUERY PLAN " + sql)
        if SCANNED.search(row[3])
    ]
    assert statements and not scans, scans
    conn.execute("INSERT INTO searchidx_fts(searchidx_fts) VALUES ('integrity-check')")
    hits, _rem = ftsvec.search(ix, "error", n=20)
    assert hits and all(h.marks for h in hits)
    assert all("error" in h.text[a:b].lower() for h in hits for a, b in h.marks)
    assert not {h.doc for h in hits} & set(victims)

    control = sqlite3.connect(lane.scratch / "control.db", isolation_level=None)
    control.execute(
        "CREATE VIRTUAL TABLE f USING fts5(text, conversation_id UNINDEXED, tokenize='porter unicode61 remove_diacritics 1')"
    )
    rows = lane.adopted.index.conn.execute(
        "SELECT u.text, d.doc FROM searchidx_units u JOIN searchidx_docs d ON d.ord = u.doc ORDER BY u.id"
    )
    control.execute("BEGIN")
    control.executemany("INSERT INTO f (text, conversation_id) VALUES (?, ?)", rows)
    control.execute("COMMIT")
    control_ms = []
    for doc in victims:
        t0 = time.perf_counter()
        control.execute("DELETE FROM f WHERE conversation_id = ?", (doc,))
        control_ms.append((time.perf_counter() - t0) * 1000)
    plan = control.execute("EXPLAIN QUERY PLAN DELETE FROM f WHERE conversation_id = 'x'").fetchall()
    lane.report["delete_ms"] = {"library": _ms(timings), "unindexed_column_control": _ms(control_ms)}
    lane.report["delete_control_plan"] = [r[3] for r in plan]


def test_chunker_change_keeps_vectors(lane: Lane) -> None:
    copy = lane.scratch / "rechunk.db"
    shutil.copyfile(lane.scratch / "index.db", copy)
    conn = sqlite3.connect(copy)
    ix = ftsvec.Index(conn)
    rng = random.Random(SEED + 1)
    docs = rng.sample([r[0] for r in conn.execute("SELECT doc FROM searchidx_docs ORDER BY doc")], 100)

    class Counting:
        identity = lane.adopted.embedder.identity

        def __init__(self) -> None:
            self.texts: list[str] = []

        def embed(self, texts, role):
            self.texts += texts
            return np.random.default_rng(len(self.texts)).normal(size=(len(texts), 384)).astype(np.float32)

    shutil.copytree(lane.scratch / "vectors", lane.scratch / "rechunk-vectors")
    stored = ftsvec.VectorStore(lane.scratch / "rechunk-vectors", Counting())
    assert stored.space == lane.adopted.store.space
    kept = new = 0
    new_texts: set[str] = set()
    for doc in docs:
        ord_ = conn.execute("SELECT ord FROM searchidx_docs WHERE doc = ?", (doc,)).fetchone()[0]
        units = [
            ftsvec.Unit(a, t)
            for a, t in conn.execute("SELECT anchor, text FROM searchidx_units WHERE doc = ? ORDER BY id", (ord_,))
        ]
        chunks = []
        for kind, anchors, text in conn.execute(
            "SELECT kind, anchors, text FROM searchidx_chunks WHERE doc = ? ORDER BY ord", (ord_,)
        ):
            anchors = tuple(json.loads(anchors))
            if kind == "exchange" and len(text) > 600:
                half = len(text) // 2
                chunks += [ftsvec.Chunk(text[:half], anchors, kind), ftsvec.Chunk(text[half:], anchors, kind)]
                new_texts |= {text[:half], text[half:]}
                new += 2
            else:
                chunks.append(ftsvec.Chunk(text, anchors, kind))
                kept += 1
        ix.put(doc, units, chunks)
    cov = ix.embed_missing(stored)
    embedder = stored.embedder
    assert isinstance(embedder, Counting)
    _epoch, already = lane.adopted.store._rows_for(ftsvec_key(t) for t in new_texts)
    assert cov.embedded == len(embedder.texts) == len(new_texts) - len(already)
    assert set(embedder.texts) == new_texts - {t for t in new_texts if ftsvec_key(t) in already}
    assert cov.vectored == cov.docs
    lane.report["chunker_change"] = {
        "docs": len(docs),
        "unchanged_chunks": kept,
        "new_chunks": new,
        "embedded": cov.embedded,
        "reused_texts": cov.reused,
    }


def ftsvec_key(text: str) -> bytes:
    from ftsvec.keys import chunk_key

    return chunk_key(text)
