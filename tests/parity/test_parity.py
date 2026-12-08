"""The outside judge: the library's search against siftd's own, on the frozen snapshot.

Opt-in. Skipped unless both are set:

- ``SIFTD_SRC``: a siftd checkout (only read);
- ``FROZEN``: the frozen snapshot (``data/siftd.db``, ``data/embeddings.db``,
  ``data/embeddings.vectors.{f32,rows}``), only read;

and ``SIFTD_PYTHON`` names a Python with siftd installed (``./dev parity`` builds
one from ``SIFTD_SRC``, offline and not editable). The siftd process runs with
HOME and every XDG directory pointed at fresh scratch directories.

What it does:

1. Copies ``embeddings.db`` and its two sidecar files to scratch and adopts them,
   with ``siftd.db``'s ``content_fts`` rows, into a library index and store. No text
   is embedded (``adopt.py``).
2. Draws queries from the corpus. There is no embedder (no network, no model), so a
   stored chunk vector is the query vector and words of that chunk's text are the
   keywords. siftd's ``hybrid_search`` is called below its embedder with a backend
   that returns that vector.
3. Compares, per query and fusion, the conversation ids, their order and their
   scores. siftd's narrow list is chunks, so it is read as conversations by first
   appearance (the library returns one hit per doc).

Every difference must be explained, by a check, as one of these approved classes;
anything else fails:

- ``ties`` (review fix 9). siftd breaks equal cosines on chunk row/ULID order and
  equal fused scores on chunk ULIDs; the library on ``(doc, chunk ord)``. Shown by
  three checks: replaying siftd's own lists through the library's fusion code
  reproduces siftd's result; the library's lists equal siftd's except for order
  within runs of equal score; and the library's result is its fusion of its lists.
- ``rounding``. The same three checks, where the lists agree only within 1e-6 per
  cosine: siftd scores against its sidecar file, the library against its
  deduplicated store, and multithreaded BLAS rounds a row by an ulp or two
  depending on where it sits (none occur with ``OPENBLAS_NUM_THREADS=1``). Order may
  then differ between cosines that close.
- ``content-addressed`` (design: a vector is keyed on its text). Seven chunks repeat
  an earlier chunk's text but were stored with a vector up to 4e-4 away (embedding
  batches are not bit-reproducible). The store keeps one vector per text, so those
  chunks score by the earlier vector and move a little in the vector lists. Shown by
  the ``ties`` checks with those chunks set aside, and by their scores equalling the
  cosine to the kept vector.
- ``extended`` (review fix 8). siftd's narrow returns n chunks, which can cover fewer
  than n conversations; the library continues to n docs. siftd's list is a prefix.
  RRF likewise: siftd's fusion of 300-deep lists can hold fewer than n
  conversations; the library deepens both lists until it holds n. Its lists at
  depth 300 are siftd's (by the ``ties`` checks); deeper ranks can add keyword or
  vector terms to docs already listed, so scores may rise.
- ``recall-scales`` (review fix 8). For n > 40 the library's narrow recall is n
  conversations, siftd's 40.
- ``scoped-recall`` (design section 10, needs the owner's sign-off). siftd's narrow
  recall is global and then intersected with the scope; the library recalls within
  the scope.

The report (counts per class, examples, latencies) goes to ``PARITY_REPORT``
(default ``ftsvec-parity-report.json`` in the system temp dir).
"""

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
from ftsvec.vectors import layout, scope_ords, vector_top

from .adopt import Adopted, adopt

SIFTD_SRC = os.environ.get("SIFTD_SRC")
FROZEN = os.environ.get("FROZEN")
SIFTD_PYTHON = os.environ.get("SIFTD_PYTHON")

pytestmark = pytest.mark.skipif(not (SIFTD_SRC and FROZEN), reason="parity lane: set SIFTD_SRC and FROZEN")

SIDE = Path(__file__).resolve().parent / "siftd_side.py"
BLAS_THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
SEED = 20261207
#: siftd reports narrow scores as float64 from float32 parts; the library keeps float32.
NARROW_TOL = 1e-6
#: A float32 cosine is one GEMV row. siftd computes it over its sidecar file (dead rows
#: included), the library over its deduplicated store: the same row lands at another
#: offset, and multithreaded BLAS splits the two matrices differently, rounding a row
#: by a unit or two in the last place (measured: up to 1.8e-7; none with
#: OPENBLAS_NUM_THREADS=1). Within this tolerance two cosines are a tie whose order may differ.
COSINE_TOL = 1e-6
#: A plan step that reads a whole index table, FTS5's shadow tables included. (FTS5
#: reads its one-row config table by SCAN on a connection's first use; that is
#: constant work and not listed.)
SCANNED = re.compile(r"^SCAN (main\.)?searchidx_(?!fts_config\b)\w+")
WORKSPACES = ("stream-archiver", "gruel.network", "rei-tools", "idp-eval", "margins")


# --- the lane ------------------------------------------------------------------------


@dataclass
class Lane:
    scratch: Path
    adopted: Adopted
    queries: list[dict]
    siftd: dict[tuple[int, str], dict]
    report: dict = field(default_factory=dict)


def _queries(embed_db: Path, siftd_db: Path) -> list[dict]:
    """Deterministic queries: 200 at n=10, 40 at n=25, 10 with no keyword hit, 10 at n=100,
    and 40 scoped to a workspace (siftd's own workspace filter builds the scope)."""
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
    return out


@pytest.fixture(scope="module")
def lane():
    if not SIFTD_PYTHON:
        pytest.skip("SIFTD_PYTHON names no Python with siftd installed (./dev parity builds one)")
    frozen = Path(FROZEN or "") / "data"
    scratch = Path(tempfile.mkdtemp(prefix="ftsvec-parity-", dir=os.environ.get("PARITY_SCRATCH")))
    try:
        for name in ("embeddings.db", "embeddings.vectors.f32", "embeddings.vectors.rows"):
            shutil.copyfile(frozen / name, scratch / name)
        t0 = time.perf_counter()
        adopted = adopt(frozen / "siftd.db", scratch / "embeddings.db", scratch / "index.db", scratch / "vectors")
        adopt_s = time.perf_counter() - t0
        queries = _queries(scratch / "embeddings.db", frozen / "siftd.db")
        siftd, siftd_s = _run_siftd(scratch, frozen / "siftd.db", queries)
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
    finally:
        if not os.environ.get("PARITY_KEEP"):
            shutil.rmtree(scratch, ignore_errors=True)


def _run_siftd(scratch: Path, siftd_db: Path, queries: list[dict]) -> tuple[dict, float]:
    home = scratch / "home"
    env = {"PATH": os.environ.get("PATH", ""), "HOME": str(home), "TZ": "UTC"}
    env |= {k: os.environ[k] for k in BLAS_THREADS if k in os.environ}  # both sides time alike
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


# --- comparison helpers ----------------------------------------------------------------


Ranked = list[tuple[Hashable, float]]


def _by_conversation(results: list[dict]) -> Ranked:
    """siftd's chunk list read as conversations, by first appearance."""
    seen: dict[str, float] = {}
    for r in results:
        seen.setdefault(r["conversation_id"], r["score"])
    return list(seen.items())


def _same(a: Ranked, b: Ranked, tol: float) -> bool:
    return len(a) == len(b) and all(x[0] == y[0] and abs(x[1] - y[1]) <= tol for x, y in zip(a, b, strict=True))


def _tie_difference(a: Ranked, b: Ranked, tol: float = 0.0) -> str | None:
    """None when ``a`` equals ``b`` but for order within runs of equal score (the last run
    may differ in members: both lists are cut there); else where they first differ."""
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


@dataclass
class Verdict:
    kind: str
    detail: str = ""


class Judge:
    """Explains one (query, fusion) difference, or says it cannot."""

    def __init__(self, lane: Lane) -> None:
        self.lane = lane
        self.a = lane.adopted
        self.conn = self.a.index.conn
        self.snap = self.a.store._snapshot()
        assert self.snap is not None
        self.lay = layout(self.a.index, self.a.store, self.snap)
        self.names = dict(self.conn.execute("SELECT ord, doc FROM searchidx_docs"))

    # siftd's MMR renormalizes the (already normalized) rows it is handed
    def _siftd_mmr_vectors(self, chunk_ids: Sequence[str]) -> np.ndarray:
        raw = np.stack([self.a.vectors[c] for c in chunk_ids])
        rows = raw / np.where((n := np.linalg.norm(raw, axis=1, keepdims=True)) == 0, 1, n)
        return rows / np.where((m := np.linalg.norm(rows, axis=1, keepdims=True)) == 0, 1, m)

    def _first_n_selections(self, scores, vectors, docs, n: int, replay: Sequence[int] = ()) -> Ranked:
        picks, order = mmr(np.asarray(scores, np.float32), vectors, np.asarray(docs), n, replay=replay)
        within = set(order[:n])
        return [(docs[i], s) for i, s in picks if i in within]

    def _vector_difference(self, own: Ranked, theirs: Ranked, qv: np.ndarray) -> tuple[str, str]:
        """How the library's vector list differs from siftd's: ``same``, or the approved
        kinds joined by ``+`` (``ties``, ``rounding``, ``content-addressed``), or
        ``unexplained`` with where."""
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

    def narrow(self, q: dict, s: Ranked, f: Ranked, inputs: dict) -> Verdict:
        n = q["n"]
        pool = inputs["pool"]
        reasons: list[str] = []
        # 1. siftd's pool through the library's MMR, in siftd's tie order (highest chunk id first)
        order = sorted(range(len(pool)), key=lambda i: pool[i][0], reverse=True)
        replayed = self._first_n_selections(
            [pool[i][2] for i in order],
            self._siftd_mmr_vectors([pool[i][0] for i in order]),
            [pool[i][1] for i in order],
            n,
        )
        if why := _tie_difference(replayed, s, NARROW_TOL):
            return Verdict("unexplained", f"the library's MMR over siftd's pool does not reproduce siftd: {why}")
        # 2. the narrowed set
        among = scope_ords(self.conn, inputs["scope"])
        found, _match, _or = _keyword_docs(self.conn, q["q"], among, max(RECALL, n))
        ours = {self.names[d.doc] for d in found} or (set(inputs["scope"]) if inputs["scope"] else None)
        theirs = None if inputs["narrowed"] is None else set(inputs["narrowed"])
        qv = _query_vector(self.a.vectors[q["vector_of"]])
        narrowed = scope_ords(self.conn, ours) if ours is not None else None
        positions, scores = vector_top(self.snap, self.lay, qv, 3 * n, narrowed)
        own = [((self.names[int(self.lay.doc[p])], int(self.lay.ord[p])), float(x)) for p, x in zip(positions, scores)]
        if ours != theirs:
            scope = set(inputs["scope"] or ())
            scoped = set(inputs["recall"]) & scope
            if n > RECALL and theirs is not None and len(set(inputs["recall"])) <= RECALL < len(ours or ()):
                reasons.append("recall-scales")
            elif inputs["scope"] is not None and theirs == (scoped or scope):
                reasons.append("scoped-recall")
            else:
                return Verdict("unexplained", f"narrowed sets differ: {len(ours or ())} vs {len(theirs or ())}")
        else:
            # 3. the library's own pool equals siftd's but for order within equal cosines
            kind, why = self._vector_difference(own, [(self.a.chunk_at[c], x) for c, _conv, x in pool], qv)
            if kind == "unexplained":
                return Verdict(kind, f"the vector pools differ: {why}")
            reasons.extend(kind.split("+"))
        # 4. the library's result is its MMR over its own pool (first n selections), then extended
        vectors = np.asarray(self.snap.matrix[self.lay.row[positions]], dtype=np.float32)
        prefix = self._first_n_selections(scores, vectors, [d for (d, _o), _x in own], n)
        if not _same(f[: len(prefix)], prefix, NARROW_TOL):
            return Verdict("unexplained", "the library's result is not its own MMR over its pool")
        if len(f) > len(prefix):
            # siftd's n selections may cover n docs where the library's cover fewer: that
            # takes a different pick among equal MMR scores, which the default "ties" names
            reasons.append("extended")
        return _verdict(reasons, f"{len(s)} -> {len(f)} docs")

    def rrf(self, q: dict, s: Ranked, f: Ranked, inputs: dict) -> Verdict:
        n = q["n"]
        vector = [self.a.chunk_at[c] for c, _conv, _x in inputs["vector"]]
        keyword = [(conv, self.a.unit_of[(conv, eid)], eid) for conv, eid, _r in inputs["keyword"]]
        reasons: list[str] = []

        def covering(doc: str, anchor: str) -> list[int]:
            return self.a.covers.get((doc, anchor), [])

        # 1. siftd's lists through the library's fusion
        replayed = [(it.doc, it.fused()) for it in rrf(vector, keyword, covering, lambda d: d, n)]
        if why := _tie_difference(replayed, s):
            return Verdict("unexplained", f"the library's fusion of siftd's lists does not reproduce siftd: {why}")
        # 2. the library's own lists equal siftd's but for order within equal scores
        among = scope_ords(self.conn, inputs["scope"])
        match = grammar.parse_query(q["q"])
        qv = _query_vector(self.a.vectors[q["vector_of"]])

        def lists(depth: int) -> tuple[Ranked, list[tuple]]:
            positions, scores = vector_top(self.snap, self.lay, qv, depth, among)
            v = [
                ((self.names[int(self.lay.doc[p])], int(self.lay.ord[p])), float(x)) for p, x in zip(positions, scores)
            ]
            return v, (_unit_hits(self.conn, match, among, depth) if match else [])

        base = depth = max(POOL, 3 * n)
        own_v, own_k = lists(depth)
        kind, why = self._vector_difference(own_v, [(self.a.chunk_at[c], x) for c, _conv, x in inputs["vector"]], qv)
        if kind == "unexplained":
            return Verdict(kind, f"the vector lists differ: {why}")
        reasons.extend(kind.split("+"))
        own_kw = [((self.names[d], anchor), rank) for _u, d, anchor, rank in own_k]
        theirs_kw = [((conv, eid), r) for conv, eid, r in inputs["keyword"]]
        if own_kw != theirs_kw:
            if why := _tie_difference(own_kw, theirs_kw):
                return Verdict("unexplained", f"the keyword lists differ beyond tie order: {why}")
            reasons.append("ties")
        # 3. the library's result is its fusion of its own lists, deepened until it holds n docs
        while True:
            mine = rrf(
                [k for k, _x in own_v], [(self.names[d], u, a) for u, d, a, _r in own_k], covering, lambda d: d, n
            )
            if len(mine) >= n or (len(own_v) < depth and len(own_k) < depth):
                break
            depth *= 4
            deeper_v, own_k = lists(depth)
            assert deeper_v[: len(own_v)] == own_v, "a deeper vector list must extend the shallower one"
            own_v = deeper_v
        if not _same(f, [(it.doc, it.fused()) for it in mine], 0.0):
            return Verdict("unexplained", "the library's result is not its own fusion of its lists")
        if depth > base:
            if len(s) >= n and reasons == ["same"]:
                return Verdict("unexplained", "the library deepened lists whose fusion siftd filled")
            reasons.append("extended")
        return _verdict(reasons, f"lists {base} -> {depth} deep", deepening_moves_scores=True)


#: The order verdict parts are listed in.
KINDS = ("ties", "rounding", "content-addressed", "recall-scales", "scoped-recall", "extended")


def _verdict(reasons: list[str], detail: str, *, deepening_moves_scores: bool = False) -> Verdict:
    """Name the approved classes a difference falls in. The judge reaches this only when
    every check held; with no other reason, the inputs were the same and the fusion's
    own tie-break (MMR's argmax, or the fused order) is the whole difference. (RRF's
    deepening can itself move scores, so there "extended" alone suffices.)"""
    parts = [k for k in KINDS if k in reasons]
    if parts == [] or (parts == ["extended"] and not deepening_moves_scores):
        parts.insert(0, "ties")
    return Verdict("+".join(parts), detail)


def _search(lane: Lane, q: dict, fusion: str) -> tuple[list[ftsvec.Hit], ftsvec.Remainder, float]:
    a = lane.adopted
    a.embedder.query = a.vectors[q["vector_of"]]
    scope = lane.siftd[(q["id"], fusion)]["inputs"]["scope"]
    t0 = time.perf_counter()
    hits, rem = ftsvec.search(a.index, q["q"], n=q["n"], scope=scope, store=a.store, fusion=fusion)  # type: ignore[arg-type]
    return hits, rem, (time.perf_counter() - t0) * 1000


def _classify(judge: Judge, q: dict, fusion: str, siftd: dict, hits: list[ftsvec.Hit]) -> Verdict:
    s = _by_conversation(siftd["results"])
    f = [(h.doc, h.score) for h in hits]
    tol = NARROW_TOL if fusion == "narrow" else 0.0
    if _same(f, s, tol):
        return Verdict("identical")
    if fusion == "narrow":
        if _same(f[: len(s)], s, tol) and len(s) < q["n"]:
            return Verdict("extended", f"{len(s)} -> {len(f)} docs")
        return judge.narrow(q, s, f, siftd["inputs"])
    return judge.rrf(q, s, f, siftd["inputs"])


def _ms(values: list[float]) -> dict:
    values = sorted(values)
    return {
        "p50": round(statistics.median(values), 2),
        "p95": round(values[int(0.95 * (len(values) - 1))], 2),
        "max": round(values[-1], 2),
    }


# --- the tests -------------------------------------------------------------------------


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
    """Search latency on the frozen index, best of three per query after a warm pass, beside
    siftd's ``hybrid_search`` timed the same way (which also opens its databases per call).

    On a loaded machine, multithreaded BLAS inflates the tails of both sides; set
    ``OPENBLAS_NUM_THREADS=1`` (passed to the siftd side too) for steadier numbers.
    """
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
    """Note 05 section 7, on the frozen index: per-doc deletes are keyed, and snippet() still works."""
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
    # snippet() after the deletes: every hit carries marks that cover the query word
    hits, _rem = ftsvec.search(ix, "error", n=20)
    assert hits and all(h.marks for h in hits)
    assert all("error" in h.text[a:b].lower() for h in hits for a, b in h.marks)
    assert not {h.doc for h in hits} & set(victims)

    # the control: siftd's shape, an FTS5 table with an UNINDEXED conversation column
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
    """Note 05 section 7: vectors key on (chunk text, model, input prefix, dimensions), not the chunker.

    Re-chunk 100 docs with another chunker: siftd's chunks, each exchange chunk over
    600 characters cut in two. Only the halves are new texts, so only they are embedded;
    every chunk whose text did not change keeps its vector.
    """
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
    stored = ftsvec.VectorStore(lane.scratch / "rechunk-vectors", Counting())  # a copy of the adopted store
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
