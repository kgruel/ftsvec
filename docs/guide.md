# Adopting ftsvec in an application

The index lives in your SQLite database and is disposable. The vector store lives in a
directory per embedder identity and is durable. Per-document row maps point from the index into
the store. You decide what a document is, when to embed, what is in scope, what happens when the
embedder is down, and where the files live.
[DESIGN.md](../DESIGN.md) holds the grammar, fusion, formats and concurrency protocol.
[api.md](api.md) holds every public name.

Every block fenced as `python runnable` runs, in order, in one interpreter and a fresh
temporary directory, under `tests/test_docs.py`. Later blocks use names that earlier ones
define. Relative paths in the samples resolve against that directory. In an application, pass
absolute paths from your configuration.

## 1. Open the database and create the index

```python runnable
import hashlib
import sqlite3
from collections.abc import Sequence
from pathlib import Path

import numpy as np

import ftsvec


class HashEmbedder:
    """Deterministic bag-of-words stand-in. Replace it with your model client."""

    identity = "example/hash-bow:v1:dim=64"  # everything that changes a document vector

    def embed(self, texts: Sequence[str], role: ftsvec.Role) -> np.ndarray:
        out = np.zeros((len(texts), 64), dtype=np.float32)
        for i, text in enumerate(texts):
            for word in text.lower().split():
                out[i, hashlib.sha256(word.encode()).digest()[0] % 64] += 1.0
            if not out[i].any():
                out[i, 0] = 1.0  # the store refuses zero vectors
        return out


conn = sqlite3.connect("app.db")
ix = ftsvec.Index.ensure_schema(conn)
assert ix.present and ix.generation == 0 and not conn.in_transaction
```

- `ensure_schema` is the only schema write. With no transaction open it commits itself as one
  unit. Inside yours it is part of yours.
- `Index(conn)` only reads and is safe on `mode=ro` and `query_only` connections.
  Open readers with `file:...?mode=ro` URIs. A plain
  `sqlite3.connect(path)` on a mistyped path creates an empty database, and `Index` on it
  reports `present == False` and every search returns `[]`. A `mode=ro`
  open of a missing file raises.
- Your SQLite needs FTS5 and `json_each`, which scope filtering, snippets,
  vector reads and `embed_missing` use. Check both
  on your platform.

## 2. Plan documents: ids, units, chunks

```python runnable
posts = {
    "post/1": ["Lanterns over the harbour", "Fog rolled past the breakwater at dusk."],
    "post/2": ["The harbour master keeps a log of every boat."],
    "post/3": ["Sourdough starter, flour and patience."],
}


def plan(paragraphs: list[str]) -> tuple[list[ftsvec.Unit], list[ftsvec.Chunk]]:
    units = [ftsvec.Unit(f"p{i}", text) for i, text in enumerate(paragraphs)]
    return units, ftsvec.window(units)
```

- **Doc id.** An opaque string that maps back to your row. Ties break on it
  (`DESIGN.md` "Local invariants", Determinism). For composite keys, join the parts with a separator that only the
  last part may contain, so `split(sep, n)` round-trips.
- **Unit.** The keyword scope. A document matches by AND only when one unit holds every term.
  Put the fields a query should AND across into one unit. The
  stream-archiver mapping puts title, body, author and keywords in one
  (`put_item` in `examples/stream_archiver_search.py`). Units that are too small lose AND recall: a
  ten-word transcript cue is too small, and a 30-60 s window of cues works.
- **Anchor.** Your locator for a unit (event id, paragraph, timestamp). Several units may
  share one. Hits carry anchors back in `Hit.anchor` and `Hit.anchors`.
- **Chunk.** The text that gets embedded, with the anchors of the units it covers. Give each
  chunk at least one anchor, or `Hit.anchor in Hit.anchors` breaks (ROADMAP.md NOW-6).
  `window()` is a helper that makes chunks of about 256 estimated tokens. Its `max=384` is
  not a bound on the pieces of a split unit (`window`'s docstring). Build chunks yourself if your text
  has better boundaries. `Chunk.kind` tags chunks for `doc_vectors(kinds=...)`. A document
  with no chunks is never embedded and counts as unvectored. Give part of
  your corpus no chunks to keep it out of the store.

## 3. Write inside your transaction

```python runnable
for doc, paragraphs in posts.items():
    ix.put(doc, *plan(paragraphs))
conn.commit()  # ftsvec never commits
assert ix.generation == 3
```

`put` replaces the document whole, and every statement it runs is keyed on that document
(`Index.put`; `tests/test_writes_are_per_doc.py`). An identical `put` writes nothing
and does not bump `generation`. Re-put changed documents. Do not delete and re-put (section 8).

## 4. Embed

```python runnable
store = ftsvec.VectorStore(Path("vectors"), HashEmbedder())  # no I/O until the first write

while True:  # bounded: each pass holds your write transaction for at most `max_texts` embeds
    cov = ix.embed_missing(store, max_texts=2)
    conn.commit()
    if cov.embedded < 2:
        break
assert (cov.docs, cov.vectored) == (3, 3)
assert ix.embed_missing(store).embedded == 0  # nothing new: no embed calls
```

- `embed_missing` registers the index with the store (committed on the store at once). It then
  embeds only the texts the store lacks, 64 per `embed(texts, "document")` call, and commits
  each batch to the store before the next. An
  interrupted run loses no paid vector. The next run maps them with no embed calls.
- The row maps are written in your transaction, which holds the write lock from the first map
  until you commit. One unbounded call holds it for the whole backfill. The bounded loop costs
  no more (measured at N=20k, K=1000: 4.73 s against 5.82 s unbounded).
- To embed in parallel, make your `Embedder` fan one 64-text call out to a pool.
  Concurrency inside the library is a non-goal (`DESIGN.md` "Not in v0.1", Plumbing).
- `identity` must name everything that changes a document vector: model, document prefix or
  input type, and dimensions. The store keys its directory on it and
  compares only the dimension of what you add. A new model under an old
  identity mixes vectors silently. The query prefix is not part of the identity.

## 5. Search, and read the Remainder

```python runnable
hits, rem = ftsvec.search(ix, "harbour lanterns", n=5, store=store, fusion="rrf")
assert (rem.engine, rem.reason, rem.unvectored) == ("hybrid", None, 0)
top = hits[0]
assert top.doc == "post/1" and top.anchor in top.anchors and "vector" in top.via
highlights = [top.text[a:b] for a, b in top.marks]
assert {h.lower() for h in highlights} == {"harbour", "lanterns"}


class Down(HashEmbedder):
    def embed(self, texts, role):
        raise ftsvec.EmbedderUnavailable("endpoint answered 503")


hits, rem = ftsvec.search(ix, "harbour", store=ftsvec.VectorStore(Path("vectors"), Down()))
assert (rem.engine, rem.reason) == ("keyword", "embedder-unavailable") and hits
degraded = rem.engine == "keyword" and rem.reason != "no-store"  # store=None is a choice
assert degraded
```

- **Fusion.** `"rrf"` fuses the vector list with the strict-AND keyword list. `"narrow"` (the
  default) ranks by vector only the documents that keyword recall found, whenever it found any
  in scope. It suits "find this, ordered by meaning", not "dig by topic"
  (see Pitfalls). siftd maps its `hybrid` mode to `rrf` and its `auto` and `semantic` modes to
  `narrow`.
- **Scores.** Order by `Hit.score` within one list only. Threshold on `Hit.cosine`, which is
  list-independent and `None` unless `"vector"` is in `Hit.via`.
- **Degrading.** Raise `EmbedderUnavailable` from your embedder for transient failures
  (network, 429, 5xx, weights absent). Search then answers by keyword and says why. Any other
  exception propagates. Retry and latch policy is yours. The
  stream-archiver mapping sends 401 and 403 to its own exception, not to the degrade path
  (`HttpEmbedder.embed` in `examples/stream_archiver_search.py`).
- **Remainder.** Show it to the user. `unvectored` counts in-scope documents reachable only by
  keyword. `or_fallback` says the keyword side matched any term rather than all.
  siftd uses `engine` and `reason` and drops the other two.

## 6. Filter: scope, matches, match_units

```python runnable
conn.execute("CREATE TABLE boards (doc TEXT PRIMARY KEY, board TEXT NOT NULL)")
conn.executemany("INSERT INTO boards VALUES (?, ?)", [("post/1", "sea"), ("post/2", "sea"), ("post/3", "kitchen")])
conn.commit()

conn.execute("BEGIN")  # one snapshot for your scope query and the search: search() joins it
scope = {doc for (doc,) in conn.execute("SELECT doc FROM boards WHERE board = ?", ("sea",))}
hits, rem = ftsvec.search(ix, "harbour", scope=scope, store=store)
conn.rollback()
assert {h.doc for h in hits} <= scope

assert ftsvec.matches(ix, "harbour", scope=scope) == ftsvec.matches(ix, "harbour") & scope
assert ftsvec.match_units(ix, "post/1", "the harbour") == ["p0"]
```

- `scope` is a collection of doc ids that you build from your own tables. Ids the index lacks
  are ignored, and an empty scope is no document. The
  OR-fallback decision never looks at it (`DESIGN.md` "Query grammar").
- Open the transaction yourself to put the scope query and the search in one snapshot. A read
  that joins your transaction cannot restart when a compaction overtakes it. Documents whose
  vectors went count as unvectored (`DESIGN.md` "Single-snapshot reads across both
  databases").
- `matches` is strict AND with no fallback. Use it for totals and for id sets that you order
  yourself, such as a date sort. `match_units` returns the anchors of a document's units that
  match a phrase (stemmed, as FTS5 matches it), in unit order. Use it for "show me where".

## 7. Per-document vectors

```python runnable
dv = ftsvec.doc_vectors(ix, store)
assert dv.ids == sorted(posts) and dv.vectors.shape == (3, 64) and dv.chunks.tolist() == [1, 1, 1]
cache_key = (ix.holder, ix.generation, store.identity)  # recompute what you derive from dv when this changes
```

`doc_vectors` returns the unit-norm mean of each document's chunk vectors, restricted to
`kinds` when the document has chunks of them. Use it to map or cluster a
corpus. siftd reads it with `kinds=("exchange",)` for its atlas, a map of the corpus, and keys
the atlas cache, kept in the index database, on `generation`. A rebuilt index starts
`generation` at 0 again, so a cache kept anywhere else needs `holder` in its
key. `generation` also moves when no read result changed (section 9), so such a cache errs
towards recomputing.

## 8. Change and remove documents

```python runnable
g = ix.generation
ix.put("post/2", *plan(posts["post/2"]))  # identical: no write, no bump
assert ix.generation == g
posts["post/3"] = ["Rye starter, flour and patience."]
ix.put("post/3", *plan(posts["post/3"]))  # new chunk text: unvectored until embedded
ix.delete("post/9")  # a missing doc is a no-op
conn.commit()
assert ix.coverage(store).vectored == 2
assert ix.embed_missing(store).embedded == 1
conn.commit()
```

To reconcile a partition (one platform, one device), re-put every document you extracted and
delete only the ids that are gone. Deleting and re-putting unchanged documents drops their row
maps. They read as unvectored until the next `embed_missing`,
and `generation` moves twice. The stream-archiver example's `index_items` shows the
reconciliation. `delete` never touches the store. A deleted document's vectors stay until
`compact`.

## 9. Compact, and keep the holders honest

```python runnable
assert store.compact(ix) == 1  # the old post/3 text; commit index writes before compacting
assert store.holders() == {ix.holder}
```

- `compact(*indexes)` drops every row that no passed index refers to. It refuses unless you
  pass every index registered with the store.
- `compact` reads each index through its own connection, uncommitted writes included, and its
  own commit is final. Commit your index writes first, so a rollback cannot bring back a text
  whose vector it dropped. Do not compact while another writer holds an uncommitted index
  transaction (`VectorStore.compact`;
  `test_embed_pending_commits_before_it_compacts` in `tests/test_example_stream_archiver.py`).
- `compact` is garbage collection, not erasure. A text that another index still holds keeps its
  vector.
- After a compaction the next `embed_missing` remaps every document to the new epoch with no
  embed calls. It bumps `generation` once, although no read changes (ROADMAP.md LATER-2).

## 10. Rebuild the index

```python runnable
old = ix.holder
ftsvec.drop(conn)
ix = ftsvec.Index.ensure_schema(conn)  # a new index draws a new holder
for doc, paragraphs in posts.items():
    ix.put(doc, *plan(paragraphs))
conn.commit()
assert ix.embed_missing(store).embedded == 0  # vectors outlive the index
conn.commit()
assert store.holders() == {old, ix.holder}
try:
    store.compact(ix)
    raise AssertionError("compact must refuse while the old holder is registered")
except ValueError as refusal:
    assert "missing" in str(refusal)
store.forget(old)  # only you know `old` is gone
assert store.compact(ix) == 0
```

Every way of replacing an index leaves its holder registered: `drop` plus `ensure_schema`,
deleting the database file, swapping in a staging database, rolling back a creation. Record
the live holder durably. After the swap, `forget` the replaced holder, then compact.
`store.holders() - {ix.holder}` is the set to forget only while a single index uses the store.
Holders stay random on purpose, so two indexes that share a store never draw the same id
(`AMBIENT_ALLOWED` in `tests/test_ratchets.py`).

## What you may rely on, and what remains your job

| Concern | ftsvec guarantees | Your job |
|---|---|---|
| Transactions | Never calls `commit()`. `ensure_schema` and `drop` land whole. | Commit. Size transactions: `embed_missing` holds yours until you commit. |
| Reads | Reads write to neither database. All but `Index(conn)` read one snapshot (`DESIGN.md` "Single-snapshot reads across both databases"). | Open readers `mode=ro`. Build an `Index` per read. |
| Write cost | Every `put` and `delete` statement is keyed on the doc (`tests/test_writes_are_per_doc.py`). | Re-put rather than delete and re-put. |
| Paid vectors | `embed_missing` embeds each missing text once per call. Appends are fsynced before the row count commits. | An identity that names model, prefix and dimensions. One store root per identity per index, never emptied under a live index (ROADMAP.md NOW-1). |
| Degrading | Only `EmbedderUnavailable` degrades. `Remainder` says what ran and why. | Map transient failures to it. Retries, latches, rate limits. Show the `Remainder`. |
| Ranking | Fixed constants. Deterministic ties. Scores never rise along a list. `Hit.anchor in Hit.anchors` for chunks with an anchor (ROADMAP.md NOW-6). | A floor on `Hit.cosine`. An empty-query guard (`parse_query(q) is None`). The fusion choice. At least one anchor per chunk. |
| Filters | `scope` is honoured exactly. The OR decision ignores `scope` and `n`. | Build `scope` from your tables. |
| Garbage | `compact` drops only unreferenced rows and refuses without every registered holder. | Commit first. `forget` replaced holders. Decide when to compact. |
| Concurrency | A read in another process never loses a vector that the store still holds. It retries, then raises `CompactionContention` (`DESIGN.md` "Single-snapshot reads across both databases"; `specs/compaction.spock`). | One writer per index. No compaction during another writer's open index transaction. |
| Schema | `SchemaMismatch` on another index version. | `drop` and rebuild from your data. |
| Files | Nothing. ftsvec lives in your connection and your directory. | Paths, staging and swap, WAL mode, backups. A store root outside every directory you treat as disposable. |

## Integration seams in the two worked consumers

### siftd

siftd imports ftsvec in eleven modules, today from a local editable checkout. It keeps these
on its side of the seam:

- **Planning.** One `Unit` per prompt and per response, anchored on the event id, and
  `kind="exchange"` chunks from `window(..., target=256, max=384, overlap=25)`.
- **The embedder.** A lazy `fastembed` adapter with identity `fastembed:<model>`.
- **The index file.** A staging database per rebuild, swapped in, with `ensure_schema` inside
  siftd's own DDL. The store's identity, space and resolved root are part of the build stamp,
  and a mismatch triggers a full rebuild into a fresh index. That avoids the two-roots half of
  ROADMAP.md NOW-1 but not the wiped-root half: the stamp does not see a root emptied in
  place, and only a full rebuild refills it (read from siftd's code, not run).
- **Query policy.** Modes map to `(store, fusion)`, scope comes from session filters, and
  `Remainder` becomes errors.
- **Pre-embedding** outside its write lock during incremental updates. It skips only texts
  that the updated sessions already map, so a text held for another session is embedded again
  and `store.add` discards the result (read from the code, not run; ROADMAP.md NEXT-1).

The seam leaks in three places:

- **Private reach.** siftd imports `ftsvec.keys.chunk_key`, counts `searchidx_vrows` bytes,
  joins three private tables in its pre-embed, probes `searchidx_chunks` in its query path, and
  reads chunk texts in its atlas. `bool(ix.hashes())` answers "has chunks" publicly (it reads
  every key). `Coverage` counts vectored docs, not chunks. See ROADMAP.md NEXT-1 and NEXT-2.
- **No compaction.** siftd never calls `compact`, `forget` or `holders`. Each rebuild registers
  a new staging holder, and the store keeps every text ever embedded. Section 10 is the recipe.
- **The query embeds inside the read snapshot** (Pitfalls, "Query embedding").

### stream-archiver

stream-archiver does not use ftsvec. The worked mapping is `examples/stream_archiver_search.py`,
run by `tests/test_example_stream_archiver.py`. The host keeps these on its side of the seam:

- doc ids `platform:item_type:item_id` (the item key), one unit per item, and chunks over prose
  only;
- `scope` from `catalog_keys` SQL;
- an OpenAI-compatible embedder whose identity leaves out the endpoint host, so moving the
  endpoint re-embeds nothing;
- embedding at the end of ingest, with the catalog committed before compacting;
- the `Remainder` as a note for the agent, and a cosine floor that the example does not apply
  yet;
- `items_fts` for raw FTS5, cursors, totals, date sort and browse;
- one store per machine, outside the directory of databases that the host treats as disposable.

Two gates come first. stream-archiver's own hybrid-search work ships its own `EmbeddingCache`,
so ftsvec may at most supply optional storage and scoring, not `search()`. Its Python floor is
`>=3.11` against ftsvec's `>=3.12`. The example forgets the replaced holder after
stream-archiver's rebuild (deleting `search.db` and re-ingesting), which is valid because its
store serves one index (section 10).

## Pitfalls

**A small index searches by OR.** Keyword recall falls back to OR when AND finds fewer than 10
documents in the whole index. On a test corpus of a few documents, every
multi-word keyword search is an OR search. `matches` stays strict.

```python runnable
assert ftsvec.matches(ix, "harbour flour") == set()
hits, rem = ftsvec.search(ix, "harbour flour", fusion="rrf")  # store=None: keyword-only
assert rem.or_fallback and len(hits) == 3
```

**`fusion="rrf"` does not make a keyword-only search strict.** With `store=None`, or once a
hybrid search degrades, the keyword path runs whatever `fusion` says, OR fallback included (see
the sample above). Use `matches` when you need AND.

**`narrow` is bounded by keyword recall.** When any keyword hit falls in scope, narrow ranks
only the recalled documents. A query with one keyword hit returns one
document, which is why the stream-archiver example picks `rrf`. On a siftd corpus, "kubernetes"
gave 1 hit in siftd's `semantic` mode (narrow) and 5 in `hybrid` (rrf).

```python runnable
narrow, _ = ftsvec.search(ix, "master", n=3, store=store)
fused, _ = ftsvec.search(ix, "master", n=3, store=store, fusion="rrf")
assert [h.doc for h in narrow] == ["post/2"] and len(fused) == 3
```

**Growing `n` can reorder a narrow list.** Narrow's vector pool is `3n` chunks,
so a larger `n` can bring in a more diverse chunk that MMR prefers to the
one a smaller `n` chose. Offset paging by growing `n` is prefix-stable for keyword-only search
only (`test_metamorphic_search_laws` in `tests/test_properties.py`). `rrf` deepening reorders too (`DESIGN.md` "Fusion and
Remainder", `rrf`).
The sample pins one case. How often it occurs on a real corpus is unmeasured.

```python runnable
class Pinned:
    identity = "example/pinned:v1"
    table = {"lamp": [1.0, 0.0, 0.0], "lamp a": [0.9, 0.436, 0.0], "lamp c": [0.6, -0.8, 0.0]}
    table |= {f"lamp b{i}": [0.85, 0.527, 0.0] for i in range(5)}

    def embed(self, texts, role):
        return np.array([self.table[t] for t in texts], dtype=np.float32)


lamps = ftsvec.Index.ensure_schema(sqlite3.connect(":memory:"))
for text in list(Pinned.table)[1:]:
    lamps.put(text, [ftsvec.Unit("u", text)], [ftsvec.Chunk(text, ("u",))])
lamp_store = ftsvec.VectorStore(Path("lamps"), Pinned())
lamps.embed_missing(lamp_store)
two = [h.doc for h in ftsvec.search(lamps, "lamp", n=2, store=lamp_store)[0]]
three = [h.doc for h in ftsvec.search(lamps, "lamp", n=3, store=lamp_store)[0]]
assert two == ["lamp a", "lamp b0"] and three == ["lamp a", "lamp c", "lamp b0"]
```

**Vector hits fill `n` at cosine 0.** `rrf` always, and `narrow` when no keyword hit falls in
scope, return `n` documents if the store holds them, however unrelated. Filter on `Hit.cosine`.
A floor is a non-goal of the library (`DESIGN.md` "Not in v0.1", Knobs and syntax).

```python runnable
hits, _ = ftsvec.search(ix, "walrus", n=3, store=store, fusion="rrf")
assert len(hits) == 3 and all(h.via == {"vector"} and h.cosine == 0.0 for h in hits)
FLOOR = 0.2  # calibrate against your embedder
assert [h for h in hits if "keyword" in h.via or (h.cosine or 0.0) >= FLOOR] == []
```

**A query with no words is still embedded.** `parse_query` returns `None` and the keyword side
finds nothing. With a store, the query text is still embedded and ranked by vector.
The guard is yours.

```python runnable
assert ftsvec.parse_query("?!") is None
hits, rem = ftsvec.search(ix, "?!", store=store)
assert rem.engine == "hybrid" and hits and all(h.via == {"vector"} for h in hits)
```

**Query embedding runs inside the index read transaction.** `search` pins the index snapshot,
then calls your embedder. A cold model load or a slow endpoint
holds a read transaction for its duration. In rollback-journal mode that blocks writers'
commits (inferred, not reproduced in siftd). Embed first and let the embedder answer from a
memo. The memo relies on `search` calling `embed([q], "query")` at most once,
which is not yet promised (ROADMAP.md NEXT-3).

```python runnable
class Spy(HashEmbedder):
    seen: list[bool] = []

    def embed(self, texts, role):
        if role == "query":
            Spy.seen.append(conn.in_transaction)
        return super().embed(texts, role)


class Primed:
    """Embeds the query before search() opens a snapshot; search() then reads the memo."""

    def __init__(self, inner):
        self.inner, self.identity, self.memo = inner, inner.identity, {}

    def prime(self, q):
        self.memo = {q: self.inner.embed([q], "query")}

    def embed(self, texts, role):
        if role == "query" and len(texts) == 1 and texts[0] in self.memo:
            return self.memo[texts[0]]
        return self.inner.embed(texts, role)


ftsvec.search(ix, "harbour", store=ftsvec.VectorStore(Path("vectors"), Spy()))
assert Spy.seen == [True]
primed = Primed(Spy())
primed.prime("harbour")
ftsvec.search(ix, "harbour", store=ftsvec.VectorStore(Path("vectors"), primed))
assert Spy.seen == [True, False]
```

**An `Index` is a snapshot of its meta.** `present` and `holder` are read at construction.
A handle built before `ensure_schema` reads as empty, and a write through it raises
`RuntimeError`, saying the handle saw no index when it was built: write through the `Index`
that `ensure_schema` returns. A handle kept across `drop` and `ensure_schema` is not caught: its
writes land in the new index, but it names the old holder, so its `embed_missing` registers that
holder and `compact` refuses until you `forget` it. Build a new `Index(conn)` after a rebuild.

```python runnable
other = sqlite3.connect("other.db")
early = ftsvec.Index(other)
ftsvec.Index.ensure_schema(other)
assert not early.present and ftsvec.search(early, "harbour")[0] == []
try:
    early.put("x", [ftsvec.Unit("u", "harbour")], [])
    raise AssertionError("a stale handle refuses writes")
except RuntimeError as stale:
    assert "saw no index when it was built" in str(stale)
assert ftsvec.Index(other).present
```

**A registration outlives a rollback.** `embed_missing` registers before it embeds and commits
that on the store at once. If you roll your transaction
back, the holder stays and `compact` refuses until you `forget` it.

```python runnable
scratch = ftsvec.Index.ensure_schema(sqlite3.connect("scratch.db"))
scratch.put("x", [ftsvec.Unit("u", "harbour")], [ftsvec.Chunk("harbour", ("u",))])
scratch.embed_missing(store)
scratch.conn.rollback()
assert scratch.holder in store.holders()
store.forget(scratch.holder)
```

**Every store write creates the store.** Reads never create anything.
`add`, `forget`, `compact` and `embed_missing` create the directory and `space.sqlite`.
A mistyped root is therefore an empty store, not an error. An index whose
row maps are at epoch 0 re-embeds nothing into it (next pitfall).

```python runnable
typo = ftsvec.VectorStore(Path("vectros"), HashEmbedder())
assert typo.holders() == set() and not Path("vectros").exists()
typo.forget("nobody")
assert (typo.dir / "space.sqlite").exists()
```

**Row maps do not name the store that numbered them** (ROADMAP.md NOW-1). They record the space
and the epoch, and `embed_missing` skips every doc whose map is at the
store's current epoch. A store root that is emptied or replaced starts
again at epoch 0, so nothing is remapped. `embed_missing` reports the docs it had mapped as
vectored, `coverage` counts them out, and a search reaches them only by keyword (`"no-vectors"`
while none resolves) until you `drop` and rebuild the index. These samples show the defect.
Their assertions flip when it is fixed.

```python runnable
import shutil

lost = ftsvec.Index.ensure_schema(sqlite3.connect("lost.db"))
lost.put("d", [ftsvec.Unit("u", "harbour")], [ftsvec.Chunk("harbour", ("u",))])
lost_store = ftsvec.VectorStore(Path("lost-vectors"), HashEmbedder())
lost.embed_missing(lost_store)
lost.conn.commit()
shutil.rmtree("lost-vectors")
cov = lost.embed_missing(lost_store)
assert (cov.vectored, cov.embedded) == (1, 0) and lost.coverage(lost_store).vectored == 0
assert ftsvec.search(lost, "harbour", store=lost_store)[1].reason == "no-vectors"
```

One index used with two roots of one identity reads rows that the other root numbered:

```python runnable
class OneHot:
    identity = "example/one-hot:v1"

    def embed(self, texts, role):
        words = ["alpha", "beta", "gamma", "delta"]
        return np.array([[float(w in t.split()) for w in words] for t in texts], dtype=np.float32)


def one_doc_per_text(path, docs):
    index = ftsvec.Index.ensure_schema(sqlite3.connect(path))
    for doc, text in docs:
        index.put(doc, [ftsvec.Unit("u", text)], [ftsvec.Chunk(text, ("u",))])
    index.conn.commit()
    return index


root_a = ftsvec.VectorStore(Path("store-a"), OneHot())
root_b = ftsvec.VectorStore(Path("store-b"), OneHot())  # same identity, another root
one_doc_per_text("b.db", [("b1", "delta"), ("b2", "gamma"), ("b3", "beta")]).embed_missing(root_b)
mixed = one_doc_per_text("mixed.db", [("alpha", "alpha"), ("beta", "beta"), ("gamma", "gamma")])
mixed.embed_missing(root_a)
mixed.conn.commit()
cov = mixed.embed_missing(root_b)  # same space, same epoch: nothing remapped, nothing embedded
assert (cov.vectored, cov.embedded) == (3, 0)
dv = ftsvec.doc_vectors(mixed, root_b)
assert dv.vectors[dv.ids.index("beta")].tolist() == [0.0, 0.0, 1.0, 0.0]  # root_b's "gamma" row
```

**Other traps.**

- Durable vectors inside a directory you wipe: a host that treats a directory of databases as
  disposable and keeps paid results there pays for them again after every wipe. Keep the store
  root apart.
- A store shared by two machines (on a network share, or a second machine that replicates the
  first's store root): `compact` needs every holder, so neither machine can compact. SQLite
  files must not be shared anyway.
- `searchidx_*` tables are not an API. A schema change bumps `SCHEMA` and means
  `drop` and rebuild (`DESIGN.md` "The index (`searchidx_*`)").
- A zero query vector is not an error: every cosine is 0. `add` refuses zero
  document vectors.

## Testing an integration

- **Stub the embedder deterministically.** Hash words with sha256, never `hash()`, which
  `PYTHONHASHSEED` changes (`StubEmbedder` in `tests/conftest.py`; ROADMAP.md NEXT-4 would ship one). Count
  texts per call to prove that nothing is embedded twice. Raise `EmbedderUnavailable` to test
  degrading.
- **Replay your host's lifecycle, not only the API.** Delete the database and re-ingest,
  rebuild one partition, prune one, roll a transaction back after `embed_missing`. The
  stream-archiver example's test did not, and the example shipped a defect on the host's rebuild
  path. Its test now replays that lifecycle as a Hypothesis state machine
  (`tests/test_example_stream_archiver.py`, `HostLifecycle`).
- **Read through `mode=ro` connections** in tests, as production readers do
  (`_reader` in `tests/test_example_stream_archiver.py`).
- **Check your scope builder with the scope law:** `matches(ix, q, scope=s) == matches(ix, q) &
  s` for every filter you offer. The library checks the nested-scope form
  (`test_metamorphic_search_laws` in `tests/test_properties.py`).
- **Assert order within one list and thresholds on `cosine`.** Never compare scores across
  lists.
- **Seed at least 10 matching documents** when a test means AND semantics through `search`, or
  assert through `matches` (Pitfalls, "A small index searches by OR").
- **Assert that the `Remainder` reaches your surface.** A degraded or partly embedded answer
  must say so.

## Not here, and where it lives instead

ROADMAP.md "Non-goals reaffirmed" gives the reasons. In your application:

- **Raw FTS5 syntax, per-field weights, cursors, totals:** use your own FTS5 table
  (stream-archiver's `items_fts`). For a total, use `len(matches())`. For paging, grow `n` on
  a keyword-only search, which is prefix-stable (`test_metamorphic_search_laws` in `tests/test_properties.py`). Hybrid
  search has top-`n` only.
- **Date-sorted results:** take the id set from `matches()` and order it in SQL.
- **Similarity floor, semantic-only mode, recency weighting:** filter on `Hit.cosine` and
  re-sort by your own fields. A semantic-only mode is host code.
- **Embedder clients, retries, latches, rate limits, parallel embedding:** write an `Embedder`
  (the example's is about 20 lines). No bundled embedders (`test_no_bundled_embedders_or_presets` in
  `tests/test_ratchets.py`).
- **The index file** (staging, swap, WAL, backups): your storage layer. siftd stages a database
  per rebuild and swaps it in.
- **Tags, relations, dates, platforms:** build `scope` from your catalog.
- **Takedown or erasure:** keep a durable takedown record with your raw records and fan it out
  as `delete` plus `compact`.
- **Classification or other paid answers:** use a cache of your own, keyed on input and model.
- **Near-duplicate detection:** use exact keys (URL, blob hash). Use near-copy edges over
  `doc_vectors` as a hint only.
- **ANN, quantization, `sqlite-vec`:** brute force over an mmap is the design. Give the part of
  the corpus you do not search by meaning no chunks.
