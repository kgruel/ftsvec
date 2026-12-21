# Use ftsvec in an application

This guide covers the tasks in order. For names and signatures, see [api.md](api.md). For the
reasons behind each rule, see [DESIGN.md](../DESIGN.md), especially "Caveats".

Every `python runnable` block runs, in order, in one interpreter and a fresh temporary directory
(`tests/test_docs.py`). Later blocks use names that earlier ones define. In an application, pass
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

- Open readers with `file:...?mode=ro` URIs. A plain `sqlite3.connect(path)` on a mistyped path
  creates an empty database, and every search on it returns `[]`. A `mode=ro` open of a missing
  file raises instead.
- Your SQLite needs FTS5 and `json_each`.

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

- **Doc id.** An opaque string that maps back to your row. For composite keys, join the parts
  with a separator that only the last part may contain.
- **Unit.** The keyword scope. A doc matches by AND only when one unit holds every term, so put
  the fields a query should AND across into one unit. A unit that is too small loses AND recall:
  a ten-word transcript cue is too small, and a 30 to 60 second window of cues works.
- **Anchor.** Your locator for a unit. Hits return it in `Hit.anchor` and `Hit.anchors`.
- **Chunk.** The text that gets embedded, with the anchors of the units it covers. Give each
  chunk at least one anchor. `window()` makes chunks of about 256 estimated tokens. Build chunks
  yourself if your text has better boundaries. A doc with no chunks is never embedded.

## 3. Write inside your transaction

```python runnable
for doc, paragraphs in posts.items():
    ix.put(doc, *plan(paragraphs))
conn.commit()  # ftsvec never commits
assert ix.generation == 3
```

`put` replaces the doc whole. An identical `put` writes nothing.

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

- `embed_missing` embeds only the texts the store lacks, and an interrupted run loses no paid vector.
- Bound each call with `max_texts`. The row maps go into your transaction, which holds the write
  lock until you commit, so one unbounded call holds it for the whole backfill. The bounded loop
  costs no more: 4.73 s against 5.82 s unbounded, measured at N=20k, K=1000.
- To embed in parallel, make your `Embedder` fan one call out to a pool.
- Make `identity` name the model, document prefix or input type, and dimensions.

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

- Choose `"rrf"` to fuse the vector list with the keyword list. Choose `"narrow"` (the default)
  to order the keyword matches by meaning.
- Order by `Hit.score` within one list. Threshold on `Hit.cosine`.
- Raise `EmbedderUnavailable` from your embedder for transient failures. Retry and latch policy is yours.
- Raise your own exception for failures that retrying will not fix, such as 401 and 403. It propagates.
- Show the `Remainder` to the user.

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

- Build `scope` from your own tables.
- Use `matches` for totals and for id sets you order yourself, such as a date sort.
- Use `match_units` for "show me where".

## 7. Read per-document vectors

```python runnable
dv = ftsvec.doc_vectors(ix, store)
assert dv.ids == sorted(posts) and dv.vectors.shape == (3, 64) and dv.chunks.tolist() == [1, 1, 1]
cache_key = (ix.holder, ix.generation, store.identity)  # recompute what you derive from dv when this changes
```

Use `doc_vectors` to map or cluster a corpus. Key a cache of what you derive on the index's
`holder` and `generation` and the store's `identity`, as `cache_key` does.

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

To reconcile a partition, re-put every doc you extracted and delete only the ids that are gone.
Do not delete and re-put. `delete` never touches the store.

## 9. Compact

```python runnable
assert store.compact(ix) == 1  # the old post/3 text; commit index writes before compacting
assert store.holders() == {ix.holder}
```

Pass every index that uses the store. Commit your index writes first. `compact` is garbage
collection, not erasure: a text another index holds keeps its vector.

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

Record the live holder durably. After any replacement of the index, `forget` the old holder,
then compact. Build a new `Index(conn)` after a rebuild.

## Pitfalls

Each sample runs. The reasons are in [DESIGN.md](../DESIGN.md) "Caveats".

A small index runs multi-word keyword searches by OR, so `matches` is the strict check:

```python runnable
assert ftsvec.matches(ix, "harbour flour") == set()
hits, rem = ftsvec.search(ix, "harbour flour", fusion="rrf")  # store=None: keyword-only
assert rem.or_fallback and len(hits) == 3
```

`narrow` ranks only the keyword matches, while `rrf` fills `n`:

```python runnable
narrow, _ = ftsvec.search(ix, "master", n=3, store=store)
fused, _ = ftsvec.search(ix, "master", n=3, store=store, fusion="rrf")
assert [h.doc for h in narrow] == ["post/2"] and len(fused) == 3
```

Growing `n` can reorder a narrow list. Page by growing `n` only on a keyword-only search:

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

Vector hits fill `n` at cosine 0, so filter on `Hit.cosine`:

```python runnable
hits, _ = ftsvec.search(ix, "walrus", n=3, store=store, fusion="rrf")
assert len(hits) == 3 and all(h.via == {"vector"} and h.cosine == 0.0 for h in hits)
FLOOR = 0.2  # calibrate against your embedder
assert [h for h in hits if "keyword" in h.via or (h.cosine or 0.0) >= FLOOR] == []
```

A query with no words is still embedded. Guard with `parse_query(q) is None`:

```python runnable
assert ftsvec.parse_query("?!") is None
hits, rem = ftsvec.search(ix, "?!", store=store)
assert rem.engine == "hybrid" and hits and all(h.via == {"vector"} for h in hits)
```

`search` embeds the query inside its read transaction. To keep a slow embedder out of that
transaction, embed the query first and let your embedder answer from a memo. The memo relies on
`search` calling `embed([q], "query")` at most once, which is not yet promised (ROADMAP.md NEXT-3):

```python runnable
class Spy(HashEmbedder):
    seen: list[bool] = []

    def embed(self, texts, role):
        if role == "query":
            Spy.seen.append(conn.in_transaction)
        return super().embed(texts, role)


class Primed:
    """Embeds the query before search() opens a snapshot. search() then reads the memo."""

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

A stale `Index` handle refuses writes. Build a new `Index(conn)` after `ensure_schema`:

```python runnable
other = sqlite3.connect("other.db")
early = ftsvec.Index(other)
ftsvec.Index.ensure_schema(other)
try:
    early.put("x", [ftsvec.Unit("u", "harbour")], [])
    raise AssertionError("a stale handle refuses writes")
except RuntimeError as stale:
    assert "saw no index when it was built" in str(stale)
```

A store root that is emptied under an index costs every vector again. Until the next
`embed_missing`, search reaches those docs by keyword only:

```python runnable
import shutil

lost = ftsvec.Index.ensure_schema(sqlite3.connect("lost.db"))
lost.put("d", [ftsvec.Unit("u", "harbour")], [ftsvec.Chunk("harbour", ("u",))])
lost_store = ftsvec.VectorStore(Path("lost-vectors"), HashEmbedder())
lost.embed_missing(lost_store)
lost.conn.commit()
shutil.rmtree("lost-vectors")
assert lost.coverage(lost_store).vectored == 0
assert ftsvec.search(lost, "harbour", store=lost_store)[1].reason == "no-vectors"
cov = lost.embed_missing(lost_store)  # a new store, at an epoch no row map holds
assert (cov.vectored, cov.embedded) == (1, 1) and lost.coverage(lost_store).vectored == 1
assert ftsvec.search(lost, "harbour", store=lost_store)[1].reason is None
```

One index can move between two roots of one identity. Each root numbers its rows its own way, and
a row map numbered by one is read in the other by text key. `embed_missing` embeds only the texts the
new root lacks:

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
dv = ftsvec.doc_vectors(mixed, root_b)  # root_b has no "alpha" yet
assert dv.ids == ["beta", "gamma"] and dv.vectors[0].tolist() == [0.0, 1.0, 0.0, 0.0]
cov = mixed.embed_missing(root_b)
assert (cov.vectored, cov.embedded) == (3, 1)
dv = ftsvec.doc_vectors(mixed, root_b)
assert dv.ids == ["alpha", "beta", "gamma"] and dv.vectors[1].tolist() == [0.0, 1.0, 0.0, 0.0]
```

## Test your integration

- Stub the embedder with sha256, never `hash()`, which `PYTHONHASHSEED` changes. Count texts per
  call to prove nothing is embedded twice. Raise `EmbedderUnavailable` to test degrading.
- Replay your host's lifecycle: delete the database and re-ingest, rebuild one partition, prune
  one, and roll back after `embed_missing`.
- Read through `mode=ro` connections, as production readers do.
- Check each scope builder with `matches(ix, q, scope=s) == matches(ix, q) & s`.
- Assert order within one list and thresholds on `cosine`, never scores across lists.
- Seed at least 10 matching docs to test AND through `search`, or assert through `matches`.
- Assert that the `Remainder` reaches your surface.

## What ftsvec leaves to you

Your application owns these. [ROADMAP.md](../ROADMAP.md) "Non-goals" says where each one lives.

- Embedder clients, retries and rate limits.
- The index file's paths, staging, swap, WAL mode and backups.
- Raw FTS5 syntax, cursors, totals and date sorts.
- Similarity floors and recency weighting.
