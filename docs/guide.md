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
  creates an empty database, and every search on it returns `[]`.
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
  the fields a query should AND across into one unit. A unit that is too small loses AND recall.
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

Use `doc_vectors` to map or cluster a corpus. Key a cache on `(holder, generation)`.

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

A small index searches by OR, so `matches` is the strict check:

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

A stale `Index` handle refuses writes. A store root that is emptied under an index is not
refilled (ROADMAP.md NOW-1). Its assertions flip when that is fixed:

```python runnable
import shutil

other = sqlite3.connect("other.db")
early = ftsvec.Index(other)
ftsvec.Index.ensure_schema(other)
try:
    early.put("x", [ftsvec.Unit("u", "harbour")], [])
    raise AssertionError("a stale handle refuses writes")
except RuntimeError as stale:
    assert "saw no index when it was built" in str(stale)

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

## Test your integration

- Stub the embedder with sha256, never `hash()`, which `PYTHONHASHSEED` changes. Count texts per
  call to prove nothing is embedded twice. Raise `EmbedderUnavailable` to test degrading.
- Replay your host's lifecycle: delete the database and re-ingest, rebuild one partition, roll
  back after `embed_missing`.
- Read through `mode=ro` connections, as production readers do.
- Check each scope builder with `matches(ix, q, scope=s) == matches(ix, q) & s`.
- Assert order within one list and thresholds on `cosine`, never scores across lists.
- Seed at least 10 matching docs to test AND through `search`, or assert through `matches`.
- Assert that the `Remainder` reaches your surface.

## What ftsvec leaves to you

Embedder clients, retries and rate limits. The index file's paths, staging, swap, WAL mode and
backups. Raw FTS5 syntax, cursors, totals and date sorts. Similarity floors and recency
weighting. See [ROADMAP.md](../ROADMAP.md) "Non-goals".
