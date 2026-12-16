# ftsvec

Keyword search (SQLite FTS5) and vector search over one application's documents,
fused into one ranked list with one hit per document. Each search also reports
what its list could not cover.

## Why ftsvec

- **Disposable SQLite index, caller-owned transactions.** Six `searchidx_*`
  tables live in your SQLite database, updated per document in O(doc) inside
  your own transaction. The library never commits, never writes on reads, and
  rebuilds from source data instead of migrating schemas.
- **Durable, content-addressed `VectorStore`, embedder-agnostic.** Vectors live
  separately as memory-mapped float32 files keyed by SHA-256 of chunk text and
  embedder identity. Rebuilding the index or re-chunking embeds only texts the
  store lacks; you supply any local or HTTP `Embedder` implementation.
- **RRF and MMR fusion, one hit per document.** Choose `"narrow"` (keyword
  recall followed by MMR) or `"rrf"` (reciprocal-rank fusion). Both break ties
  deterministically, keep scores non-increasing, and expose list-independent
  `Hit.cosine`.
- **Honest `Remainder` reporting.** Every search returns `(hits, remainder)`
  stating which engine ran, why vector search degraded (`no-store`,
  `no-vectors`, or `embedder-unavailable`), how many in-scope documents it
  could reach only by keyword, and whether keyword search fell back to OR.

## Install

Requires Python 3.12+ and NumPy (`>=2.0`). Ships no embedders or network
clients.

```bash
uv add ftsvec
```

```bash
pip install ftsvec
```

## Quickstart

```python
import sqlite3
from collections.abc import Sequence
from pathlib import Path
import numpy as np
import ftsvec


class DemoEmbedder:  # replace with your HTTP or local embedding client
    identity = "demo/bow:v1:dim=8"

    def embed(self, texts: Sequence[str], role: ftsvec.Role) -> np.ndarray:
        vecs = np.zeros((len(texts), 8), dtype=np.float32)
        for i, text in enumerate(texts):
            for word in text.lower().split():
                vecs[i, sum(word.encode()) % 8] += 1.0
        return vecs


conn = sqlite3.connect("app.db")
ix = ftsvec.Index.ensure_schema(conn)          # creates searchidx_* tables once
units = [
    ftsvec.Unit("title", "Lanterns over the harbour"),
    ftsvec.Unit("body/0", "Fog rolled past the breakwater at dusk."),
]
ix.put("post/1", units, ftsvec.window(units))  # whole-doc replace, inside your transaction
conn.commit()                                  # ftsvec never commits

store = ftsvec.VectorStore(Path("vectors"), DemoEmbedder())
ix.embed_missing(store)                        # embeds only texts the store lacks
conn.commit()

hits, rem = ftsvec.search(ftsvec.Index(conn), "harbour lanterns", n=10, store=store, fusion="rrf")
```

For keyword-only search, omit `store` (`ftsvec.search(ftsvec.Index(conn), "harbour")`).

## Public API

| Name | Role |
|---|---|
| `Index(conn)` | Read-only handle to the index tables in `conn`. Safe on `mode=ro`, `query_only`, and unindexed databases. |
| `Index.ensure_schema(conn)` | Creates the `searchidx_*` tables if absent. The only schema write. |
| `Index.put(doc, units, chunks)`, `Index.delete(doc)` | Whole-doc replace or delete in O(doc), inside the caller's transaction. |
| `Index.embed_missing(store, *, max_texts=None)` -> `Coverage` | Maps docs to vectors in `store`'s space, embedding only missing chunk texts. |
| `Index.coverage(store)` -> `Coverage` | Read-only count of total and vector-reachable docs; never writes or embeds. |
| `Index.hashes()`, `Index.generation` | Chunk text keys referenced by the index, and a change counter. Writes that alter a read bump it, and so does an `embed_missing` that only remaps docs after a compaction. |
| `drop(conn)` | Removes all index tables and triggers as one unit. |
| `VectorStore(root, embedder)` | Durable vector cache for one embedder identity: `add(texts, vectors)`, `compact(*indexes)`, `holders()`, `forget(holder)`. |
| `search(index, q, *, n=10, scope=None, store=None, fusion="narrow")` -> `(list[Hit], Remainder)` | Top `n` documents, one hit per doc. `store=None` is keyword-only; `fusion` is `"narrow"` or `"rrf"`. |
| `matches(index, q, *, scope=None)` -> `set[str]` | Every doc with a unit holding all query terms. Strict AND, no fallback. |
| `match_units(index, doc, phrase)` -> `list[str]` | Anchors of `doc`'s units matching `phrase` as one FTS5 phrase (through the tokenizer: "the harbour" matches "the harbours"), in unit order. |
| `parse_query(q)` -> `str \| None` | Total query grammar. Returns `None` when `q` contains no words. |
| `doc_vectors(index, store, docs=None, *, kinds=None)` -> `DocVectors` | Per-doc unit-norm mean vectors (with kind fallback) and vectored chunk counts. |
| `window(units, *, target=256, max=384, overlap=25)` -> `list[Chunk]` | Token-windowing helper. Optional; callers may supply their own chunks. |
| `Unit`, `Chunk`, `Hit`, `Remainder`, `Coverage`, `DocVectors`, `Embedder`, `EmbedderUnavailable`, `CompactionContention`, `SchemaMismatch`, `Role`, `Fusion` | Value types, protocol, and exceptions. |

`Embedder` is a protocol: an `identity` string naming everything that affects
document vectors (model, prefix or input type, dimensions) plus
`embed(texts, role)` returning a `(len(texts), dim)` float32 array.
`EmbedderUnavailable` is the only exception that makes `search()` degrade to
keyword search; all other exceptions propagate.

A `Hit`'s `score` orders its single result list and means nothing across lists:
an RRF score is a fused rank below 0.1, while a narrow score is an MMR score.
`Hit.cosine` carries the hit chunk's cosine similarity to the query whenever
`"vector"` is in `Hit.via` (`None` otherwise), so a caller applying a
similarity threshold reads `cosine`. `Hit.anchor` is always a member of
`Hit.anchors`.

`Remainder(engine, reason, unvectored, or_fallback)` reports what the search
could not cover: which engine ran (`"hybrid"` or `"keyword"`), why vector
search did not run (`"no-store"`, `"no-vectors"`, `"embedder-unavailable"`, or
`None`), how many in-scope docs were reachable only by keyword, and whether
keyword recall fell back to OR.

## Design

See [DESIGN.md](https://github.com/kgruel/ftsvec/blob/main/DESIGN.md) for the
query grammar, fusion and deepening semantics, on-disk formats, compaction and
two-database snapshot concurrency, local invariants, and scope boundaries.

## Documentation

- [docs/guide.md](https://github.com/kgruel/ftsvec/blob/main/docs/guide.md):
  adopt ftsvec in an application, task by task, with guarantees and pitfalls.
- [docs/api.md](https://github.com/kgruel/ftsvec/blob/main/docs/api.md): every
  public name, with signature, errors and guarantees.
- [ROADMAP.md](https://github.com/kgruel/ftsvec/blob/main/ROADMAP.md): known
  defects, next work, deferred items and non-goals.

`tests/test_docs.py` runs the guide's samples and this README's quickstart.

## License

MIT. Copyright (c) 2026 Kyle Gruel.
