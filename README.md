# ftsvec

Keyword search (SQLite FTS5) and vector search over one application's documents,
fused into one ranked list with one hit per document. Each search also reports
what its list could not cover.

**Status:** 0.1.0, unpublished.

**The name is unsettled.** `ftsvec` is a working name. It stays out of every
on-disk format: no table name, file name, file header or hash preimage contains
it. The index tables are `searchidx_*`, the vector file magic is `VECST01`, and
the hash labels are `vecstore/...`. A rename changes no stored byte.

## Use

```python
import sqlite3, ftsvec

conn = sqlite3.connect("app.db")
ix = ftsvec.Index.ensure_schema(conn)          # the one call that creates tables
units = [ftsvec.Unit("title", "Lanterns over the harbour"), ftsvec.Unit("body/0", "...")]
ix.put("post/1", units, ftsvec.window(units))  # whole-doc replace, inside your transaction
conn.commit()                                  # the library never commits

store = ftsvec.VectorStore(root / "vectors", my_embedder)  # you supply the Embedder
ix.embed_missing(store)                        # embeds only texts the store lacks
conn.commit()

hits, rem = ftsvec.search(ftsvec.Index(conn), "harbour lanterns", n=20, store=store, fusion="rrf")
```

`examples/stream_archiver_search.py` is a complete consumer outside siftd. It
gives a stream archive a semantic `search_archive`, using an OpenAI-compatible
embedder over the host's own HTTP client. `python examples/stream_archiver_search.py`
runs its demo, and `tests/test_example_stream_archiver.py` runs it end to end.

## Public API

| Name | What it is |
|---|---|
| `Index(conn)` | The index tables in the caller's connection. It only reads, so it is safe on a `mode=ro` or `query_only` connection and on a database with no index. |
| `Index.ensure_schema(conn)` | Creates the tables if absent. This is the only schema write. |
| `Index.put(doc, units, chunks)`, `Index.delete(doc)` | Replace a whole doc, or delete it. Every statement is keyed on the doc. |
| `Index.embed_missing(store, max_texts=None)` → `Coverage` | Gives every doc vectors in the store's space. Only texts the store lacks are embedded. |
| `Index.coverage(store)` → `Coverage` | How many docs the index holds and how many a search can reach by vector. Never writes or embeds, so it suits a status probe on a `mode=ro` connection. |
| `Index.hashes()`, `Index.generation` | The text keys the index refers to, and a counter bumped by every write that changes what a read returns: a changed put, a delete, an `embed_missing` that mapped docs (a cheap fingerprint). |
| `drop(conn)` | Removes the whole index. A schema change is a drop and a rebuild. |
| `VectorStore(root, embedder)` | The durable vector cache for one embedder identity. It has `add(texts, vectors)`, `compact(*indexes)`, `holders()` (the indexes registered with it, which `compact` requires) and `forget(holder)` (for a registered index that no longer exists). |
| `search(index, q, *, n, scope, store, fusion)` → `(list[Hit], Remainder)` | The `n` best docs. `store=None` is keyword-only. `fusion` is `"narrow"` or `"rrf"`. |
| `matches(index, q, *, scope)` → `set[str]` | Every doc with a unit that holds all the terms. Strict AND, no fallback. |
| `match_units(index, doc, phrase)` → `list[str]` | The anchors of `doc`'s units that contain `phrase`, in unit order. |
| `parse_query(q)` → `str \| None` | The query grammar. `None` means there is no word, so it doubles as the empty-query guard. |
| `doc_vectors(index, store, docs=None, *, kinds=None)` → `DocVectors` | Per-doc unit-norm mean vectors and each doc's chunk count. |
| `window(units, *, target=256, max=384, overlap=25)` → `list[Chunk]` | A chunking helper. It is not policy. |
| `Unit`, `Chunk`, `Hit`, `Remainder`, `Coverage`, `Embedder`, `EmbedderUnavailable`, `CompactionContention`, `Role`, `Fusion`, `SchemaMismatch` | Value types and errors. |

`Embedder` is a protocol: an `identity` string plus `embed(texts, role)`, which
returns a float32 array. The library ships no embedder; a consumer writes a small
adapter around its own HTTP or local client. `EmbedderUnavailable` is the only
exception that makes `search()` fall back to keyword search.

A `Hit`'s `score` orders its one list and means nothing outside it: an RRF score
is a fused rank below 0.1, a narrow score an MMR score. `Hit.cosine` is the hit's
chunk's cosine to the query whenever the doc was found by vector (None
otherwise), the same number in every list and fusion, so a host's similarity
threshold reads `cosine`.

This `Remainder` is `(engine, reason, unvectored, or_fallback)`. It is not the
`faces` library's `Remainder(kind, note, count, ids)`; a host that uses both
converts between them at its seam.

## Query grammar

`word | word* | "phrase" | "phrase"*`, where `word` is `\w+`. Everything else is
a separator. Every term is emitted quoted, so FTS5 operators (`OR`, `NOT`,
`NEAR`), column filters, carets and NUL are searched for, never interpreted.
`parse_query` never raises, and FTS5 accepts everything it returns.

Terms are ANDed. The search falls back to OR only when AND finds fewer than 10
docs in the whole index; neither the scope nor `n` enters that decision. RRF's
keyword list is AND only, as siftd's hybrid list is.

## On-disk formats

**The index** is six tables in the caller's own SQLite database. It is
disposable: there are no migrations, and it is rebuilt from the application's
data.

- `searchidx_meta` holds key/value pairs: `schema` (`"1"`), `generation` (the
  change counter) and `holder` (a random id that names this index to vector
  stores).
- `searchidx_docs(ord, doc)` has one row per document. `doc` is the caller's
  opaque id. `ord` is an internal integer whose order nothing depends on.
- `searchidx_units(id, doc, anchor, text)` holds the keyword-indexed pieces and
  is indexed on `doc`. Several units of one doc may share an anchor.
- `searchidx_fts` is an external-content FTS5 table over `searchidx_units.text`,
  kept in step by insert and delete triggers. Its tokenizer is
  `porter unicode61 remove_diacritics 2`. Text is stored once, and `snippet()`
  works.
- `searchidx_chunks(doc, ord, kind, sha, anchors, text)` holds the embedded
  pieces. `sha` is the store key of the chunk text, and `anchors` is a JSON list.
- `searchidx_vrows(doc, space, epoch, rows)` holds, per doc and vector space, the
  store row of each chunk as little-endian int32 in chunk order, plus the store
  epoch the rows were read at. A doc gets this row only when every one of its
  chunks has a vector.

**The vector store** is durable, because its vectors cost money. It keeps one
directory per vector space under the caller's root.

- The directory name is the first 26 characters of
  `base32(sha256("vecstore/space/v1\0" + identity))`, in lowercase.
- `identity` is the embedder's own string. It should name everything that changes
  a document vector: the model, the document prefix or input type, and the
  dimensions.
- `space.sqlite` holds four tables:
  - `meta`: identity, dimension, committed row count, epoch and format (`1`);
  - `vec`: text key to row;
  - `holders`: the indexes that map into this space;
  - `fwd`: for each compaction, where every row moved, as little-endian int32
    (-1 for a dropped row). A map is kept while some index still holds rows of
    its epoch or older; `embed_missing` moves an index to the current epoch, and
    the next `compact` drops the maps nobody needs. A map is a shortcut, never the
    only way to a row: a reader whose snapshot needs a dropped map finds those rows
    by their text keys.
- `vectors.<epoch>.f32` starts with a 48-byte header: the magic `VECST01\0`, the
  format and the dimension as uint32, the epoch as uint64, then padding. The rows
  follow, as unit-norm little-endian float32.
- A text's key is `sha256("vecstore/chunk/v1\0" + utf8(text))`. A vector belongs
  to a text and a space, never to a document or a chunker. Re-chunking embeds
  only the texts that are new.
- A format change ships a converter, never a rebuild.

## Local invariants

Each of these is held by a test in `tests/`.

- **Import closure.** The library imports only the standard library and numpy.
  numpy appears only in `rank`, `store`, `vectors` and `search`.
- **No ambient state.** No environment reads, home paths, clocks, threads,
  subprocesses, randomness or `ATTACH`. The allowlist holds one entry: the
  index's holder id, which `ensure_schema` draws once with `secrets` and stores.
- **O(doc) writes.** No statement that `put` or `delete` runs plans a scan of an
  index table. Deleting one doc does not cost more as the corpus grows.
- **Fixed knobs.** The arguments of `search()` stay within
  `{index, q, n, scope, store, fusion}`. These are constants from siftd's bench,
  not settings:
  - recall of 40;
  - MMR λ of 0.7;
  - RRF k of 20/20 with a pool of 300;
  - OR fallback below 10 docs.
- **Reads never write.** `Index(conn)`, `search`, `matches`, `match_units` and
  `doc_vectors` never write, scope included. Store readers never write. Only a
  writer holding `BEGIN IMMEDIATE` drops a torn tail.
- **A read is one snapshot, across both databases.** `search`, `doc_vectors`,
  `coverage`, `matches` and `match_units` each read one snapshot of the index
  (inside the caller's transaction, the caller's). Those that use vectors read the
  store after it, in one store transaction. Readers in other processes may run
  while a writer puts, embeds and compacts:
  - Rows that a compaction moved in between are found through its move map or,
    once that map is dropped, by text key. A read never loses a vector the store
    still holds.
  - A compaction that dropped vectors the snapshot still refers to (those of a
    doc deleted or changed since the snapshot was taken) leaves the snapshot
    unresolvable. The read starts again on fresh snapshots, and raises
    `CompactionContention` if compactions keep overtaking it.
  - A read inside the caller's transaction keeps the caller's snapshot and cannot
    start again. There such a doc counts as unvectored, as it does in an index
    whose holder was forgotten before a compaction.
- **The library never commits.** The caller owns the transaction.
- **Determinism.** Ties break on `(doc id, chunk ord)`. Any history of puts and
  deletes that reaches the same docs gives the same tables and results, under any
  `PYTHONHASHSEED`.
- **Lists grow with n.**
  - Narrow recalls `max(40, n)` docs.
  - When a few long docs crowd narrow's pool, MMR continues on a deeper pool.
    Narrow's deepening only ever appends.
  - RRF's lists are `max(300, 3n)` deep and deepen until the fusion holds `n`
    docs. RRF's deepening may reorder the docs it held, because deeper lists add
    rank contributions to them.
  - Scores never rise along a list, whichever fusion made it.
- **A hit's anchor is one of its anchors.** `Hit.anchor in Hit.anchors` for every
  hit, so a host marking the matched turn and a host enriching the chunk's turns
  agree.
- **Laws.** These are property-tested with a stub embedder: irrelevance, filter
  monotonicity, degradation, determinism and cache transparency, content
  addressing, and a total grammar. Each stated exception has its own test.

## Provenance

Built from siftd at commit `692be278` (the `ui-signin` worktree).

Lifted verbatim, so siftd's adoption can diff them:

| Here | siftd at `692be278` |
|---|---|
| `window.py`: `estimate_tokens`, `chunk_text`, `_split_with_overlap`, `_split_words`, `_split_sentences`, `_window_exchanges` | `src/siftd/embeddings/chunker.py` |
| `rank.py`: `_top_k` | `src/siftd/storage/embeddings.py` |
| `store.py`: `_normalize_rows_in_place` | `src/siftd/storage/embeddings.py` |
| `search.py`: `_normalize_fts_score` | `src/siftd/api/search.py` |

Adapted:

| Here | siftd at `692be278` | Change |
|---|---|---|
| `rank.mmr` | `src/siftd/search.py::mmr_rerank` | Vectorized. Continues a selection on a deeper pool. Ties go to canonical order. |
| `rank.rrf` | `src/siftd/api/search.py::_fuse_hybrid` | Works on plain tuples. Bridges on `unit.anchor in chunk.anchors`. |
| `vectors.doc_vectors` | `src/siftd/storage/embeddings.py::conversation_vectors` | Same block arithmetic. |
| constants in `rank.py` | `embeddings/presets.py` (`NARROW_RECALL_DEFAULT`), `api/search.py` (`_RRF_*`), `storage/fts.py` (`min_and_hits`) | Values unchanged. |

## Development

```bash
./dev setup    # .venv with Python 3.12 (uv)
./dev lint     # ty, ruff (fixes), ruff format
./dev test     # the default suite: no siftd, no network
./dev check    # lint without fixing, then the suite (plus specs/ if spock is installed)
./dev spec     # formal protocol models in specs/ via spock test
./dev parity   # opt-in: against siftd on a frozen snapshot (tests/parity/README.md)
```

## Not in v0.1

- **Retrieval:** ANN, quantization, `sqlite-vec`, rerankers, query expansion.
- **Knobs and syntax:**
  - recency, thresholds, and recall or λ settings;
  - a semantic-only mode;
  - raw FTS syntax, and OR, NOT or NEAR;
  - auto-prefixing the last typed word, which belongs to the caller's UI.
- **Catalog features:** multi-field bm25, paging cursors, totals, an `exclude` id
  set.
- **Plumbing:**
  - bundled embedders and provider presets;
  - chunk-plan caching and concurrent embedding;
  - a shared matrix cache;
  - table prefixes;
  - backends other than SQLite.

## Licence

MIT. Copyright (c) 2026 Kyle Gruel.
