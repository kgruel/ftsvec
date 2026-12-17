# ftsvec Design

`ftsvec` separates disposable search state from durable embedding state. The
keyword index and per-document vector pointers live in six tables inside the
caller's SQLite database; vectors live separately in a content-addressed store
keyed by embedder identity and chunk text hash.

On-disk formats are decoupled from the package name: index tables use the
`searchidx_*` prefix, vector files carry magic `VECST01\0`, and hash preimages
use `vecstore/...` domain labels.

## Query grammar

```
word | word* | "phrase" | "phrase"*
```

`word` is `\w+`. Everything else is a separator, including an unclosed `"`.
Every term is emitted quoted, so FTS5 operators (`OR`, `NOT`, `NEAR`), column
filters, carets, and NUL bytes are searched for literally and never interpreted
as syntax. `parse_query(q)` never raises, returns `None` when `q` contains no
words, and every string it returns is accepted by FTS5.

Terms are ANDed. Narrow and keyword-only search fall back to OR only when AND
finds fewer than 10 documents across the whole index; neither `scope` nor `n`
enters that decision, so tightening a scope never widens AND into OR and
changing `n` never changes a keyword-only search's leading hits. (A narrow
search's leading hits can change with `n`: its vector pool is `3n` chunks deep.)
A hybrid RRF search's keyword list is AND-only and never triggers `or_fallback`; a
keyword-only search runs the OR fallback whatever `fusion` says.

## Fusion and Remainder

Ranking constants are fixed, not search parameters:

| Constant | Value | Role |
|---|---|---|
| `RECALL` | `40` | Minimum keyword docs recalled in `narrow` (`max(40, n)`) |
| `LAMBDA` | `0.7` | MMR relevance weight in `narrow` |
| `POOL` | `300` | Initial depth of each ranked list in `rrf` (`max(300, 3n)`) |
| `K_KW`, `K_VEC`, `W_KW` | `20`, `20`, `1.0` | RRF damping and keyword list weight |
| `OR_BELOW` | `10` | Whole-index AND hit count below which keyword recall falls back to OR |

### `narrow`

Keyword recall bounds the vector search to `max(40, n)` documents; if no
document in scope matches by keyword, vector search runs over the whole scope.
The vector candidate pool starts at `3n` chunks (ordered canonically by
`(-cosine, doc, chunk ord)`) and is reranked with greedy MMR until `n` distinct
documents are selected. Duplicate chunks of an already-chosen document carry
penalty `1.0` for the first `n` iterations and are masked thereafter.

If a few long documents crowd the pool before `n` documents are found, the pool
deepens fourfold and MMR replays its earlier selections before continuing, so
deepening only ever appends to what a shallower pool chose. Each hit's `score`
is its MMR score at selection, capped at the preceding hit's score so scores
never rise even across deepening boundaries. Recalled documents without vectors
follow the vector picks with negative scores (`-1 - i`).

To keep `Hit.anchor in Hit.anchors`, a narrow hit pairs the chosen chunk
with the best matching keyword unit whose anchor that chunk covers; if none of
the chunk's anchors matched by keyword, the hit shows the chunk's own text with
no snippet marks.

### `rrf`

Reciprocal-rank fusion combines the top vector chunks and the top strict-AND
keyword units, each list starting at `max(300, 3n)` and deepening fourfold
until the fused list holds `n` documents or both lists are exhausted. Unlike
`narrow`, deepening runs a fresh fusion over the deeper lists, so documents
already in a shallower result may reorder as deeper ranks contribute.

Each keyword unit lends its rank to every chunk of its document whose `anchors`
contain the unit's anchor; a keyword unit covered by no chunk enters on its own
(one entrant per `(doc, anchor)`). Fused score is
`1 / (20 + vector_rank) + 1 / (20 + keyword_rank)`, omitting absent terms.
Ties break on `(doc id, is_uncovered_entrant, chunk ord or unit id)`, and only
each document's top item is emitted.

### `Hit` and `Remainder`

- `Hit.score` orders its single list (monotone non-increasing) and is not
  comparable across lists or fusions.
- `Hit.cosine` is the hit chunk's cosine to the query whenever `"vector"` is in
  `Hit.via`, else `None`. It is list-independent and suitable for similarity
  thresholds.
- `Hit.text` and `Hit.marks` come from the matched keyword unit (a 64-token
  FTS5 snippet with `(start, end)` character offsets into `text`), or from the
  chunk's text with empty marks when no covered unit matched by keyword.
- `Remainder(engine, reason, unvectored, or_fallback)` makes location claims
  about coverage:
  - `engine`: `"hybrid"` or `"keyword"`.
  - `reason`: `"no-store"`, `"no-vectors"`, `"embedder-unavailable"`, or `None`.
  - `unvectored`: count of in-scope documents reachable only by keyword (all
    in-scope docs when `engine == "keyword"`).
  - `or_fallback`: whether keyword search ran in OR mode.
- When `scope` resolves to zero documents in a populated store, `search()`
  returns an empty list without calling `embedder.embed()` for the query.
- Only `EmbedderUnavailable` degrades hybrid search to keyword search; every
  other exception propagates.

## On-disk formats

### The index (`searchidx_*`)

Six tables and two triggers inside the caller's SQLite database. The index is
disposable: schema version changes do not migrate; callers `drop(conn)` and
rebuild from application data.

- `searchidx_meta(key, value)` — `schema` (`"1"`), `generation` (write counter
  bumped by changed puts, deletes, and `embed_missing` calls that map docs),
  and `holder` (a random 128-bit hex id naming this index to vector stores).
- `searchidx_docs(ord, doc)` — one row per document. `doc` is the caller's
  opaque id; `ord` is an internal integer whose order nothing depends on.
- `searchidx_units(id, doc, anchor, text)` — keyword-indexed pieces, indexed on
  `doc`. Multiple units of one document may share an anchor.
- `searchidx_fts` — external-content FTS5 virtual table over
  `searchidx_units.text`, tokenizer `porter unicode61 remove_diacritics 2`,
  kept in sync by `AFTER INSERT` and `AFTER DELETE` triggers. Text is stored
  once and `snippet()` operates directly on it.
- `searchidx_chunks(doc, ord, kind, sha, anchors, text)` (`WITHOUT ROWID`) —
  embedded pieces. `sha` is the 32-byte store key of `text`; `anchors` is a
  JSON list of unit anchors.
- `searchidx_vrows(doc, space, epoch, rows)` (`WITHOUT ROWID`) — per-doc,
  per-space vector row numbers as packed little-endian `int32` in chunk order,
  tagged with the store `epoch` they were read at. A document receives a row
  here only when every one of its chunks has a vector.

### The vector store

Durable, because vectors are expensive to recompute. One directory per vector
space under the caller's `root`:

- **Space directory:** the first 26 lowercase characters of
  `base32(sha256("vecstore/space/v1\0" + utf8(identity)))`.
- **Embedder `identity`:** should name everything that changes a document
  vector (model, document prefix or input type, dimensions).
- **Text key (`sha`):** `sha256("vecstore/chunk/v1\0" + utf8(text))`. A vector
  belongs to a text and a space, never to a document or chunker, so re-chunking
  embeds only texts that are new.
- **`space.sqlite`** holds four tables:
  - `meta`: `identity`, `format` (`"1"`), `dim`, `rows` (committed row count),
    and `epoch`.
  - `vec(sha, row)` (`WITHOUT ROWID`): text key to float32 row index.
  - `holders(id)` (`WITHOUT ROWID`): indexes registered with this space.
  - `fwd(epoch, map)`: for each compaction from `epoch` to `epoch + 1`, where
    every row moved, as packed little-endian `int32` (`-1` for a dropped row).
- **`vectors.<epoch>.f32`** starts with a 48-byte header: magic `VECST01\0`
  (8 bytes), `format` (`uint32`), `dim` (`uint32`), `epoch` (`uint64`), and
  24 bytes of zero padding. Unit-norm little-endian `float32` rows follow.
- **Crash safety:** writers acquire `BEGIN IMMEDIATE` on `space.sqlite` before
  touching `vectors.<epoch>.f32`, truncate any uncommitted tail to
  `48 + rows * dim * 4`, append, `fsync` (plus an `fsync` of the space
  directory when the file is created), then commit `rows`. The first write
  creates the root and space directories and fsyncs each directory it created
  and the parent of the topmost one, before it commits. A write that finds them
  already there fsyncs none, even if another writer created them and has not
  fsynced them yet. Readers map only committed rows and never write.
- **Format evolution:** a store format change ships a converter rather than
  forcing a re-embed.

## Compaction and two-database concurrency

### Holders and `compact(*indexes)`

`Index.embed_missing(store)` registers `index.holder` in `space.sqlite`'s
`holders` table immediately (committed before any embedding work).
`VectorStore.compact(*indexes)` reads `holders` and the passed indexes' text
keys (`Index.hashes()`) under `BEGIN IMMEDIATE` on `space.sqlite` and refuses
to run unless every registered holder is supplied, preventing compaction from
dropping vectors shared by a sibling index. Call `store.holders()` to inspect
registered ids and `store.forget(holder)` for an index that was dropped or
rolled back.

When orphan rows exist, `compact` writes `vectors.<epoch + 1>.f32` with only
kept rows, `fsync`s the file and directory, replaces `vec`, inserts the
`fwd[epoch]` move map, deletes `fwd` maps older than the oldest epoch held by
any passed index, increments `epoch`, and commits. After `COMMIT`, it unlinks
only `vectors.<k>.f32` files with `k <= old_epoch`, so a second process that
compacted later never loses its live vector file.

`compact()` reads what each index connection has committed (or holds in its own
transaction): run compaction when no other writer holds an uncommitted index
transaction putting new documents, or uncommitted texts may lose their vectors
and be re-embedded later.

### Single-snapshot reads across both databases

`search`, `doc_vectors`, `coverage`, `matches`, and `match_units` each read one
consistent snapshot of the index (opening a read transaction if the caller has
not opened one, or joining the caller's transaction). Operations that read
vectors pin the index snapshot first, then open one `mode=ro` read transaction
on `space.sqlite` so the store snapshot is never older than the index's row
maps.

Readers in other processes may run concurrently with writers and compactors:

- Rows moved by a compaction between epochs are resolved by composing `fwd`
  maps. If an older `fwd` map has already been pruned, the reader resolves
  those chunks by their text keys (`sha`) in the same `space.sqlite` snapshot.
  A read never loses a vector the store still holds.
- If a compaction unlinks a file between reading `meta` and mapping it, the
  store reader rolls back and retries (up to 3 attempts), raising
  `CompactionContention` if the file keeps moving.
- If a compaction drops vectors that the reader's pinned index snapshot still
  refers to (from a document deleted or changed since the snapshot was taken),
  a reader that began its own transaction restarts on fresh snapshots (up to 5
  attempts), raising `CompactionContention` if compactions keep overtaking it.
- A read running inside the caller's open transaction keeps the caller's
  snapshot and cannot restart; any document whose vectors were dropped counts
  as unvectored (the same as an index whose holder was forgotten before a
  compaction).

The two-database concurrency protocol and its safety invariants are formally
modeled in `specs/compaction.spock`.

## Local invariants

Enforced by tests in `tests/` and the formal model in `specs/`:

- **Import closure.** Runtime imports are restricted to the Python standard
  library and NumPy. NumPy is imported only in `rank`, `store`, `vectors`, and
  `search`. No HTTP, socket, config, or embedding-client modules are imported,
  and no optional dependencies are declared.
- **No ambient state.** No environment variables, home/cwd paths, clocks,
  threads, subprocesses, randomness, or SQLite `ATTACH`. The sole allowlisted
  exception is `secrets.token_hex(16)` in `Index.ensure_schema` to generate a
  unique index `holder` id once at creation.
- **O(doc) writes.** Every SQL statement executed by `Index.put` and
  `Index.delete` is verified against `EXPLAIN QUERY PLAN` to avoid full scans
  of index tables.
- **Fixed knobs.** The parameter set of `search()` stays within
  `{index, q, n, scope, store, fusion}`.
- **Reads never write.** `Index(conn)`, `search`, `matches`, `match_units`,
  `coverage`, and `doc_vectors` execute no writes on either database.
- **Caller owns transactions.** The library never calls `commit()` on the
  caller's connection. `ensure_schema` and `drop` use a savepoint so multi-DDL
  operations land atomically inside or outside an outer transaction.
- **Determinism.** Ties break on `(doc id, chunk ord)`. Any sequence of puts
  and deletes reaching the same document set yields identical tables and search
  results under any `PYTHONHASHSEED`.
- **Monotonicity and list growth.** `narrow` recalls `max(40, n)` docs and its
  deepening only appends; `rrf` lists start at `max(300, 3n)` and deepen until
  `n` docs are found; scores never rise along any result list;
  `Hit.anchor in Hit.anchors` holds for every hit whose chunk has an anchor (a
  chunk put with `anchors=()` gives `anchor == ""` and `anchors == ()`).
- **Property-tested laws.** Verified with Hypothesis against a stub embedder
  and stateful oracle: irrelevance, filter monotonicity, graceful degradation,
  determinism and cache transparency, content addressing, and grammar totality.

## Not in v0.1

- **Retrieval:** ANN indexes, quantization, `sqlite-vec`, cross-encoder
  rerankers, query expansion.
- **Knobs and syntax:** recency weighting, built-in score thresholds, tunable
  recall or MMR `lambda`, semantic-only mode, raw FTS5 syntax (`OR`/`NOT`/`NEAR`),
  auto-prefixing the last typed token (belongs in the caller's UI).
- **Catalog features:** multi-field BM25 weights, paging cursors, total result
  counts, exclusion id sets.
- **Plumbing:** bundled embedders or provider presets, chunk-plan caching,
  concurrent embedding, shared in-memory matrix caches, custom table prefixes,
  non-SQLite backends.
