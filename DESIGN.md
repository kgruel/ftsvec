# ftsvec design

`ftsvec` separates disposable search state from durable embedding state. The
keyword index and per-document vector pointers live in six tables inside the
caller's SQLite database. Vectors live separately in a content-addressed store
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
finds fewer than 10 documents across the whole index. Neither `scope` nor `n`
enters that decision, so tightening a scope never widens AND into OR, and
changing `n` never changes a keyword-only search's leading hits. On a test
corpus of a few documents, every multi-word keyword search therefore runs as
OR. `matches` stays strict.

A hybrid RRF search's keyword list is AND-only and never sets `or_fallback`.
A keyword-only search, or a degraded RRF search, runs the OR fallback whatever
`fusion` says.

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

Keyword recall bounds the vector search to `max(40, n)` documents. If no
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
with the best matching keyword unit whose anchor that chunk covers. If none of
the chunk's anchors matched by keyword, the hit shows the chunk's own text with
no snippet marks.

### `rrf`

Reciprocal-rank fusion combines the top vector chunks and the top strict-AND
keyword units, each list starting at `max(300, 3n)` and deepening fourfold
until the fused list holds `n` documents or both lists are exhausted. Unlike
`narrow`, deepening runs a fresh fusion over the deeper lists, so documents
already in a shallower result may reorder as deeper ranks contribute.

Each keyword unit lends its rank to every chunk of its document whose `anchors`
contain the unit's anchor. A keyword unit covered by no chunk enters on its own
(one entrant per `(doc, anchor)`). Fused score is
`1 / (20 + vector_rank) + 1 / (20 + keyword_rank)`, omitting absent terms.
Ties break on `(doc id, is_uncovered_entrant, chunk ord or unit id)`, and only
each document's top item is emitted.

### `Hit` and `Remainder`

- `Hit.score` orders its single list (non-increasing) and is not comparable
  across lists or fusions. Order by it within one list only.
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
  returns an empty list without embedding the query.
- Only `EmbedderUnavailable` degrades hybrid search to keyword search. Every
  other exception propagates.

## On-disk formats

### The index (`searchidx_*`)

Six tables and two triggers inside the caller's SQLite database. The index is
disposable. Schema version changes do not migrate. Callers `drop(conn)` and
rebuild from application data.

- `searchidx_meta(key, value)`: `schema` (`"1"`), `generation` (write counter
  bumped by changed puts, deletes, and `embed_missing` calls that map docs),
  and `holder` (a random 128-bit hex id naming this index to vector stores).
- `searchidx_docs(ord, doc)`: one row per document. `doc` is the caller's
  opaque id. `ord` is an internal integer whose order nothing depends on.
- `searchidx_units(id, doc, anchor, text)`: keyword-indexed pieces, indexed on
  `doc`. Multiple units of one document may share an anchor.
- `searchidx_fts`: external-content FTS5 virtual table over
  `searchidx_units.text`, tokenizer `porter unicode61 remove_diacritics 2`,
  kept in sync by `AFTER INSERT` and `AFTER DELETE` triggers. Text is stored
  once and `snippet()` operates directly on it.
- `searchidx_chunks(doc, ord, kind, sha, anchors, text)` (`WITHOUT ROWID`):
  embedded pieces. `sha` is the 32-byte store key of `text`. `anchors` is a
  JSON list of unit anchors.
- `searchidx_vrows(doc, space, epoch, rows)` (`WITHOUT ROWID`): per-doc,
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
    and `epoch`. The write that creates a store draws its first epoch at random
    from `[1, 2^62]`, so an epoch names the store as well as its numbering.
    Stores made before that began at `0` and keep counting from there.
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
  fsynced them yet. Readers map only committed rows and never write. A
  `space.sqlite` with no `meta` table, which SQLite leaves empty until the
  first writer commits its schema or after that writer crashes, reads as no
  store; the next writer creates the schema.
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

`compact()` reads what each index connection has committed, plus what it holds
in its own open transaction. Run compaction when no other writer holds an
uncommitted index transaction putting new documents, or uncommitted texts may
lose their vectors and be re-embedded later. Commit your own index writes
first: a rollback after `compact` can bring back a text whose vector it
dropped, and that text is embedded again.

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
  So does a row map at an epoch this store never had: one numbered by another
  root of the same identity, or by this root before it was emptied.
  A read never loses a vector the store still holds.
- If a compaction unlinks a file between reading `meta` and mapping it, the
  store reader rolls back and retries (up to 3 attempts), raising
  `CompactionContention` if the file keeps moving.
- If a compaction drops vectors that the reader's pinned index snapshot still
  refers to (from a document deleted or changed since the snapshot was taken),
  a reader that began its own transaction restarts on fresh snapshots (up to 5
  attempts), raising `CompactionContention` if compactions keep overtaking it.
- A read running inside the caller's open transaction keeps the caller's
  snapshot and cannot restart. Any document whose vectors were dropped counts
  as unvectored (the same as an index whose holder was forgotten before a
  compaction).

The two-database concurrency protocol and its safety invariants are formally
modeled in `specs/compaction.spock`.

## Caveats

Each of these is a consequence of a rule above. The guide and the API reference link here.

- **`narrow` is bounded by keyword recall.** When any keyword hit falls in
  scope, narrow ranks only the recalled documents, so a query with one keyword
  hit returns one document. Use `rrf` to fill `n`.
- **Growing `n` can reorder a narrow list.** The vector pool is `3n` chunks, so
  a larger `n` can bring in a more diverse chunk that MMR prefers. Only a
  keyword-only search is prefix-stable under growing `n`. `rrf` deepening
  reorders too. How often either happens on a real corpus is unmeasured.
- **Vector hits fill `n` at cosine 0.** `rrf` always, and `narrow` when no
  keyword hit falls in scope, return `n` documents if the store holds them,
  however unrelated. The host filters on `Hit.cosine`. A built-in floor is a
  non-goal.
- **A query with no words is still embedded.** `parse_query` returns `None` and
  the keyword side finds nothing, but with a store the query text is embedded
  and ranked by vector. The guard is the caller's. A zero query vector is not
  an error: every cosine is 0. `add` refuses zero document vectors.
- **The query is embedded inside the index read transaction.** A cold model load
  or a slow endpoint holds that read transaction. In rollback-journal mode it
  blocks writers' commits (inferred, not reproduced). `search` calls
  `embed([q], "query")` at most once, so an embedder can answer from a memo
  filled before the search. It makes no call without a store, when the store
  holds no vectors for the index, or when `scope` holds no doc. Deepening
  reuses the one query vector, and a read restarts only before it is embedded.
- **An `Index` snapshots its meta.** `present` and `holder` are read at
  construction. A handle built before `ensure_schema` reads as empty and its
  writes raise `RuntimeError`. A handle kept across `drop` and `ensure_schema`
  writes into the new index but names the old holder, so its `embed_missing`
  registers that holder and `compact` refuses until the caller forgets it.
  Build a new `Index(conn)` after a rebuild.
- **Holders outlive their index.** `embed_missing` registers the holder on the
  store and commits it at once, so a rollback leaves it registered. So does
  every way of replacing an index: `drop` plus `ensure_schema`, deleting the
  database file, swapping in a staging database. `compact` refuses until the
  caller `forget`s the old holder. `holders() - {ix.holder}` names the set to
  forget only while one index uses the store. Holders are random on purpose, so
  two indexes sharing a store never draw the same id.
- **Every store write creates the store.** Reads create nothing. `add`,
  `forget`, `compact` and `embed_missing` create the directory and
  `space.sqlite`, so a mistyped root is an empty store, not an error.
- **Row maps name their store by its epoch.** They record the space and the
  epoch, and `embed_missing` skips every doc whose map is at the store's
  current epoch. A new store draws a random first epoch, so a map numbered by
  another root of the same identity, or by a root since emptied or replaced, is
  read by text key and remapped by the next `embed_missing`, which embeds what
  the store lacks. Two stores share an epoch only by a 62-bit draw, or when
  both were made before first epochs were drawn: both count from 0, and one
  index used with both reads the other's rows. A backup restored at the epoch
  the maps record but older than them shares that epoch too: `embed_missing`
  reports the docs whose rows it lacks as vectored, and reads count them out
  (ROADMAP.md LATER-11).
- **`generation` can move without a read changing.** The first `embed_missing`
  after a `compact` remaps docs to the new epoch with no embed calls, and bumps
  once. A rebuilt index
  restarts `generation` at 0, so a cache kept outside the database keys on
  `(holder, generation)`. Store-side events (a compaction after a holder was
  forgotten, an emptied root) change reads with no bump.
- **Deleting and re-putting a document** drops its row maps and bumps
  `generation` twice. `put` alone replaces a document.
- **`identity` is the only guard on the model.** The store compares the
  dimension of what is added, nothing more, so a new model under an old
  identity mixes vectors silently (ROADMAP.md LATER-10).
- **Where the store lives.** Keep the root outside any directory the host
  wipes, or it pays for its vectors again. Do not share a store between two
  machines: `compact` needs every holder, so neither machine can compact, and
  SQLite files must not be shared.
- **`searchidx_*` tables are not an API.** A schema change bumps `SCHEMA` and
  means `drop` and rebuild.

## Local invariants

Enforced by tests in `tests/` and the formal model in `specs/`:

- **Import closure.** Runtime imports are restricted to the Python standard
  library and NumPy. NumPy is imported only in `rank`, `store`, `vectors`, and
  `search`. No HTTP, socket, config, or embedding-client modules are imported,
  and no optional dependencies are declared.
- **No ambient state.** No environment variables, home/cwd paths, clocks,
  threads, subprocesses, randomness, or SQLite `ATTACH`. The allowlisted
  exceptions are `secrets.token_hex(16)` in `Index.ensure_schema`, to generate a
  unique index `holder` id once at creation, and the random first epoch a new
  vector store draws once in the write that creates it.
- **O(doc) writes.** Every SQL statement executed by `Index.put` and
  `Index.delete` is verified against `EXPLAIN QUERY PLAN` to avoid full scans
  of index tables.
- **Fixed knobs.** The parameter set of `search()` stays within
  `{index, q, n, scope, store, fusion}`.
- **One query embed.** `search` calls `embed([q], "query")` at most once per
  call, with the list `[q]` and role `"query"`.
- **Reads never write.** `Index(conn)`, `search`, `matches`, `match_units`,
  `coverage`, `doc_vectors`, and `VectorStore.missing` execute no writes on
  either database.
- **Caller owns transactions.** The library never calls `commit()` on the
  caller's connection. `ensure_schema` and `drop` use a savepoint so multi-DDL
  operations land atomically inside or outside an outer transaction.
- **Determinism.** Ties break on `(doc id, chunk ord)`. Any sequence of puts
  and deletes reaching the same document set yields identical tables and search
  results under any `PYTHONHASHSEED`.
- **Monotonicity.** Scores never rise along any result list.
  `Hit.anchor in Hit.anchors` holds for every hit whose chunk has an anchor. A
  chunk put with `anchors=()` gives `anchor == ""` and `anchors == ()`
  (ROADMAP.md NOW-6). `window()` never makes one.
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
