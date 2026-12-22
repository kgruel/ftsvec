# Changelog

## [Unreleased]

## [0.2.0] - 2026-12-21

### Added

- A promise that `search` calls `embed([q], "query")` at most once, and never
  without a store, without vectors for the index, or with a scope that holds no
  doc. An embedder can answer from a memo filled before the search, keeping a
  slow model out of the read transaction. Pinned by `tests/test_claims.py`.
- `VectorStore.missing(texts)`: the distinct texts the store has no vector for,
  in first-seen order, read from one snapshot with no embed and no write. A host
  builds its embedding work list from it instead of reading the index's tables.
- `Index.coverage(store)`: a read-only probe of how many docs a search can reach
  by vector, for status checks that must neither write nor embed.
- `Hit.cosine`: the hit's chunk's cosine to the query when the doc was found by
  vector. A host's similarity threshold reads it; `score` is list-local.
- `CompactionContention`: public exception raised when compactions keep
  overtaking a read across all retry attempts (replaces plain `RuntimeError`).
- `docs/guide.md`, `docs/api.md` (every public name) and `ROADMAP.md`.
  `tests/test_docs.py` runs the guide's samples and the README quickstart, and
  checks that `docs/api.md` names everything in `__all__` and each public
  class's public methods, properties and nested classes, and nothing else.

### Changed

- The publish workflow fails unless it runs on the tag `v` plus the version in
  `pyproject.toml`, pushed or chosen for a manual run; with `skip-existing:
  true`, a tag pushed without a version bump used to build the old version,
  upload nothing and report success. A manual run from a branch fails, even a
  branch named like the tag. The check runs before anything else, so a wrong
  ref tests, builds and uploads nothing.
- `VectorStore.snapshot`, `rows_for` and `forward` are private (`_snapshot` and
  so on): the library's own read helpers, never part of the contract. `holders()`
  stays public and is documented, since finding an index to `forget` needs it.
- The search example's doc id is the item key
  `platform:item_type:item_id` (`item_key`, `parse_item_key`), not
  `platform/item_type/item_id`: a typed reference whose prefix is the platform,
  with the id last and opaque, so ids holding `:` or `/` round-trip.

### Fixed

- A read of a store whose first writer has not committed yet, or crashed
  before committing, sees no store. SQLite creates `space.sqlite` empty before
  the schema commits, and `missing`, `holders`, `search`, `doc_vectors` and
  `coverage` raised `no such table` on it. The next write creates the schema.
- A row map from another store of the same identity, or from a store root that
  was deleted or emptied, is no longer read as this store's rows. A new store
  draws a random first epoch, so such a map is at an epoch the store never had:
  reads place its rows by text key, and `embed_missing` maps it again, embedding
  what the store lacks. It used to skip those docs and report them vectored,
  or read another root's rows by the old numbers. Stores made at epoch 0 keep
  working unchanged.
- `compact` removes only the vector files it superseded. Its cleanup runs after
  the commit, and used to delete every other file, including one a second
  process's later compaction had just committed, leaving the store unusable.
- Narrow scores never rise along a list, even after deepening.
- `search`, `doc_vectors`, `match_units` and `matches` read one snapshot, so a
  writer committing mid-read can no longer tear them (a torn `matches` could
  return a doc outside its scope), and a compaction landing between the index
  read and the store read no longer leaves docs unvectored.
- `ensure_schema` and `drop` land whole; a rollback after `ensure_schema` no
  longer leaves tables without meta.
- `embed_missing` bumps `generation` when it maps docs to vectors.
- A crash before a store's first commit no longer leaves a vectors file whose
  header every later snapshot refuses.
- `VectorStore.add` refuses a row whose float32 length overflows (it was stored
  as zeros), and `search` raises `ValueError` for a query vector that is not
  finite or whose length overflows.
- `VectorStore.compact` reads the holders and the indexes' text keys under the
  store's write lock, so a holder registering or a vector landing mid-compaction
  is no longer dropped. `forget` documents when a holder outlives its index.
- DESIGN.md's "deepening only ever appends" is scoped to narrow; RRF's
  deepening may reorder the docs it held.
- DESIGN.md's "changing `n` never changes the leading hits" is scoped to
  keyword-only search: a narrow search's vector pool is `3n` chunks deep.
- The README says `unvectored` counts docs reachable only by keyword (a
  keyword-only search counts every doc in scope), and that remaps after a
  compaction bump `generation`.
- The OR fallback is decided on the whole index alone, as DESIGN.md states:
  it no longer depends on `n`, so a keyword search's first hits no longer change
  with `n`, and a degraded narrow search matches the same form as a healthy one.
- A hit's `anchor` is always one of its `anchors`. A narrow hit paired the doc's
  best keyword unit with the chunk MMR chose, which in a long doc could be another
  turn; it now takes the best matching unit that chunk covers, or the chunk.
- The search example indexes one keyword unit per item, so a query's
  terms match across fields; it scopes by `item_type` and commits before it
  compacts.
- `embed_missing` refuses a negative `max_texts` (it embedded all texts but one).
- `Remainder`'s docstring and DESIGN.md scope "RRF never sets `or_fallback`" to a
  hybrid RRF search: a keyword-only search (no store, or degraded) runs the OR
  fallback whatever `fusion` says.
- `window()`'s docstring no longer says "never over `max`": `max` bounds the
  units left whole, not the pieces of a split unit. `match_units`' docstring
  and the README say the phrase matches through the tokenizer, not literally.
- A write through an `Index` built before `ensure_schema` says that the handle
  saw no index when it was built, rather than that the database has none.
- A store's first write fsyncs every directory it creates and the parent of the
  topmost one before it commits, so a power loss cannot drop the new space
  directory's entry while `space.sqlite` holds a committed row count. A write
  that finds the directories already there fsyncs none of them: when two first
  writes race, or one dies between `mkdir` and its fsyncs, the other can commit
  before the directories are durable (ROADMAP.md NOW-4).
  A regular file at the space directory still raises `FileExistsError`, as
  `mkdir -p` does, rather than passing for a directory until `sqlite3.connect`
  fails.
- `embed_missing` bumps `generation` once per call that maps docs, at the first
  batch that does, rather than once per 256-doc batch: a remap after a
  compaction moved it 157 times at N=40k, invalidating generation-keyed caches
  whose results had not changed. On a connection with no transaction open
  (`autocommit=True`, or `isolation_level=None` with no `BEGIN`), each batch
  commits on its own and still bumps, so another connection never sees two
  different reads under one generation.
- The search example keeps working after the host deletes `search.db`
  and re-ingests: `embed_pending` forgets the replaced index's holder before it
  compacts (every later run raised `compact needs every index holding this
  space`). Its incremental and rebuild paths delete only the items that are
  gone, so unchanged items keep their row maps and `generation`. Its test
  replays the host's lifecycle as a Hypothesis state machine.
- A search whose scope holds no doc no longer embeds the query.
- Snippets fall back to no marks when a unit holds every sentinel candidate
  (it raised), and `window()` skips blank units (it made a whitespace chunk).
- `VectorStore.compact` drops the move maps no index needs any more; it kept one
  per compaction for ever (4 bytes a row each).
- A read no longer loses vectors to a compaction that lands mid-read. Once
  `compact` had dropped the move map a reader's index snapshot needed, every doc
  in that snapshot read as unvectored, and a hybrid search fell back to keyword
  search without saying why. A read now takes the store's rows, move maps and
  text keys from one transaction, and finds a row whose map is gone by its text
  key.
- A read overtaken by a compaction that drops vectors its snapshot still refers
  to (those of a doc deleted since) starts again on fresh snapshots, rather than
  show that doc without vectors. It raises `CompactionContention` if compactions
  keep overtaking it.

## [0.1.0] - 2026-12-09

First version.

### Added

- `Index` keeps external-content FTS5 units, chunks and a per-doc vector row map
  in the caller's SQLite connection.
  - `Index(conn)` only reads.
  - `Index.ensure_schema(conn)` is the only schema write.
  - `put` and `delete` work per doc.
  - `embed_missing` embeds only texts the store lacks.
  - `generation` is a cheap change fingerprint.
- `VectorStore` is a durable, content-addressed float32 store with one directory
  per embedder identity.
  - Rows are keyed on `sha256` of the chunk text.
  - `add()` validates and normalizes vectors.
  - Only a writer holding `BEGIN IMMEDIATE` drops a torn tail.
  - `compact()` requires every registered index and records where rows moved, so
    a reader on an older epoch keeps its vectors.
- `search()` offers two fusions.
  - `narrow` is keyword recall of `max(40, n)` docs, then MMR with λ 0.7.
  - `rrf` is reciprocal-rank fusion with k 20/20 over lists `max(300, 3n)` deep.
  - Both return one hit per doc, deepen until they hold `n` docs, and break ties
    on `(doc id, chunk ord)`.
  - `Remainder` reports what ran and what the list could not cover.
- `matches()` filters by strict AND.
- `match_units()` returns a doc's units matching a phrase, in unit order.
- `parse_query()` is a total query grammar: `word`, `word*`, `"phrase"` and
  `"phrase"*`.
- `doc_vectors()` returns per-doc mean vectors with a kind fallback and chunk
  counts.
- `window()` is the chunking helper, built on a chunker lifted from an earlier
  implementation.
- A search example under `examples/` runs as a script.
- `tests/parity/` is an opt-in lane that compares search with the earlier
  implementation on a frozen snapshot.
