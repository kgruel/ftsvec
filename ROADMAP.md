# ftsvec roadmap

Written 2026-12-11 from main at `285bac3`. The evidence is two consumers mapped onto the
library: siftd, which uses it, and stream-archiver, which does not yet and is worked through
`examples/stream_archiver_search.py`. Each item states the failing scenario or consumer need
behind it. "This pass" marks a fact reproduced while writing this file. The probes are the
runnable samples in [docs/guide.md](docs/guide.md#pitfalls).

Sizes are estimates. XS: one function or a docstring. S: under about 100 lines with tests. M: a
schema or cross-module change. Consumers are siftd, stream-archiver (SA, through the example or a
future port), or both.

## Now: defects in ftsvec itself

**NOW-1. Row maps do not name the store that numbered them.** (both; M; this pass)
- Where: `searchidx_vrows(doc, space, epoch, rows)`.
  `embed_missing` skips every doc whose map has the store's current epoch.
  Every store starts at epoch 0.
- Scenario (a), lost root: index two docs, run `embed_missing`, commit, delete the store's root,
  run `embed_missing` again. It embeds nothing and reports `vectored=2`. `Index.coverage`
  reports `vectored=0`. Every hybrid search returns `Remainder(reason="no-vectors")` until the
  index is dropped and rebuilt. `vectored` counts maps, resolved or not. The
  same code path, not run: a backup restored at the epoch that the maps record, or a mistyped
  root while the maps are at epoch 0. siftd's build stamp catches a moved root but not a root
  emptied in place, and its incremental path never refills it (read from siftd's code, not run).
- Scenario (b), two roots of one identity: one index embedded into root A, then pointed at root
  B where another index's texts sit at epoch 0, reads B's rows by A's numbers. The vectors are
  wrong and there is no error. The deployment shape is an index database copied to a second
  machine and used there with that machine's own store root.
- Both scenarios are runnable samples under "Row maps do not name the store" in the guide's
  Pitfalls. Their assertions flip when this is fixed.
- Sketch: the store mints a random `uid` into its `meta`. `vrows` gains a `store` column, and
  `embed_missing` treats a map from another `uid` as stale. Index `SCHEMA` goes to `"2"`, so
  hosts rebuild. `secrets` in `store.py` is an edit to the ambient-state allowlist
  (`AMBIENT_ALLOWED` in `tests/test_ratchets.py`).
- Smaller alternative (dissolution test): a new store draws a random 62-bit first epoch instead
  of 0. The existing stale-epoch path then remaps by text key. A probe that set fresh stores'
  first epoch by hand fixed both scenarios, compaction included (not a prototype). It needs no
  schema change. Existing stores keep epoch 0.
- Add a stateful-test rule that swaps the store root, so the oracle covers it.

**NOW-2. The stream-archiver example fails forever after the host's own rebuild rule.** (SA; S;
this pass)
- **Done** (CHANGELOG, Unreleased). `embed_pending` forgets every holder but the live one
  before it compacts, `index_items` deletes only the keys that are gone, and
  `tests/test_example_stream_archiver.py` replays the host lifecycle as a state machine
  (`HostLifecycle`). The text below is the defect as found.
- Scenario: run `index_items` and `embed_pending`, delete `search.db` (stream-archiver rebuilds a
  derived database by deleting it and re-ingesting), then run both again. The second
  `embed_pending` raises `ValueError: compact needs every index holding this space` at
  `vectors.compact` (`embed_pending` in `examples/stream_archiver_search.py`; `VectorStore.compact`), and on every
  later run, because the deleted index's holder is still registered. Reproduced this pass
  (`holders now: 2`). It is an example defect and reaches SA only if SA ports to `VectorStore`.
- Also: the incremental path deletes dirty docs and then re-puts them
  (`index_items` in `examples/stream_archiver_search.py`, before the fix). That drops their row maps
  and bumps `generation` twice. `put` alone replaces a doc.
- Fix: before compacting, `forget` every holder in `vectors.holders() - {ix.holder}` (valid
  because the example's store has one index), or record the holder beside `search.db`. Put
  without the delete for ids still present. Extend `tests/test_example_stream_archiver.py` to
  replay the host lifecycle: delete `search.db` and re-run, force-rebuild one platform, prune one
  platform. Today's test passes with the defect.

**NOW-3. `Remainder`'s docstring overclaims `or_fallback`.** (both; XS; the guide's "A small
index searches by OR" sample)
- **Done** (CHANGELOG, Unreleased). The docstring and DESIGN.md scope the claim to hybrid RRF;
  `tests/test_claims.py` pairs it with a property.
- `Remainder`'s docstring said "RRF's keyword list is AND only, so it never sets this."
  But `search(..., store=None, fusion="rrf")` and a degraded rrf search run the keyword path, OR
  fallback included. DESIGN.md is consistent
  (`DESIGN.md` "Query grammar").
- Fix: "A hybrid RRF search never sets this; its keyword list is AND only." The degrade law
  (`test_metamorphic_search_laws` in `tests/test_properties.py`) stays. Making rrf strict everywhere is rejected, because
  `fusion` would then change a keyword-only search.

**NOW-4. Directory creation is not made durable.** (both; S; this pass, location claim)
- **Done** (CHANGELOG, Unreleased). The first write fsyncs each directory it created and the
  parent of the topmost one, before its first COMMIT (`tests/test_properties.py`). Still not
  measured: whether the unfixed path lost an entry on any filesystem.
- Still open: only the write that created a directory fsyncs it. When two first writes race, or
  one dies between `mkdir` and its fsyncs, the other finds the directories, fsyncs none, and can
  commit a row count before they are durable. Closing it means a later write cannot tell new
  directories from old ones: fsync the whole chain on the write that creates `space.sqlite`, or
  take a lock before `mkdir`. The owner decides whether the window is worth that.
- `VectorStore._write` creates `<root>/<space>/` with `mkdir(parents=True)`
  and fsyncs no parent. The space directory is fsynced when a vectors
  file is created and after compaction.
- Not reproduced: whether a power loss right after the first `add` can lose the new directory
  entry, and with it vectors whose row counts the store committed. Not measured on any
  filesystem.
- Fix sketch: on the store's first write, fsync each directory that `mkdir` created, and the
  parent once. DESIGN.md "The vector store" (Crash safety) now says which directory is fsynced.

**NOW-5. A stale `Index` handle's write error is wrong.** (both; XS; this pass)
- **Done** (CHANGELOG, Unreleased). The error says what the handle saw; behaviour is unchanged.
- `Index(conn)` reads `present` once. A handle built before
  `ensure_schema` raises "no index in this database: call Index.ensure_schema(conn)" on `put`,
  although the index exists (`Index._writable`; guide Pitfalls sample).
- Fix: say what the handle saw and when: "this Index saw no index when it was built; build a new
  Index(conn) after ensure_schema". Behaviour stays.

**NOW-6. Three more public claims the code does not keep.** (both; XS each; reproduced while
checking this file)
- **Two of three done** (CHANGELOG, Unreleased): the `window()` and `match_units` docstrings,
  paired with properties in `tests/test_claims.py`. The anchor claim waits on the owner's
  choice below.
- `window()` "never over `max`": an overlap sentence carried onto a sentence
  just under `max` gives a 399-token piece at the defaults (`max=384`), in the lift from siftd.
  Fix the docstring. The lifted code stays verbatim for parity.
- `match_units` "contain `phrase` literally" (`match_units`' docstring, README): matching goes through the
  porter tokenizer, so "the harbour" matches "the harbours". Fix the wording.
- `Hit.anchor in Hit.anchors` "for every hit" (`Hit`'s docstring, DESIGN.md "Local invariants", README): a
  `Chunk` put with `anchors=()` gives `anchor == ""` and `anchors == ()` under both fusions.
  `window()` never makes one. Either `put` refuses an anchorless chunk (a behaviour change) or
  the claim is scoped to chunks with an anchor. The claim is now scoped in docs/api.md,
  DESIGN.md and the `Hit` docstring, paired with a property in `tests/test_claims.py`, so the
  docs are true today. Whether `put` should refuse instead is still the owner's call.

This change fixes documentation errors in place: README (`Remainder.unvectored`, `generation`),
DESIGN.md (`n` and leading hits applies to keyword-only search; which directory is fsynced),
CHANGELOG (README references that moved to DESIGN.md, the removed Provenance section,
"chronological" for unit order).

## Next: what consumers need, in order

What gates what:
- siftd can take a release only once its CI can resolve ftsvec. Today siftd depends on a local
  editable checkout that no CI runner has. Every siftd item below reaches siftd's CI only after a
  publish (or a git source).
- SA can adopt nothing until its Python floor is `>=3.12` and it settles its own hybrid-search
  work, which ships its own `EmbeddingCache`. SA drives none of these items today.

**NEXT-1. `VectorStore.missing(texts)`.** (siftd now; SA once it settles its hybrid search; S)
- Sketch: `VectorStore.missing(texts: Iterable[str]) -> list[str]` returns the distinct texts
  that the store has no vector for, in first-seen order. One read snapshot, no embed calls, no
  write.
- siftd: its pre-embed step for incremental updates builds its skip set by joining three private
  ftsvec tables for the updated sessions only, and imports the private `ftsvec.keys.chunk_key`.
  Texts that the store holds for other sessions are embedded again, and `store.add` discards the
  vectors (read from the code, not run). With `missing`, both private reaches go and the
  pre-embed pays once.
- SA: a port keeps its concurrent embedding pool in host code. `missing` stops it paying twice.
- Ratchets: `test_public_methods` gains `missing` (`tests/test_ratchets.py`), and
  `docs/api.md` gains `VectorStore.missing` (`tests/test_docs.py` fails until it does).

**NEXT-2. Public reads for what siftd reads from private tables.** (siftd now; SA once it settles
its hybrid search; S)
- After NEXT-1, siftd still reads `searchidx_*` directly in five places. Its atlas is a map of
  the corpus that it derives from `doc_vectors`.

| siftd site | Reads | Public answer |
|---|---|---|
| query path, on its `no-vectors` error | whether any chunk exists | today: `bool(ix.hashes())` (reads every key, but siftd asks only on that error path) |
| atlas build | chunk texts of given docs | new: `Index.chunks(docs, *, kinds=None) -> dict[str, list[str]]` |
| atlas build | how many given docs have chunks | new: `len(ix.chunks(docs))` |
| full rebuild; incremental update | vectored chunk count | undecided: `Coverage.vectored` counts docs. Add `Coverage.chunks` only if siftd keeps a chunk count |

- Dissolution check before `Index.chunks`: siftd folds the exchanges that these chunks were
  windowed from, so the atlas may read its own tables. Build `Index.chunks` only if that read is
  worse.
- `Index.docs(prefix="") -> list[str]` waits for an SA port. The example reads its own
  `catalog_keys` before purging (`purge_platform` in `examples/stream_archiver_search.py`), which suffices.
- Ratchets as in NEXT-1. Each new read joins `reading()` and writes nothing.

**NEXT-3. Query embedding outside the read snapshot.** (siftd; XS or S)
- Today `search` pins the index snapshot, then embeds the query (`search` and `_search` in `search.py`;
  guide Pitfalls sample). In rollback-journal mode, a cold model load holds a read lock that
  blocks writers' commits. siftd's fastembed adapter loads the model on its first `embed`
  (inferred, not reproduced).
- The guide's `Primed` memo moves the embed before the snapshot with no API change. It relies on
  `search` calling `embed([q], "query")` at most once, which no document
  promises.
- Sketch A (XS, preferred by the dissolution test): promise that call shape in DESIGN.md and
  `docs/api.md`, and pin it with a test. Sketch B (S): `search(..., query_vector=None)` plus
  `VectorStore.embed_query(q)`. It grows the fixed knob set (DESIGN.md "Local invariants", Fixed knobs), a reviewed edit
  of `SEARCH_KNOBS` (`test_search_knobs` in `tests/test_ratchets.py`). Choose B only if the owner will
  not promise the call shape.

**NEXT-4. `ftsvec.testing.HashEmbedder`.** (siftd; S)
- Seven copies of a deterministic stub exist in code: `StubEmbedder` in `tests/conftest.py`, the example's
  `_demo_post` (`examples/stream_archiver_search.py`), and five in siftd's test suite.
  The README's `DemoEmbedder` and the guide's `HashEmbedder` are two more.
- Sketch: `ftsvec.testing.HashEmbedder(dim=8, identity="test/hash:v1")`, numpy only. Hypothesis
  strategies stay out: they would fail the import-closure and no-extras ratchets
  (`test_import_closure_is_stdlib_and_numpy` and `test_no_bundled_embedders_or_presets` in
  `tests/test_ratchets.py`).
- DESIGN.md lists "bundled embedders" as a non-goal (`DESIGN.md` "Not in v0.1", Plumbing). A hash stub needs no
  network and passes `test_no_bundled_embedders_or_presets`. Whether it counts as bundled is the
  owner's call. A separate `ftsvec-testing` package avoids the question.
- Ratchets: `NUMPY_ALLOWED` gains `testing.py` (`tests/test_ratchets.py`), and `docs/api.md`
  documents `ftsvec.testing` as public. Lowest value of the four.

## Later: deferred, with what would revive each

| Id | Item | Today's answer | Revive when | Size | Raised by |
|---|---|---|---|---|---|
| LATER-1 | Holder replacement: `ix.embed_missing(store, replaces=old)` forgets `old` as it registers | Record the holder durably and `forget` the replaced one (guide section 10). Holders stay random by design (`AMBIENT_ALLOWED` in `tests/test_ratchets.py`) | A host loses an old holder id while a second index shares the store, so `holders() - {ix.holder}` cannot name it | S | siftd registers a new holder per rebuild and forgets none. A host-named holder was rejected: two indexes could share an id |
| LATER-2 | `embed_missing` bumps `generation` only when a remap changes a read | Over-invalidation after `compact` only: one bump per call (it was one per 256-doc batch; fixed in Unreleased) | A consumer compacts and keys a costly cache on `generation` (siftd keys its atlas cache on it but never compacts) | S | A remap after `compact` bumped `generation` once per 256-doc batch (157 bumps at N=40k) although no read changes (guide section 9). Now it bumps once (once per batch on a connection with no transaction open, where each batch commits) |
| LATER-3 | `scope` as SQL run inside the search's snapshot | A Python set. `BEGIN` before computing it gives one snapshot (guide section 6) | A profile shows `scope_ords` dominating a search (about +20 ms at 30k ids on 90k docs) | M | A consumer building `scope` from SQL. `BEGIN` already gives one snapshot, so only performance motivates it |
| LATER-4 | `snippets(index, q, docs)` for docs that ftsvec did not rank | `match_units` per doc | A host shows highlights on `matches()` listings in its own order (an SA option, siftd's need unverified) | S | stream-archiver's date-sorted listings, which ftsvec does not rank |
| LATER-5 | `VectorStore.orphans(*indexes) -> int` | Compact every time (about 178 ms at 40k rows) | A host wants to compact on a threshold because `compact` got slow | S | The example compacts at the end of every ingest (`embed_pending` in `examples/stream_archiver_search.py`) |
| LATER-6 | `Remainder.degraded` | `engine == "keyword" and reason != "no-store"` (`search_archive` in `examples/stream_archiver_search.py`) | A second consumer spells out the expression (the example is the first) | XS | The example spells out the expression |
| LATER-7 | `VectorStore` read constructor by identity alone | Pass any object with `.identity`. Only search and ingest call `embed` | A read-only consumer has no embedder to hand and the typing wart bites | S | A read-only consumer of `doc_vectors` passes an embedder it never calls. A typing wart, not a defect |
| LATER-8 | Test that the index survives `wal_checkpoint`, a journal-mode switch and `os.replace` | siftd stages and swaps already | A consumer adopts staging and swap in WAL mode (stream-archiver plans to) | S | stream-archiver's index-file lifecycle. The test would exercise SQLite more than ftsvec |
| LATER-9 | `Unit` and `Chunk` serialisation helpers | Iterate `dataclasses.fields(Unit)` and `fields(Chunk)`, so a new field is not dropped silently | `Unit` or `Chunk` gains a field (siftd serialises both by hand) | XS | siftd's rebuild serialises `Unit` and `Chunk` field by field |
| LATER-10 | Space canary: fail closed when the model behind an identity changes | Name model, prefix and dimensions in `identity` | A consumer ships a model change under an old identity | S | The store compares only the dimension of what is added, so a new model under an old identity mixes vectors silently |

## Non-goals reaffirmed

| Id | Need | Where it lives instead | Why |
|---|---|---|---|
| NG-1 | Semantic-only search, similarity floor, vector-only docs as a supported recipe | Host: filter on `Hit.cosine`. stream-archiver's hybrid-search work keeps `mode="semantic"` in host code. Lifting it is an owner decision | `DESIGN.md` "Not in v0.1" (Knobs and syntax). Vector hits fill `n` at cosine 0 (guide Pitfalls) |
| NG-2 | Paging cursors, totals, raw FTS5 syntax, per-field weights, recency, exclusion sets | Host catalog. `len(matches())` for a total. Date sort is `matches()` plus SQL | `DESIGN.md` "Not in v0.1" (Knobs and syntax; Catalog features). stream-archiver keeps these on its own FTS5 table (the docstring of `examples/stream_archiver_search.py`) |
| NG-3 | Bundled or HTTP embedders, retries, latches | Host (stream-archiver: about 40 lines over its own HTTP client). A shared embedders package once a third consumer appears | `DESIGN.md` "Not in v0.1" (Plumbing); `test_no_bundled_embedders_or_presets`; the example's `HttpEmbedder` |
| NG-4 | Concurrent embedding | An `Embedder` that fans out one call, or NEXT-1 plus a host pool | `DESIGN.md` "Not in v0.1" (Plumbing) |
| NG-5 | The index file's lifecycle: paths, staging, swap, WAL, backups | Host | ftsvec sees only a connection and a directory. A store root inside a directory that the host wipes loses paid vectors (guide, "Other traps") |
| NG-6 | ANN and quantization | Brute force over an mmap. Embed only the slice searched by meaning and give the rest no chunks. stream-archiver's slice is about 41,857 items, and search latency at that size is unmeasured | `DESIGN.md` "Not in v0.1" (Retrieval) |
| NG-7 | One store shared by two machines | One store per serving machine, on local disk. Each machine that serves vector search pays for its own embeddings | `compact` needs every holder, so neither machine can compact. SQLite files must not be shared between machines (guide, "Other traps") |
| NG-8 | Classification caching | A host cache keyed on input and model | `VectorStore` holds float32 rows for scoring, not arbitrary answers |
| NG-9 | Near-duplicate detection through `search` | Exact keys (URL, blob hash). Near-copy edges over `doc_vectors` as a hint | `search` takes text queries |
| NG-10 | A change journal built on `generation`. A takedown ledger | Host: `generation` is a cache key. `delete` removes a doc's text and `compact` its vectors once no index holds them, and neither records anything. A durable takedown record belongs with the host's raw records | Neither `delete` nor `compact` keeps a record. A consumer that needs takedowns fans its own record out as `delete` plus `compact` |

## Release hygiene

- **CHANGELOG.** `[Unreleased]` (the first heading of `CHANGELOG.md`) sits above `[0.1.0] - unreleased`, yet
  annotated tag `v0.1.0` points at main's head `285bac3`, which contains every `[Unreleased]`
  entry. Either date `[0.1.0]` and fold `[Unreleased]` into it, or move the tag. The owner
  decides.
- **CI and `./dev check` differ.** CI (the Lint, Type check and Test steps of `.github/workflows/ci.yml`) runs `ruff check .`,
  `ty check` and serial `pytest` on 3.12 to 3.14. `./dev check` (the `check` case in `dev`) runs
  `ty check src/ examples/`, `ruff check` and `ruff format --check` on `src/ tests/ examples/`,
  `pytest -n 4`, and `spock test specs/` when spock is installed, on 3.12 only. CI has no format
  check and no spock.
- **Python floor** `>=3.12` (`requires-python` in `pyproject.toml`) with `numpy>=2.0`. stream-archiver declares
  `>=3.11` throughout.
- **Publish state: unverified.** `.github/workflows/publish.yml` publishes on a `v*` tag after
  CI. Its publish job now fails first unless the ref is `v` plus `project.version`
  (`tests/test_release.py`), since `skip-existing: true` would turn a tag pushed without a
  version bump into a green run that uploads nothing. Whether 0.1.0 reached PyPI was not checked. siftd's local editable dependency cannot
  resolve in CI either way.
- **Docs.** `tests/test_docs.py` runs every runnable block in [docs/guide.md](docs/guide.md) and
  the README quickstart. It keeps [docs/api.md](docs/api.md) naming exactly `__all__` and the
  public methods of `Index` and `VectorStore`. It also rejects absolute home-directory and
  scratchpad paths in every tracked or new Markdown file.
