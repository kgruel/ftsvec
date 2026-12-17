# ftsvec roadmap

Open work only. [CHANGELOG.md](CHANGELOG.md) records what shipped. Evidence comes from two
consumers: siftd, which uses ftsvec, and stream-archiver (SA), which does not yet and is worked
through `examples/stream_archiver_search.py`. Sizes: XS is one function or a docstring, S is under
about 100 lines with tests, M is a schema or cross-module change.

## Open defects and decisions

| ID | Item | Status |
|---|---|---|
| NOW-1 | Row maps do not name the store that numbered them (M) | Open. Reproduced. See notes |
| NOW-4 | Directory creation is durable only for the write that created it (S) | Partly done. The owner decides whether the remaining window is worth closing |
| NOW-6 | `put` accepts a chunk with `anchors=()`, so `Hit.anchor in Hit.anchors` holds only for chunks with an anchor (XS) | The claim is scoped in the docs. The owner decides whether `put` should refuse instead |

## Next: what consumers need

siftd can take a release only once its CI can resolve ftsvec, which needs a publish or a git source.
SA adopts nothing until its Python floor is `>=3.12` and it settles its own hybrid-search work.

| ID | Item | Why |
|---|---|---|
| NEXT-1 | `VectorStore.missing(texts) -> list[str]` (S) | siftd joins three private tables and imports `ftsvec.keys.chunk_key` to build its skip set. It also embeds texts the store already holds for other sessions |
| NEXT-2 | Public reads for what siftd reads from private tables (S) | After NEXT-1, siftd still reads `searchidx_*` in five places. See notes |
| NEXT-3 | Query embedding outside the read snapshot (XS or S) | A cold model load holds a read lock that blocks writers in rollback-journal mode (inferred, not reproduced) |
| NEXT-4 | `ftsvec.testing.HashEmbedder` (S) | Seven copies of a deterministic stub exist. Lowest value of the four |

## Later: deferred

| ID | Item | Revive when |
|---|---|---|
| LATER-1 | `ix.embed_missing(store, replaces=old)` forgets `old` as it registers | A host loses an old holder id while a second index shares the store |
| LATER-2 | `embed_missing` bumps `generation` only when a remap changes a read | A consumer compacts and keys a costly cache on `generation`. Today it bumps once per call after a compaction |
| LATER-3 | `scope` as SQL run inside the search's snapshot | A profile shows `scope_ords` dominating (about +20 ms at 30k ids on 90k docs) |
| LATER-4 | `snippets(index, q, docs)` for docs ftsvec did not rank | A host shows highlights on `matches()` listings in its own order. Today it calls `match_units` per doc |
| LATER-5 | `VectorStore.orphans(*indexes) -> int` | A host wants to compact on a threshold because `compact` got slow (about 178 ms at 40k rows) |
| LATER-6 | `Remainder.degraded` | A second consumer spells out `engine == "keyword" and reason != "no-store"` |
| LATER-7 | `VectorStore` read constructor by identity alone | A read-only consumer has no embedder to hand. Today any object with `.identity` works, since only search and `embed_missing` call `embed` |
| LATER-8 | Test that the index survives `wal_checkpoint`, a journal-mode switch and `os.replace` | A consumer adopts staging and swap in WAL mode |
| LATER-9 | `Unit` and `Chunk` serialisation helpers | `Unit` or `Chunk` gains a field. Hosts iterate `dataclasses.fields` meanwhile |
| LATER-10 | Space canary: fail closed when the model behind an identity changes | A consumer ships a model change under an old identity. The store compares only dimensions |

## Non-goals

The third column says where each need lives instead. The reasons are in [DESIGN.md](DESIGN.md) "Not in v0.1".

| ID | Need | Where it lives instead |
|---|---|---|
| NG-1 | Semantic-only search, similarity floor | Filter on `Hit.cosine` |
| NG-2 | Paging cursors, totals, raw FTS5 syntax, per-field weights, recency, exclusion sets | Host catalog. `len(matches())` is a total. A date sort is `matches()` plus SQL |
| NG-3 | Bundled or HTTP embedders, retries, latches | Host. A shared embedders package once a third consumer appears |
| NG-4 | Concurrent embedding | An `Embedder` that fans out one call, or NEXT-1 plus a host pool |
| NG-5 | The index file's lifecycle: paths, staging, swap, WAL, backups | Host |
| NG-6 | ANN and quantization | Brute force over an mmap. Give docs searched by text only no chunks |
| NG-7 | One store shared by two machines | One store per serving machine, on local disk. Each machine pays for its own embeddings |
| NG-8 | Classification caching | A host cache keyed on input and model |
| NG-9 | Near-duplicate detection through `search` | Exact keys, or near-copy edges over `doc_vectors` as a hint |
| NG-10 | A change journal on `generation`, a takedown ledger | Host. Keep a durable takedown record with the raw records and fan it out as `delete` plus `compact`. Neither records anything |

## Release hygiene

| Item | Status |
|---|---|
| CHANGELOG | `[Unreleased]` sits above `[0.1.0] - unreleased`, yet tag `v0.1.0` already contains every `[Unreleased]` entry. Date `[0.1.0]` and fold, or move the tag. The owner decides |
| CI and `./dev check` | CI runs `ruff check .`, `ty check` and serial `pytest` on 3.12 to 3.14. `./dev check` adds `ruff format --check`, and `spock test specs/` when spock is installed, on 3.12 only |
| Python floor | `>=3.12`. SA declares `>=3.11` |
| Publish | Unverified whether 0.1.0 reached PyPI. siftd's local editable dependency cannot resolve in CI either way |

## Notes

**NOW-1.**
- Lost root: index two docs, `embed_missing`, commit, delete the store root, run `embed_missing` again. It embeds nothing and reports `vectored=2`, while `Index.coverage` reports 0 and every hybrid search returns reason `"no-vectors"`. siftd's build stamp does not catch a root emptied in place.
- Same code path, not run: a backup restored at the epoch the maps record, or a mistyped root while the maps are at epoch 0.
- Two roots of one identity: an index embedded into root A then pointed at root B reads B's rows by A's numbers, with no error. The deployment shape is an index database copied to a second machine that has its own store root.
- The guide's last two pitfall samples show both cases. Their assertions flip when this is fixed.
- Sketch: a random `uid` in the store's `meta`, a `store` column in `vrows`, `SCHEMA` `"2"`. Smaller alternative: a new store draws a random 62-bit first epoch, so the stale-epoch path remaps by text key with no schema change. A probe that set the first epoch by hand fixed both cases. Existing stores keep epoch 0. Add a stateful-test rule that swaps the store root.

**NOW-4.**
- Only the write that created a directory fsyncs it. If two first writes race, or one dies between `mkdir` and its fsyncs, the other can commit a row count before the directories are durable.
- Closing it means fsyncing the whole chain on the write that creates `space.sqlite`, or taking a lock before `mkdir`. Whether any filesystem loses the entry is not measured.

**NOW-6.** Either `put` refuses an anchorless chunk (a behaviour change), or the scoped claim stays. `window()` never makes one.

**NEXT-1.** `VectorStore.missing(texts)` returns the distinct texts the store has no vector for, in first-seen order, from one read snapshot, with no embed and no write. Add it to `test_public_methods` in `tests/test_ratchets.py` and to `docs/api.md`.

**NEXT-2.** Today `bool(ix.hashes())` answers whether any chunk exists, reading every key. Candidates: `Index.chunks(docs, *, kinds=None) -> dict[str, list[str]]` for the atlas build, and `Coverage.chunks` only if siftd keeps a chunk count. siftd may read its own tables instead, so build `Index.chunks` only if that is worse. `Index.docs(prefix="")` waits for an SA port.

**NEXT-3.** Sketch A (XS, preferred): promise in DESIGN.md and `docs/api.md` that `search` calls `embed([q], "query")` at most once, and pin it with a test. A host can then embed from a memo before the snapshot. Sketch B (S): `search(..., query_vector=None)` plus `VectorStore.embed_query(q)`. It grows `SEARCH_KNOBS` (`test_search_knobs`), so choose it only if the owner will not promise the call shape.

**NEXT-4.** `ftsvec.testing.HashEmbedder(dim=8, identity="test/hash:v1")`, numpy only, with no Hypothesis strategies (they would fail `test_import_closure_is_stdlib_and_numpy`). `NUMPY_ALLOWED` gains `testing.py`. Whether it counts as a bundled embedder is the owner's call. A separate `ftsvec-testing` package avoids the question.
