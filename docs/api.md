# ftsvec API reference

The public surface is `__all__`. `tests/test_docs.py` keeps this file in step with it and with
the public methods, properties and nested classes of each public class. Import from `ftsvec`.
Submodules are not a contract. The `searchidx_*` tables and the files under a store root are
formats, not an API (`DESIGN.md` "On-disk formats"). Ranking constants are fixed.

Requirements: Python 3.12+, NumPy 2.0+, and an SQLite build with FTS5 and `json_each`.
Rationale and caveats are in [DESIGN.md](../DESIGN.md) "Caveats".

## Transactions

- Nothing here calls `commit()` on your connection.
- `Index.put`, `Index.delete` and `Index.embed_missing` write inside your transaction and leave it open.
  With Python's default isolation, the first write opens one.
- `Index.ensure_schema` and `drop` run under a savepoint. Inside your transaction they are part of it.
  With none open they commit as one unit.
- `search`, `matches`, `match_units`, `Index.coverage` and `doc_vectors` read one snapshot. They
  join your open transaction, including the one that `autocommit=False` always holds, or open and
  roll back their own. A read that joined cannot restart when a compaction overtakes it
  (`DESIGN.md` "Single-snapshot reads across both databases").
- `Index(conn)`, `Index.generation` and `Index.hashes` run plain SELECTs and open nothing.
- Store writes commit on the store's own database at once.

## Index

### `Index`

```python
class Index:
    def __init__(self, conn: sqlite3.Connection) -> None
```

A handle on the `searchidx_*` tables in `conn`. Construction only reads, so it is safe on
`mode=ro` and `query_only` connections and on a database with no index.

| Attribute | Type | Meaning |
|---|---|---|
| `conn` | `sqlite3.Connection` | Your connection |
| `present` | `bool` | Whether `searchidx_meta` existed at construction |
| `holder` | `str \| None` | This index's id in stores' `holders` tables. `None` when not present |

`present` and `holder` are read once.

Raises `SchemaMismatch` for an index of another schema version.

#### `Index.ensure_schema`

```python
@classmethod
def ensure_schema(cls, conn: sqlite3.Connection) -> Index
```

Creates the index if `searchidx_meta` is absent, and returns `Index(conn)`. An existing index is
left alone. The tables and meta rows land together or not at all.

Raises `SchemaMismatch`, and `sqlite3.OperationalError` on a read-only connection or an SQLite
without FTS5.

#### `Index.generation`

```python
@property
def generation(self) -> int
```

A counter read from `searchidx_meta` on every access. `0` when not present. It increments once
for each of these:

- a `put` that changed units or chunks
- a `delete` of an existing doc
- an `embed_missing` call that mapped docs, or once per batch that mapped docs when no transaction is open

Equal generations within one index mean no write through it changed a read.

#### `Index.put`

```python
def put(self, doc: str, units: Sequence[Unit], chunks: Sequence[Chunk]) -> None
```

Replaces `doc` whole.

- Identical units and chunks write nothing and leave `generation` alone.
- Changed chunks delete the doc's row maps in every space. The doc is unvectored until the next `embed_missing`.
- Not checked: that chunk anchors name units of the doc. Empty `units` make a doc no keyword search finds. Empty `chunks` make a doc `embed_missing` skips.

Raises `RuntimeError` when the handle saw no index when it was built. SQLite errors propagate.

Every statement is keyed on the doc (`tests/test_writes_are_per_doc.py`).

#### `Index.delete`

```python
def delete(self, doc: str) -> None
```

Removes the doc's units, chunks, row maps and doc row. A missing doc is a no-op and does not
bump `generation`. Vectors stay in the store until `compact`.

Raises `RuntimeError` when the index is not present.

#### `Index.hashes`

```python
def hashes(self) -> set[bytes]
```

The distinct 32-byte keys of every chunk in the index. `set()` when not present. `compact` reads it.
`bool(ix.hashes())` says whether the index holds any chunk, and reads every key to say it.

#### `Index.embed_missing`

```python
def embed_missing(self, store: VectorStore, *, max_texts: int | None = None) -> Coverage
```

Gives every doc vectors in `store`'s space, embedding only the texts the store lacks.

1. Registers `self.holder` with the store and commits that on the store. This creates the store if absent.
2. Selects docs with chunks whose row map is missing or at an epoch other than the store's, in doc-id order, 256 per batch.
3. Embeds the missing texts of each batch, each once, 64 per `embed(texts, "document")` call, up to `max_texts` in total. Each call is followed by `store.add`.
4. Writes a row map for each doc whose chunks all have vectors, and deletes the map of each doc that lacks one.

Returns `Coverage(docs, vectored, embedded, reused)`. `vectored` counts row maps whether or not
they resolve in this store. `Index.coverage` counts those that do.

Raises:

- `RuntimeError` when the index is not present.
- `ValueError` for `max_texts < 0`, from `VectorStore.add`, and for the store errors under `VectorStore`.
- Any exception your embedder raises, `EmbedderUnavailable` included.

Vectors added before an exception stay in the store. Row maps written before it are in your open
transaction. An interrupted run loses no paid vector.

#### `Index.coverage`

```python
def coverage(self, store: VectorStore) -> Coverage
```

Returns `Coverage(docs, vectored, 0, 0)`, where `vectored` counts docs whose every chunk resolves
to a vector the store holds now. Reads only, creates nothing, and is safe on `mode=ro`.

Raises `CompactionContention`, and `ValueError` for the store errors under `VectorStore`.

### `drop`

```python
def drop(conn: sqlite3.Connection) -> None
```

Drops the triggers and tables, each `IF EXISTS`, as one unit. It does not touch any store. The
dropped index's holder stays registered until `VectorStore.forget`.

### `SchemaMismatch`

```python
class SchemaMismatch(Exception)
```

Raised by `Index(conn)` when `searchidx_meta.schema` is not `"1"`. Call `drop(conn)` and rebuild.

## Vector store

### `VectorStore`

```python
class VectorStore:
    def __init__(self, root: Path, embedder: Embedder) -> None
```

The durable vectors of one embedder identity, in `<root>/<space>/`. Construction does no I/O.

| Attribute | Type | Meaning |
|---|---|---|
| `embedder` | `Embedder` | Called with role `"document"` by `Index.embed_missing` and `"query"` by `search` |
| `identity` | `str` | `embedder.identity`, read once |
| `space` | `str` | First 26 characters of lowercase base32 `sha256("vecstore/space/v1\0" + identity)` |
| `dir` | `Path` | `Path(root) / space` |

Reads open `space.sqlite` with `mode=ro` and create nothing. Writes (`add`, `forget`, `compact`,
and the registration in `Index.embed_missing`) create `dir` and `space.sqlite`.

Every access except `holders()` raises `ValueError` when `space.sqlite` names another identity or
store format. A read of vectors also raises it when the vectors file's header disagrees with that
meta.

#### `VectorStore.add`

```python
def add(self, texts: Sequence[str], vectors: np.ndarray) -> int
```

Stores vectors for the texts the store lacks and returns the number of rows appended. Each row is
L2-normalized in float32. A text already stored, or repeated in the call, keeps its first vector.

Raises `ValueError` for a shape other than `(len(texts), dim)`, `dim` of 0 or different from the
store's, or a row that is non-finite, zero, or whose float32 length overflows. It validates the
whole input first.

#### `VectorStore.missing`

```python
def missing(self, texts: Iterable[str]) -> list[str]
```

The distinct `texts` the store has no vector for, in first-seen order. It reads one snapshot of
`space.sqlite`, embeds nothing and writes nothing. With no store yet it returns every distinct
text and creates nothing. Pass what it returns to your embedder, then to `add`.

#### `VectorStore.compact`

```python
def compact(self, *indexes: Index) -> int
```

Drops every row that no given index refers to and returns how many rows went. Readers in other
processes keep working across it. Commit your index writes first, and do not compact while another
writer holds an uncommitted index transaction (`DESIGN.md` "Compaction and two-database concurrency").

Raises `ValueError` unless every holder registered with the store is among the given indexes.

#### `VectorStore.holders`

```python
def holders(self) -> set[str]
```

The holder ids registered with this space. `set()` when there is no store. Reads only.

#### `VectorStore.forget`

```python
def forget(self, holder: str) -> None
```

Stops requiring `holder` at `compact`. An unknown holder is a no-op. It writes, and creates the
store if absent.

## Search

### `search`

```python
def search(
    index: Index,
    q: str,
    *,
    n: int = 10,
    scope: Collection[str] | None = None,
    store: VectorStore | None = None,
    fusion: Fusion = "narrow",
) -> tuple[list[Hit], Remainder]
```

Returns at most `n` docs, one hit per doc, and a `Remainder`.

- `scope=None` is every doc. Ids the index lacks are ignored. An empty scope is no doc.
- `store=None` runs a keyword search.
- Index not present: `([], Remainder("keyword", "no-store" if store is None else "no-vectors", 0, False))`.
- With a store that holds no vectors for this index: a keyword search with reason `"no-vectors"`.
- With a store and a scope that holds no doc: an empty list, and the query is not embedded.
- Otherwise, with a store, `search` calls `store.embedder.embed([q], "query")` once, even for a `q` with no words. Ranking follows `DESIGN.md` "Fusion and Remainder".
- It never makes more than that one call: deepening reuses the query vector and a read restarts only before it is embedded, so an embedder can answer `[q]` from a memo filled before `search`.
- `EmbedderUnavailable` degrades to keyword search with reason `"embedder-unavailable"`.
- Keyword `Hit.score` is `|bm25| / (1 + |bm25|)`.

Raises:

- `ValueError` for `n < 1`, a `fusion` other than `"narrow"` or `"rrf"` (before any I/O), a query vector that is not `(1, dim)`, not finite or overflowing, and the store errors under `VectorStore`.
- `CompactionContention`.
- Any embedder exception other than `EmbedderUnavailable`.
- SQLite errors.

Scores never rise along the list. Ties break on doc id, then chunk order. No writes to either
database. The parameter set stays `{index, q, n, scope, store, fusion}`
(`test_search_knobs` in `tests/test_ratchets.py`).

### `matches`

```python
def matches(index: Index, q: str, *, scope: Collection[str] | None = None) -> set[str]
```

Every doc in `scope` with a unit that holds all of `q`'s terms. Strict AND, no fallback. `set()`
when `q` has no words or the index is not present.

### `match_units`

```python
def match_units(index: Index, doc: str, phrase: str) -> list[str]
```

The anchors of `doc`'s units that match `phrase` as one FTS5 phrase, in put order, each once.
The phrase is its words in order. Quotes and `*` are separators, not syntax. Matching goes through
the tokenizer, so "the harbour" matches "the harbours". Returns `[]` when
`phrase` has no words, the index is not present, or `doc` is unknown or has no units.

### `parse_query`

```python
def parse_query(q: str) -> str | None
```

The AND form of `q` as an FTS5 MATCH expression, or `None` when `q` has no word. Never raises.
The grammar is in `DESIGN.md` "Query grammar".

## Vectors

### `doc_vectors`

```python
def doc_vectors(
    index: Index,
    store: VectorStore,
    docs: Collection[str] | None = None,
    *,
    kinds: Collection[str] | None = None,
) -> DocVectors
```

Each doc's mean vector: the float64 sum of its vectored chunks of `kinds`, L2-normalized, as
float32. A zero sum stays zero. A doc with none of those kinds, or `kinds=None`, uses all its
vectored chunks. `docs` restricts the result, and ids the index lacks are ignored. Docs whose
vectors do not resolve in `store` are absent. With the index not present or the store empty, the
result has shape `(0, 0)`. With no doc left after filtering, `(0, dim)`.

Raises `CompactionContention` and the store errors under `VectorStore`.

### `DocVectors`

```python
class DocVectors(NamedTuple):
    ids: list[str]
    vectors: np.ndarray
    chunks: np.ndarray
```

`ids` is sorted. `vectors` is float32 of shape `(len(ids), dim)`. `chunks` is int64: each doc's
count of vectored chunks of every kind. When empty, `ids == []` and `chunks.shape == (0,)`.

## Chunking

### `window`

```python
def window(units: Sequence[Unit], *, target: int = 256, max: int = 384, overlap: int = 25) -> list[Chunk]
```

Groups units into chunks of about `target` estimated tokens (`ceil(len(text) / 4)`), joined with
a blank line. A unit over `max` is split at sentence, then word, boundaries, with up to `overlap`
tokens carried over. Each piece names that unit's anchor. `max` does not bound a result: overlap
can make a piece longer (399 estimated tokens at the defaults). Each chunk's anchors are its units'
anchors in order, each once, and its `kind` is `""`. Empty and whitespace-only units are skipped.
`put` accepts any chunks, so `window` is optional.

## Value types

`Unit`, `Chunk`, `Coverage`, `Hit` and `Remainder` are frozen dataclasses with slots.

### `Unit`

| Field | Type | Meaning |
|---|---|---|
| `anchor` | `str` | Your locator for the unit. Several units of one doc may share one |
| `text` | `str` | Keyword-indexed text. A doc matches by AND only when one unit holds every term |

### `Chunk`

| Field | Type | Meaning |
|---|---|---|
| `text` | `str` | Embedded text. Its hash is its store key |
| `anchors` | `tuple[str, ...]` | The anchors of the units it covers |
| `kind` | `str = ""` | A tag that `doc_vectors(kinds=...)` selects on |

### `Coverage`

| Field | Type | Meaning |
|---|---|---|
| `docs` | `int` | Docs in the index |
| `vectored` | `int` | From `embed_missing`: docs with a row map. From `coverage`: docs whose vectors resolve |
| `embedded` | `int` | Texts this `embed_missing` call embedded. `0` from `coverage` |
| `reused` | `int` | Distinct texts this call found already stored, earlier batches' embeds included, so `embedded + reused` can exceed the distinct texts read. `0` from `coverage` |

### `Hit`

| Field | Type | Meaning |
|---|---|---|
| `doc` | `str` | The doc id |
| `score` | `float` | Orders this list only. RRF: a fused rank below 0.1. Narrow: the MMR score at selection, capped at the previous hit's, or `-1 - i` for recalled docs without vectors. Keyword-only: `|bm25| / (1 + |bm25|)` |
| `anchor` | `str` | With a chunk: the anchor of the best matching keyword unit the chunk covers, else the chunk's first anchor, so it is one of `anchors`. A chunk put with `anchors=()` gives `""` (ROADMAP.md NOW-6). With no chunk: the keyword unit's anchor |
| `anchors` | `tuple[str, ...]` | The hit chunk's anchors. `(anchor,)` for a hit with no chunk |
| `kind` | `str` | The hit chunk's kind. `""` with no chunk |
| `text` | `str` | A 64-token snippet of the matched unit, else the chunk's text |
| `marks` | `tuple[tuple[int, int], ...]` | `(start, end)` offsets of matched terms in `text`. Empty without a keyword unit |
| `via` | `frozenset[Literal["keyword", "vector"]]` | How the doc was found |
| `cosine` | `float \| None` | The chunk's cosine to the query when `"vector"` is in `via`, else `None`. Same meaning in every list and fusion |

### `Remainder`

| Field | Type | Meaning |
|---|---|---|
| `engine` | `Literal["hybrid", "keyword"]` | What ran |
| `reason` | `Literal["no-store", "embedder-unavailable", "no-vectors"] \| None` | Why it was keyword-only. `None` for hybrid |
| `unvectored` | `int` | In-scope docs reachable only by keyword. Every in-scope doc when `engine == "keyword"` |
| `or_fallback` | `bool` | The keyword side matched any term, not all. Never set by a hybrid RRF search |

### `Embedder`

```python
class Embedder(Protocol):
    identity: str
    def embed(self, texts: Sequence[str], role: Role) -> np.ndarray: ...
```

What you supply. It is not `runtime_checkable`: any object with these members works.

`identity` names everything that changes a document vector: model, document prefix or input type,
dimensions. Two embedders with one identity must produce interchangeable document vectors. The
query prefix is not part of it.

#### `Embedder.embed`

```python
def embed(self, texts: Sequence[str], role: Role) -> np.ndarray
```

Returns a `(len(texts), dim)` array convertible to float32. `embed_missing` calls it with at most
64 texts, `search` with exactly `[q]`, at most once per search.

Raise `EmbedderUnavailable` for a transient failure. Any other exception propagates.

### `Role`

`Literal["document", "query"]`.

### `Fusion`

`Literal["narrow", "rrf"]`.

## Exceptions

### `EmbedderUnavailable`

```python
class EmbedderUnavailable(Exception)
```

A transient embedding failure: network, 429, 5xx, weights absent. It is the only exception that
`search` degrades on.
`Index.embed_missing` lets it propagate.

### `CompactionContention`

```python
class CompactionContention(Exception)
```

Compactions kept overtaking a read. A store read raises it after 3 attempts that each found the
vectors file moved. A read that began its own transaction raises it after 5 attempts that each
found vectors of its index snapshot dropped.
Raised from `search`, `doc_vectors` and `Index.coverage`.
