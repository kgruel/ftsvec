# ftsvec API reference

The public surface is `__all__` (`src/ftsvec/__init__.py`). `tests/test_docs.py` keeps this
file and `__all__` in step, and the public members of `Index` and `VectorStore` with it. Line
references are to `src/ftsvec/`.

Import from `ftsvec`. The modules `ftsvec.index`, `ftsvec.store`, `ftsvec.search`,
`ftsvec.vectors`, `ftsvec.rank`, `ftsvec.query`, `ftsvec.keys`, `ftsvec.window` and
`ftsvec.types` have no leading underscore, but only `__all__` is ratcheted
(`test_public_surface` in `tests/test_ratchets.py`), so they are not a contract. The `searchidx_*` tables and
the files under a store root are formats (`DESIGN.md` "On-disk formats"), not an API. The
ranking constants are fixed, not parameters.

Requirements: Python 3.12+, NumPy 2.0+ (`pyproject.toml`), and an SQLite build with FTS5
and `json_each`.

## Transactions

- Nothing here calls `commit()` on your connection (`DESIGN.md` "Local invariants", Caller owns transactions).
- `Index.put`, `Index.delete` and `Index.embed_missing` write inside your transaction (with
  Python's default isolation, the first write opens one) and leave it open.
- `Index.ensure_schema` and `drop` run under a savepoint. Inside your
  transaction they are part of it. With none open they commit as one unit.
- Multi-statement reads (`search`, `matches`, `match_units`, `Index.coverage`, `doc_vectors`)
  open a read transaction and roll it back, or join yours if one is open, including the one that
  `autocommit=False` always holds. A read that joined cannot restart when a
  compaction overtakes it. `Index(conn)`, `Index.generation` and
  `Index.hashes` run plain SELECTs and open nothing.
- The vector store has its own SQLite database per space. Store writes commit there at once,
  whatever happens to your transaction.

## Index

### `Index`

```python
class Index:
    def __init__(self, conn: sqlite3.Connection) -> None
```

A handle on the `searchidx_*` tables in `conn`. Construction runs SELECTs
only, so it is safe on `mode=ro` and `query_only` connections and on a database with no index.

| Attribute | Type | Meaning |
|---|---|---|
| `conn` | `sqlite3.Connection` | Your connection |
| `present` | `bool` | Whether `searchidx_meta` existed at construction |
| `holder` | `str \| None` | This index's id in stores' `holders` tables. `None` when not present |

`present` and `holder` are read once, at construction. A handle built
before `ensure_schema` stays `present == False` and reads as empty. A handle kept across a
rebuild stays `present == True` and names the old holder: its writes land in the new index, and
its `embed_missing` registers the old holder, which `compact` then requires until you `forget`
it.

Raises `SchemaMismatch` when the database holds an index of another schema version. SQLite
errors propagate.

#### `Index.ensure_schema`

```python
@classmethod
def ensure_schema(cls, conn: sqlite3.Connection) -> Index
```

Creates the index if `searchidx_meta` is absent: five tables, the FTS5 table (tokenizer
`porter unicode61 remove_diacritics 2`), one SQL index, two sync triggers, and the meta rows
`schema = "1"`, `generation = "0"` and `holder = secrets.token_hex(16)` (`_TABLES` and
`Index.ensure_schema` in `index.py`). An existing index is left alone. Returns `Index(conn)`.

Raises `SchemaMismatch` for an existing index of another version, and
`sqlite3.OperationalError` on a read-only connection or an SQLite without FTS5.

Guarantee: the tables and meta rows land together or not at all.

#### `Index.generation`

```python
@property
def generation(self) -> int
```

A counter read from `searchidx_meta` on every access. `0` when not present.
It increments:

- once for a `put` that changed units or chunks;
- once for a `delete` of an existing doc;
- once per `embed_missing` call that mapped docs to vectors, including a remap to a new store
  epoch after `compact`, which changes no read (ROADMAP.md LATER-2). On a connection with no
  transaction open, where each batch commits on its own, once per batch that mapped docs.

Within one index, equal generations mean that no write through it changed a read. A rebuilt
index starts again at `0`, so a cache kept outside the database keys on `(holder, generation)`.
Store-side events change reads with no bump: a compaction after this index's holder was
forgotten, or a store root emptied under it (ROADMAP.md NOW-1).

#### `Index.put`

```python
def put(self, doc: str, units: Sequence[Unit], chunks: Sequence[Chunk]) -> None
```

Replaces `doc` whole.

- Identical units and chunks: no statement writes and `generation` stays.
- Changed units: the doc's units are rewritten, and triggers keep FTS5 in step.
- Changed chunks: the doc's chunks are rewritten and its row maps in every vector space are
  deleted. The doc is unvectored until the next `embed_missing`.
- Each chunk is keyed by `sha256("vecstore/chunk/v1\0" + text)`. Its anchors
  are stored as a JSON list.
- Not checked: that chunk anchors name units of the doc. Empty `units` make a doc that no
  keyword search finds. Empty `chunks` make a doc that `embed_missing` skips.

Raises `RuntimeError` when the handle saw no index when it was built, including a handle built
before `ensure_schema`: write through the `Index` that `ensure_schema` returns. SQLite errors
propagate, for example on a read-only connection.

Guarantee: every statement is keyed on the doc, checked against `EXPLAIN QUERY PLAN`
(`tests/test_writes_are_per_doc.py`).

#### `Index.delete`

```python
def delete(self, doc: str) -> None
```

Removes the doc's units, chunks, row maps and doc row. A doc that the index
lacks is a no-op and does not bump `generation`. Vectors stay in the store until `compact`.

Raises `RuntimeError` when the index is not present.

#### `Index.hashes`

```python
def hashes(self) -> set[bytes]
```

The distinct 32-byte keys of every chunk in the index. `set()` when not present. `compact`
reads it, and `bool(ix.hashes())` says whether the index holds anything to embed.

#### `Index.embed_missing`

```python
def embed_missing(self, store: VectorStore, *, max_texts: int | None = None) -> Coverage
```

Gives every doc vectors in `store`'s space, embedding only the texts that the store lacks.
In order:

1. Registers `self.holder` with the store and commits that on the store, before any embedding.
   This creates the store if absent.
2. Selects the docs that have chunks and whose row map in this space is missing or at another
   epoch than the store's, in doc-id order, 256 per batch.
3. For each batch, looks the chunk keys up in the store and embeds the missing texts, each once.
   A call embeds at most `max_texts` texts in total, 64 per
   `store.embedder.embed(texts, "document")` call, each followed by `store.add`.
4. Writes a row map for each doc whose every chunk now has a vector, deletes the row map of each
   doc that lacks one, and bumps `generation` at the first batch that mapped docs, once per call.
   With no transaction open on your connection, each batch commits on its own and bumps.

Returns `Coverage(docs, vectored, embedded, reused)`: docs in the index, docs with a row map in
this space, texts embedded by this call, and distinct texts found already stored when their
batch looked them up. A text that an earlier batch of the same call embedded counts there too,
so `embedded + reused` can exceed the distinct texts the call read (more than 256 docs sharing
a text). `vectored`
counts row maps whether or not they resolve in this store. `Index.coverage` counts those that
do. The two differ under ROADMAP.md NOW-1.

Raises:

- `RuntimeError` when the index is not present.
- `ValueError` for `max_texts < 0`, and from `VectorStore.add` (bad vectors, a dimension that
  differs from the store's).
- The other store errors under `VectorStore`.
- Any exception that your embedder raises, `EmbedderUnavailable` included.

Vectors added before an exception stay in the store. The row maps written before it are in your
open transaction, and you commit them.

Guarantee: an interrupted run loses no paid vector. The next run maps them with no embed calls.

#### `Index.coverage`

```python
def coverage(self, store: VectorStore) -> Coverage
```

Returns `Coverage(docs, vectored, 0, 0)`: docs in the index, and docs whose every chunk resolves
to a vector that `store` holds now. Reads only, creates nothing, and is safe
on `mode=ro`. Use it as a status probe.

Raises `CompactionContention`, and the store errors under `VectorStore`: `ValueError` when
`space.sqlite` names another identity or store format, or the vectors file's header disagrees
with its meta.

### `drop`

```python
def drop(conn: sqlite3.Connection) -> None
```

Drops the triggers and tables, each `IF EXISTS`, as one unit. It touches no
vector store. The dropped index's holder stays registered until `VectorStore.forget`.

### `SchemaMismatch`

```python
class SchemaMismatch(Exception)
```

Raised by `Index(conn)`, and so by `Index.ensure_schema`, when `searchidx_meta.schema` is not
`"1"`. The index is disposable: `drop(conn)` and rebuild.

## Vector store

### `VectorStore`

```python
class VectorStore:
    def __init__(self, root: Path, embedder: Embedder) -> None
```

The durable vectors of one embedder identity, in `<root>/<space>/`.
Construction does no I/O.

| Attribute | Type | Meaning |
|---|---|---|
| `embedder` | `Embedder` | Called by `Index.embed_missing` (role `"document"`) and `search` (role `"query"`) |
| `identity` | `str` | `embedder.identity`, read once at construction |
| `space` | `str` | The first 26 characters of lowercase base32 `sha256("vecstore/space/v1\0" + identity)` |
| `dir` | `Path` | `Path(root) / space` |

Reads (`holders`, and the store side of `search`, `Index.coverage` and `doc_vectors`) open
`space.sqlite` with `mode=ro` and create nothing. Writes (`add`, `forget`,
`compact`, and the registration in `Index.embed_missing`) create `dir` with its parents and
`space.sqlite`.

Every access except `holders()` reads the store's meta and raises `ValueError` when
`space.sqlite` names another identity or store format. Every read of
vectors also raises it when the vectors file's header disagrees with that meta.

An index's row maps do not record which store numbered them. An emptied root is never refilled,
and one index used with two roots of one identity reads wrong vectors (ROADMAP.md NOW-1).

#### `VectorStore.add`

```python
def add(self, texts: Sequence[str], vectors: np.ndarray) -> int
```

Stores vectors for the texts that the store lacks and returns how many rows it appended.

- Validates the whole input first: shape `(len(texts), dim)` with `dim > 0`, every value finite,
  and every row's float32 length nonzero and finite.
- L2-normalizes each row in float32.
- A text already stored, or repeated in this call, keeps its first vector.
- Under `BEGIN IMMEDIATE` on `space.sqlite`, truncates any uncommitted tail of the vectors file,
  appends, fsyncs, then commits the row count.

Raises `ValueError` for any invalid input above, and for a `dim` other than the store's.

#### `VectorStore.compact`

```python
def compact(self, *indexes: Index) -> int
```

Drops every row that no given index refers to and returns how many rows went.
Under the store's write lock:

1. Refuses with `ValueError` unless every holder registered with the store is among the given
   indexes' holders.
2. Keeps the rows whose keys any given index's `hashes()` holds, as its connection sees them:
   committed rows plus its own open transaction's.
3. Deletes the move maps older than the oldest epoch that any given index still holds.
4. With nothing to drop, commits that and returns `0`. The vectors file is not rewritten.
5. Otherwise writes `vectors.<epoch+1>.f32` (fsync, then directory fsync), rewrites the key
   table, records where every row moved, bumps the epoch and commits. It then unlinks only the
   files of epochs up to the old one.

Readers in other processes keep working across it (`DESIGN.md` "Single-snapshot reads across
both databases"). Commit your index
writes first. Do not compact while another writer holds an uncommitted index transaction.

#### `VectorStore.holders`

```python
def holders(self) -> set[str]
```

The holder ids registered with this space. `set()` when there is no store.
Reads only.

#### `VectorStore.forget`

```python
def forget(self, holder: str) -> None
```

Stops requiring `holder` at `compact`. An unknown holder is a no-op. It is
a write and creates the store if absent. Use it for an index that was dropped, replaced, or
rolled back at creation.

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

Returns at most `n` docs, one hit per doc, and what the list could not cover.

- Before any I/O, raises `ValueError` for `n < 1` or a `fusion` other than `"narrow"` or
  `"rrf"`.
- Index not present: `([], Remainder("keyword", "no-store" if store is None else "no-vectors",
  0, False))`.
- `scope=None` is every doc. Ids that the index lacks are ignored. An empty scope is no doc.
- `store=None`: keyword search, in one snapshot.
- With a store, the index's row maps resolve against one store snapshot.
  - No vectors for this index: keyword search with reason `"no-vectors"`.
  - A scope that holds no doc: an empty list, without embedding the query.
  - Otherwise `q` is embedded once with role `"query"`, inside the index read transaction.
    `EmbedderUnavailable` turns the search into a keyword search with reason
    `"embedder-unavailable"`.
- Keyword search uses the AND form of `q`. It uses OR when AND finds fewer than 10 docs in the
  whole index, whatever `scope`, `n` and `fusion` are. `Hit.score` is
  `|bm25| / (1 + |bm25|)`.
- Hybrid search is `"narrow"` or `"rrf"` as `DESIGN.md` "Fusion and Remainder" specifies.
- A `q` with no words finds nothing by keyword. With a store it is still embedded and ranked by
  vector. `parse_query(q) is None` is the guard.
- A query vector of length zero is not an error: every cosine is `0.0`.

Raises:

- `ValueError` for the arguments above, for a query vector whose shape is not `(1, dim)`, that
  is not finite, or whose float32 length overflows, and for the store errors under
  `VectorStore`.
- `CompactionContention`.
- Any embedder exception other than `EmbedderUnavailable`.
- SQLite errors.

Guarantees (`DESIGN.md` "Local invariants"): one hit per doc. Scores never rise along the list.
`Hit.anchor in Hit.anchors` for every hit whose chunk has an anchor; a chunk put with
`anchors=()` gives `anchor == ""` and `anchors == ()` (ROADMAP.md NOW-6). Ties break on doc id, then chunk order, under any `PYTHONHASHSEED`.
No writes to either database. The parameter set stays `{index, q, n, scope, store, fusion}`
(`test_search_knobs` in `tests/test_ratchets.py`).

### `matches`

```python
def matches(index: Index, q: str, *, scope: Collection[str] | None = None) -> set[str]
```

Every doc in `scope` with a unit that holds all of `q`'s terms: strict AND, no fallback.
`set()` when `q` has no words or the index is not present. The scope's
ids and the match are read in one snapshot.

### `match_units`

```python
def match_units(index: Index, doc: str, phrase: str) -> list[str]
```

The anchors of `doc`'s units that match `phrase` as one FTS5 phrase, in the order the units were
put, each once. The phrase is its words in order. Quotes and `*` are
separators. Matching goes through the index's tokenizer (`porter unicode61
remove_diacritics 2`), so "the harbour" matches a unit that reads "the harbours". Returns `[]` when `phrase` has no words,
the index is not present, or `doc` is unknown or has no units.

### `parse_query`

```python
def parse_query(q: str) -> str | None
```

The AND form of `q` as an FTS5 MATCH expression, or `None` when `q` has no word.
The grammar is `word | word* | "phrase" | "phrase"*`, where `word` is `\w+`.
Everything else, an unclosed `"` included, separates terms. Every term is emitted quoted, so
FTS5 operators are searched for literally. Never raises. FTS5 accepts every
string it returns (`test_total_query_grammar` in `tests/test_properties.py`).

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

Each doc's mean vector: the float64 sum of its vectored chunks of
`kinds` (or of all its vectored chunks when it has none of them, or when `kinds` is `None`),
L2-normalized, as float32. A zero sum stays zero. `docs` restricts the result, and ids that the
index lacks are ignored. Docs whose vectors do not resolve in `store` are absent, as
`Index.coverage` counts them. With the index not present or a store with no rows, the result is
an empty `DocVectors` of shape `(0, 0)`. With no doc left after filtering, it is `(0, dim)`.

Raises `CompactionContention` and the store errors under `VectorStore`.

### `DocVectors`

```python
class DocVectors(NamedTuple):
    ids: list[str]
    vectors: np.ndarray
    chunks: np.ndarray
```

`ids` is sorted. `vectors` is float32 of shape `(len(ids), dim)`. `chunks` is int64: each doc's
count of vectored chunks of every kind. When empty, `ids == []` and
`chunks.shape == (0,)`.

## Chunking

### `window`

```python
def window(units: Sequence[Unit], *, target: int = 256, max: int = 384, overlap: int = 25) -> list[Chunk]
```

Groups units into chunks of about `target` estimated tokens, where a text's estimate is
`ceil(len(text) / 4)`. Units are joined with a blank line. A unit over `max`
is split at sentence, then word, boundaries, with up to `overlap` tokens carried over. Each
piece names that unit's anchor. `max` is not a bound on the result: sentences carried as overlap
onto a sentence just under `max` make a longer piece (399 estimated tokens at the defaults). A
unit of at most `max` estimated tokens is never split. A chunk's anchors are its units'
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
| `vectored` | `int` | From `embed_missing`: docs with a row map in the store's space. From `coverage`: docs whose vectors resolve in the store |
| `embedded` | `int` | Texts embedded by this `embed_missing` call (`0` from `coverage`) |
| `reused` | `int` | Distinct texts that this call found already stored when their batch looked them up, an earlier batch's embeds included (`0` from `coverage`) |

### `Hit`

| Field | Type | Meaning |
|---|---|---|
| `doc` | `str` | The doc id |
| `score` | `float` | Orders this list only and never rises along it. RRF: a fused rank below 0.1. Narrow: the MMR score at selection, capped at the previous hit's, or `-1 - i` for recalled docs without vectors. Keyword-only: `|bm25| / (1 + |bm25|)` |
| `anchor` | `str` | One of `anchors` whenever the hit's chunk has an anchor: the best matching keyword unit that the chunk covers, else the chunk's first anchor. A chunk put with `anchors=()` gives `anchor == ""` and `anchors == ()` (ROADMAP.md NOW-6). `window()` never makes one |
| `anchors` | `tuple[str, ...]` | The hit chunk's anchors. `(anchor,)` for a hit with no chunk |
| `kind` | `str` | The hit chunk's kind. `""` with no chunk |
| `text` | `str` | A 64-token snippet of the matched unit, else the chunk's text |
| `marks` | `tuple[tuple[int, int], ...]` | `(start, end)` character offsets of matched terms in `text`. Empty without a keyword unit |
| `via` | `frozenset[Literal["keyword", "vector"]]` | How the doc was found |
| `cosine` | `float \| None` | The chunk's cosine to the query when `"vector"` is in `via`, else `None`. It means the same in every list and fusion, so threshold on it |

### `Remainder`

| Field | Type | Meaning |
|---|---|---|
| `engine` | `Literal["hybrid", "keyword"]` | What ran |
| `reason` | `Literal["no-store", "embedder-unavailable", "no-vectors"] \| None` | Why it was keyword-only. `None` for hybrid |
| `unvectored` | `int` | In-scope docs that this search could reach only by keyword. Every in-scope doc when `engine == "keyword"` |
| `or_fallback` | `bool` | The keyword side matched any term, not all |

`Remainder` makes location claims, not verdicts. A search degraded when
`engine == "keyword" and reason != "no-store"`. `or_fallback` stays `False` in a hybrid RRF
search, whose keyword list is AND only. Keyword-only and degraded searches can set it whatever
`fusion` says.

### `Embedder`

```python
class Embedder(Protocol):
    identity: str
    def embed(self, texts: Sequence[str], role: Role) -> np.ndarray: ...
```

What you supply. It is not `runtime_checkable`: any object with these members
works.

- `identity` names the document vector space: everything that changes a document vector (model,
  document prefix or input type, dimensions). Two embedders with one identity must produce
  interchangeable document vectors. The store keys its directory on it.
- `embed` returns a `(len(texts), dim)` array convertible to float32. `Index.embed_missing`
  calls it with role `"document"` and at most 64 texts. `search` calls it with role `"query"`
  and one text.
- Raise `EmbedderUnavailable` for a transient failure. Any other exception propagates through
  `search` and `Index.embed_missing`.

### `Role`

`Literal["document", "query"]`.

### `Fusion`

`Literal["narrow", "rrf"]`.

## Exceptions

### `EmbedderUnavailable`

```python
class EmbedderUnavailable(Exception)
```

A transient embedding failure: network, 429, 5xx, weights absent. It is the
only exception that `search` degrades on. `Index.embed_missing` lets it propagate.

### `CompactionContention`

```python
class CompactionContention(Exception)
```

Compactions kept overtaking a read. A store read raises it when the vectors
file moved under it on 3 attempts. A read that began its own transaction
raises it when compactions dropped vectors that its index snapshot refers to, on 5 attempts.
Raised from `search`, `doc_vectors` and `Index.coverage`.
