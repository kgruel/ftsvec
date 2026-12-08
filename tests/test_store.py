"""The vector store: validation, crash safety, compaction (review fix 10) and neutral labels (fix 2)."""

from __future__ import annotations

import hashlib
import sqlite3
import struct
from pathlib import Path

import numpy as np
import pytest

from ftsvec import Chunk, Index, Unit, VectorStore, search
from ftsvec.keys import chunk_key, space_id
from ftsvec.store import HEADER, MAGIC, header

from .conftest import DIM, StubEmbedder, put_text


def _vectors(n: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=(n, DIM)).astype(np.float32)


def test_add_normalizes_and_dedupes(store: VectorStore) -> None:
    raw = _vectors(3)
    assert store.add(["a", "b", "a"], raw) == 2
    assert store.add(["a", "c"], _vectors(2, 1)) == 1
    snap = store._snapshot()
    assert snap is not None and snap.matrix.shape == (3, DIM)
    expected = raw[0] / np.linalg.norm(raw[0])
    np.testing.assert_array_equal(snap.matrix[0], expected.astype(np.float32))
    assert np.allclose(np.linalg.norm(snap.matrix, axis=1), 1.0, atol=1e-6)
    epoch, rows = store._rows_for([chunk_key("a"), chunk_key("c"), chunk_key("zz")])
    assert epoch == 0 and rows == {chunk_key("a"): 0, chunk_key("c"): 2}


@pytest.mark.parametrize(
    "bad",
    [
        np.full((1, DIM), np.nan, np.float32),
        np.full((1, DIM), np.inf, np.float32),
        np.zeros((1, DIM), np.float32),
        np.ones((2, DIM), np.float32),
        np.ones((1, 0), np.float32),
        np.full((1, DIM), 1e38, np.float32),  # finite, but its float32 length overflows: it normalized to zeros
        np.full((1, DIM), 1e-30, np.float32),  # nonzero, but its float32 length underflows to zero
    ],
)
def test_add_refuses_bad_vectors(store: VectorStore, bad: np.ndarray) -> None:
    """Review fix 10: embeddings.db holds unnormalized vectors, so add() must validate. A stored
    row is always unit-length."""
    with pytest.raises(ValueError):
        store.add(["a"], bad)
    assert store._snapshot() is None


def test_add_refuses_another_dimension(store: VectorStore) -> None:
    store.add(["a"], _vectors(1))
    with pytest.raises(ValueError, match="dimension"):
        store.add(["b"], np.ones((1, DIM + 1), np.float32))


def test_uncommitted_tail_is_dropped_only_under_the_write_lock(store: VectorStore) -> None:
    """Review fix 10: a reader never truncates; the next writer does, holding BEGIN IMMEDIATE."""
    store.add(["a", "b"], _vectors(2))
    path = store.dir / "vectors.0.f32"
    with open(path, "ab") as fh:
        fh.write(b"\xff" * (DIM * 4 * 3 + 7))  # a writer died after appending, before committing
    torn = path.stat().st_size
    snap = store._snapshot()
    assert snap is not None and snap.matrix.shape[0] == 2
    assert path.stat().st_size == torn  # reading changed nothing

    lock = sqlite3.connect(store.dir / "space.sqlite", isolation_level=None)
    lock.execute("BEGIN IMMEDIATE")
    slow = VectorStore(store.dir.parent, store.embedder)
    with pytest.raises(sqlite3.OperationalError, match="locked"):
        sqlite3.connect(store.dir / "space.sqlite", timeout=0.05).execute("BEGIN IMMEDIATE")
    lock.execute("ROLLBACK")
    lock.close()

    new = _vectors(1, 5)
    assert slow.add(["c"], new) == 1
    assert path.stat().st_size == HEADER + 3 * DIM * 4
    snap = store._snapshot()
    assert snap is not None
    np.testing.assert_allclose(snap.matrix[2], new[0] / np.linalg.norm(new[0]), rtol=1e-6)


@pytest.mark.parametrize(
    "left",
    [b"", MAGIC[:5], header(DIM * 2, 0), header(DIM * 2, 0) + b"\x01" * (DIM * 8)],
    ids=["empty", "cut-header", "other-dim", "other-dim-with-rows"],
)
def test_a_crash_before_the_first_commit_leaves_a_usable_store(store: VectorStore, left: bytes) -> None:
    """A writer died after creating vectors.0.f32 and before committing its first rows (meta
    still says 0 rows, dim 0). The next add must not trust the header it finds: it once
    appended after it, committed, and every snapshot then raised."""
    store.add(["seed"], _vectors(1))
    conn = sqlite3.connect(store.dir / "space.sqlite")
    conn.execute("DELETE FROM vec")
    conn.execute("UPDATE meta SET value = '0' WHERE key IN ('rows', 'dim')")
    conn.commit()
    conn.close()
    (store.dir / "vectors.0.f32").write_bytes(left)
    raw = _vectors(2, 3)
    assert store.add(["a", "b"], raw) == 2
    snap = store._snapshot()
    assert snap is not None and snap.matrix.shape == (2, DIM)
    np.testing.assert_allclose(snap.matrix[1], raw[1] / np.linalg.norm(raw[1]), rtol=1e-6)


def test_header_and_labels_are_neutral(store: VectorStore) -> None:
    """Review fix 2: the working name never reaches a durable byte."""
    store.add(["a"], _vectors(1))
    with open(store.dir / "vectors.0.f32", "rb") as fh:
        head = fh.read(HEADER)
    assert head[:8] == MAGIC == b"VECST01\0"
    assert struct.unpack("<II", head[8:16]) == (1, DIM)
    assert space_id("model=bge-small;prefix=;dims=384") == "ifjvwbuhwp2nmgub6247w5yotk"
    assert chunk_key("hello") == hashlib.sha256(b"vecstore/chunk/v1\0hello").digest()
    digest = hashlib.sha256(b"vecstore/space/v1\0" + store.identity.encode()).digest()
    import base64

    assert store.space == base64.b32encode(digest).decode().lower()[:26]
    for path in store.dir.rglob("*"):
        assert b"ftsvec" not in path.read_bytes().lower(), path
        assert "ftsvec" not in path.name


def test_index_tables_do_not_carry_the_name(ix: Index) -> None:
    names = [r[0] for r in ix.conn.execute("SELECT name FROM sqlite_master")]
    assert names and not any("ftsvec" in n for n in names)


def test_identity_mismatch_is_refused(tmp_path: Path) -> None:
    a = VectorStore(tmp_path, StubEmbedder("one"))
    a.add(["x"], _vectors(1))
    conn = sqlite3.connect(a.dir / "space.sqlite")
    conn.execute("UPDATE meta SET value = 'two' WHERE key = 'identity'")
    conn.commit()
    with pytest.raises(ValueError, match="another vector space"):
        a._snapshot()


def _two_indexes(tmp_path: Path, embedder: StubEmbedder) -> tuple[Index, Index, VectorStore]:
    store = VectorStore(tmp_path / "v", embedder)
    one = Index.ensure_schema(sqlite3.connect(tmp_path / "one.db"))
    two = Index.ensure_schema(sqlite3.connect(tmp_path / "two.db"))
    put_text(one, "a", ["shared lantern text"])
    put_text(one, "b", ["only in one, harbour"])
    put_text(two, "c", ["shared lantern text"])
    put_text(two, "d", ["only in two, meadow"])
    for ix in (one, two):
        ix.embed_missing(store)
        ix.conn.commit()
    return one, two, store


def test_shared_texts_are_embedded_once(tmp_path: Path, embedder: StubEmbedder) -> None:
    _one, _two, _store = _two_indexes(tmp_path, embedder)
    assert embedder.calls == 3


def test_compact_needs_every_holder(tmp_path: Path, embedder: StubEmbedder) -> None:
    """Review fix 10: compact must not drop vectors a sibling index still uses."""
    one, two, store = _two_indexes(tmp_path, embedder)
    with pytest.raises(ValueError, match="missing"):
        store.compact(one)
    assert store.compact(one, two) == 0
    put_text(one, "b", ["one rewritten, harbour lights"])
    one.embed_missing(store)
    assert store.compact(one, two) == 1  # only b's old text goes
    store.forget(two.holder or "")
    assert store.compact(one) == 1  # d's text goes once two is forgotten
    hits, rem = search(two, "meadow", store=store)
    assert [h.doc for h in hits] == ["d"] and rem.unvectored == 1  # still found, by keyword only
    calls = embedder.calls
    assert two.embed_missing(store).embedded == 1 and embedder.calls == calls + 1
    assert search(two, "meadow", store=store)[1].unvectored == 0


def test_compact_leaves_a_newer_vector_file_alone(tmp_path: Path, embedder: StubEmbedder) -> None:
    """Cleanup runs after COMMIT, outside the write lock, so another process's compaction may
    already have committed a newer file by then. Only the files this compaction superseded go."""
    one, two, store = _two_indexes(tmp_path, embedder)
    put_text(one, "b", ["one rewritten, harbour lights"])
    one.embed_missing(store)
    epoch = max(int(p.name.split(".")[1]) for p in store.dir.glob("vectors.*.f32"))
    later = store._path(epoch + 2)
    later.write_bytes(b"a later compaction's file")
    assert store.compact(one, two) == 1
    assert later.exists()
    assert store._path(epoch + 1).exists() and not store._path(epoch).exists()


def test_a_rolled_back_index_stays_registered_until_forgotten(tmp_path: Path, embedder: StubEmbedder) -> None:
    """embed_missing registers its index before paying for a vector, and that commits in the store
    whatever the caller's transaction does. A rolled-back (or dropped) index so stays a holder:
    compact refuses, naming it, rather than drop vectors a live index might hold; holders() shows
    it and forget() releases it."""
    store = VectorStore(tmp_path / "v", embedder)
    kept = Index.ensure_schema(sqlite3.connect(tmp_path / "kept.db"))
    put_text(kept, "a", ["kept text"])
    kept.embed_missing(store)
    kept.conn.commit()
    conn = sqlite3.connect(tmp_path / "gone.db")
    conn.execute("BEGIN")
    gone = Index.ensure_schema(conn)
    put_text(gone, "b", ["gone text"])
    gone.embed_missing(store)
    conn.rollback()
    assert not Index(conn).present
    assert store.holders() == {kept.holder, gone.holder}
    with pytest.raises(ValueError, match=str(gone.holder)):
        store.compact(kept)
    store.forget(gone.holder or "")
    assert store.compact(kept) == 1  # the rolled-back index's vector goes


class _Racing:
    """An index whose text keys are read while another process tries to write the store."""

    def __init__(self, ix: Index, race) -> None:
        self.ix, self.race = ix, race
        self.holder, self.present, self.conn = ix.holder, ix.present, ix.conn

    def hashes(self) -> set[bytes]:
        keep = self.ix.hashes()
        self.race()
        return keep


def test_compact_reads_holders_and_keys_under_the_write_lock(tmp_path: Path, embedder: StubEmbedder) -> None:
    """Another process registering an index and paying for its vectors once compact has read
    the holders and keys: compact must not then drop those vectors. It holds the write lock
    while it reads, so the other process waits until the compaction is done."""
    one, two, store = _two_indexes(tmp_path, embedder)
    store.forget(two.holder or "")
    late = Index.ensure_schema(sqlite3.connect(tmp_path / "late.db"))
    put_text(late, "e", ["only in one, harbour"])  # b's text: compact(one) alone would keep it anyway
    put_text(late, "f", ["paid for just now"])
    late.conn.commit()
    tried: list[str] = []

    def race() -> None:
        other = sqlite3.connect(store.dir / "space.sqlite", timeout=0.05, isolation_level=None)
        try:
            other.execute("BEGIN IMMEDIATE")
            other.execute("INSERT INTO holders (id) VALUES (?)", (late.holder,))
            other.execute("COMMIT")
            late.embed_missing(store)  # stands in for the rest of that process's embed_missing
            tried.append("registered")
        except sqlite3.OperationalError as e:
            tried.append(str(e))
        finally:
            other.close()

    store.compact(_Racing(one, race), _Racing(two, lambda: None))  # type: ignore[arg-type]
    assert tried == ["database is locked"]
    assert late.embed_missing(store).embedded == 1  # it registers and pays after the compaction
    assert store.holders() == {one.holder, late.holder}


def test_doc_that_lost_some_rows_is_unvectored(tmp_path: Path, embedder: StubEmbedder) -> None:
    """d shares one text with index one and has one of its own. Once two is forgotten, compaction
    keeps the shared row and drops the other: d is half mapped, and a doc is vectored whole or not
    at all, so search reaches it by keyword only until embed_missing maps it again."""
    store = VectorStore(tmp_path / "v", embedder)
    one = Index.ensure_schema(sqlite3.connect(tmp_path / "one.db"))
    two = Index.ensure_schema(sqlite3.connect(tmp_path / "two.db"))
    one.put("a", [Unit("u", "shared text")], [Chunk("shared text", ("u",))])
    two.put(
        "d",
        [Unit("u", "shared text"), Unit("w", "only two text")],
        [Chunk("shared text", ("u",)), Chunk("only two text", ("w",))],
    )
    for ix in (one, two):
        ix.embed_missing(store)
        ix.conn.commit()
    store.forget(two.holder or "")
    assert store.compact(one) == 1
    hits, rem = search(two, "only two", n=5, store=store)
    assert (rem.engine, rem.reason, rem.unvectored) == ("keyword", "no-vectors", 1)
    assert [(h.doc, h.via) for h in hits] == [("d", {"keyword"})]
    assert two.embed_missing(store).embedded == 1
    rem = search(two, "only two", n=5, store=store)[1]
    assert (rem.engine, rem.reason, rem.unvectored) == ("hybrid", None, 0)


def test_compaction_never_blinds_a_read_only_index(tmp_path: Path, embedder: StubEmbedder) -> None:
    """Review fix 10: an index still on the old epoch keeps its vectors via the compaction map."""
    one, two, store = _two_indexes(tmp_path, embedder)
    reader = Index(sqlite3.connect(f"file:{tmp_path / 'two.db'}?mode=ro", uri=True))
    before = search(reader, "lantern meadow", store=store, fusion="rrf")
    put_text(one, "b", ["one rewritten, harbour lights"])
    one.embed_missing(store)
    one.conn.commit()
    assert store.compact(one, two) == 1
    assert store._snapshot() is not None and store._snapshot().epoch == 1  # type: ignore[union-attr]
    after = search(reader, "lantern meadow", store=store, fusion="rrf")
    assert after == before
    assert after[1].engine == "hybrid" and after[1].reason is None


def test_move_maps_are_kept_only_while_an_index_needs_them(tmp_path: Path, embedder: StubEmbedder) -> None:
    """Each compaction records where every row moved (4 bytes a row). A map is needed while some
    index holds rows of its epoch; once embed_missing has remapped every index, older maps go,
    so they do not pile up one per compaction."""
    one, two, store = _two_indexes(tmp_path, embedder)

    def maps() -> list[int]:
        with sqlite3.connect(store.dir / "space.sqlite") as c:
            return [r[0] for r in c.execute("SELECT epoch FROM fwd ORDER BY epoch")]

    reader = Index(sqlite3.connect(f"file:{tmp_path / 'two.db'}?mode=ro", uri=True))
    before = search(reader, "lantern meadow", store=store, fusion="rrf")
    for i in range(3):  # two stays on epoch 0 throughout: every map back to 0 is kept
        put_text(one, "b", [f"rewrite {i}, harbour"])
        one.embed_missing(store)
        one.conn.commit()
        assert store.compact(one, two) == 1
    assert maps() == [0, 1, 2]
    assert search(reader, "lantern meadow", store=store, fusion="rrf") == before
    for ix in (one, two):
        assert ix.embed_missing(store).embedded == 0  # remaps both to epoch 3, embedding nothing
        ix.conn.commit()
    put_text(one, "b", ["rewrite 3, harbour"])
    one.embed_missing(store)
    one.conn.commit()
    assert store.compact(one, two) == 1
    assert maps() == [3]
    assert search(reader, "lantern meadow", store=store, fusion="rrf") == before


def test_compaction_erases_dropped_vectors(tmp_path: Path, embedder: StubEmbedder) -> None:
    store = VectorStore(tmp_path / "v", embedder)
    ix = Index.ensure_schema(sqlite3.connect(":memory:"))
    embedder.overrides["secret text"] = np.full(DIM, 7.25, np.float32)
    put_text(ix, "a", ["secret text"])
    put_text(ix, "b", ["public text"])
    ix.embed_missing(store)
    secret = (np.full(DIM, 7.25, np.float32) / np.linalg.norm(np.full(DIM, 7.25, np.float32))).tobytes()
    assert any(secret in p.read_bytes() for p in store.dir.glob("vectors.*"))
    put_text(ix, "a", [])
    assert store.compact(ix) == 1
    assert not any(secret in p.read_bytes() for p in store.dir.glob("vectors.*"))
    assert sorted(p.name for p in store.dir.glob("vectors.*")) == ["vectors.1.f32"]
