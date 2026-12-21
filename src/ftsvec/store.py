"""The vector store: a durable, content-addressed cache of paid-for vectors.

One directory per vector space under the caller's root, named by ``space_id``:

- ``space.sqlite``: ``meta`` (identity, dim, rows, epoch, format),
  ``vec(sha -> row)``, ``holders`` (indexes that map into this space) and
  ``fwd(epoch -> row map)`` (where a compaction moved every row; kept while an
  index still holds rows of that epoch or older).
- ``vectors.<epoch>.f32``: a 48-byte header (magic ``VECST01\\0``, format, dim,
  epoch) followed by unit-norm little-endian float32 rows.

Writers take ``BEGIN IMMEDIATE`` on ``space.sqlite`` before touching the file:
they drop any uncommitted tail, append, fsync, then commit the new row count.
Readers map only the committed rows and never write. A reader takes its rows, the
move maps and the rows of text keys from one read transaction (``_pinned``), so all
three describe the same commit. The move maps are a shortcut: a row whose map is
gone is found by its text key, as content addressing always allows.

A new store draws a random first epoch (``_first_epoch``), so the epoch names the store as well
as its numbering: a row map read at another store's epoch, or at a store that was emptied or
replaced since, is at an epoch this store never had and is placed by text key.
"""

from __future__ import annotations

import os
import secrets
import sqlite3
import struct
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import quote

import numpy as np

from ftsvec.keys import chunk_key, space_id
from ftsvec.types import CompactionContention, Embedder

if TYPE_CHECKING:
    from ftsvec.index import Index

FORMAT = 1
MAGIC = b"VECST01\0"
HEADER = 48
_HEADER = struct.Struct("<8sIIQ24x")
_BATCH = 500

_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS vec (sha BLOB PRIMARY KEY, row INTEGER NOT NULL) WITHOUT ROWID",
    "CREATE TABLE IF NOT EXISTS holders (id TEXT PRIMARY KEY) WITHOUT ROWID",
    "CREATE TABLE IF NOT EXISTS fwd (epoch INTEGER PRIMARY KEY, map BLOB NOT NULL)",
)


@dataclass(frozen=True)
class Snapshot:
    """The committed rows of one epoch, memory-mapped read-only."""

    epoch: int
    dim: int
    matrix: np.ndarray


class Pinned:
    """One read transaction on ``space.sqlite``: the epoch it saw, its committed rows (None when
    there are none), and, from the same commit, the move maps and the rows of text keys."""

    def __init__(self, conn: sqlite3.Connection, epoch: int, snap: Snapshot | None) -> None:
        self._conn = conn
        self.epoch = epoch
        self.snap = snap

    def forward(self, since: int) -> np.ndarray | None:
        """Where rows of epoch ``since`` live at this epoch (-1 = dropped); None when a map on the
        way was deleted (compact keeps only the maps the indexes it is given still need)."""
        maps = self._conn.execute(
            "SELECT map FROM fwd WHERE epoch >= ? AND epoch < ? ORDER BY epoch", (since, self.epoch)
        ).fetchall()
        if not maps or len(maps) != self.epoch - since:
            return None
        composed = np.frombuffer(maps[0][0], dtype="<i4").astype(np.int64)
        for (blob,) in maps[1:]:
            step = np.frombuffer(blob, dtype="<i4").astype(np.int64)
            composed = np.where(composed >= 0, step[np.maximum(composed, 0)], -1)
        return composed

    def rows_for(self, keys: Iterable[bytes]) -> dict[bytes, int]:
        """``{key: row}`` at this epoch for the keys the store holds."""
        return _lookup(self._conn, keys)


def _lookup(conn: sqlite3.Connection, keys: Iterable[bytes]) -> dict[bytes, int]:
    keys = list(keys)
    found: dict[bytes, int] = {}
    for i in range(0, len(keys), _BATCH):
        part = keys[i : i + _BATCH]
        marks = ",".join("?" * len(part))
        found.update(conn.execute(f"SELECT sha, row FROM vec WHERE sha IN ({marks})", part).fetchall())
    return found


def _first_epoch() -> int:
    """The epoch of a new store: random in ``[1, 2**62]``. Positive, so no new store shares epoch 0
    with a store made before epochs were drawn. 62 bits leave room in SQLite's signed 64-bit
    integers for every compaction's increment."""
    return 1 + secrets.randbelow(1 << 62)


def header(dim: int, epoch: int) -> bytes:
    return _HEADER.pack(MAGIC, FORMAT, dim, epoch)


def _normalize_rows_in_place(block: np.ndarray) -> None:
    """L2-normalize each row of ``block`` in place (zero rows stay zero)."""
    norms = np.linalg.norm(block, axis=1, keepdims=True)
    np.divide(block, np.where(norms == 0, 1, norms), out=block)


class VectorStore:
    """``<root>/<space>/``, where ``space`` is the hash of ``embedder.identity``."""

    def __init__(self, root: Path, embedder: Embedder) -> None:
        self.embedder = embedder
        self.identity = embedder.identity
        self.space = space_id(self.identity)
        self.dir = Path(root) / self.space
        self._db = self.dir / "space.sqlite"

    def _read(self) -> sqlite3.Connection | None:
        """A read-only connection, or None when the space has no store yet.

        ``space.sqlite`` exists before its schema commits: SQLite creates the file empty when the
        first writer opens it, and a crash can leave it so. The store exists once ``meta`` does,
        since the schema lands in one transaction and is never dropped."""
        if not self._db.exists():
            return None
        conn = sqlite3.connect(f"file:{quote(str(self._db))}?mode=ro", uri=True, isolation_level=None)
        try:
            if conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'meta'").fetchone():
                return conn
        except BaseException:
            conn.close()
            raise
        conn.close()
        return None

    def _meta(self, conn: sqlite3.Connection) -> dict[str, str]:
        meta = {row[0]: row[1] for row in conn.execute("SELECT key, value FROM meta")}
        if meta and meta.get("identity") != self.identity:
            raise ValueError(f"{self.dir} holds another vector space ({meta.get('identity')!r})")
        if meta and int(meta.get("format", FORMAT)) != FORMAT:
            raise ValueError(f"{self.dir} is store format {meta['format']}, this library reads {FORMAT}")
        return meta

    def _path(self, epoch: int) -> Path:
        return self.dir / f"vectors.{epoch}.f32"

    @contextmanager
    def _pinned(self) -> Iterator[Pinned | None]:
        """One read transaction for the ``with`` block: the committed rows of one epoch,
        memory-mapped, with that commit's move maps and text keys. None when the space has no
        store yet. Never writes. The mapped rows stay valid after the block, even once a
        compaction deletes their file."""
        conn = self._read()
        if conn is None:
            yield None
            return
        try:
            yield self._pin(conn)
        finally:
            conn.close()

    def _pin(self, conn: sqlite3.Connection) -> Pinned:
        for _attempt in range(3):
            conn.execute("BEGIN")
            meta = self._meta(conn)
            rows, epoch = int(meta.get("rows", 0)), int(meta.get("epoch", 0))
            if rows == 0:
                return Pinned(conn, epoch, None)
            dim = int(meta["dim"])
            try:
                with open(self._path(epoch), "rb") as fh:
                    if fh.read(HEADER) != header(dim, epoch):
                        raise ValueError(f"{self._path(epoch)}: header does not match the store's meta")
                matrix = np.memmap(self._path(epoch), dtype="<f4", mode="r", offset=HEADER, shape=(rows, dim))
            except FileNotFoundError:
                conn.execute("ROLLBACK")
                continue
            return Pinned(conn, epoch, Snapshot(epoch=epoch, dim=dim, matrix=matrix))
        raise CompactionContention(f"{self.dir}: vectors file keeps moving; is a compaction looping?")

    def _snapshot(self) -> Snapshot | None:
        """The committed rows, or None when the space has none. Never writes."""
        with self._pinned() as at:
            return None if at is None else at.snap

    def _epoch(self) -> int:
        """The committed epoch (0 for a space with no store yet). Never writes."""
        conn = self._read()
        if conn is None:
            return 0
        try:
            return int(self._meta(conn).get("epoch", 0))
        finally:
            conn.close()

    def _rows_for(self, keys: Iterable[bytes]) -> tuple[int, dict[bytes, int]]:
        """``(epoch, {key: row})`` for the keys the store holds, read in one transaction."""
        conn = self._read()
        if conn is None:
            return 0, {}
        try:
            conn.execute("BEGIN")
            meta = self._meta(conn)
            return int(meta.get("epoch", 0)), _lookup(conn, keys)
        finally:
            conn.close()

    def holders(self) -> set[str]:
        """The indexes registered with this space (their ``Index.holder``), which
        ``compact`` requires. Never writes; compare with live indexes to find any to
        ``forget``."""
        conn = self._read()
        if conn is None:
            return set()
        try:
            return {row[0] for row in conn.execute("SELECT id FROM holders")}
        finally:
            conn.close()

    def missing(self, texts: Iterable[str]) -> list[str]:
        """The distinct ``texts`` this store has no vector for, in first-seen order.

        One read transaction answers for every text, and nothing is embedded or written: with no
        store yet, that is every distinct text. A host builds its embedding work list from it.
        """
        keyed: dict[bytes, str] = {}
        for text in texts:
            keyed.setdefault(chunk_key(text), text)
        _epoch, held = self._rows_for(keyed)
        return [text for key, text in keyed.items() if key not in held]

    def _write(self) -> sqlite3.Connection:
        """A write connection with the store's schema, inside ``BEGIN IMMEDIATE``."""
        _make_dirs(self.dir)
        conn = sqlite3.connect(self._db, isolation_level=None)
        try:
            conn.execute("BEGIN IMMEDIATE")
            for statement in _SCHEMA:
                conn.execute(statement)
            meta = self._meta(conn)
            if not meta:
                conn.executemany(
                    "INSERT INTO meta (key, value) VALUES (?, ?)",
                    [
                        ("identity", self.identity),
                        ("format", str(FORMAT)),
                        ("dim", "0"),
                        ("rows", "0"),
                        ("epoch", str(_first_epoch())),
                    ],
                )
        except BaseException:
            conn.close()
            raise
        return conn

    def _register(self, holder: str) -> None:
        conn = self._write()
        try:
            conn.execute("INSERT OR IGNORE INTO holders (id) VALUES (?)", (holder,))
            conn.execute("COMMIT")
        finally:
            conn.close()

    def forget(self, holder: str) -> None:
        """Stop requiring ``holder`` (an index that no longer exists) at ``compact``.

        ``embed_missing`` registers its index before it pays for a vector, and that
        registration commits at once, whatever becomes of the caller's transaction.
        So an index that is dropped, or whose creation is rolled back, stays
        registered and ``compact`` refuses until it is forgotten: refusing is the safe
        side, since compacting without a live holder would drop its vectors.
        """
        conn = self._write()
        try:
            conn.execute("DELETE FROM holders WHERE id = ?", (holder,))
            conn.execute("COMMIT")
        finally:
            conn.close()

    def add(self, texts: Sequence[str], vectors: np.ndarray) -> int:
        """Store vectors for texts it lacks; returns how many rows were appended.

        Each row is L2-normalized in float32; a row that normalization would not leave unit-length is
        refused: not finite, or a float32 length that is zero or overflows.
        A text already stored (or repeated in this call) keeps its first vector.
        """
        matrix = np.array(vectors, dtype=np.float32, copy=True)
        if matrix.ndim != 2 or matrix.shape[0] != len(texts) or matrix.shape[1] == 0:
            raise ValueError(f"vectors must be ({len(texts)}, dim), got {matrix.shape}")
        if not np.isfinite(matrix).all():
            raise ValueError("vectors must be finite")
        with np.errstate(over="ignore"):
            norms = np.linalg.norm(matrix, axis=1)
        if (norms == 0).any() or not np.isfinite(norms).all():
            raise ValueError("vectors must have a nonzero length that float32 can hold")
        _normalize_rows_in_place(matrix)
        keys = [chunk_key(t) for t in texts]
        conn = self._write()
        try:
            meta = self._meta(conn)
            dim, rows, epoch = int(meta["dim"]), int(meta["rows"]), int(meta["epoch"])
            if dim not in (0, matrix.shape[1]):
                raise ValueError(f"store dimension is {dim}, vectors are {matrix.shape[1]}")
            dim = matrix.shape[1]
            held: set[bytes] = set()
            for i in range(0, len(keys), _BATCH):
                part = keys[i : i + _BATCH]
                held.update(
                    r[0] for r in conn.execute(f"SELECT sha FROM vec WHERE sha IN ({','.join('?' * len(part))})", part)
                )
            fresh: dict[bytes, int] = {}
            for i, key in enumerate(keys):
                if key not in held and key not in fresh:
                    fresh[key] = i
            if fresh:
                self._append(epoch, dim, rows, matrix[list(fresh.values())])
                conn.executemany(
                    "INSERT INTO vec (sha, row) VALUES (?, ?)", [(k, rows + j) for j, k in enumerate(fresh)]
                )
                conn.executemany(
                    "UPDATE meta SET value = ? WHERE key = ?", [(str(dim), "dim"), (str(rows + len(fresh)), "rows")]
                )
            conn.execute("COMMIT")
            return len(fresh)
        finally:
            conn.close()

    def _append(self, epoch: int, dim: int, rows: int, block: np.ndarray) -> None:
        """Under the write lock: drop any uncommitted tail, append ``block``, fsync.

        With no committed rows the file's header is uncommitted too: a crash can leave
        it empty or cut short, and a rolled-back add can leave another dimension's.
        It is written afresh then, never trusted.
        """
        path = self._path(epoch)
        if rows == 0:
            with open(path, "wb") as fh:
                fh.write(header(dim, epoch))
            _fsync_dir(self.dir)
        with open(path, "r+b") as fh:
            fh.truncate(HEADER + rows * dim * 4)
            fh.seek(0, os.SEEK_END)
            fh.write(block.astype("<f4", copy=False).tobytes())
            fh.flush()
            os.fsync(fh.fileno())

    def compact(self, *indexes: Index) -> int:
        """Drop every row no given index refers to; returns how many rows went.

        Every index registered with this space must be passed, so vectors shared by
        a sibling index are never dropped. Kept rows move; the move is recorded so an
        index still on the old epoch (a read-only one included) keeps finding them.

        The holders and the indexes' text keys are read under the store's write lock,
        so no holder registers and no vector lands between the reads and the drop. An
        index's keys are what its connection has committed (or holds in its own open
        transaction): compact when no other writer is mid-transaction on an index, or
        a text it is putting may lose its vector and be embedded again.
        """
        conn = self._write()
        try:
            held = {row[0] for row in conn.execute("SELECT id FROM holders")}
            missing = held - {ix.holder for ix in indexes if ix.holder}
            if missing:
                raise ValueError(
                    f"compact needs every index holding this space; missing {sorted(missing)}. Pass them,"
                    " or forget() any that no longer exist (a dropped index, or one whose creation rolled back)"
                )
            keep: set[bytes] = set().union(*(ix.hashes() for ix in indexes))
            meta = self._meta(conn)
            dim, rows, epoch = int(meta["dim"]), int(meta["rows"]), int(meta["epoch"])
            self._prune_move_maps(conn, indexes, epoch)
            entries = conn.execute("SELECT sha, row FROM vec ORDER BY row").fetchall()
            kept = [(sha, row) for sha, row in entries if sha in keep]
            if len(kept) == rows:
                conn.execute("COMMIT")
                return 0
            old = np.memmap(self._path(epoch), dtype="<f4", mode="r", offset=HEADER, shape=(rows, dim))
            new_path = self._path(epoch + 1)
            kept_rows = np.array([row for _sha, row in kept], dtype=np.int64)
            with open(new_path, "wb") as fh:
                fh.write(header(dim, epoch + 1))
                for i in range(0, len(kept_rows), 65536):
                    fh.write(np.ascontiguousarray(old[kept_rows[i : i + 65536]], dtype="<f4").tobytes())
                fh.flush()
                os.fsync(fh.fileno())
            _fsync_dir(self.dir)
            moved = np.full(rows, -1, dtype="<i4")
            moved[kept_rows] = np.arange(len(kept), dtype="<i4")
            conn.execute("DELETE FROM vec")
            conn.executemany(
                "INSERT INTO vec (sha, row) VALUES (?, ?)", [(sha, j) for j, (sha, _row) in enumerate(kept)]
            )
            conn.execute("INSERT OR REPLACE INTO fwd (epoch, map) VALUES (?, ?)", (epoch, moved.tobytes()))
            conn.executemany(
                "UPDATE meta SET value = ? WHERE key = ?", [(str(epoch + 1), "epoch"), (str(len(kept)), "rows")]
            )
            conn.execute("COMMIT")
            del old
            self._unlink_superseded(epoch)
            return rows - len(kept)
        finally:
            conn.close()

    def _prune_move_maps(self, conn: sqlite3.Connection, indexes: Sequence[Index], epoch: int) -> None:
        oldest = min((e for ix in indexes if (e := _oldest_epoch(ix, self.space)) is not None), default=epoch)
        conn.execute("DELETE FROM fwd WHERE epoch < ?", (min(oldest, epoch),))

    def _unlink_superseded(self, epoch: int) -> None:
        for stale in self.dir.glob("vectors.*.f32"):
            number = stale.name.split(".")[1]
            if number.isdigit() and int(number) <= epoch:
                stale.unlink(missing_ok=True)


def _oldest_epoch(index: Index, space: str) -> int | None:
    """The oldest store epoch ``index`` holds rows of in ``space``; None when it holds none."""
    if not index.present:
        return None
    return index.conn.execute("SELECT MIN(epoch) FROM searchidx_vrows WHERE space = ?", (space,)).fetchone()[0]


def _make_dirs(path: Path) -> None:
    """``mkdir -p`` that makes what it created durable: each new directory is fsynced, so its
    entries survive, and so is the parent of the topmost, so the entry naming it does. Costs a
    stat when ``path`` is a directory. Anything else in the way raises what ``mkdir -p`` raises.

    Only what this call created is fsynced: a writer that finds directories another writer
    created and has not fsynced yet fsyncs none of them (ROADMAP.md NOW-4)."""
    created = []
    while not path.is_dir():
        created.append(path)
        path = path.parent
    if not created:
        return
    created[0].mkdir(parents=True, exist_ok=True)
    for new in created:
        _fsync_dir(new)
    _fsync_dir(created[-1].parent)


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
