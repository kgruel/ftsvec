"""The index: tables in the caller's SQLite connection. Disposable; never commits.

``Index(conn)`` only reads (SELECT probes), so it is safe on a ``mode=ro`` or
``query_only`` connection and on a database that has no index yet. Writers call
``Index.ensure_schema(conn)`` first.

``put``, ``delete`` and ``embed_missing`` write inside the caller's transaction.
``ensure_schema`` and ``drop`` land whole: inside the caller's transaction, or, with
none open, as one unit of their own (SQLite commits any statement run outside a
transaction; a savepoint makes their several statements one).
"""

from __future__ import annotations

import json
import secrets
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING

from ftsvec.keys import chunk_key
from ftsvec.types import Chunk, Coverage, Unit

if TYPE_CHECKING:
    from ftsvec.store import VectorStore

SCHEMA = "1"
TOKENIZER = "porter unicode61 remove_diacritics 2"

_TABLES = (
    "CREATE TABLE searchidx_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)",
    "CREATE TABLE searchidx_docs (ord INTEGER PRIMARY KEY, doc TEXT NOT NULL UNIQUE)",
    "CREATE TABLE searchidx_units (id INTEGER PRIMARY KEY, doc INTEGER NOT NULL, anchor TEXT NOT NULL, text TEXT NOT NULL)",
    "CREATE INDEX searchidx_units_doc ON searchidx_units(doc)",
    f"CREATE VIRTUAL TABLE searchidx_fts USING fts5(text, content='searchidx_units', content_rowid='id', tokenize='{TOKENIZER}')",
    "CREATE TRIGGER searchidx_units_ai AFTER INSERT ON searchidx_units BEGIN"
    " INSERT INTO searchidx_fts(rowid, text) VALUES (new.id, new.text); END",
    "CREATE TRIGGER searchidx_units_ad AFTER DELETE ON searchidx_units BEGIN"
    " INSERT INTO searchidx_fts(searchidx_fts, rowid, text) VALUES ('delete', old.id, old.text); END",
    "CREATE TABLE searchidx_chunks (doc INTEGER NOT NULL, ord INTEGER NOT NULL, kind TEXT NOT NULL,"
    " sha BLOB NOT NULL, anchors TEXT NOT NULL, text TEXT NOT NULL, PRIMARY KEY (doc, ord)) WITHOUT ROWID",
    "CREATE TABLE searchidx_vrows (doc INTEGER NOT NULL, space TEXT NOT NULL, epoch INTEGER NOT NULL,"
    " rows BLOB NOT NULL, PRIMARY KEY (doc, space)) WITHOUT ROWID",
)
_DROP = (
    "DROP TRIGGER IF EXISTS searchidx_units_ai",
    "DROP TRIGGER IF EXISTS searchidx_units_ad",
    "DROP TABLE IF EXISTS searchidx_fts",
    "DROP TABLE IF EXISTS searchidx_vrows",
    "DROP TABLE IF EXISTS searchidx_chunks",
    "DROP TABLE IF EXISTS searchidx_units",
    "DROP TABLE IF EXISTS searchidx_docs",
    "DROP TABLE IF EXISTS searchidx_meta",
)


class SchemaMismatch(Exception):
    """The connection holds an index of another schema version: ``drop()`` it and rebuild."""


@contextmanager
def reading(conn: sqlite3.Connection) -> Iterator[bool]:
    """Hold one snapshot of ``conn`` for a read of several statements.

    Outside a transaction every SELECT sees the latest commit, so a writer committing
    between two statements of one search would tear it. This opens a read transaction
    for the read and ends it afterwards (there is nothing to undo), or joins the
    caller's transaction when one is open. The snapshot is pinned on entry, so a
    store snapshot taken inside is never older than the row maps the index holds.
    Yields whether it began the transaction (a read that did can start again on a
    fresh snapshot; one that joined the caller's cannot).
    """
    began = not conn.in_transaction
    if began:
        conn.execute("BEGIN")
    try:
        conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchall()  # SQLite takes the snapshot at a read
        yield began
    finally:
        if began and conn.in_transaction:
            conn.execute("ROLLBACK")


@contextmanager
def _whole(conn: sqlite3.Connection) -> Iterator[None]:
    """Make a schema change of several statements land whole or not at all.

    Inside the caller's transaction it becomes part of that transaction, so a rollback
    removes all of it. Outside one, SQLite would commit each statement on its own (as
    it does any statement outside a transaction): a rollback or crash after the first
    CREATE then left tables with no meta, and every later open raised SchemaMismatch.
    A savepoint commits the change as one unit instead.
    """
    conn.execute("SAVEPOINT searchidx_schema")
    try:
        yield
    except BaseException:
        conn.execute("ROLLBACK TO searchidx_schema")
        conn.execute("RELEASE searchidx_schema")
        raise
    conn.execute("RELEASE searchidx_schema")


def _read_meta(conn: sqlite3.Connection) -> dict[str, str] | None:
    """The meta table, or None when the database has no index. SELECT only."""
    if conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'searchidx_meta'").fetchone() is None:
        return None
    return {row[0]: row[1] for row in conn.execute("SELECT key, value FROM searchidx_meta")}


class Index:
    """The ``searchidx_*`` tables in the caller's connection."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn
        meta = _read_meta(conn)
        if meta is not None and meta.get("schema") != SCHEMA:
            raise SchemaMismatch(f"index schema {meta.get('schema')!r}, this library reads {SCHEMA!r}")
        self.present = meta is not None
        self.holder = meta.get("holder") if meta else None

    @classmethod
    def ensure_schema(cls, conn: sqlite3.Connection) -> Index:
        """Create the index tables if absent (a write), and return the index.

        The tables and their meta land as one unit: with the caller's transaction, or
        on their own when none is open.
        """
        if _read_meta(conn) is None:
            with _whole(conn):
                for statement in _TABLES:
                    conn.execute(statement)
                conn.executemany(
                    "INSERT INTO searchidx_meta (key, value) VALUES (?, ?)",
                    [("schema", SCHEMA), ("generation", "0"), ("holder", secrets.token_hex(16))],
                )
        return cls(conn)

    @property
    def generation(self) -> int:
        """A counter bumped by every write that changes what a read returns: a put that changed
        something, a delete, and an ``embed_missing`` that mapped docs to vectors. A cheap
        fingerprint for caching ``doc_vectors``."""
        if not self.present:
            return 0
        row = self.conn.execute("SELECT value FROM searchidx_meta WHERE key = 'generation'").fetchone()
        return int(row[0])

    def _writable(self) -> None:
        if not self.present:
            raise RuntimeError(
                "this Index saw no index when it was built: write through the Index that"
                " Index.ensure_schema(conn) returns, or build a new Index(conn) after it"
            )

    def _bump(self) -> None:
        self.conn.execute("UPDATE searchidx_meta SET value = CAST(value AS INTEGER) + 1 WHERE key = 'generation'")

    def put(self, doc: str, units: Sequence[Unit], chunks: Sequence[Chunk]) -> None:
        """Replace ``doc`` whole. O(doc): every statement is keyed on the doc."""
        self._writable()
        c = self.conn
        new_units = [(u.anchor, u.text) for u in units]
        new_chunks = [(ch.kind, chunk_key(ch.text), json.dumps(list(ch.anchors)), ch.text) for ch in chunks]
        row = c.execute("SELECT ord FROM searchidx_docs WHERE doc = ?", (doc,)).fetchone()
        if row is None:
            ord_ = c.execute("INSERT INTO searchidx_docs (doc) VALUES (?)", (doc,)).lastrowid
            same_units = same_chunks = False
        else:
            ord_ = row[0]
            old_units = c.execute("SELECT anchor, text FROM searchidx_units WHERE doc = ? ORDER BY id", (ord_,))
            same_units = [tuple(r) for r in old_units] == new_units
            old_chunks = c.execute(
                "SELECT kind, sha, anchors, text FROM searchidx_chunks WHERE doc = ? ORDER BY ord", (ord_,)
            )
            same_chunks = [tuple(r) for r in old_chunks] == new_chunks
        if not same_units:
            c.execute("DELETE FROM searchidx_units WHERE doc = ?", (ord_,))
            c.executemany(
                "INSERT INTO searchidx_units (doc, anchor, text) VALUES (?, ?, ?)",
                [(ord_, anchor, text) for anchor, text in new_units],
            )
        if not same_chunks:
            c.execute("DELETE FROM searchidx_chunks WHERE doc = ?", (ord_,))
            c.execute("DELETE FROM searchidx_vrows WHERE doc = ?", (ord_,))
            c.executemany(
                "INSERT INTO searchidx_chunks (doc, ord, kind, sha, anchors, text) VALUES (?, ?, ?, ?, ?, ?)",
                [(ord_, i, *fields) for i, fields in enumerate(new_chunks)],
            )
        if not (same_units and same_chunks):
            self._bump()

    def delete(self, doc: str) -> None:
        """Remove ``doc`` and everything keyed on it. O(doc). A missing doc is a no-op."""
        self._writable()
        row = self.conn.execute("SELECT ord FROM searchidx_docs WHERE doc = ?", (doc,)).fetchone()
        if row is None:
            return
        for table in ("searchidx_units", "searchidx_chunks", "searchidx_vrows"):
            self.conn.execute(f"DELETE FROM {table} WHERE doc = ?", (row[0],))
        self.conn.execute("DELETE FROM searchidx_docs WHERE ord = ?", (row[0],))
        self._bump()

    def hashes(self) -> set[bytes]:
        """The store keys every chunk in this index refers to (the input to ``VectorStore.compact``)."""
        if not self.present:
            return set()
        return {row[0] for row in self.conn.execute("SELECT DISTINCT sha FROM searchidx_chunks")}

    def embed_missing(self, store: VectorStore, *, max_texts: int | None = None) -> Coverage:
        """Give every doc vectors in ``store``'s space, embedding only texts the store lacks.

        Vectors are durable in the store per batch, so an interrupted run loses no
        paid work: the next call maps them with zero embed calls. Writes this
        index's row map; does not commit.
        """
        self._writable()
        from ftsvec.vectors import embed_missing

        return embed_missing(self, store, max_texts=max_texts)

    def coverage(self, store: VectorStore) -> Coverage:
        """How far ``store`` covers this index, read without writing or embedding.

        ``docs`` counts the docs in the index and ``vectored`` those a search can
        reach by vector (as ``Remainder.unvectored`` counts the rest); ``embedded`` and
        ``reused`` are 0. Safe on a ``mode=ro`` connection: a status probe.
        """
        from ftsvec.vectors import coverage

        return coverage(self, store)


def drop(conn: sqlite3.Connection) -> None:
    """Remove the whole index, as one unit. A schema change is a drop and a rebuild."""
    with _whole(conn):
        for statement in _DROP:
            conn.execute(statement)
