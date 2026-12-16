"""The non-siftd consumer sketch (examples/stream_archiver_search.py), run end to end.

The catalog here is a minimal stand-in for stream-archiver's: a ``catalog_keys`` table,
a WAL-mode writer, ``mode=ro`` readers with ``sqlite3.Row`` rows, and an injected
HTTP transport that records every call so the no-retry rule can be checked.
"""

from __future__ import annotations

import importlib.util
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pytest

import ftsvec

from .conftest import StubEmbedder

_PATH = Path(__file__).parent.parent / "examples" / "stream_archiver_search.py"
_spec = importlib.util.spec_from_file_location("stream_archiver_search", _PATH)
assert _spec and _spec.loader
sa = importlib.util.module_from_spec(_spec)
sys.modules["stream_archiver_search"] = sa
_spec.loader.exec_module(sa)


class Transport:
    """A fake embedding endpoint: bag-of-words vectors, or a forced status."""

    def __init__(self) -> None:
        self.status = 200
        self.calls = 0
        self.bow = StubEmbedder()

    def __call__(self, path: str, payload: dict) -> tuple[int, dict]:
        self.calls += 1
        if self.status != 200:
            return self.status, {"error": "nope"}
        return 200, {"data": [{"embedding": self.bow.vector(t).tolist()} for t in payload["input"]]}


ITEMS = [
    sa.Item(
        "hackernews",
        "story",
        "1",
        "Lanterns over the harbour",
        "A long read.\n\nAbout harbour lights.",
        "pg",
        "lighting",
    ),
    sa.Item("hackernews", "comment", "2", "", "I disagree about the beacon placement.", "dang", ""),
    sa.Item("reddit", "post", "9", "Beacon repair", "How do you fix an old beacon?", "keeper", "maritime repair"),
    sa.Item("reddit", "post", "10", "Unrelated", "Sourdough starters and flour.", "baker", "bread"),
]


def _catalog(tmp_path: Path, items: list) -> Path:
    path = tmp_path / "search.db"
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute(
        "CREATE TABLE catalog_keys (platform TEXT, item_type TEXT, item_id TEXT, PRIMARY KEY(platform, item_type, item_id))"
    )
    with conn:
        for platform in sorted({i.platform for i in items}):
            mine = [i for i in items if i.platform == platform]
            sa.index_items(conn, platform, mine)
            conn.executemany(
                "INSERT INTO catalog_keys VALUES (?, ?, ?)", [(i.platform, i.item_type, i.item_id) for i in mine]
            )
    conn.close()
    return path


def _reader(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


@pytest.fixture
def setup(tmp_path: Path):
    path = _catalog(tmp_path, ITEMS)
    transport = Transport()
    vectors = sa.store(tmp_path, sa.HttpEmbedder(transport, model="voyage-3.5-lite", dims=32))
    writer = sqlite3.connect(path)
    writer.row_factory = sqlite3.Row
    with writer:
        cov = sa.embed_pending(writer, vectors)
    assert isinstance(cov, ftsvec.Coverage) and cov.vectored == 4
    return path, transport, vectors


def test_search_every_field_and_scope_by_platform(setup) -> None:
    path, _transport, vectors = setup
    conn = _reader(path)
    reply = sa.search_archive(conn, vectors, "beacon")
    assert {r["id"] for r in reply["results"]} >= {"hackernews/comment/2", "reddit/post/9"}
    assert sa.search_archive(conn, vectors, "keeper")["results"][0]["id"] == "reddit/post/9"
    by_author = sa.search_archive(conn, None, "keeper")["results"][0]
    assert (by_author["id"], by_author["matched_by"]) == ("reddit/post/9", ["keyword"])
    assert sa.search_archive(conn, None, "maritime")["results"][0]["id"] == "reddit/post/9"
    scoped = sa.search_archive(conn, vectors, "beacon", platform="reddit")
    assert {r["id"] for r in scoped["results"]} <= {"reddit/post/9", "reddit/post/10"}
    assert scoped["results"][0]["highlights"] == ["Beacon", "beacon"] and scoped["note"] is None


def test_terms_match_across_fields_as_in_items_fts(setup) -> None:
    """items_fts is one row per item, so "pg harbour" (author and title) is an AND match there."""
    path, _transport, vectors = setup
    conn = _reader(path)
    assert ftsvec.matches(ftsvec.Index(conn), "pg harbour") == {"hackernews/story/1"}
    for store in (None, vectors):
        reply = sa.search_archive(conn, store, "pg harbour")
        top = reply["results"][0]
        assert top["id"] == "hackernews/story/1" and {h.lower() for h in top["highlights"]} == {"pg", "harbour"}


def test_scope_by_item_type(setup) -> None:
    path, _transport, vectors = setup
    conn = _reader(path)
    reply = sa.search_archive(conn, vectors, "beacon", item_type="comment")
    assert [r["id"] for r in reply["results"]] == ["hackernews/comment/2"]
    assert sa.search_archive(conn, vectors, "beacon", platform="reddit", item_type="comment")["results"] == []


def test_embed_pending_commits_before_it_compacts(setup) -> None:
    """The host's transaction fails after embed_pending: the edit it embedded must stay, or the
    old text comes back with its vector compacted away (and is paid for again)."""
    path, transport, vectors = setup
    writer = sqlite3.connect(path)
    edited = sa.Item("reddit", "post", "9", "Beacon rebuilt", "Entirely new words.", "keeper", "")
    sa.index_items(writer, "reddit", [edited], dirty=[("post", "9")])
    cov = sa.embed_pending(writer, vectors)
    assert isinstance(cov, ftsvec.Coverage) and cov.embedded == 1
    writer.rollback()
    assert ftsvec.Index(_reader(path)).coverage(vectors).vectored == 4
    calls = transport.calls
    again = sa.embed_pending(writer, vectors)  # remaps to the compacted epoch, embeds nothing
    assert isinstance(again, ftsvec.Coverage) and (again.vectored, again.embedded, transport.calls) == (4, 0, calls)


def test_outage_degrades_without_retrying(setup) -> None:
    path, transport, vectors = setup
    transport.status = 429
    before = transport.calls
    reply = sa.search_archive(_reader(path), vectors, "beacon")
    assert transport.calls == before + 1  # one attempt, no retry loop
    assert reply["note"] == "keyword results only (embedder-unavailable)"
    assert {r["matched_by"][0] for r in reply["results"]} == {"keyword"}


def test_refused_credentials_are_not_an_outage(setup) -> None:
    path, transport, vectors = setup
    transport.status = 401
    with pytest.raises(sa.EmbedderRefused):
        sa.search_archive(_reader(path), vectors, "beacon")


def test_rebuilding_one_platform_leaves_the_other(setup, tmp_path: Path) -> None:
    path, transport, vectors = setup
    writer = sqlite3.connect(path)
    with writer:
        sa.index_items(
            writer, "hackernews", [sa.Item("hackernews", "story", "3", "Fresh story", "Nothing about lights.")]
        )
        writer.execute("DELETE FROM catalog_keys WHERE platform = 'hackernews'")
        writer.execute("INSERT INTO catalog_keys VALUES ('hackernews', 'story', '3')")
    conn = _reader(path)
    assert ftsvec.matches(ftsvec.Index(conn), "harbour") == set()
    assert ftsvec.matches(ftsvec.Index(conn), "beacon") == {"reddit/post/9"}
    reply = sa.search_archive(conn, vectors, "fresh")
    assert reply["note"] == "1 items are not embedded yet; they can match by keyword only"
    transport.status = 503
    with writer:
        assert sa.embed_pending(writer, vectors) == "embedding paused: embedding endpoint unavailable (503)"
    transport.status = 200
    with writer:
        cov = sa.embed_pending(writer, vectors)
    assert isinstance(cov, ftsvec.Coverage) and (cov.docs, cov.vectored, cov.embedded) == (3, 3, 1)
    # The purged items' vectors are gone from the store after compaction.
    snap = vectors._snapshot()
    assert snap is not None and snap.matrix.shape[0] == 3


def _delete_catalog(path: Path) -> None:
    """stream-archiver's rebuild rule for a derived database: delete it (and its WAL files)."""
    for suffix in ("", "-wal", "-shm", "-journal"):
        Path(f"{path}{suffix}").unlink(missing_ok=True)


@pytest.mark.xfail(strict=True, reason="LIB-01 / ROADMAP NOW-2: the deleted index's holder stays registered")
def test_deleting_the_catalog_and_reingesting_keeps_embedding(setup, tmp_path: Path) -> None:
    """The host deletes search.db and re-ingests: every later embed_pending must still compact."""
    path, transport, vectors = setup
    _delete_catalog(path)
    _catalog(tmp_path, ITEMS)
    calls = transport.calls
    for _run in range(2):
        writer = sqlite3.connect(path)
        with writer:
            cov = sa.embed_pending(writer, vectors)
        assert isinstance(cov, ftsvec.Coverage) and (cov.docs, cov.vectored, cov.embedded) == (4, 4, 0)
        assert vectors.holders() == {ftsvec.Index(writer).holder}
        writer.close()
    assert transport.calls == calls  # the vectors outlived the catalog: nothing paid twice


@pytest.mark.xfail(strict=True, reason="ROADMAP NOW-2: the incremental path deletes and re-puts unchanged items")
def test_an_incremental_pass_over_unchanged_items_changes_nothing(setup) -> None:
    """Dirty keys whose items did not change keep their vectors and leave generation alone."""
    path, _transport, vectors = setup
    writer = sqlite3.connect(path)
    before = ftsvec.Index(writer).generation
    reddit = [i for i in ITEMS if i.platform == "reddit"]
    with writer:
        sa.index_items(writer, "reddit", reddit, dirty=[(i.item_type, i.item_id) for i in reddit])
    assert ftsvec.Index(writer).generation == before
    assert ftsvec.Index(_reader(path)).coverage(vectors).vectored == 4


def test_identity_ignores_the_endpoint_host() -> None:
    laptop = sa.HttpEmbedder(Transport(), model="bge-small", dims=384)
    homelab = sa.HttpEmbedder(Transport(), model="bge-small", dims=384)
    assert laptop.identity == homelab.identity == "openai-compatible|bge-small||384"
    assert np.asarray(Transport().bow.vector("x")).shape == (32,)


def test_the_example_runs_as_a_script() -> None:
    """``python examples/stream_archiver_search.py`` runs its demo end to end."""
    import subprocess

    out = subprocess.run([sys.executable, str(_PATH)], capture_output=True, text=True, check=True).stdout
    assert "embedded: Coverage(docs=3, vectored=3" in out
    assert '"id": "hn/story/9"' in out and '"matched_by": [' in out
