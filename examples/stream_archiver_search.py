"""A second consumer: semantic ``search_archive`` for stream-archiver, sketched without touching it.

The shapes follow stream-archiver's catalog (``common/src/stream_archiver_common/query.py``
at e616a4b): an item is keyed by ``(platform, item_type, item_id)`` and indexes four
fields (title, body, author, keywords); ``catalog_keys`` lists every item of a platform;
a rebuild purges one platform; an incremental pass replaces the dirty keys; readers open
the catalog ``mode=ro`` with ``row_factory = sqlite3.Row``.

What the sketch keeps from stream-archiver's rules:

* **No retry loops.** A 429 or 5xx from the embedding endpoint raises
  ``EmbedderUnavailable`` at once: search answers by keyword and says why, and
  ``embed_pending`` stops where it is (the next run resumes, embedding nothing twice).
  A 401 or 403 is not an outage. It raises ``EmbedderRefused`` for the operator, the
  way a platform's latch does.
* **Per-platform rebuilds.** ``purge_platform`` deletes the platform's docs by reading the
  host's own ``catalog_keys`` before the host purges them; nothing else is touched.

The space identity leaves out the endpoint's host: the same model served from a laptop
or a homelab is one space, so moving the endpoint re-embeds nothing.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

import ftsvec

#: ``post(path, payload) -> (status, body)``: stream-archiver's own HTTP client, injected.
Post = Callable[[str, dict[str, Any]], tuple[int, dict[str, Any]]]


@dataclass(frozen=True)
class Item:
    platform: str
    item_type: str
    item_id: str
    title: str = ""
    body: str = ""
    author: str = ""
    keywords: str = ""


class EmbedderRefused(Exception):
    """The endpoint refused the credentials (401/403). An operator has to look."""


class HttpEmbedder:
    """An OpenAI-compatible ``/embeddings`` client over the host's transport. Never retries."""

    def __init__(self, post: Post, *, model: str, dims: int, document_prefix: str = "", query_prefix: str = ""):
        self.post = post
        self.model, self.dims = model, dims
        self.prefixes = {"document": document_prefix, "query": query_prefix}
        self.identity = f"openai-compatible|{model}|{document_prefix}|{dims}"

    def embed(self, texts: Sequence[str], role: ftsvec.Role) -> np.ndarray:
        payload = {"model": self.model, "input": [self.prefixes[role] + t for t in texts], "dimensions": self.dims}
        try:
            status, body = self.post("/embeddings", payload)
        except OSError as exc:  # connection refused, timeout: an outage
            raise ftsvec.EmbedderUnavailable(str(exc)) from exc
        if status in (401, 403):
            raise EmbedderRefused(f"embedding endpoint refused credentials ({status})")
        if status == 429 or status >= 500:
            raise ftsvec.EmbedderUnavailable(f"embedding endpoint unavailable ({status})")
        if status != 200:
            raise RuntimeError(f"embedding endpoint answered {status}: {body}")
        return np.array([row["embedding"] for row in body["data"]], dtype=np.float32)


def doc_id(platform: str, item_type: str, item_id: str) -> str:
    return f"{platform}/{item_type}/{item_id}"


def units_of(item: Item) -> list[ftsvec.Unit]:
    """Every indexed field is searchable by keyword; author and keywords are not embedded."""
    units = [ftsvec.Unit("title", item.title)] if item.title else []
    paragraphs = [p.strip() for p in item.body.split("\n\n") if p.strip()]
    units += [ftsvec.Unit(f"body/{i}", p) for i, p in enumerate(paragraphs)]
    if item.author:
        units.append(ftsvec.Unit("author", item.author))
    if item.keywords:
        units.append(ftsvec.Unit("keywords", item.keywords))
    return units


def put_item(ix: ftsvec.Index, item: Item) -> None:
    units = units_of(item)
    prose = [u for u in units if u.anchor == "title" or u.anchor.startswith("body/")]
    ix.put(doc_id(item.platform, item.item_type, item.item_id), units, ftsvec.window(prose))


def purge_platform(conn: sqlite3.Connection, platform: str) -> int:
    """Delete one platform's docs, found through the host's catalog_keys (call before the host purges)."""
    ix = ftsvec.Index(conn)
    keys = conn.execute("SELECT item_type, item_id FROM catalog_keys WHERE platform = ?", (platform,)).fetchall()
    for item_type, item_id in keys:
        ix.delete(doc_id(platform, item_type, item_id))
    return len(keys)


def index_items(
    conn: sqlite3.Connection, platform: str, items: Iterable[Item], *, dirty: Iterable[tuple[str, str]] | None = None
) -> None:
    """Runs inside index_platform's catalog transaction. ``dirty=None`` is a rebuild."""
    ix = ftsvec.Index.ensure_schema(conn)
    if dirty is None:
        purge_platform(conn, platform)
    else:
        for item_type, item_id in dirty:
            ix.delete(doc_id(platform, item_type, item_id))
    for item in items:
        put_item(ix, item)


def store(root: Path, embedder: HttpEmbedder) -> ftsvec.VectorStore:
    return ftsvec.VectorStore(root / "vectors", embedder)


def embed_pending(conn: sqlite3.Connection, vectors: ftsvec.VectorStore) -> ftsvec.Coverage | str:
    """End of ``./stream ingest``: embed what is new. An outage leaves the rest for the next run."""
    try:
        coverage = ftsvec.Index(conn).embed_missing(vectors)
    except ftsvec.EmbedderUnavailable as exc:
        return f"embedding paused: {exc}"
    vectors.compact(ftsvec.Index(conn))  # drop vectors of edited or purged items
    return coverage


def search_archive(
    conn: sqlite3.Connection,
    vectors: ftsvec.VectorStore | None,
    query: str,
    *,
    platform: str | None = None,
    limit: int = 20,
) -> dict[str, Any]:
    """The MCP tool's reply: hits plus a plain statement of what the list could not cover."""
    scope = None
    if platform is not None:
        keys = conn.execute("SELECT item_type, item_id FROM catalog_keys WHERE platform = ?", (platform,))
        scope = {doc_id(platform, t, i) for t, i in keys}
    hits, rem = ftsvec.search(ftsvec.Index(conn), query, n=limit, scope=scope, store=vectors, fusion="rrf")
    note = None
    if rem.engine == "keyword" and rem.reason != "no-store":
        note = f"keyword results only ({rem.reason})"
    elif rem.unvectored:
        note = f"{rem.unvectored} items are not embedded yet; they can match by keyword only"
    return {
        "results": [
            {
                "id": h.doc,
                "field": h.anchor.split("/")[0],
                "snippet": h.text,
                "highlights": [h.text[a:b] for a, b in h.marks],
                "matched_by": sorted(h.via),
            }
            for h in hits
        ],
        "note": note,
    }


def _demo_post(path: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """A stand-in endpoint: hashed bag-of-words vectors, so the demo needs no network or model."""
    import hashlib
    import re

    rows = []
    for text in payload["input"]:
        vec = np.zeros(payload["dimensions"], dtype=np.float32)
        for word in re.findall(r"\w+", text.lower()):
            vec[int.from_bytes(hashlib.sha256(word.encode()).digest()[:4], "little") % len(vec)] += 1.0
        rows.append({"embedding": (vec if vec.any() else vec + 1.0).tolist()})
    return 200, {"data": rows}


def main() -> None:
    """Index two platforms into a throwaway catalog, embed, and search it."""
    import json
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        conn = sqlite3.connect(root / "search.db")
        conn.execute("CREATE TABLE catalog_keys (platform TEXT, item_type TEXT, item_id TEXT)")
        items = [
            Item("bsky", "post", "1", body="Lanterns over the harbour tonight", author="ana"),
            Item("bsky", "post", "2", body="Rust borrow checker rant", keywords="rust"),
            Item("hn", "story", "9", title="A history of harbour lighthouses", body="Lighthouses and lanterns."),
        ]
        conn.executemany(
            "INSERT INTO catalog_keys VALUES (?, ?, ?)", [(i.platform, i.item_type, i.item_id) for i in items]
        )
        for platform in ("bsky", "hn"):
            index_items(conn, platform, [i for i in items if i.platform == platform])
        vectors = store(root, HttpEmbedder(_demo_post, model="demo", dims=64))
        print("embedded:", embed_pending(conn, vectors))
        conn.commit()
        print(json.dumps(search_archive(conn, vectors, "harbour lanterns"), indent=2))
        print(json.dumps(search_archive(conn, vectors, "lanterns", platform="hn"), indent=2))
        conn.close()


if __name__ == "__main__":
    main()
