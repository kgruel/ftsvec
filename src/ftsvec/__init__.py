"""Keyword (SQLite FTS5) and vector search over one application's documents.

``ftsvec`` is a working name; see the README.
"""

from ftsvec.index import Index, SchemaMismatch, drop
from ftsvec.query import parse_query
from ftsvec.search import match_units, matches, search
from ftsvec.store import VectorStore
from ftsvec.types import (
    Chunk,
    CompactionContention,
    Coverage,
    Embedder,
    EmbedderUnavailable,
    Fusion,
    Hit,
    Remainder,
    Role,
    Unit,
)
from ftsvec.vectors import DocVectors, doc_vectors
from ftsvec.window import window

__all__ = [
    "Chunk",
    "CompactionContention",
    "Coverage",
    "DocVectors",
    "Embedder",
    "EmbedderUnavailable",
    "Fusion",
    "Hit",
    "Index",
    "Remainder",
    "Role",
    "SchemaMismatch",
    "Unit",
    "VectorStore",
    "doc_vectors",
    "drop",
    "match_units",
    "matches",
    "parse_query",
    "search",
    "window",
]
