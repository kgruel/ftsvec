"""The two hash preimages of the durable vector store.

Both carry a domain label and a version and neither carries the library's name:
the name is a working name, and these bytes outlive it. Changing either label
re-keys every stored vector, so it is a format change that ships a converter.
"""

from __future__ import annotations

import base64
import hashlib

SPACE_LABEL = b"vecstore/space/v1\0"
CHUNK_LABEL = b"vecstore/chunk/v1\0"


def space_id(identity: str) -> str:
    """The directory name of one vector space: 26 base32 characters of its identity's hash."""
    digest = hashlib.sha256(SPACE_LABEL + identity.encode("utf-8")).digest()
    return base64.b32encode(digest).decode("ascii").lower()[:26]


def chunk_key(text: str) -> bytes:
    """The 32-byte store key of one chunk text."""
    return hashlib.sha256(CHUNK_LABEL + text.encode("utf-8")).digest()
