"""The query grammar: one total function from any string to an FTS5 MATCH expression.

Grammar: ``word | word* | "phrase" | "phrase"*`` where ``word`` is ``\\w+``.
Everything else is a separator. Every term is emitted quoted, so FTS5 operators
(``OR``, ``NOT``, ``NEAR``), column filters, carets and NUL can only ever be
searched for, never interpreted. A ``"`` with no closing partner is a separator.
"""

from __future__ import annotations

import re

_TOKEN = re.compile(r'"([^"]*)"(\*?)|(\w+)(\*?)')
_WORD = re.compile(r"\w+")


def terms(q: str) -> list[str]:
    """The quoted FTS5 terms of ``q``, in order (empty when it has no word)."""
    out: list[str] = []
    for m in _TOKEN.finditer(q):
        inner, phrase_star, word, word_star = m.groups()
        if word is not None:
            out.append(f'"{word}"' + ("*" if word_star else ""))
            continue
        words = _WORD.findall(inner)
        if words:
            out.append('"' + " ".join(words) + '"' + ("*" if phrase_star else ""))
    return out


def parse_query(q: str) -> str | None:
    """The AND form of ``q`` as an FTS5 MATCH expression, or None when ``q`` has no word.

    Never raises, and every string it returns is accepted by FTS5. A caller uses
    the None as its empty-query guard.
    """
    t = terms(q)
    return " ".join(t) if t else None


def any_form(q: str) -> str | None:
    """The OR form of ``q`` (the recall fallback), or None when ``q`` has no word."""
    t = terms(q)
    return " OR ".join(t) if t else None


def phrase(text: str) -> str | None:
    """``text`` as one literal FTS5 phrase, or None when it has no word."""
    words = _WORD.findall(text)
    return '"' + " ".join(words) + '"' if words else None
