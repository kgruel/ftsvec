"""The query grammar, including the total-grammar law and review fix 7 (``"word"*``)."""

from __future__ import annotations

import random
import sqlite3

import pytest

from ftsvec import parse_query
from ftsvec.query import any_form, phrase, terms


@pytest.mark.parametrize(
    ("q", "expected"),
    [
        ("hello", '"hello"'),
        ("hello world", '"hello" "world"'),
        ("auth*", '"auth"*'),
        ('"exact phrase"', '"exact phrase"'),
        ('"wor"*', '"wor"*'),  # review fix 7: ui/sieve sends "word"* (ui/lib/corpus.ts:285)
        ('"two wor"*', '"two wor"*'),
        ("a OR b", '"a" "OR" "b"'),
        ("NOT x NEAR(y)", '"NOT" "x" "NEAR" "y"'),
        ("title:foo ^bar", '"title" "foo" "bar"'),
        ('unterminated "quote here', '"unterminated" "quote" "here"'),
        ('"" "!!" x', '"x"'),
        ("foo**", '"foo"*'),
        ("foo_bar", '"foo_bar"'),
        ("naïve café", '"naïve" "café"'),
    ],
)
def test_parse(q: str, expected: str) -> None:
    assert parse_query(q) == expected


@pytest.mark.parametrize("q", ["", "   ", "!!!", '""', "*", "\0", '"*"'])
def test_no_word_is_none(q: str) -> None:
    assert parse_query(q) is None
    assert any_form(q) is None


def test_or_form() -> None:
    assert any_form('a "b c" d*') == '"a" OR "b c" OR "d"*'
    assert terms("x y") == ['"x"', '"y"']


def test_phrase_is_one_literal() -> None:
    assert phrase('say "hi" now') == '"say hi now"'
    assert phrase("...") is None


def _fts() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE VIRTUAL TABLE t USING fts5(x, tokenize='porter unicode61 remove_diacritics 2')")
    conn.execute("INSERT INTO t VALUES ('hello world of words with \"quotes\" and NEAR operators')")
    return conn


ADVERSARIAL = [
    '"',
    '""',
    '"""',
    '"a',
    'a"',
    "*",
    "**",
    "a**b",
    '"a"*"b"*',
    "NEAR(a b, 2)",
    "a NOT b",
    "a OR",
    "OR",
    "AND AND",
    "(",
    ")",
    "{a b}:c",
    "col:val",
    "^start",
    "a + b",
    "\0",
    "a\0b",
    '"\0"',
    "\x01\x02",
    "�",
    "\U0001f600 emoji",
    "x" * 10_000,
    " ".join(["w"] * 2000),
    "_",
    "__init__",
    "'single'",
    "a-b-c",
    "-a",
    "́",  # a lone combining mark
    "é",
    "ＡＢ",  # fullwidth letters
    "١٢٣",  # arabic-indic digits
]

_ALPHABET = ['"', "*", " ", "a", "b", "OR", "NOT", "NEAR", "(", ")", ":", "^", "-", "+", "\0", "_", "é", "́", "1", "\n"]


def _fuzz(seed: int, count: int) -> list[str]:
    rng = random.Random(seed)
    return ["".join(rng.choice(_ALPHABET) for _ in range(rng.randint(0, 12))) for _ in range(count)]


def _accepted(conn: sqlite3.Connection, q: str) -> None:
    for form in (parse_query(q), any_form(q), phrase(q)):
        if form is not None:
            conn.execute("SELECT count(*) FROM t WHERE t MATCH ?", (form,)).fetchone()


@pytest.mark.parametrize("q", ADVERSARIAL)
def test_total_grammar_adversarial(q: str) -> None:
    """Law: for every string the parser returns None or a MATCH that FTS5 accepts, and never raises."""
    _accepted(_fts(), q)


def test_total_grammar_fuzzed() -> None:
    """The same law over 20,000 seeded random strings (Hypothesis is not installable offline for 3.12)."""
    conn = _fts()
    for q in _fuzz(7, 20_000):
        _accepted(conn, q)


def test_prefix_token_matches_while_typing() -> None:
    conn = _fts()
    assert conn.execute("SELECT count(*) FROM t WHERE t MATCH ?", (parse_query('"wor"*'),)).fetchone()[0] == 1
    assert conn.execute("SELECT count(*) FROM t WHERE t MATCH ?", (parse_query('"wor"'),)).fetchone()[0] == 0
