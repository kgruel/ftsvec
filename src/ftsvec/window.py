"""``window()``: group units into token-bounded chunks. A helper, not policy.

Everything below the ``window`` function is lifted verbatim from siftd
``src/siftd/embeddings/chunker.py`` at 692be278 (``estimate_tokens``,
``chunk_text``, ``_split_with_overlap``, ``_split_words``, ``_split_sentences``,
``_window_exchanges``) so that siftd's adoption can diff it. ``window`` adapts it:
each unit plays the part of one exchange, and its anchor the part of its event id.
"""

from __future__ import annotations

from collections.abc import Sequence

from ftsvec.types import Chunk, Unit


def window(units: Sequence[Unit], *, target: int = 256, max: int = 384, overlap: int = 25) -> list[Chunk]:
    """Accumulate ``units`` into chunks of about ``target`` estimated tokens.

    A unit of at most ``max`` estimated tokens is never split. A longer one is split at
    sentence then word boundaries with ``overlap`` tokens of carry-over; each piece names
    that unit's anchor. ``max`` bounds the units left whole, not the pieces: sentences
    carried over onto a sentence just under ``max`` make a longer piece. A chunk's
    anchors are its units' anchors in order, each once. A unit that is empty or only
    whitespace has nothing to embed and is skipped (siftd skips empty exchanges).
    """
    exchanges = [{"text": u.text, "prompt_id": u.anchor, "event_ids": [u.anchor]} for u in units if u.text.strip()]
    return [
        Chunk(text=text, anchors=tuple(dict.fromkeys(ids)))
        for text, _tokens, ids in _window_exchanges(exchanges, target, max, overlap)
    ]


# fmt: off
# --- lifted verbatim from siftd src/siftd/embeddings/chunker.py at 692be278 ---
# Characters per token — the standard English heuristic (~4 chars/token). Deliberately
# an estimate: the real tokenizer lives in the backend, and every backend's true count
# differs, so the safety margins (target vs max) absorb the estimator's error.
_CHARS_PER_TOKEN = 4


def estimate_tokens(text: str) -> int:
    """Estimate a text's token count from its length (ceil of chars / 4)."""
    n = len(text)
    if n == 0:
        return 0
    return (n + _CHARS_PER_TOKEN - 1) // _CHARS_PER_TOKEN


# --- Low-level: split a single text into token-bounded chunks ---


def chunk_text(
    text: str,
    *,
    target_tokens: int = 256,
    max_tokens: int = 512,
    overlap_tokens: int = 25,
) -> list[str]:
    """Split text into estimator-token-bounded chunks with overlap.

    - If text fits within target_tokens, returns it as-is.
    - Otherwise splits at sentence/word boundaries aiming for target_tokens,
      never exceeding max_tokens, with overlap_tokens of context between chunks.
    """
    text = text.strip()
    if not text:
        return []

    if estimate_tokens(text) <= target_tokens:
        return [text]

    return _split_with_overlap(text, target_tokens, max_tokens, overlap_tokens)


def _split_with_overlap(
    text: str,
    target_tokens: int,
    max_tokens: int,
    overlap_tokens: int,
) -> list[str]:
    """Split text into overlapping chunks at sentence/word boundaries."""
    # Split into sentences first, fall back to words
    sentences = _split_sentences(text)

    chunks: list[str] = []
    current_parts: list[str] = []
    current_tokens = 0

    for sentence in sentences:
        sent_tokens = estimate_tokens(sentence)

        # If a single sentence exceeds max, split it by words
        if sent_tokens > max_tokens:
            # Flush current buffer
            if current_parts:
                chunks.append(" ".join(current_parts))
                current_parts = []
                current_tokens = 0
            # Split long sentence by words
            word_chunks = _split_words(sentence, target_tokens, max_tokens, overlap_tokens)
            chunks.extend(word_chunks)
            continue

        # Would adding this sentence exceed target?
        if current_tokens + sent_tokens > target_tokens and current_parts:
            chunk_text_str = " ".join(current_parts)
            chunks.append(chunk_text_str)

            # Overlap: keep trailing sentences that fit within overlap_tokens
            overlap_parts: list[str] = []
            overlap_count = 0
            for part in reversed(current_parts):
                part_tokens = estimate_tokens(part)
                if overlap_count + part_tokens > overlap_tokens:
                    break
                overlap_parts.insert(0, part)
                overlap_count += part_tokens

            current_parts = overlap_parts + [sentence]
            current_tokens = overlap_count + sent_tokens
        else:
            current_parts.append(sentence)
            current_tokens += sent_tokens

    if current_parts:
        chunks.append(" ".join(current_parts))

    return chunks


def _split_words(
    text: str,
    target_tokens: int,
    max_tokens: int,
    overlap_tokens: int,
) -> list[str]:
    """Split text by words into estimator-token-bounded chunks."""
    words = text.split()
    chunks: list[str] = []
    current_words: list[str] = []
    current_tokens = 0

    for word in words:
        word_tokens = estimate_tokens(word)
        if current_tokens + word_tokens > target_tokens and current_words:
            chunks.append(" ".join(current_words))

            # Overlap
            overlap_words: list[str] = []
            overlap_count = 0
            for w in reversed(current_words):
                wt = estimate_tokens(w)
                if overlap_count + wt > overlap_tokens:
                    break
                overlap_words.insert(0, w)
                overlap_count += wt

            current_words = overlap_words + [word]
            current_tokens = overlap_count + word_tokens
        else:
            current_words.append(word)
            current_tokens += word_tokens

    if current_words:
        chunks.append(" ".join(current_words))

    return chunks


def _split_sentences(text: str) -> list[str]:
    """Naive sentence splitting on period/newline boundaries."""
    import re
    # Split on sentence-ending punctuation followed by space, or newlines
    parts = re.split(r'(?<=[.!?])\s+|\n+', text)
    return [p.strip() for p in parts if p.strip()]



def _window_exchanges(
    exchanges: list[dict],
    target_tokens: int,
    max_tokens: int,
    overlap_tokens: int,
) -> list[tuple[str, int, list[str]]]:
    """Accumulate exchanges into estimator-token-bounded windows.

    Returns list of (text, token_count, event_ids) tuples, where event_ids are
    all constituent event ids (each exchange's prompt id followed by its response
    ids), prompt-first so the turn anchor stays source_ids[0].
    """
    windows: list[tuple[str, int, list[str]]] = []
    current_parts: list[str] = []
    current_ids: list[str] = []
    current_tokens = 0

    for exchange in exchanges:
        text = exchange["text"]
        # Prompt id first (turn anchor), response ids follow; older callers that
        # only carried prompt_id degrade to a one-element list.
        event_ids = exchange.get("event_ids") or ([exchange["prompt_id"]] if exchange["prompt_id"] else [])
        token_count = estimate_tokens(text)

        # If single exchange exceeds max, split it
        if token_count > max_tokens:
            # Flush current window
            if current_parts:
                window_text = "\n\n".join(current_parts)
                windows.append((window_text, estimate_tokens(window_text), current_ids))
                current_parts = []
                current_ids = []
                current_tokens = 0

            # Split the oversized exchange — all sub-chunks reference the same events
            sub_chunks = chunk_text(
                text,
                target_tokens=target_tokens,
                max_tokens=max_tokens,
                overlap_tokens=overlap_tokens,
            )
            for sc in sub_chunks:
                windows.append((sc, estimate_tokens(sc), list(event_ids)))
            continue

        # Would adding this exchange exceed target?
        if current_tokens + token_count > target_tokens and current_parts:
            window_text = "\n\n".join(current_parts)
            windows.append((window_text, estimate_tokens(window_text), current_ids))
            current_parts = []
            current_ids = []
            current_tokens = 0

        current_parts.append(text)
        current_ids.extend(event_ids)
        current_tokens += token_count

    # Flush remaining
    if current_parts:
        window_text = "\n\n".join(current_parts)
        windows.append((window_text, estimate_tokens(window_text), current_ids))

    return windows
# --- end of lift ---
# fmt: on
