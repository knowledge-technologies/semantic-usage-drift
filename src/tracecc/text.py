"""Text normalization and span helpers."""

import re
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass

WORD_PATTERN = re.compile(r"\S+")


@dataclass(frozen=True)
class TextSpan:
    """A character span in a source text."""

    start: int
    end: int


@dataclass(frozen=True)
class ContextSlice:
    """A context substring and the target span inside that substring."""

    text: str
    target_span: TextSpan


def normalize_for_match(text: str) -> str:
    """Normalize text for exact phase-one matching."""
    return unicodedata.normalize("NFKC", text).casefold()


def build_term_pattern(term: str) -> re.Pattern[str]:
    """Build a casefolded exact term pattern with flexible whitespace."""
    normalized = normalize_for_match(term).strip()
    escaped_parts = [re.escape(part) for part in normalized.split()]
    if not escaped_parts:
        raise ValueError("Target term must not be empty")
    return re.compile(r"\b" + r"\s+".join(escaped_parts) + r"\b")


def iter_term_spans(text: str, term: str) -> Iterator[TextSpan]:
    """Yield source character spans for exact normalized target matches."""
    normalized_text = normalize_for_match(text)
    pattern = build_term_pattern(term)
    for match in pattern.finditer(normalized_text):
        yield TextSpan(match.start(), match.end())


def context_window(text: str, span: TextSpan, *, token_radius: int = 64) -> str:
    """Return a token-radius context window around a character span."""
    return context_slice(text, span, token_radius=token_radius).text


def context_slice(text: str, span: TextSpan, *, token_radius: int = 64) -> ContextSlice:
    """Return a token-radius context slice with a span relative to the slice."""
    tokens = list(WORD_PATTERN.finditer(text))
    if not tokens:
        return ContextSlice(text=text, target_span=span)

    overlapping = [
        index
        for index, token in enumerate(tokens)
        if token.start() < span.end and token.end() > span.start
    ]
    if not overlapping:
        start = max(span.start - 256, 0)
        end = min(span.end + 256, len(text))
        return ContextSlice(
            text=text[start:end],
            target_span=TextSpan(span.start - start, span.end - start),
        )

    start_index = max(overlapping[0] - token_radius, 0)
    end_index = min(overlapping[-1] + token_radius + 1, len(tokens))
    start = tokens[start_index].start()
    end = tokens[end_index - 1].end()
    return ContextSlice(
        text=text[start:end],
        target_span=TextSpan(span.start - start, span.end - start),
    )
