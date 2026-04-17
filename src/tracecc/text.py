"""Text normalization and span helpers."""

import re
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass

WORD_PATTERN = re.compile(r"\S+")
ARTIFACT_CHARS = frozenset("^_#|■®")
MAX_REPEATED_CHAR_PATTERN = re.compile(r"(.)\1{5,}")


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


def symbol_ratio(text: str) -> float:
    """Return the share of non-alphanumeric, non-whitespace characters."""
    if not text:
        return 0.0
    symbols = sum(1 for character in text if not character.isalnum() and not character.isspace())
    return symbols / len(text)


def artifact_char_ratio(text: str) -> float:
    """Return the share of known OCR image-artifact characters."""
    if not text:
        return 0.0
    artifacts = sum(1 for character in text if character in ARTIFACT_CHARS)
    return artifacts / len(text)


def alpha_ratio(text: str) -> float:
    """Return the share of alphabetic characters."""
    if not text:
        return 0.0
    alpha = sum(1 for character in text if character.isalpha())
    return alpha / len(text)


def is_ocr_noise_token(token: str) -> bool:
    """Return whether a token is unlikely to be natural text."""
    if len(token) < 2:
        return False
    if MAX_REPEATED_CHAR_PATTERN.search(token):
        return True
    if artifact_char_ratio(token) >= 0.2:
        return True
    if len(token) >= 8 and symbol_ratio(token) >= 0.3:
        return True
    return len(token) >= 12 and alpha_ratio(token) < 0.45


def is_suspicious_ocr_token(token: str) -> bool:
    """Return whether a token contributes to a broader OCR-artifact run."""
    if is_ocr_noise_token(token):
        return True
    if any(character in ARTIFACT_CHARS for character in token):
        return True
    return len(token) >= 2 and symbol_ratio(token) >= 0.5


def ocr_noise_ranges(
    text: str,
    *,
    min_run_tokens: int = 3,
    clean_tolerance: int = 1,
) -> list[tuple[int, int]]:
    """Return character ranges that look like OCR output from images rather than text."""
    tokens = list(WORD_PATTERN.finditer(text))
    if not tokens:
        return []

    masked_ranges: list[tuple[int, int]] = []
    for token in tokens:
        if is_ocr_noise_token(token.group()):
            masked_ranges.append(token.span())

    run_start: int | None = None
    last_suspicious: int | None = None
    clean_count = 0
    for index, token in enumerate(tokens):
        if is_suspicious_ocr_token(token.group()):
            if run_start is None:
                run_start = index
            last_suspicious = index
            clean_count = 0
            continue

        if run_start is not None:
            clean_count += 1
        if run_start is not None and clean_count > clean_tolerance:
            if last_suspicious is not None and last_suspicious - run_start + 1 >= min_run_tokens:
                masked_ranges.append((tokens[run_start].start(), tokens[last_suspicious].end()))
            run_start = None
            last_suspicious = None
            clean_count = 0

    if (
        run_start is not None
        and last_suspicious is not None
        and last_suspicious - run_start + 1 >= min_run_tokens
    ):
        masked_ranges.append((tokens[run_start].start(), tokens[last_suspicious].end()))

    return merge_ranges(masked_ranges)


def mask_span(text: str, start: int, end: int) -> str:
    """Replace one source span with spaces while preserving string length."""
    return text[:start] + (" " * (end - start)) + text[end:]


def mask_ocr_noise(text: str, *, min_run_tokens: int = 3, clean_tolerance: int = 1) -> str:
    """Mask spans that look like OCR output from images while preserving length."""
    masked_ranges = ocr_noise_ranges(
        text,
        min_run_tokens=min_run_tokens,
        clean_tolerance=clean_tolerance,
    )
    if not masked_ranges:
        return text
    characters = list(text)
    for start, end in masked_ranges:
        characters[start:end] = " " * (end - start)
    return "".join(characters)


def delete_ocr_noise(text: str, *, min_run_tokens: int = 3, clean_tolerance: int = 1) -> str:
    """Delete spans that look like OCR output from images."""
    ranges = ocr_noise_ranges(
        text,
        min_run_tokens=min_run_tokens,
        clean_tolerance=clean_tolerance,
    )
    if not ranges:
        return text

    parts: list[str] = []
    cursor = 0
    for start, end in ranges:
        parts.append(text[cursor:start])
        cursor = end
    parts.append(text[cursor:])
    return re.sub(r"[ \t]{2,}", " ", "".join(parts))


def merge_ranges(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge overlapping character ranges."""
    if not ranges:
        return []
    ordered = sorted(ranges)
    merged = [ordered[0]]
    for start, end in ordered[1:]:
        previous_start, previous_end = merged[-1]
        if start <= previous_end:
            merged[-1] = (previous_start, max(previous_end, end))
        else:
            merged.append((start, end))
    return merged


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
