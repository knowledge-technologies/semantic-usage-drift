"""Text normalization and span helpers."""

import re
import unicodedata
from bisect import bisect_right
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import overload

WORD_PATTERN = re.compile(r"\S+")
ARTIFACT_CHARS = frozenset("^_#|■®")
MAX_REPEATED_CHAR_PATTERN = re.compile(r"(.)\1{5,}")
CAMEL_ALNUM_PATTERN = re.compile(r"(?=.*[A-Z])(?=.*[a-z])(?=.*[0-9A-Za-z])^[0-9A-Za-z]+$")
SUSPICIOUS_TOKEN_LENGTH = 20
EDGE_PUNCTUATION = "\"'\u201c\u201d\u2018\u2019\u201e\u201f\u201a\u201b()[]{}"
EDGE_WORD_PUNCTUATION = EDGE_PUNCTUATION + ".,;:!?"
WORD_INTERNAL_PUNCTUATION = "-_'\u2019"
LEXICAL_INTERNAL_PUNCTUATION = "-'\u2019"
CLEANUP_TRANSLATION = str.maketrans(
    {
        "\u00a0": " ",
        "\u202f": " ",
        "\u2007": " ",
        "\ufeff": " ",
        "\u2028": " ",
        "\u2029": " ",
        "\u3000": " ",
        "\u00ad": "",
    }
)
SOUTH_SLAVIC_HTML_ENTITIES = {
    "&ccaron;": "č",
    "&Ccaron;": "Č",
    "&cacute;": "ć",
    "&Cacute;": "Ć",
    "&scaron;": "š",
    "&Scaron;": "Š",
    "&zcaron;": "ž",
    "&Zcaron;": "Ž",
    "&dstrok;": "đ",
    "&Dstrok;": "Đ",
}
HTML_ENTITY_REPLACEMENTS = {
    **SOUTH_SLAVIC_HTML_ENTITIES,
    **{
        f"&amp;{entity[1:]}": replacement
        for entity, replacement in SOUTH_SLAVIC_HTML_ENTITIES.items()
    },
}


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


@dataclass(frozen=True)
class _SparseSourceOffsets(Sequence[int]):
    """Map normalized positions using only changes in the source offset shift."""

    length: int
    positions: tuple[int, ...]
    shifts: tuple[int, ...]

    def __len__(self) -> int:
        return self.length

    @overload
    def __getitem__(self, index: int) -> int: ...

    @overload
    def __getitem__(self, index: slice) -> Sequence[int]: ...

    def __getitem__(self, index: int | slice) -> int | Sequence[int]:
        if isinstance(index, slice):
            return [self[position] for position in range(*index.indices(self.length))]
        if index < 0:
            index += self.length
        if index < 0 or index >= self.length:
            raise IndexError("source offset index out of range")
        return index + self.shifts[bisect_right(self.positions, index) - 1]


def normalize_for_match_with_offsets(text: str) -> tuple[str, Sequence[int]]:
    """Normalize text with a compact map from normalized to source positions."""
    if unicodedata.is_normalized("NFKC", text):
        folded = text.casefold()
        # Casefolding never contracts a character, so equal lengths imply that
        # every source character still occupies exactly one output position.
        if len(folded) == len(text):
            return folded, range(len(text))

    normalized_parts: list[str] = []
    positions: list[int] = []
    shifts: list[int] = []
    normalized_offset = 0
    for source_offset, char in enumerate(text):
        normalized = normalize_for_match(char)
        normalized_parts.append(normalized)
        if normalized:
            shift = source_offset - normalized_offset
            if not shifts or shift != shifts[-1]:
                positions.append(normalized_offset)
                shifts.append(shift)
            for extra_offset in range(1, len(normalized)):
                positions.append(normalized_offset + extra_offset)
                shifts.append(shift - extra_offset)
        normalized_offset += len(normalized)
    source_offsets: Sequence[int] = (
        range(normalized_offset)
        if not shifts or shifts == [0]
        else _SparseSourceOffsets(normalized_offset, tuple(positions), tuple(shifts))
    )
    return "".join(normalized_parts), source_offsets


def normalized_span_to_source_span(
    source_offsets: Sequence[int],
    start: int,
    end: int,
) -> TextSpan:
    """Convert a normalized-text span to a source-text span."""
    if start < 0 or end <= start or end > len(source_offsets):
        raise ValueError("normalized span is outside the source offset map")
    return TextSpan(source_offsets[start], source_offsets[end - 1] + 1)


def normalize_for_cleanup(text: str) -> str:
    """Normalize scraped/OCR text before cleanup and indexing."""
    normalized = unicodedata.normalize("NFKC", text).translate(CLEANUP_TRANSLATION)
    for entity, replacement in sorted(
        HTML_ENTITY_REPLACEMENTS.items(),
        key=lambda item: len(item[0]),
        reverse=True,
    ):
        normalized = normalized.replace(entity, replacement)
    normalized = re.sub(r"(?<=[^\W\d_]),(?=[^\W\d_])", ", ", normalized)
    return re.sub(r"[ \t]{2,}", " ", normalized).strip()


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


def is_word_with_trailing_ellipsis(token: str) -> bool:
    """Return whether a token is a normal word followed by an ellipsis."""
    stripped = token.strip()
    without_dots = stripped.rstrip(".")
    if len(stripped) - len(without_dots) < 3:
        return False
    core = without_dots.strip(EDGE_PUNCTUATION)
    if not core or not any(character.isalpha() for character in core):
        return False
    return all(
        character.isalnum() or character in WORD_INTERNAL_PUNCTUATION
        for character in core
    )


def is_lexical_word_token(token: str) -> bool:
    """Return whether a token looks like a real word, including hyphenated words."""
    stripped = token.strip(EDGE_WORD_PUNCTUATION)
    if not stripped or not any(character.isalpha() for character in stripped):
        return False
    return all(
        character.isalpha() or character in LEXICAL_INTERNAL_PUNCTUATION
        for character in stripped
    )


def is_stable_text_token(token: str) -> bool:
    """Return whether a token can anchor the start of normal text."""
    stripped = token.strip(EDGE_WORD_PUNCTUATION)
    segments = [segment for segment in re.split(r"[-'\u2019]", stripped) if segment]
    return (
        len(stripped) >= 4
        and all(len(segment) >= 2 for segment in segments)
        and is_lexical_word_token(stripped)
        and symbol_ratio(stripped) <= 0.15
    )


def is_prefix_junk_token(token: str) -> bool:
    """Return whether a token contributes to a noisy OCR preamble."""
    stripped = token.strip()
    if not stripped:
        return False
    if is_suspicious_ocr_token(stripped):
        return True
    if len(stripped) <= 2:
        return True
    if symbol_ratio(stripped) >= 0.25:
        return True
    return len(stripped) <= 3 and alpha_ratio(stripped) > 0.0


def leading_ocr_noise_range(
    text: str,
    *,
    stable_run_tokens: int = 3,
    min_prefix_chars: int = 120,
    min_prefix_tokens: int = 20,
    min_junk_ratio: float = 0.65,
) -> tuple[int, int] | None:
    """Return a leading OCR-artifact range before the first stable text run."""
    tokens = list(WORD_PATTERN.finditer(text))
    if len(tokens) < min_prefix_tokens + stable_run_tokens:
        return None

    for index in range(0, len(tokens) - stable_run_tokens + 1):
        candidate = tokens[index : index + stable_run_tokens]
        if not all(is_stable_text_token(token.group()) for token in candidate):
            continue

        prefix = tokens[:index]
        if len(prefix) < min_prefix_tokens:
            continue
        prefix_end = tokens[index].start()
        if prefix_end < min_prefix_chars:
            continue

        junk_tokens = sum(1 for token in prefix if is_prefix_junk_token(token.group()))
        if junk_tokens / len(prefix) >= min_junk_ratio:
            return (0, prefix_end)

    return None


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
    if is_word_with_trailing_ellipsis(token):
        return False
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


def uppercase_ratio(text: str) -> float:
    """Return the share of uppercase letters among alphabetic characters."""
    letters = [character for character in text if character.isalpha()]
    if not letters:
        return 0.0
    uppercase = sum(1 for character in letters if character.isupper())
    return uppercase / len(letters)


def digit_ratio(text: str) -> float:
    """Return the share of digit characters."""
    if not text:
        return 0.0
    digits = sum(1 for character in text if character.isdigit())
    return digits / len(text)


def is_second_pass_ocr_token(token: str) -> bool:
    """Return whether one leftover OCR token should be deleted in a moderate pass."""
    stripped = token.strip()
    if len(stripped) < 8:
        return False
    if len(stripped) >= SUSPICIOUS_TOKEN_LENGTH and not is_lexical_word_token(stripped):
        return True
    if is_ocr_noise_token(stripped):
        return True
    if len(stripped) >= 10 and CAMEL_ALNUM_PATTERN.match(stripped):
        upper_ratio = uppercase_ratio(stripped)
        if upper_ratio >= 0.55 and (digit_ratio(stripped) > 0.0 or len(stripped) >= 14):
            return True
    return len(stripped) >= 12 and symbol_ratio(stripped) >= 0.2


def second_pass_ocr_noise_ranges(text: str) -> list[tuple[int, int]]:
    """Return moderate second-pass OCR ranges without deleting whole articles."""
    return merge_ranges(
        [
            token.span()
            for token in WORD_PATTERN.finditer(text)
            if is_second_pass_ocr_token(token.group())
        ]
    )


def delete_second_pass_ocr_noise(text: str) -> str:
    """Delete moderate second-pass OCR artifact spans."""
    ranges = second_pass_ocr_noise_ranges(text)
    if not ranges:
        return text

    parts: list[str] = []
    cursor = 0
    for start, end in ranges:
        parts.append(text[cursor:start])
        cursor = end
    parts.append(text[cursor:])
    return re.sub(r"[ \t]{2,}", " ", "".join(parts))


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
    leading_range = leading_ocr_noise_range(text)
    if leading_range is not None:
        masked_ranges.append(leading_range)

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
    normalized_text, source_offsets = normalize_for_match_with_offsets(text)
    pattern = build_term_pattern(term)
    for match in pattern.finditer(normalized_text):
        yield normalized_span_to_source_span(source_offsets, match.start(), match.end())


def context_window(text: str, span: TextSpan, *, token_radius: int = 64) -> str:
    """Return a token-radius context window around a character span."""
    return context_slice(text, span, token_radius=token_radius).text


_NON_SPACE = re.compile(r"\S")
_LAST_NON_SPACE = re.compile(r"\S(?=\s*\Z)")
_FIRST_RADIUS = 512


def context_bounds(
    body: str, char_start: int, char_end: int, *, token_radius: int,
) -> tuple[int, int]:
    """The bounds of ``context_slice``: ``token_radius`` (at least 1) tokens on each side.

    Equivalent to tokenizing the whole body, but scans only the neighbourhood
    of the span, widening it until enough complete tokens are found. A span
    covering no token gets 256 characters on each side, and a body without
    tokens is its own context.
    """
    if _NON_SPACE.search(body, char_start, char_end) is None:
        if _NON_SPACE.search(body) is None:
            return 0, len(body)
        return max(char_start - 256, 0), min(char_end + 256, len(body))
    radius = _FIRST_RADIUS
    while True:
        start = max(0, char_start - radius)
        before = [match.span() for match in WORD_PATTERN.finditer(body, start, char_start)]
        # A token running into the span is not before it; one cut by the
        # search start is incomplete.
        if before and before[-1][1] == char_start and _NON_SPACE.match(body, char_start):
            before.pop()
        if before and start > 0 and before[0][0] == start and _NON_SPACE.match(body, start - 1):
            before.pop(0)
        if len(before) >= token_radius or start == 0:
            break
        radius *= 4
    if len(before) >= token_radius:
        window_start = before[-token_radius][0]
    elif before:
        window_start = before[0][0]
    else:
        window_start = _NON_SPACE.search(body).start()
    radius = _FIRST_RADIUS
    while True:
        end = min(len(body), char_end + radius)
        after = [match.span() for match in WORD_PATTERN.finditer(body, char_end, end)]
        if after and after[0][0] == char_end and char_end > 0 and _NON_SPACE.match(
            body, char_end - 1
        ):
            after.pop(0)
        if after and end < len(body) and after[-1][1] == end and _NON_SPACE.match(body, end):
            after.pop()
        if len(after) >= token_radius or end == len(body):
            break
        radius *= 4
    if len(after) >= token_radius:
        window_end = after[token_radius - 1][1]
    elif after:
        window_end = after[-1][1]
    else:
        window_end = _LAST_NON_SPACE.search(body).end()
    return window_start, window_end


def context_slice(text: str, span: TextSpan, *, token_radius: int = 64) -> ContextSlice:
    """Return a token-radius context slice with a span relative to the slice."""
    if token_radius > 0:
        start, end = context_bounds(text, span.start, span.end, token_radius=token_radius)
        return ContextSlice(
            text=text[start:end], target_span=TextSpan(span.start - start, span.end - start),
        )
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


_SENTENCE_END = re.compile(r"(\w*)([.!?])[\"'»«”“)\]]*\s+[\"'»«„“(\[]*(\w)")
_LINE_BREAKS = ("\n", "\r", "\u2028", "\u2029")


def has_sentence_break(text: str, start: int = 0, end: int | None = None) -> bool:
    """Whether ``text`` crosses a line break or a clear sentence end.

    Only line breaks and sentence-ending marks from ``start`` to ``end`` count,
    so that text around them can show the word before a dot and the letter
    after it while a dot inside a matched word ("Rus.") is not a sentence end.

    A sentence end is ``.``, ``!`` or ``?`` followed by whitespace and an
    uppercase letter, except a dot after a digit or after a lowercase word of
    at most three letters, which is more likely an ordinal or an abbreviation
    ("5. maja", "dr. Novak", "itd. Tudi"). Commas, semicolons and colons never
    end a sentence here.
    """
    end = len(text) if end is None else end
    if any(mark in text[start:end] for mark in _LINE_BREAKS):
        return True
    for match in _SENTENCE_END.finditer(text):
        word, mark, following = match.groups()
        if not start <= match.start(2) < end or not following.isupper():
            continue
        if mark == "." and (word[-1:].isdigit() or (word.islower() and len(word) <= 3)):
            continue
        return True
    return False
