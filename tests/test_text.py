import pytest

import tracecc.text as text_helpers
from tracecc.text import (
    TextSpan,
    _SparseSourceOffsets,
    iter_term_spans,
    normalize_for_match,
    normalize_for_match_with_offsets,
    normalized_span_to_source_span,
)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "Already normalized ASCII",
        "\u010cISTO besedilo \u0422\u0435\u0441\u043b\u0430",
        "Stra\u00dfe \u2026 \u0130 \ufb03 end",
        "\u2026\u00df\u2026",
        "A\u030a e\u0301 \u1100\u1161",
        "\uff21\uff22\uff23\u00a0word",
        "\ufdfa end",
    ],
)
def test_compact_normalization_preserves_dense_offsets_and_spans(text: str) -> None:
    parts = [normalize_for_match(char) for char in text]
    dense_offsets = [index for index, part in enumerate(parts) for _ in part]
    normalized, offsets = normalize_for_match_with_offsets(text)

    assert normalized == "".join(parts)
    assert list(offsets) == dense_offsets
    assert list(offsets[::-1]) == dense_offsets[::-1]
    for start in range(len(normalized)):
        assert offsets[start - len(normalized)] == dense_offsets[start]
        for end in range(start + 1, len(normalized) + 1):
            assert normalized_span_to_source_span(offsets, start, end) == TextSpan(
                dense_offsets[start], dense_offsets[end - 1] + 1
            )
    with pytest.raises(IndexError):
        _ = offsets[len(normalized)]
    for start, end in [(-1, 1), (0, 0), (0, len(normalized) + 1)]:
        with pytest.raises(ValueError):
            normalized_span_to_source_span(offsets, start, end)


def test_normalized_document_uses_bulk_casefold_and_identity_offsets(monkeypatch) -> None:
    text = "\u010cISTO ordinary text " * 10000

    def unexpected_character_normalization(_text: str) -> str:
        pytest.fail("fast path must not normalize individual characters")

    monkeypatch.setattr(text_helpers, "normalize_for_match", unexpected_character_normalization)
    normalized, offsets = normalize_for_match_with_offsets(text)

    assert normalized == text.casefold()
    assert isinstance(offsets, range)
    assert offsets == range(len(text))


def test_expansion_offset_storage_depends_on_expansions_not_document_length() -> None:
    prefix = "ordinary text " * 10000
    text = prefix + "\u00df\u2026" + prefix
    normalized, offsets = normalize_for_match_with_offsets(text)

    assert isinstance(offsets, _SparseSourceOffsets)
    assert len(offsets.positions) == 4
    assert normalized_span_to_source_span(offsets, len(prefix), len(prefix) + 5) == TextSpan(
        len(prefix), len(prefix) + 2
    )
    assert offsets[-1] == len(text) - 1
    assert normalized.endswith(prefix)


def test_term_spans_remain_source_spans_after_multiple_expansions() -> None:
    text = "\u2026 Stra\u00dfe \u0130 \ufb03 Tesla"

    for term, source in [("strasse", "Stra\u00dfe"), ("ffi", "\ufb03"), ("tesla", "Tesla")]:
        start = text.index(source)
        assert list(iter_term_spans(text, term)) == [TextSpan(start, start + len(source))]


def test_context_slices_equal_those_from_tokenizing_the_whole_text() -> None:
    import random

    rng = random.Random(11)
    pieces = ["a", "bb", "žeton", "x-y", " ", "  ", "\n", chr(0x2003), chr(0xA0), "\t", "."]
    for _ in range(3000):
        body = "".join(rng.choice(pieces) for _ in range(rng.choice([1, 3, 20, 200, 3000])))
        start = rng.randrange(len(body))
        span = text_helpers.TextSpan(start, rng.randrange(start + 1, len(body) + 1))
        radius = rng.choice([1, 2, 10, 64])
        assert text_helpers.context_slice(body, span, token_radius=radius) == _whole_text_slice(
            body, span, radius
        )


def _whole_text_slice(body: str, span, radius: int):
    tokens = list(text_helpers.WORD_PATTERN.finditer(body))
    if not tokens:
        return text_helpers.ContextSlice(text=body, target_span=span)
    overlapping = [i for i, t in enumerate(tokens) if t.start() < span.end and t.end() > span.start]
    if not overlapping:
        start, end = max(span.start - 256, 0), min(span.end + 256, len(body))
    else:
        start = tokens[max(overlapping[0] - radius, 0)].start()
        end = tokens[min(overlapping[-1] + radius + 1, len(tokens)) - 1].end()
    return text_helpers.ContextSlice(
        text=body[start:end],
        target_span=text_helpers.TextSpan(span.start - start, span.end - start),
    )
