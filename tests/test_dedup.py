import random
from bisect import bisect_left, bisect_right
from dataclasses import replace

import duckdb
import pytest
import xxhash

from tracecc.dedup import (
    CONTEXT_WORDS,
    HASHES_PER_FEATURE,
    MAX_HASH16,
    _feature_signature,
    context_window,
    iter_occurrence_contexts,
    normalized_context,
    span_signature,
)
from tracecc.text import WORD_PATTERN, TextSpan, context_slice


def test_derived_signatures_match_scalar_reference() -> None:
    mask = (1 << 64) - 1

    def reference_hash(feature: str, stream: int) -> int:
        value = (xxhash.xxh64_intdigest(feature.encode("utf-8")) +
                 (stream + 1) * 0x9E3779B97F4A7C15) & mask
        value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & mask
        value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & mask
        return value ^ (value >> 31)

    assert _feature_signature([]) == (MAX_HASH16,) * HASHES_PER_FEATURE
    for count in (1, 5, 30, 70, 120):
        features = [f"žeton-{index}" for index in range(count)]
        expected = tuple(
            min(reference_hash(feature, stream) for feature in features)
            & MAX_HASH16 for stream in range(HASHES_PER_FEATURE)
        )
        assert _feature_signature(features) == expected
        assert _feature_signature(reversed(features)) == expected
        assert _feature_signature(features * 2) == expected


def test_derived_signatures_track_set_similarity() -> None:
    agreements = 0
    for trial in range(300):
        features = [f"feature-{trial}-{index}" for index in range(60)]
        left = _feature_signature(features[:40])
        right = _feature_signature(features[20:])
        agreements += sum(a == b for a, b in zip(left, right, strict=True))
    # Intersection 20 / union 60; check aggregate similarity over fixed sets.
    assert agreements / (300 * HASHES_PER_FEATURE) == pytest.approx(1 / 3, abs=0.05)


def test_occurrence_contexts_preserve_order_across_document_batches() -> None:
    with duckdb.connect(":memory:") as connection:
        connection.execute(
            "CREATE TABLE documents AS SELECT i::VARCHAR AS document_id, i AS position, "
            "'before target after' AS body FROM range(1001) AS t(i)"
        )
        connection.execute(
            "CREATE TEMP TABLE spans AS "
            "SELECT i * 2 + j AS occurrence_id, "
            "i::VARCHAR AS document_id, "
            "7 AS char_start, 13 AS char_end "
            "FROM range(1001) AS t(i) CROSS JOIN range(2) AS u(j)"
        )

        rows = list(iter_occurrence_contexts(connection, "spans"))
        expected = [
            (document_id, int(document_id) * 2 + j)
            # Documents follow their positions, not their IDs.
            for document_id in (str(i) for i in range(1001))
            for j in range(2)
        ]
        assert [(row.document_id, row.occurrence_id) for row in rows] == expected
        assert all(row.text == "before target after" for row in rows)
        assert all(row.context_span == TextSpan(7, 13) for row in rows)


@pytest.mark.parametrize(
    "body",
    [
        "\u2003".join(f"žeton{i}," for i in range(150)),
        " alpha\tbeta\n\ngamma delta ",
        "   \n\t  ",
    ],
    ids=["dense-unicode", "mixed-whitespace", "no-tokens"],
)
def test_compact_dedup_contexts_preserve_spans_order_and_signatures(body: str) -> None:
    with duckdb.connect(":memory:") as connection:
        connection.execute(
            "CREATE TABLE documents (document_id TEXT, position BIGINT, body TEXT)"
        )
        connection.execute(
            "CREATE TEMP TABLE spans "
            "(occurrence_id BIGINT, document_id TEXT, "
            "char_start INTEGER, char_end INTEGER)"
        )
        tokens = list(WORD_PATTERN.finditer(body))
        spans = [token.span() for token in tokens]
        if tokens:
            # Partial tokens, multiword targets, and a whitespace-only target.
            spans.extend(
                [
                    (tokens[0].start() + 1, tokens[0].end()),
                    (tokens[0].start(), tokens[-1].end()),
                    (tokens[0].end(), tokens[1].start()),
                ]
            )
        else:
            spans = [(1, 2)]
        original: dict[int, tuple[int, int]] = {}
        for document_index, document_id in enumerate(["later", "earlier"]):
            connection.execute(
                "INSERT INTO documents VALUES (?, ?, ?)",
                [document_id, 2 - document_index, body],
            )
            for index, (start, end) in reversed(list(enumerate(spans))):
                row_id = document_index * len(spans) + index
                original[row_id] = (start, end)
                connection.execute(
                    "INSERT INTO spans VALUES (?, ?, ?, ?)",
                    [row_id, document_id, start, end],
                )

        compact = list(iter_occurrence_contexts(connection, "spans"))
        # "earlier" has the earlier position although it was inserted second.
        position = {"earlier": 1, "later": 2}
        assert [
            (position[row.document_id], row.char_start, row.char_end, row.occurrence_id)
            for row in compact
        ] == sorted(
            (position[row.document_id], row.char_start, row.char_end, row.occurrence_id)
            for row in compact
        )
        for row in compact:
            assert (row.char_start, row.char_end) == original[row.occurrence_id]
            expected = context_slice(
                body, TextSpan(row.char_start, row.char_end), token_radius=CONTEXT_WORDS
            )
            assert row.text == expected.text
            assert row.context_span == expected.target_span
        if len(tokens) > 100:
            single_word_rows = [
                row for row in compact if row.occurrence_id % len(spans) < len(tokens)
            ]
            assert max(len(row.text) for row in single_word_rows) < len(body) / 4

        # Compact windows give the same fuzzy text and signatures as the full body.
        for row in compact:
            full = replace(row, text=body, context_span=None)
            assert normalized_context(row) == normalized_context(full)
            assert span_signature(body, row.char_start, row.char_end) == span_signature(
                row.text, row.context_span.start, row.context_span.end
            )


def _reference_context_window(body: str, char_start: int, char_end: int) -> tuple[int, int]:
    """Context bounds from tokenizing the whole body (the original definition)."""
    starts = [token.start() for token in WORD_PATTERN.finditer(body)]
    ends = [token.end() for token in WORD_PATTERN.finditer(body)]
    first = bisect_right(ends, char_start)
    stop = bisect_left(starts, char_end)
    if not starts:
        return 0, len(body)
    if first >= stop:
        return max(char_start - 256, 0), min(char_end + 256, len(body))
    return starts[max(first - CONTEXT_WORDS, 0)], ends[min(stop + CONTEXT_WORDS, len(ends)) - 1]


def test_local_context_windows_equal_whole_body_tokenization() -> None:
    rng = random.Random(7)
    pieces = ["a", "bb", "žeton", "x-y", " ", "  ", "\n", chr(0x2003), chr(0xA0), "\t", "."]
    for _ in range(3000):
        size = rng.choice([1, 3, 20, 200, 3000])
        body = "".join(rng.choice(pieces) for _ in range(size))
        start = rng.randrange(len(body))
        end = rng.randrange(start + 1, len(body) + 1)
        assert context_window(body, start, end) == _reference_context_window(body, start, end)
