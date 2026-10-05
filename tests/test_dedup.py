from dataclasses import replace

import duckdb
import pytest

from tracecc.dedup import (
    CONTEXT_WORDS,
    _iter_concept_occurrences,
    classify_occurrences,
)
from tracecc.text import WORD_PATTERN, TextSpan, context_slice


@pytest.mark.parametrize(
    "body",
    [
        "\u2003".join(f"žeton{i}," for i in range(150)),
        " alpha\tbeta\n\ngamma delta ",
        "   \n\t  ",
    ],
    ids=["dense-unicode", "mixed-whitespace", "no-tokens"],
)
def test_compact_dedup_contexts_preserve_spans_order_and_classification(body: str) -> None:
    with duckdb.connect(":memory:") as connection:
        connection.execute("CREATE TABLE documents (document_id TEXT, body TEXT)")
        connection.execute(
            "CREATE TEMP TABLE _tracecc_reconciled_occurrences "
            "(occurrence_row_id BIGINT, lemma_id BIGINT, document_id TEXT, "
            "timestamp TIMESTAMP, char_start INTEGER, char_end INTEGER)"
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
            connection.execute("INSERT INTO documents VALUES (?, ?)", [document_id, body])
            timestamp = "2021-01-01" if document_id == "later" else "2020-01-01"
            for index, (start, end) in reversed(list(enumerate(spans))):
                row_id = document_index * len(spans) + index
                original[row_id] = (start, end)
                connection.execute(
                    "INSERT INTO _tracecc_reconciled_occurrences VALUES (?, 1, ?, ?, ?, ?)",
                    [row_id, document_id, timestamp, start, end],
                )

        compact = list(_iter_concept_occurrences(connection, 1))
        assert [
            (row.timestamp, row.document_id, row.char_start, row.char_end, row.occurrence_row_id)
            for row in compact
        ] == sorted(
            (row.timestamp, row.document_id, row.char_start, row.char_end, row.occurrence_row_id)
            for row in compact
        )
        for row in compact:
            assert (row.char_start, row.char_end) == original[row.occurrence_row_id]
            expected = context_slice(
                body, TextSpan(row.char_start, row.char_end), token_radius=CONTEXT_WORDS
            )
            assert row.text == expected.text
            assert row.context_span == expected.target_span
        if len(tokens) > 100:
            single_word_rows = [
                row for row in compact if row.occurrence_row_id % len(spans) < len(tokens)
            ]
            assert max(len(row.text) for row in single_word_rows) < len(body) / 4

        full = [replace(row, text=body, context_span=None) for row in compact]
        compact_results = classify_occurrences(iter(compact))
        full_results = classify_occurrences(full)
        assert [
            (item.left_minhash, item.right_minhash, item.duplicate_of) for item in compact_results
        ] == [(item.left_minhash, item.right_minhash, item.duplicate_of) for item in full_results]
