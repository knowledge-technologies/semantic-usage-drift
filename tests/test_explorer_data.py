from __future__ import annotations

import duckdb
import pandas as pd

from tracecc.db import ensure_schema
from tracecc.explorer import _community_example_text
from tracecc.explorer_data import concept_timeline, search_terms
from tracecc.inventory import CommunityExample, occurrence_vectors


def _explorer_connection() -> duckdb.DuckDBPyConnection:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    connection.execute("INSERT INTO lemmas (lemma_id, lemma) VALUES (1, 'climate')")
    for index, (timestamp, duplicate) in enumerate(
        [("2020-01-01", False), ("2020-01-01", True), ("2020-01-02", False)],
        start=1,
    ):
        document_id = f"d{index}"
        occurrence_id = index
        text = f"A climate example {index}."
        connection.execute(
            """
            INSERT INTO documents (document_id, timestamp, body, metadata, source_file)
            VALUES (?, ?, ?, '{}'::JSON, 'test')
            """,
            [document_id, timestamp, text],
        )
        connection.execute(
            """
            INSERT INTO word_occurrences (
                occurrence_row_id, lemma_id, document_id, char_start, char_end, timestamp,
                left_minhash, right_minhash, duplicate_of
            ) VALUES (?, 1, ?, 2, 9, ?, ?, ?, ?)
            """,
            [occurrence_id, document_id, timestamp,
             None if duplicate else bytes(24), None if duplicate else bytes(24),
             1 if duplicate else None],
        )
        if not duplicate:
            connection.execute(
                """
                INSERT INTO lemma_occurrence_embeddings (
                    occurrence_row_id, lemma_id, document_id, timestamp, model_name,
                    dimension, vector
                ) VALUES (?, 1, ?, ?, 'fake', 2, [1.0, 0.0])
                """,
                [occurrence_id, document_id, timestamp],
            )
    return connection


def test_explorer_queries_current_occurrence_schema() -> None:
    connection = _explorer_connection()

    assert search_terms(connection, query="clim") == [
        {
            "label": "climate [climate] (2 occurrences)",
            "value": "climate",
        }
    ]
    timeline = concept_timeline(connection, concept_id="climate")
    assert timeline["occurrence_count"].tolist() == [1, 1]

    vectors = occurrence_vectors(
        connection,
        concept_id="climate",
        start=timeline.iloc[0]["day"],
        end=timeline.iloc[-1]["day"] + pd.Timedelta(days=1),
    )
    assert vectors["occurrence_id"].tolist() == [1, 3]
    assert vectors["term"].tolist() == ["climate", "climate"]

    connection.close()


def test_community_examples_render_structured_context() -> None:
    example = CommunityExample(timestamp="2020-01-01", context_text="before target after")

    assert _community_example_text(example) == "2020-01-01: before target after"
