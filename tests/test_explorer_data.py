from __future__ import annotations

import duckdb
import pandas as pd

from tracecc.db import ensure_schema
from tracecc.explorer import _community_example_text
from tracecc.explorer_data import concept_timeline, search_terms
from tracecc.inventory.loading import occurrence_vectors
from tracecc.inventory.model import CommunityExample
from tracecc.occurrences import index_occurrences
from tracecc.resolution import store_concept_rules
from tracecc.rules import rules_from_lines


def _explorer_connection() -> duckdb.DuckDBPyConnection:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    # d2 reprints d1, so only d1 represents that context for the concept.
    for document_id, timestamp, text in [
        ("d1", "2020-01-01", "A climate example about forests and rivers."),
        ("d2", "2020-01-01", "A climate example about forests and rivers."),
        ("d3", "2020-01-02", "Policy on climate changed rapidly in many countries."),
    ]:
        connection.execute(
            """
            INSERT INTO documents (document_id, timestamp, body, metadata, source_file)
            VALUES (?, ?, ?, '{}'::JSON, 'test')
            """,
            [document_id, timestamp, text],
        )
    rules = rules_from_lines(["-*", "+climate:concept=climate"])
    index_occurrences(connection, rules)
    store_concept_rules(connection, rules)
    connection.execute(
        """
        INSERT INTO occurrence_embeddings (occurrence_id, model_name, dimension, vector)
        SELECT occurrence_id, 'fake', 2, [1.0, 0.0] FROM occurrence_spans
        WHERE document_id <> 'd2'
        """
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
