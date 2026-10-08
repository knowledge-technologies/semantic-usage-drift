from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd
import pytest
from refactor_fixture import build_fixture_database

from tracecc.db import ensure_schema
from tracecc.indexing import run_occurrence_indexing_pipeline
from tracecc.ingest import ingest_corpus
from tracecc.ordering import default_ordering, parse_ordering
from tracecc.report_data import (
    MissingVectorsError,
    ReportOrderingError,
    concepts_observed_in_periods,
    observed_concepts,
    occurrence_context_examples,
    occurrence_vectors,
    prepare_report_inputs,
    sample_occurrence_contexts,
)
from tracecc.resolution import CONCEPT_OCCURRENCES
from tracecc.rules import rules_from_lines

ORIGINAL = (
    "Scientists presented new climate measurements from the polar stations showing "
    "faster warming than the models had predicted for the decade."
)
REPRINT = (
    "Scientists presented new climate measurements from the polar stations, showing "
    "faster warming than models had predicted for this decade."
)


def _observations(connection) -> list[tuple]:
    return connection.execute(
        """
        SELECT concept_id, embedding_document_id, coordinate_document_id, coordinate
        FROM report_observations ORDER BY concept_id, coordinate
        """
    ).fetchall()


def _reprint_connection(tmp_path: Path, *, embed: bool = True) -> duckdb.DuckDBPyConnection:
    """An original and its later reprint, whose metadata date is earlier, plus a lone text."""
    corpus = tmp_path / "corpus.csv"
    pd.DataFrame(
        {
            "document_id": ["original", "reprint", "lone"],
            "text": [ORIGINAL, REPRINT, "A short note on the climate of the valley."],
            "timestamp": ["2020-01-12", "2020-01-15", "2020-02-01"],
            "pub.date": ["2020-01-10", "2019-12-30", "not a date"],
        }
    ).to_csv(corpus, index=False)
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    ingest_corpus(
        connection, corpus, id_col="document_id", text_col="text",
        default_ordering="$.timestamp:date"
    )
    run_occurrence_indexing_pipeline(connection, rules_from_lines(["-*", "+climate:concept=c"]))
    if embed:
        connection.execute(
            """
            INSERT INTO occurrence_embeddings (occurrence_id, model_name, dimension, vector)
            SELECT occurrence_id, 'fake', 2, [1.0, 0.0] FROM occurrence_spans
            WHERE document_id <> 'reprint'
            """
        )
    return connection


PUB_DATE = parse_ordering('$."pub.date"')


def test_default_ordering_dates_each_group_by_its_representative(tmp_path: Path) -> None:
    connection = _reprint_connection(tmp_path)

    inputs = prepare_report_inputs(connection)

    assert (inputs.ordering.spec, inputs.ordering_source) == (
        "$.timestamp:date",
        "database default",
    )
    assert [row[:3] for row in _observations(connection)] == [
        ("c", "original", "original"),
        ("c", "lone", "lone"),
    ]
    assert connection.execute(
        "SELECT DISTINCT precision, path FROM report_document_coordinates"
    ).fetchall() == [("datetime", "$.timestamp")]
    vectors = occurrence_vectors(
        connection,
        inputs,
        concept_id="c",
        start=pd.Timestamp("2020-01-01"),
        end=pd.Timestamp("2020-02-01"),
    )
    assert vectors["document_id"].tolist() == ["original"]


def test_metadata_path_dates_groups_by_earliest_member_but_keeps_the_vector(
    tmp_path: Path,
) -> None:
    connection = _reprint_connection(tmp_path)

    inputs = prepare_report_inputs(connection, ordering=PUB_DATE)

    # An explicit ordering overrides the stored default without changing it.
    assert (inputs.ordering, inputs.ordering_source) == (PUB_DATE, "option")
    assert default_ordering(connection).spec == "$.timestamp:date"
    # The reprint's earlier date dates the group; the original keeps supplying the vector.
    assert _observations(connection) == [
        ("c", "original", "reprint", pd.Timestamp("2019-12-30").to_pydatetime()),
    ]
    assert inputs.undated_groups == 1
    contexts = sample_occurrence_contexts(
        connection, inputs, concept_id="c", start="2019-12-01", end="2020-01-01"
    )
    assert contexts[["document_id", "coordinate_document_id"]].values.tolist() == [
        ["original", "reprint"]
    ]
    assert concepts_observed_in_periods(
        connection,
        inputs,
        periods=[(pd.Timestamp("2019-01-01"), pd.Timestamp("2020-01-01"))],
        min_observations=1,
    ) == ["c"]


def test_reports_refuse_representatives_without_vectors(tmp_path: Path) -> None:
    connection = _reprint_connection(tmp_path, embed=False)
    connection.execute(
        """
        INSERT INTO occurrence_embeddings (occurrence_id, model_name, dimension, vector)
        SELECT occurrence_id, 'fake', 2, [1.0, 0.0] FROM occurrence_spans
        WHERE document_id = 'lone'
        """
    )

    with pytest.raises(MissingVectorsError, match=r"1 representative .* no vector: c \(1\)"):
        prepare_report_inputs(connection)
    # A group with no usable coordinate needs no vector.
    connection.execute("DELETE FROM occurrence_embeddings")
    connection.execute(
        """
        INSERT INTO occurrence_embeddings (occurrence_id, model_name, dimension, vector)
        SELECT occurrence_id, 'fake', 2, [1.0, 0.0] FROM occurrence_spans
        WHERE document_id = 'original'
        """
    )
    inputs = prepare_report_inputs(connection, ordering=PUB_DATE)
    assert observed_concepts(connection, inputs) == ["c"]
    with pytest.raises(MissingVectorsError):
        prepare_report_inputs(connection, concepts=["c"])
    assert prepare_report_inputs(connection, concepts=["other"]).undated_groups == 0


def test_fixture_reports_count_each_group_once() -> None:
    connection = duckdb.connect(":memory:")
    build_fixture_database(connection)

    inputs = prepare_report_inputs(connection)

    groups = dict(
        connection.execute(
            f"""
            SELECT concept_id, count(DISTINCT group_id) FROM {CONCEPT_OCCURRENCES}
            GROUP BY concept_id
            """
        ).fetchall()
    )
    observations = dict(
        connection.execute(
            "SELECT concept_id, count(*) FROM report_observations GROUP BY concept_id"
        ).fetchall()
    )
    assert observations == groups
    assert observed_concepts(connection, inputs) == sorted(
        groups, key=lambda concept: (-groups[concept], concept)
    )
    connection.close()


def test_examples_show_only_requested_metadata_fields(tmp_path: Path) -> None:
    connection = _reprint_connection(tmp_path)
    occurrence = str(
        connection.execute(
            "SELECT occurrence_id FROM occurrence_spans WHERE document_id = 'original'"
        ).fetchone()[0]
    )

    def fields(show_fields: list[str]) -> list[str]:
        examples = occurrence_context_examples(
            connection,
            concept_id="c",
            occurrence_ids=[occurrence],
            context_words=3,
            show_fields=show_fields,
        )
        return examples[occurrence]["fields"]

    assert fields([]) == []
    assert fields(['$."pub.date"', "$.missing"]) == ["2020-01-10"]


def test_dates_are_read_wall_clock_from_metadata_at_report_time(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.csv"
    pd.DataFrame(
        {
            "document_id": ["a", "b"],
            "text": ["climate one", "the climate two"],
            "published": ["2020-03-01T23:30:00.250+05:00", "2020-03-02T01:00:00Z"],
        }
    ).to_csv(corpus, index=False)
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    ingest_corpus(connection, corpus, id_col="document_id", text_col="text")
    run_occurrence_indexing_pipeline(connection, rules_from_lines(["-*", "+climate:concept=c"]))
    connection.execute(
        """
        INSERT INTO occurrence_embeddings (occurrence_id, model_name, dimension, vector)
        SELECT occurrence_id, 'fake', 2, [1.0, 0.0] FROM occurrence_spans
        """
    )

    # Without a stored default, reports order by position, which they cannot use yet.
    assert default_ordering(connection).is_position
    with pytest.raises(ReportOrderingError, match="'position' ordering"):
        prepare_report_inputs(connection)
    prepare_report_inputs(connection, ordering=parse_ordering("$.published"))

    # Offsets are ignored and fractional seconds kept.
    assert [row[3] for row in _observations(connection)] == [
        pd.Timestamp("2020-03-01 23:30:00.250").to_pydatetime(),
        pd.Timestamp("2020-03-02 01:00:00").to_pydatetime(),
    ]
