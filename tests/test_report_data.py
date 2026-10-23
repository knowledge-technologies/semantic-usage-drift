from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pandas as pd
import pytest
from refactor_fixture import build_fixture_database

from tracecc.axis import ReportAxisError, parse_axis, parse_filter
from tracecc.db import ensure_schema, one_row
from tracecc.indexing import run_occurrence_indexing_pipeline
from tracecc.ingest import ingest_corpus
from tracecc.inventory.communities import _example_label
from tracecc.report_data import (
    MissingVectorsError,
    concepts_observed_in_periods,
    observed_concepts,
    occurrence_context_examples,
    occurrence_vectors,
    prepare_report_inputs,
    sample_occurrence_contexts,
    sampled_observations,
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
        SELECT concept_id, embedding_document_id, axis_document_id, bin_label
        FROM report_observations ORDER BY concept_id, bin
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
    ingest_corpus(connection, corpus, id_col="document_id", text_col="text")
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


PUB_DATE = parse_axis('$."pub.date"')
TIMESTAMP = parse_axis("$.timestamp:date")


def test_date_axis_dates_each_group_by_its_representative(tmp_path: Path) -> None:
    connection = _reprint_connection(tmp_path)

    inputs = prepare_report_inputs(connection, axis=TIMESTAMP, bins="1M")

    assert inputs.axis.spec == "$.timestamp:date"
    assert [row[:3] for row in _observations(connection)] == [
        ("c", "original", "original"),
        ("c", "lone", "lone"),
    ]
    assert connection.execute(
        "SELECT DISTINCT precision FROM report_axis_values"
    ).fetchall() == [("day",)]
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

    inputs = prepare_report_inputs(connection, axis=PUB_DATE, bins="1M")

    # The reprint's earlier date dates the group; the original keeps supplying the vector.
    assert _observations(connection) == [("c", "original", "reprint", "2019-12")]
    assert inputs.groups_without_value == 1
    assert inputs.axis_values.dtype_reason == (
        "detected: 67% of 3 non-empty values parsed as dates"
    )
    contexts = sample_occurrence_contexts(
        connection, inputs, concept_id="c", start="2019-12-01", end="2020-01-01"
    )
    assert contexts[["document_id", "axis_document_id"]].values.tolist() == [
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
        prepare_report_inputs(connection, axis=TIMESTAMP, bins="1M")
    # A group with no usable axis value needs no vector.
    connection.execute("DELETE FROM occurrence_embeddings")
    connection.execute(
        """
        INSERT INTO occurrence_embeddings (occurrence_id, model_name, dimension, vector)
        SELECT occurrence_id, 'fake', 2, [1.0, 0.0] FROM occurrence_spans
        WHERE document_id = 'original'
        """
    )
    inputs = prepare_report_inputs(connection, axis=PUB_DATE, bins="1M")
    assert observed_concepts(connection, inputs) == ["c"]
    with pytest.raises(MissingVectorsError):
        prepare_report_inputs(connection, axis=TIMESTAMP, concepts=["c"])
    assert prepare_report_inputs(
        connection, axis=TIMESTAMP, concepts=["other"]
    ).groups_without_value == 0


def test_fixture_reports_count_each_group_once() -> None:
    connection = duckdb.connect(":memory:")
    build_fixture_database(connection)

    inputs = prepare_report_inputs(connection, axis=TIMESTAMP, bins="1M")

    groups = dict(
        connection.execute(
            f"""
            SELECT concept_id, count(DISTINCT near_duplicate_id) FROM {CONCEPT_OCCURRENCES}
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


def test_samples_and_their_order_do_not_depend_on_the_bins(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.csv"
    texts = [
        "The climate of the northern valley is cold and wet in winter.",
        "Farmers worry that the climate is changing faster than expected.",
        "A new report on the climate was presented to the city council.",
        "Tourists come for the mild climate of the southern coast.",
    ]
    # Ingested out of date order, so that axis order differs between bin sizes.
    pd.DataFrame(
        {
            "document_id": ["d1", "d2", "d3", "d4"],
            "text": texts,
            "timestamp": ["2020-03-01", "2020-01-05", "2020-02-01", "2020-01-20"],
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

    def sample(bins: str | None, indices: list[int], axis=TIMESTAMP) -> list[str]:
        inputs = prepare_report_inputs(connection, axis=axis, bins=bins)
        return sampled_observations(
            connection, inputs, concept_id="c", sample_indices=indices
        )["occurrence_id"].tolist()

    for indices in ([0, 1, 2, 3], [0, 2]):
        monthly = sample("1M", indices)
        assert monthly == sorted(monthly)
        assert sample("1Y", indices) == monthly
        assert sample("2", indices, axis=None) == monthly
    connection.close()


def test_examples_show_only_requested_metadata_fields(tmp_path: Path) -> None:
    connection = _reprint_connection(tmp_path)
    occurrence = str(
        one_row(connection.execute(
            "SELECT occurrence_id FROM occurrence_spans WHERE document_id = 'original'"
        ))[0]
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
            # In UTC, a would fall in April and b in March.
            "published": ["2020-03-31T23:30:00.250-05:00", "2020-04-01T01:00:00+02:00"],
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

    # Without an axis, reports use corpus order.
    assert prepare_report_inputs(connection).metadata_dtype is None
    inputs = prepare_report_inputs(connection, axis=parse_axis("$.published"), bins="1M")

    assert [row[2:] for row in _observations(connection)] == [("a", "2020-03"), ("b", "2020-04")]
    assert "Timezone: dates are read wall-clock" in "\n".join(inputs.summary_lines())


def _corpus(rows: list[dict[str, object]], *, embed: bool = True) -> duckdb.DuckDBPyConnection:
    """Documents in position order: an ID, a text and any metadata fields."""
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    for position, row in enumerate(rows, start=1):
        metadata = {key: value for key, value in row.items() if key not in {"id", "text"}}
        connection.execute(
            """
            INSERT INTO documents (document_id, position, body, metadata, source_file)
            VALUES (?, ?, ?, ?, ?)
            """,
            [row["id"], position, row["text"], json.dumps(metadata), "test"],
        )
    run_occurrence_indexing_pipeline(connection, rules_from_lines(["-*", "+climate:concept=c"]))
    if embed:
        connection.execute(
            """
            INSERT INTO occurrence_embeddings (occurrence_id, model_name, dimension, vector)
            SELECT occurrence_id, 'fake', 2, [1.0, 0.0] FROM occurrence_spans
            """
        )
    return connection


def _axis_values(connection) -> list[tuple]:
    return connection.execute(
        """
        SELECT embedding_document_id, axis_document_id, bin_label, axis_raw,
               embedding_raw, embedding_passes_filters
        FROM report_observations ORDER BY bin, axis_position
        """
    ).fetchall()


def _state(connection) -> tuple[list[tuple], ...]:
    """Processing state: embedding and scan representatives, groups and vectors."""
    return (
        connection.execute(
            "SELECT document_id, exact_duplicate_id FROM documents ORDER BY ALL"
        ).fetchall(),
        connection.execute("SELECT * FROM scanned_documents ORDER BY ALL").fetchall(),
        connection.execute(
            "SELECT occurrence_id, near_duplicate_id FROM occurrence_spans ORDER BY ALL"
        ).fetchall(),
        connection.execute(
            f"""
            SELECT concept_id, near_duplicate_id, occurrence_id FROM {CONCEPT_OCCURRENCES}
            WHERE representative ORDER BY ALL
            """
        ).fetchall(),
        connection.execute(
            "SELECT occurrence_id, vector, created_at FROM occurrence_embeddings ORDER BY 1"
        ).fetchall(),
    )


def test_groups_take_the_earliest_bin_with_position_breaking_ties(tmp_path: Path) -> None:
    connection = _corpus(
        [
            {"id": "a", "text": ORIGINAL, "date": "2020-05-20", "source": "x"},
            {"id": "b", "text": ORIGINAL, "date": "2020-05-03", "source": "y"},
            {"id": "c", "text": REPRINT, "date": "2020-06-01T08:00:00", "source": "y"},
            {"id": "d", "text": ORIGINAL, "date": "2020", "source": "y"},
        ]
    )
    # Within May, a is earlier by position than b although b has the earlier day.
    month = prepare_report_inputs(connection, axis=parse_axis("$.date"), bins="1M")
    assert _axis_values(connection) == [("a", "a", "2020-05", "2020-05-20", "2020-05-20", True)]
    assert month.groups_without_value == 0
    before = _state(connection)
    assert "year-only value in bins finer than a year: 1 of 4" in "\n".join(
        month.summary_lines()
    )
    # A year report uses the year-only copy; position still breaks the tie.
    prepare_report_inputs(connection, axis=parse_axis("$.date"), bins="1Y")
    assert _axis_values(connection) == [("a", "a", "2020", "2020-05-20", "2020-05-20", True)]
    # A filter excluding the embedded member keeps its vector; an eligible
    # member is the axis source and the passage keeps its own value.
    filtered = prepare_report_inputs(
        connection, axis=parse_axis("$.date"), filters=[parse_filter("$.source=y")],
        bins="1M",
    )
    assert _axis_values(connection) == [("a", "b", "2020-05", "2020-05-03", "2020-05-20", False)]
    assert "Filters: $.source=y (3 documents pass)" in "\n".join(filtered.summary_lines())
    # Examples show the passage's own raw value and the axis source.
    sampled = sampled_observations(connection, filtered, concept_id="c", sample_indices=[0])
    assert _example_label(sampled.iloc[0]) == (
        "2020-05-20 (group dated 2020-05-03 by b) · passage's own source is outside the "
        "report filters"
    )
    members = connection.execute(
        """
        SELECT document_id, embedded, passes_filters, usable, bin_label
        FROM report_group_members ORDER BY position
        """
    ).fetchall()
    assert members == [
        ("a", True, False, False, None),
        ("b", False, True, True, "2020-05"),
        ("c", False, True, True, "2020-06"),
        ("d", False, True, False, None),
    ]
    # Corpus order places the group by its earliest member passing the filters.
    prepare_report_inputs(connection, filters=[parse_filter("$.source=y")], bins="2")
    assert connection.execute(
        "SELECT embedding_document_id, axis_document_id, axis_position, bin_label "
        "FROM report_observations"
    ).fetchall() == [("a", "b", 2, "positions 2-3")]
    # No report setting changes the embedding representatives or vectors.
    assert _state(connection) == before


def test_filters_drop_groups_without_an_eligible_member(tmp_path: Path) -> None:
    connection = _corpus(
        [
            {"id": "a", "text": ORIGINAL, "date": "2020-01-10", "source": "x"},
            {"id": "b", "text": "A note on the climate of the valley.", "date": "2020-02-01",
             "source": "y"},
            {"id": "c", "text": "The climate of the coast.", "date": "unknown", "source": "y"},
        {"id": "e", "text": "Nothing to see.", "date": "2020-03-01", "source": "z"},
        ]
    )

    inputs = prepare_report_inputs(
        connection, axis=parse_axis("$.date:date"), filters=[parse_filter("$.source=y")]
    )

    assert [row[:2] for row in _axis_values(connection)] == [("b", "b")]
    assert (inputs.groups, inputs.filtered_groups, inputs.groups_without_value) == (3, 1, 1)
    summary = "\n".join(inputs.summary_lines())
    assert (
        "value not parseable as a date: 1 of 2 passing the filters; for example c ('unknown')"
        in summary
    )
    # The passage is listed by its concept and value, with its document.
    assert inputs.unusable_groups == (("c", "unknown", 1, ("c",)),)
    assert "Excluded occurrences: 1 of 3 passages: no usable axis value" in summary
    assert "for example c 1: 'unknown' 1." in summary
    assert "Concept groups with no member passing the filters: 1 of 3." in summary
    with pytest.raises(ReportAxisError, match="of 3 groups, 3 have no member passing"):
        prepare_report_inputs(
            connection, axis=parse_axis("$.date:date"),
            filters=[parse_filter("$.source=z")],
        )


def test_corpus_order_bins_do_not_depend_on_the_included_concepts(tmp_path: Path) -> None:
    connection = _corpus(
        [{"id": f"d{index}", "text": f"Entry {index} without the keyword."} for index in range(8)]
        + [{"id": "late", "text": "Finally the climate."}]
    )

    everything = prepare_report_inputs(connection, bins="3")
    other = prepare_report_inputs(connection, bins="3", concepts=["other"])

    edges = (1, 4, 7, 10)
    assert everything.axis_values.position_edges == other.axis_values.position_edges == edges
    assert one_row(connection.execute("SELECT count(*) FROM report_observations")) == (0,)
    prepare_report_inputs(connection, bins="3")
    assert connection.execute(
        "SELECT axis_position, bin, bin_label, bin_start FROM report_observations"
    ).fetchall() == [(9, 2, "positions 7-9", None)]
    summary = "\n".join(everything.summary_lines())
    assert "3 equal-width position bins" in summary and "edges 1, 4, 7, 10" in summary
    assert "Timezone" not in summary


def test_corpus_order_periods_select_positions_and_date_periods_whole_bins(tmp_path: Path) -> None:
    connection = _reprint_connection(tmp_path)

    inputs = prepare_report_inputs(connection)
    contexts = sample_occurrence_contexts(connection, inputs, concept_id="c", start=1, end=3)
    assert contexts["document_id"].tolist() == ["original"]
    assert "timestamp" not in contexts.columns
    with pytest.raises(ValueError, match="select positions, not dates"):
        occurrence_vectors(
            connection, inputs, concept_id="c",
            start=pd.Timestamp("2020-01-01"), end=pd.Timestamp("2020-02-01"),
        )
    dated = prepare_report_inputs(connection, axis=TIMESTAMP, bins="3M")
    with pytest.raises(ValueError, match="not a boundary of 3M bins"):
        occurrence_vectors(connection, dated, concept_id="c", start="2020-02-01", end="2020-04-01")
    assert occurrence_vectors(
        connection, dated, concept_id="c", start="2020-01-01", end="2020-04-01"
    )["document_id"].tolist() == ["original", "lone"]


def test_a_corrected_date_reimported_under_its_id_keeps_vectors(tmp_path: Path) -> None:
    connection = _reprint_connection(tmp_path)
    prepare_report_inputs(connection, axis=PUB_DATE, bins="1M")
    assert [row[1] for row in _observations(connection)] == ["original"]
    vectors = _state(connection)[-1]

    corrected = tmp_path / "corrected.csv"
    pd.DataFrame(
        {
            "document_id": ["lone"],
            "text": ["A short note on the climate of the valley."],
            "timestamp": ["2020-02-01"],
            "pub.date": ["2020-02-01"],
        }
    ).to_csv(corrected, index=False)
    ingest_corpus(connection, corrected, id_col="document_id", text_col="text")

    prepare_report_inputs(connection, axis=PUB_DATE, bins="1M")
    assert [row[1:] for row in _observations(connection)] == [
        ("original", "reprint", "2019-12"),
        ("lone", "lone", "2020-02"),
    ]
    assert _state(connection)[-1] == vectors


def test_date_axis_shows_only_the_bins_included_concepts_reach(tmp_path: Path) -> None:
    connection = _corpus(
        [
            {"id": "early", "text": "An unrelated note from long ago.", "date": "1990-01-01"},
            {"id": "a", "text": ORIGINAL, "date": "2020-02-10"},
            {"id": "b", "text": "A note on the climate of the valley.", "date": "2020-08-01"},
            {"id": "late", "text": "Another unrelated note.", "date": "2030-01-01"},
        ]
    )

    inputs = prepare_report_inputs(connection, axis=parse_axis("$.date"), bins="3M")

    assert inputs.analysis_axis.labels == ("2020-Q1", "2020-Q2", "2020-Q3")
    assert inputs.analysis_axis.keys == (2020 * 4, 2020 * 4 + 1, 2020 * 4 + 2)
    # Corpus order keeps every bin over the documents passing the filters.
    assert len(prepare_report_inputs(connection, bins="4").analysis_axis.keys) == 4


def test_a_later_import_with_an_earlier_date_moves_the_group(tmp_path: Path) -> None:
    connection = _reprint_connection(tmp_path)
    prepare_report_inputs(connection, axis=TIMESTAMP, bins="1M")
    assert _observations(connection)[0][1:] == ("original", "original", "2020-01")
    vectors = _state(connection)[-1]

    later = tmp_path / "later.csv"
    pd.DataFrame(
        {"document_id": ["late-reprint"], "text": [REPRINT], "timestamp": ["2019-11-03"]}
    ).to_csv(later, index=False)
    ingest_corpus(connection, later, id_col="document_id", text_col="text")
    run_occurrence_indexing_pipeline(connection, rules_from_lines(["-*", "+climate:concept=c"]))

    prepare_report_inputs(connection, axis=TIMESTAMP, bins="1M")
    # The group keeps its vector-bearing original and is now dated by the new copy.
    assert _observations(connection)[0][1:] == ("original", "late-reprint", "2019-11")
    assert _state(connection)[-1] == vectors
