"""Exact duplicates are kept as members; only their representative owns scan rows."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd
import pytest
from refactor_fixture import HashEmbedder

import tracecc.dedup as dedup_module
from tracecc.axis import parse_axis
from tracecc.db import ensure_schema
from tracecc.indexing import run_occurrence_indexing_pipeline
from tracecc.ingest import ingest_corpus
from tracecc.occurrence_pipeline import embed_word_occurrences
from tracecc.report_data import prepare_report_inputs
from tracecc.rules import rules_from_lines

TEXT = "The parliament adopted a new climate law after a long debate on energy."
OTHER = "Farmers expect a dry summer and worry about the climate of the valley."
RULES = ["-*", "+climate:concept=climate", "+energy:concept=energy"]
DATE = parse_axis("$.date:date")


def _connection() -> duckdb.DuckDBPyConnection:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    return connection


def _ingest(connection, path: Path, rows: list[dict[str, str]]):
    pd.DataFrame(rows).to_csv(path, index=False)
    return ingest_corpus(connection, path, id_col="document_id", text_col="text")


def _index_and_embed(connection) -> int:
    run_occurrence_indexing_pipeline(
        connection, rules_from_lines(RULES)
    )
    return embed_word_occurrences(connection, HashEmbedder(), model_name="fake", dimension=8)


def _labels(connection) -> list[tuple[str, str]]:
    return connection.execute(
        "SELECT document_id, exact_duplicate_id FROM documents ORDER BY position"
    ).fetchall()


def _spans(connection) -> list[tuple]:
    return connection.execute(
        """
        SELECT o.document_id, o.matched_text, e.occurrence_id IS NOT NULL
        FROM occurrence_spans o LEFT JOIN occurrence_embeddings e USING (occurrence_id)
        ORDER BY o.document_id, o.char_start
        """
    ).fetchall()


def _observations(connection) -> list[tuple]:
    return connection.execute(
        """
        SELECT concept_id, embedding_document_id, axis_document_id, axis_raw
        FROM report_observations ORDER BY concept_id, bin
        """
    ).fetchall()


def _copies(tmp_path: Path, connection) -> list[dict[str, str]]:
    rows = [
        {"document_id": "a", "text": TEXT, "date": "2020-05-01", "categories": "['energy']"},
        {"document_id": "b", "text": TEXT, "date": "2020-03-01", "categories": "['climate']"},
        {"document_id": "c", "text": TEXT, "date": "2020-01-01", "categories": "[]"},
        {"document_id": "d", "text": OTHER, "date": "2020-02-01", "categories": "['climate']"},
    ]
    _ingest(connection, tmp_path / "corpus.csv", rows)
    return rows


def test_exact_copies_are_kept_and_scanned_once(tmp_path: Path) -> None:
    connection = _connection()
    _copies(tmp_path, connection)

    assert _index_and_embed(connection) == 3

    assert _labels(connection) == [("a", "a"), ("b", "a"), ("c", "a"), ("d", "d")]
    assert _spans(connection) == [
        ("a", "climate", True),
        ("a", "energy", True),
        ("d", "climate", True),
    ]
    assert connection.execute(
        "SELECT count(*) FROM scanned_documents WHERE document_id IN ('b', 'c')"
    ).fetchone() == (0,)
    # Each member keeps its own metadata and dates the group: the earliest
    # copy is the axis source, the representative supplies the vector.
    prepare_report_inputs(connection, axis=DATE, bins="1M")
    assert _observations(connection) == [
        ("climate", "a", "c", "2020-01-01"),
        ("climate", "d", "d", "2020-02-01"),
        ("energy", "a", "c", "2020-01-01"),
    ]


def test_editing_the_representative_promotes_the_next_copy(tmp_path: Path) -> None:
    connection = _connection()
    rows = _copies(tmp_path, connection)
    _index_and_embed(connection)
    vectors_of_d = _spans(connection)[-1]

    result = _ingest(
        connection, tmp_path / "edit.csv", [{**rows[0], "text": "A short note on energy."}]
    )

    assert result.forgotten == 1
    assert _labels(connection) == [("a", "a"), ("b", "b"), ("c", "b"), ("d", "d")]
    assert _spans(connection) == [vectors_of_d]
    # b is scanned as new input with new occurrence IDs, a as edited text.
    assert _index_and_embed(connection) == 3
    assert _spans(connection) == [
        ("a", "energy", True),
        ("b", "climate", True),
        ("b", "energy", True),
        ("d", "climate", True),
    ]


def test_an_edit_matching_a_later_group_joins_it_without_scanning(tmp_path: Path) -> None:
    connection = _connection()
    rows = _copies(tmp_path, connection)
    _index_and_embed(connection)

    # d (after a) now repeats a's text: it joins a's group and loses its rows.
    result = _ingest(connection, tmp_path / "edit.csv", [{**rows[3], "text": TEXT}])

    assert result.forgotten == 1
    assert _labels(connection)[-1] == ("d", "a")
    assert _index_and_embed(connection) == 0
    assert {row[0] for row in _spans(connection)} == {"a"}


def test_an_earlier_edit_joining_a_group_becomes_its_representative(tmp_path: Path) -> None:
    connection = _connection()
    rows = [
        {"document_id": "first", "text": OTHER, "date": "2020-01-01"},
        {"document_id": "second", "text": TEXT, "date": "2020-02-01"},
        {"document_id": "third", "text": TEXT, "date": "2020-03-01"},
    ]
    _ingest(connection, tmp_path / "corpus.csv", rows)
    _index_and_embed(connection)

    result = _ingest(connection, tmp_path / "edit.csv", [{**rows[0], "text": TEXT}])

    # The earliest member represents the group, so second's rows are forgotten
    # and first is scanned as new input; nothing moves between documents.
    assert result.forgotten == 2
    assert _labels(connection) == [("first", "first"), ("second", "first"), ("third", "first")]
    assert _spans(connection) == []
    assert _index_and_embed(connection) == 2
    assert {row[0] for row in _spans(connection)} == {"first"}


def test_editing_the_last_copy_keeps_the_record_and_settles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    connection = _connection()
    rows = _copies(tmp_path, connection)
    _index_and_embed(connection)
    d_occurrences = [
        row[0]
        for row in connection.execute(
            "SELECT occurrence_id FROM occurrence_spans WHERE document_id = 'd'"
        ).fetchall()
    ]

    _ingest(connection, tmp_path / "edit.csv", [{**rows[3], "text": "Nothing relevant."}])

    assert connection.execute("SELECT count(*) FROM documents").fetchone() == (4,)
    assert {row[0] for row in _spans(connection)} == {"a"}
    # The edited copy's derived rows are gone; its source record stays.
    assert d_occurrences
    for table in ("context_matches", "scanned_documents"):
        assert connection.execute(
            f"SELECT count(*) FROM {table} WHERE document_id = 'd'"
        ).fetchone() == (0,)
    assert connection.execute(
        "SELECT count(*) FROM occurrence_embeddings WHERE list_contains(?, occurrence_id)",
        [d_occurrences],
    ).fetchone() == (0,)
    calls: list[int] = []
    real_group = dedup_module.group_occurrences

    def counting_group(*args, **kwargs):
        calls.append(1)
        return real_group(*args, **kwargs)

    monkeypatch.setattr(dedup_module, "group_occurrences", counting_group)
    _index_and_embed(connection)
    calls.clear()
    assert _index_and_embed(connection) == 0
    assert calls == []


NEAR = (
    "Scientists presented new climate measurements from the polar stations showing "
    "faster warming than the models had predicted for the decade."
)
NEAR_REPRINT = NEAR.replace("stations showing", "stations, showing")


def test_a_title_edit_on_the_representative_promotes_the_next_copy(tmp_path: Path) -> None:
    connection = _connection()
    rows = [
        {"document_id": "a", "title": "Climate", "text": TEXT},
        {"document_id": "b", "title": "Climate", "text": TEXT},
    ]

    def ingest(name: str, batch: list[dict[str, str]]) -> None:
        pd.DataFrame(batch).to_csv(tmp_path / name, index=False)
        ingest_corpus(
            connection, tmp_path / name, id_col="document_id", text_col="text",
            title_col="title",
        )

    ingest("corpus.csv", rows)
    _index_and_embed(connection)
    assert {row[0] for row in _spans(connection)} == {"a"}

    ingest("edit.csv", [{**rows[0], "title": "Weather"}])

    # b now represents the old input and is scanned; the edited a is new input,
    # still the earliest near duplicate, so it keeps embedding the group.
    assert _labels(connection) == [("a", "a"), ("b", "b")]
    assert _index_and_embed(connection) == 2
    assert _spans(connection) == [
        ("a", "climate", True), ("a", "energy", True), ("b", "climate", False),
        ("b", "energy", False),
    ]


def test_metadata_never_qualifies_a_concept(tmp_path: Path) -> None:
    connection = _connection()
    _copies(tmp_path, connection)
    assert _index_and_embed(connection) == 3
    prepare_report_inputs(connection, axis=DATE, bins="1M")
    assert _observations(connection) == [
        ("climate", "a", "c", "2020-01-01"),
        ("climate", "d", "d", "2020-02-01"),
        ("energy", "a", "c", "2020-01-01"),
    ]
    assert connection.execute(
        "SELECT bool_and(embedding_passes_filters) FROM report_observations"
    ).fetchone() == (True,)


def test_copy_filters_use_metadata_and_keep_the_embedded_passage(tmp_path: Path) -> None:
    from tracecc.axis import parse_filter
    from tracecc.inventory.communities import _example_label
    from tracecc.report_data import sampled_observations

    connection = _connection()
    _ingest(connection, tmp_path / "corpus.csv", [
        {"document_id": "a", "text": TEXT, "date": "2020-05-01",
         "newspaper": "Daily News", "publisher": "P1", "categories": "['energy']"},
        {"document_id": "b", "text": TEXT, "date": "2020-03-01",
         "newspaper": "Weekly Review", "publisher": "P2", "categories": "[]"},
        {"document_id": "c", "text": OTHER, "date": "2020-02-01",
         "newspaper": "Sports", "publisher": "P2", "categories": "not a list"},
    ])
    assert _index_and_embed(connection) == 3
    vectors = connection.execute(
        "SELECT occurrence_id, vector, created_at FROM occurrence_embeddings ORDER BY 1"
    ).fetchall()
    cases = [
        ([], "b", True),
        (["$.newspaper=Daily News"], "a", True),
        (["$.newspaper=Weekly Review"], "b", False),
        (["$.newspaper=Daily News,Weekly Review", "$.publisher=P2"], "b", False),
    ]
    for filters, axis_source, passes in cases:
        inputs = prepare_report_inputs(
            connection, axis=DATE, bins="1M",
            filters=[parse_filter(value) for value in filters],
        )
        assert connection.execute(
            "SELECT embedding_document_id, axis_document_id, embedding_passes_filters "
            "FROM report_observations WHERE concept_id = 'energy'"
        ).fetchone() == ("a", axis_source, passes)
        label = _example_label(
            sampled_observations(connection, inputs, concept_id="energy", sample_indices=[0])
            .iloc[0]
        )
        assert ("outside the report filters" in label) == (not passes)
        if axis_source != "a":
            assert "by b" in label
    inputs = prepare_report_inputs(
        connection, axis=DATE, bins="1M", filters=[parse_filter("$.newspaper=Sports")]
    )
    assert inputs.filtered_groups == 2
    assert connection.execute(
        "SELECT embedding_document_id FROM report_observations"
    ).fetchall() == [("c",)]
    assert connection.execute(
        "SELECT occurrence_id, vector, created_at FROM occurrence_embeddings ORDER BY 1"
    ).fetchall() == vectors
    assert _index_and_embed(connection) == 0


def test_corpus_order_axis_source_is_the_first_imported_member_passing_the_filters(
    tmp_path: Path,
) -> None:
    from tracecc.axis import parse_filter
    from tracecc.inventory.communities import _example_label
    from tracecc.report_data import sampled_observations

    connection = _connection()
    _ingest(connection, tmp_path / "corpus.csv", [
        {"document_id": "a", "text": TEXT, "newspaper": "Daily News", "publisher": "P1"},
        {"document_id": "b", "text": TEXT, "newspaper": "Weekly Review", "publisher": "P2"},
        {"document_id": "c", "text": TEXT, "newspaper": "Weekly Review", "publisher": "P3"},
        {"document_id": "d", "text": OTHER, "newspaper": "Sports", "publisher": "P3"},
    ])
    assert _index_and_embed(connection) == 3
    cases = [
        ([], "a", 1, True),
        (["$.newspaper=Weekly Review"], "b", 2, False),
        (["$.publisher=P3"], "c", 3, False),
        (["$.newspaper=Daily News,Weekly Review", "$.publisher=P2,P3"], "b", 2, False),
        (["$.newspaper=Daily News,Weekly Review"], "a", 1, True),
    ]
    for filters, axis_source, position, passes in cases:
        inputs = prepare_report_inputs(
            connection, filters=[parse_filter(value) for value in filters]
        )
        assert inputs.axis is None and inputs.metadata_dtype is None
        assert connection.execute(
            "SELECT embedding_document_id, axis_document_id, axis_position, "
            "embedding_passes_filters, metadata_dtype "
            "FROM report_observations WHERE concept_id = 'energy'"
        ).fetchone() == ("a", axis_source, position, passes, None)
        label = _example_label(
            sampled_observations(connection, inputs, concept_id="energy", sample_indices=[0])
            .iloc[0]
        )
        if passes:
            assert label == "position 1"
        else:
            assert label.startswith(
                f"position 1 (group placed position {position} by {axis_source})"
            )
            assert "outside the report filters" in label


def test_removing_stored_category_restriction_reuses_vectors(tmp_path: Path) -> None:
    from tracecc.pipeline_state import load_step_state, record_step_state
    from tracecc.resolution import CONCEPT_RULES_STEP, ResolutionError, load_concept_rules

    connection = _connection()
    _ingest(connection, tmp_path / "corpus.csv", [
        {"document_id": "a", "text": TEXT, "categories": "['energy']"},
    ])
    assert _index_and_embed(connection) == 2
    # Emulate a legacy database that embedded energy but excluded climate by metadata.
    connection.execute(
        "DELETE FROM occurrence_embeddings WHERE occurrence_id IN "
        "(SELECT occurrence_id FROM occurrence_spans WHERE matched_text = 'climate')"
    )
    retained = connection.execute(
        "SELECT occurrence_id, vector, created_at FROM occurrence_embeddings"
    ).fetchall()
    stored = load_step_state(connection, step_name=CONCEPT_RULES_STEP)
    assert stored is not None
    record_step_state(connection, step_name=CONCEPT_RULES_STEP, config={
        **stored.config, "category_field": "$.categories",
    })
    with pytest.raises(ResolutionError, match="rerun tracecc index"):
        load_concept_rules(connection)
    assert run_occurrence_indexing_pipeline(
        connection, rules_from_lines(RULES)
    ).indexed_occurrences == 0
    assert embed_word_occurrences(
        connection, HashEmbedder(), model_name="fake", dimension=8
    ) == 1
    assert retained[0] in connection.execute(
        "SELECT occurrence_id, vector, created_at FROM occurrence_embeddings"
    ).fetchall()
    assert "category_field" not in load_step_state(
        connection, step_name=CONCEPT_RULES_STEP
    ).config
