"""Invariants on the shared refactor fixture that hold across schema changes.

These deliberately avoid golden report output: representatives, dating and
binning are expected to change by design, while the properties below are not.
"""

from __future__ import annotations

import csv
from pathlib import Path

import duckdb
import pytest
from refactor_fixture import (
    CORPUS,
    TARGETS,
    UPDATE,
    build_fixture_database,
    fixture_rows,
    index_and_embed,
    ingest_fixture,
    input_order,
    load_legacy_snapshot,
    vector_rows,
)

from tracecc.db import deduplicate_documents, ensure_schema
from tracecc.occurrences import index_occurrences
from tracecc.resolution import CONCEPT_OCCURRENCES, ensure_concept_occurrences
from tracecc.rules import load_target_rules


@pytest.fixture
def fixture_db() -> duckdb.DuckDBPyConnection:
    connection = duckdb.connect(":memory:")
    build_fixture_database(connection, update=False)
    yield connection
    connection.close()


def _state(connection: duckdb.DuckDBPyConnection) -> dict[str, list[tuple]]:
    return {
        "documents": connection.execute(
            "SELECT * FROM documents ORDER BY document_id"
        ).fetchall(),
        "spans": connection.execute(
            "SELECT * EXCLUDE (left_minhash, right_minhash) FROM occurrence_spans ORDER BY 1"
        ).fetchall(),
        "vectors": vector_rows(connection),
        "scanned": connection.execute(
            "SELECT * FROM scanned_documents ORDER BY 1"
        ).fetchall(),
    }


def _write_rows(path: Path, rows: list[dict[str, str]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_representatives_are_the_earliest_member(fixture_db) -> None:
    ensure_concept_occurrences(fixture_db)
    order = input_order()
    members: dict[tuple[str, int], list[tuple]] = {}
    for concept, group, occurrence, document, start, end, representative in fixture_db.execute(
        f"""
        SELECT concept_id, group_id, occurrence_id, document_id, char_start, char_end,
               representative
        FROM {CONCEPT_OCCURRENCES}
        """
    ).fetchall():
        members.setdefault((concept, group), []).append(
            ((order[document], start, end, occurrence), representative)
        )

    assert len(members) > 10
    near_groups = 0
    for rows in members.values():
        rows.sort()
        assert [representative for _key, representative in rows] == [True] + [False] * (
            len(rows) - 1
        )
        near_groups += len(rows) > 1
    assert near_groups >= 4


def test_each_group_counts_once_and_has_one_vector(fixture_db) -> None:
    ensure_concept_occurrences(fixture_db)

    rows = fixture_db.execute(
        f"""
        SELECT c.concept_id, c.group_id,
               count(*) FILTER (WHERE c.representative) AS representatives,
               count(e.occurrence_id) FILTER (WHERE c.representative) AS vectors
        FROM {CONCEPT_OCCURRENCES} c
        LEFT JOIN occurrence_embeddings e USING (occurrence_id)
        GROUP BY ALL
        """
    ).fetchall()

    assert rows
    assert {(representatives, vectors) for _c, _g, representatives, vectors in rows} == {(1, 1)}


def test_replaying_an_import_is_a_no_op(fixture_db) -> None:
    before = _state(fixture_db)

    assert ingest_fixture(fixture_db).already_complete
    result = index_occurrences(fixture_db, load_target_rules(TARGETS))

    assert result.scanned_documents == 0
    assert result.new_occurrences == 0
    assert index_and_embed(fixture_db) == 0
    assert _state(fixture_db) == before


def test_unchanged_index_run_scans_nothing(fixture_db) -> None:
    result = index_occurrences(fixture_db, load_target_rules(TARGETS))

    assert (result.scanned_documents, result.new_patterns, result.new_occurrences) == (0, 0, 0)


def test_metadata_only_update_deletes_no_vectors(fixture_db, tmp_path: Path) -> None:
    before = _state(fixture_db)
    rows = [
        {**row, "source": row["source"].upper(), "page": "99"} for row in fixture_rows(CORPUS)
    ]

    ingest_fixture(fixture_db, _write_rows(tmp_path / "corpus.csv", rows))

    after = _state(fixture_db)
    assert after["vectors"] == before["vectors"]
    assert after["spans"] == before["spans"]
    # Re-imported exact copies are deleted again until duplicates are kept.
    deduplicate_documents(fixture_db)
    assert index_occurrences(fixture_db, load_target_rules(TARGETS)).scanned_documents == 0


def test_update_file_forgets_only_edited_text(fixture_db) -> None:
    def spans_by_document() -> dict[str, list[tuple]]:
        rows: dict[str, list[tuple]] = {}
        for document, occurrence, timestamp, has_vector in fixture_db.execute(
            """
            SELECT o.document_id, o.occurrence_id, o.timestamp, e.occurrence_id IS NOT NULL
            FROM occurrence_spans o LEFT JOIN occurrence_embeddings e USING (occurrence_id)
            ORDER BY o.occurrence_id
            """
        ).fetchall():
            rows.setdefault(document, []).append((occurrence, str(timestamp), has_vector))
        return rows

    before = spans_by_document()

    ingest_fixture(fixture_db, UPDATE)

    after = spans_by_document()
    # d05 changed metadata and d16 its date: same spans and vectors, new date copy.
    assert after["d05"] == before["d05"]
    assert after["d16"] == [
        (occurrence, "2020-03-18 00:00:00", vector) for occurrence, _ts, vector in before["d16"]
    ]
    # d14's text changed, so its spans and vectors are gone until it is rescanned.
    assert "d14" not in after
    assert {document: rows for document, rows in after.items() if document != "d16"} == {
        document: rows for document, rows in before.items() if document not in {"d14", "d16"}
    }
    deduplicate_documents(fixture_db)
    result = index_occurrences(fixture_db, load_target_rules(TARGETS))
    assert result.scanned_documents == 2  # d14 and the new d31


def test_legacy_snapshot_loads_with_timestamps_vectors_and_step_state() -> None:
    connection = duckdb.connect(":memory:")
    load_legacy_snapshot(connection)
    ensure_schema(connection)

    documents = {row[0] for row in connection.execute("SELECT document_id FROM documents")
                 .fetchall()}
    # Exact duplicates were deleted by the legacy indexing workflow.
    assert {"d01", "d05", "d10", "d23", "d31"} <= documents
    assert not {"d02", "d06", "d11", "d12", "d24"} & documents
    assert connection.execute(
        "SELECT count(*) FROM documents WHERE timestamp IS NULL"
    ).fetchone() == (0,)
    steps = {row[0] for row in connection.execute(
        "SELECT step_name FROM pipeline_step_state"
    ).fetchall()}
    assert {
        "occurrence-patterns",
        "occurrence-groups",
        "concept-rules",
        "occurrence-embedding-cache",
    } <= steps
    vectors = vector_rows(connection)
    assert vectors
    # Opening the snapshot adds import tracking; legacy documents have no import.
    assert connection.execute(
        "SELECT count(*), count(import_id) FROM documents"
    ).fetchone() == (len(documents), 0)
    assert connection.execute("SELECT count(*) FROM imports").fetchone() == (0,)

    result = index_occurrences(connection, load_target_rules(TARGETS))
    assert (result.scanned_documents, result.new_occurrences) == (0, 0)
    assert index_and_embed(connection) == 0
    assert vector_rows(connection) == vectors
    connection.close()
