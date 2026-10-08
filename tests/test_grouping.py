"""Lazy near-duplicate grouping over stored signatures."""

from __future__ import annotations

import csv
from pathlib import Path

import duckdb
import pytest
from refactor_fixture import CORPUS, TARGETS, fixture_rows

import tracecc.dedup as dedup
from tracecc.db import ensure_schema
from tracecc.dedup import GroupingRequiredError, ensure_grouped
from tracecc.indexing import run_occurrence_indexing_pipeline
from tracecc.ingest import ingest_corpus
from tracecc.rules import load_target_rules


def _write(path: Path, rows: list[dict[str, str]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def _ingest_and_index(connection, path: Path) -> None:
    ingest_corpus(connection, path, id_col="document_id", text_col="text")
    run_occurrence_indexing_pipeline(connection, load_target_rules(TARGETS))


def _labels(connection) -> list[tuple[int, int]]:
    return connection.execute(
        "SELECT occurrence_id, near_duplicate_id FROM occurrence_spans ORDER BY 1"
    ).fetchall()


def _split_fixture(tmp_path: Path) -> tuple[Path, Path]:
    rows = fixture_rows(CORPUS)
    return (
        _write(tmp_path / "first.csv", rows[:19]),
        _write(tmp_path / "second.csv", rows[19:]),
    )


def test_appends_classify_only_new_spans_and_equal_a_full_regroup(tmp_path: Path) -> None:
    first, second = _split_fixture(tmp_path)
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    _ingest_and_index(connection, first)
    initial = ensure_grouped(connection)
    assert initial is not None and not initial.append_only
    grouped_before = _labels(connection)

    _ingest_and_index(connection, second)
    # Indexing only scans; the new spans wait, ungrouped, for the next use.
    new_spans = connection.execute(
        "SELECT count(*) FROM occurrence_spans WHERE near_duplicate_id IS NULL"
    ).fetchone()[0]
    assert new_spans > 0
    appended = ensure_grouped(connection)

    assert appended is not None and appended.append_only
    assert appended.grouped_spans == new_spans
    appended_labels = _labels(connection)
    assert appended_labels[: len(grouped_before)] == grouped_before
    # Some new span joined a group anchored in the first part.
    first_ids = {occurrence for occurrence, _ in grouped_before}
    assert any(
        label in first_ids for occurrence, label in appended_labels if occurrence not in first_ids
    )

    connection.execute("UPDATE occurrence_spans SET near_duplicate_id = NULL")
    full = ensure_grouped(connection)
    assert full is not None and not full.append_only
    assert _labels(connection) == appended_labels
    assert ensure_grouped(connection) is None


def test_regrouping_reads_text_only_for_shortlisted_spans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    _ingest_and_index(connection, CORPUS)
    ensure_grouped(connection)
    total = connection.execute("SELECT count(*) FROM occurrence_spans").fetchone()[0]
    read: list[int] = []
    real = dedup.iter_occurrence_contexts

    def counting(connection, table="occurrence_spans"):
        rows = list(real(connection, table))
        read.extend(row.occurrence_id for row in rows)
        return iter(rows)

    monkeypatch.setattr(dedup, "iter_occurrence_contexts", counting)
    # Mark one span ungrouped: a full regroup over stored signatures.
    connection.execute(
        "UPDATE occurrence_spans SET near_duplicate_id = NULL "
        "WHERE occurrence_id = (SELECT min(occurrence_id) FROM occurrence_spans)"
    )
    before = _labels(connection)
    result = ensure_grouped(connection)

    assert result is not None and not result.append_only
    assert [label for _, label in _labels(connection)] == [
        label if label is not None else occurrence for occurrence, label in before
    ]
    assert 0 < len(read) < total


def test_a_failed_grouping_leaves_spans_ungrouped_and_is_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    _ingest_and_index(connection, CORPUS)

    with monkeypatch.context() as broken:
        broken.setattr(dedup._Grouper, "classify", lambda *args, **kwargs: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            ensure_grouped(connection)
    assert connection.execute(
        "SELECT count(*) FROM occurrence_spans WHERE near_duplicate_id IS NOT NULL "
        "OR left_minhash IS NOT NULL"
    ).fetchone() == (0,)

    assert ensure_grouped(connection) is not None
    assert connection.execute(
        "SELECT count(*) FROM occurrence_spans WHERE near_duplicate_id IS NULL"
    ).fetchone() == (0,)


def test_read_only_connections_refuse_stale_groups(tmp_path: Path) -> None:
    database = tmp_path / "trace.duckdb"
    connection = duckdb.connect(str(database))
    ensure_schema(connection)
    _ingest_and_index(connection, CORPUS)
    connection.close()

    reader = duckdb.connect(str(database), read_only=True)
    with pytest.raises(GroupingRequiredError, match="run tracecc index or tracecc embed"):
        ensure_grouped(reader)
    reader.close()

    writer = duckdb.connect(str(database))
    ensure_grouped(writer)
    writer.close()
    reader = duckdb.connect(str(database), read_only=True)
    assert ensure_grouped(reader) is None
    reader.close()
