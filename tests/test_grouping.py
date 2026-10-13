"""Near-duplicate groups: connected components over verified pairs, grouped lazily."""

from __future__ import annotations

import csv
import random
from pathlib import Path

import duckdb
import pandas as pd
import pytest
from rapidfuzz import fuzz
from refactor_fixture import CORPUS, TARGETS, HashEmbedder, fixture_rows

import tracecc.dedup as dedup
from tracecc.db import ensure_schema
from tracecc.dedup import GroupingRequiredError, ensure_grouped, normalize_ocr_side
from tracecc.indexing import run_occurrence_indexing_pipeline
from tracecc.ingest import ingest_corpus
from tracecc.occurrence_pipeline import embed_word_occurrences
from tracecc.rules import load_target_rules, rules_from_lines


def _write(path: Path, rows: list[dict[str, str]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def _connection() -> duckdb.DuckDBPyConnection:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    return connection


def _ingest_and_index(connection, path: Path, rules=None) -> None:
    ingest_corpus(connection, path, id_col="document_id", text_col="text")
    run_occurrence_indexing_pipeline(connection, rules or load_target_rules(TARGETS))


def _labels(connection) -> list[tuple[int, int]]:
    return connection.execute(
        "SELECT occurrence_id, near_duplicate_id FROM occurrence_spans ORDER BY 1"
    ).fetchall()


def _partition(connection) -> set[frozenset[tuple[str, int, int]]]:
    """Groups as sets of (document, start, end), independent of IDs and order."""
    groups: dict[int, set[tuple[str, int, int]]] = {}
    for document, start, end, label in connection.execute(
        "SELECT document_id, char_start, char_end, near_duplicate_id FROM occurrence_spans"
    ).fetchall():
        groups.setdefault(label, set()).add((document, start, end))
    return {frozenset(members) for members in groups.values()}


def _earliest_labels(connection) -> bool:
    """Each group is labelled with its earliest span by position, offsets and ID."""
    return connection.execute(
        """
        SELECT bool_and(near_duplicate_id = earliest) FROM (
            SELECT o.near_duplicate_id,
                   first_value(o.occurrence_id) OVER (
                       PARTITION BY o.near_duplicate_id
                       ORDER BY d.position, o.char_start, o.char_end, o.occurrence_id
                   ) AS earliest
            FROM occurrence_spans o JOIN documents d USING (document_id)
        )
        """
    ).fetchone()[0]


def test_increments_equal_a_full_regroup(tmp_path: Path) -> None:
    rows = fixture_rows(CORPUS)
    connection = _connection()
    _ingest_and_index(connection, _write(tmp_path / "first.csv", rows[:19]))
    initial = ensure_grouped(connection)
    assert initial is not None and not initial.incremental
    grouped_before = _labels(connection)

    _ingest_and_index(connection, _write(tmp_path / "second.csv", rows[19:]))
    # Indexing only scans; the new spans wait, ungrouped, for the next use.
    new_spans = connection.execute(
        "SELECT count(*) FROM occurrence_spans WHERE near_duplicate_id IS NULL"
    ).fetchone()[0]
    assert new_spans > 0
    appended = ensure_grouped(connection)

    assert appended is not None and appended.incremental
    assert appended.grouped_spans == new_spans
    incremental = _labels(connection)
    assert incremental[: len(grouped_before)] == grouped_before
    first_ids = {occurrence for occurrence, _ in grouped_before}
    assert any(
        label in first_ids for occurrence, label in incremental if occurrence not in first_ids
    )
    assert _earliest_labels(connection)

    connection.execute("UPDATE occurrence_spans SET near_duplicate_id = NULL")
    full = ensure_grouped(connection)
    assert full is not None and not full.incremental
    assert _labels(connection) == incremental
    assert ensure_grouped(connection) is None


def test_shuffled_ingestion_order_gives_the_same_groups(tmp_path: Path) -> None:
    rows = fixture_rows(CORPUS)
    connection = _connection()
    _ingest_and_index(connection, _write(tmp_path / "ordered.csv", rows))
    ensure_grouped(connection)
    shuffled_rows = rows[:]
    random.Random(3).shuffle(shuffled_rows)
    shuffled = _connection()
    _ingest_and_index(shuffled, _write(tmp_path / "shuffled.csv", shuffled_rows))
    ensure_grouped(shuffled)

    # Exact copies are scanned once, on whichever copy came first.
    def by_text(connection):
        texts = dict(
            connection.execute("SELECT document_id, exact_key::TEXT FROM documents").fetchall()
        )
        return {
            frozenset((texts[document], start, end) for document, start, end in group)
            for group in _partition(connection)
        }

    assert by_text(shuffled) == by_text(connection)
    assert any(len(group) > 1 for group in _partition(connection))
    assert _earliest_labels(shuffled)


LEFT = [
    "the", "regional", "council", "approved", "a", "large", "budget", "for", "flood",
    "defences",
]
RIGHT = [
    "was", "reported", "by", "several", "local", "newspapers", "on", "monday", "morning",
    "today",
]


def _variant(changed: set[int]) -> str:
    words = [
        word[::-1] + "x" if index in changed else word
        for index, word in enumerate(LEFT + RIGHT)
    ]
    return " ".join(words[:10]) + " climate " + " ".join(words[10:])


def test_a_bridging_span_merges_groups_without_new_vectors(tmp_path: Path) -> None:
    first, bridge, last = (
        _variant(set()),
        _variant({0, 4, 13, 17}),
        _variant({0, 2, 4, 11, 13, 15, 17, 19}),
    )
    score = lambda x, y: fuzz.ratio(normalize_ocr_side(x), normalize_ocr_side(y))  # noqa: E731
    assert score(first, last) < 80 <= min(score(first, bridge), score(bridge, last))
    rules = rules_from_lines(["-*", "+climate:concept=climate"])
    connection = _connection()

    def embed() -> int:
        return embed_word_occurrences(connection, HashEmbedder(), model_name="fake", dimension=8)

    pd.DataFrame({"document_id": ["a", "c"], "text": [first, last]}).to_csv(
        tmp_path / "ac.csv", index=False
    )
    _ingest_and_index(connection, tmp_path / "ac.csv", rules)
    assert embed() == 2
    assert len(_partition(connection)) == 2

    pd.DataFrame({"document_id": ["b"], "text": [bridge]}).to_csv(
        tmp_path / "b.csv", index=False
    )
    _ingest_and_index(connection, tmp_path / "b.csv", rules)
    result = ensure_grouped(connection)

    # b links to both, so a, b and c form one group labelled with a's span;
    # a's occurrence already has a vector.
    assert result is not None and result.incremental
    assert len(_partition(connection)) == 1
    assert _earliest_labels(connection)
    assert embed() == 0

    # Editing b away splits the group again; only its members are recomputed.
    pd.DataFrame({"document_id": ["b"], "text": ["Nothing about the weather."]}).to_csv(
        tmp_path / "b2.csv", index=False
    )
    _ingest_and_index(connection, tmp_path / "b2.csv", rules)
    ensure_grouped(connection)
    assert len(_partition(connection)) == 2
    assert embed() == 0


def test_large_groups_are_reported_with_a_warning(tmp_path: Path) -> None:
    connection = _connection()
    _ingest_and_index(connection, CORPUS)

    with pytest.warns(UserWarning, match="very large groups"):
        result = ensure_grouped(connection, warn_above=1)

    assert result is not None and result.largest_groups[0] > 1


def test_grouping_reads_text_only_for_candidate_spans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    connection = _connection()
    _ingest_and_index(connection, CORPUS)
    total = connection.execute("SELECT count(*) FROM occurrence_spans").fetchone()[0]
    read: list[int] = []
    real = dedup.document_rows

    def counting(connection, table, positions=None):
        rows = real(connection, table, positions)
        read.extend(occurrence["occurrence_id"] for row in rows for occurrence in row[2])
        return rows

    monkeypatch.setattr(dedup, "document_rows", counting)
    result = ensure_grouped(connection)

    assert result is not None and result.candidate_pairs >= result.verified_pairs > 0
    assert 0 < len(read) < total


def test_a_failed_grouping_leaves_spans_ungrouped_and_is_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    connection = _connection()
    _ingest_and_index(connection, CORPUS)

    with monkeypatch.context() as broken:
        broken.setattr(dedup, "cpdist", lambda *args, **kwargs: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            ensure_grouped(connection)
    assert connection.execute(
        "SELECT count(*) FROM occurrence_spans WHERE near_duplicate_id IS NOT NULL"
    ).fetchone() == (0,)

    assert ensure_grouped(connection) is not None
    assert connection.execute(
        "SELECT count(*) FROM occurrence_spans WHERE near_duplicate_id IS NULL"
    ).fetchone() == (0,)


@pytest.mark.parametrize("commit", [True, False])
def test_grouping_in_a_caller_owned_transaction(tmp_path: Path, commit: bool) -> None:
    connection = _connection()
    _ingest_and_index(connection, CORPUS)
    connection.execute("CREATE TABLE caller_writes (value INTEGER)")
    connection.execute("BEGIN TRANSACTION")
    connection.execute("INSERT INTO caller_writes VALUES (1)")

    result = ensure_grouped(connection, caller_owns_transaction=True)

    assert result is not None
    assert connection.execute(
        "SELECT count(*) FROM occurrence_spans WHERE near_duplicate_id IS NULL"
    ).fetchone() == (0,)
    assert connection.execute("SELECT * FROM caller_writes").fetchall() == [(1,)]
    connection.execute("COMMIT" if commit else "ROLLBACK")
    assert connection.execute("SELECT * FROM caller_writes").fetchall() == (
        [(1,)] if commit else []
    )
    assert (ensure_grouped(connection) is None) == commit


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


def test_parallel_context_loading_gives_the_same_groups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    serial = _connection()
    _ingest_and_index(serial, CORPUS)
    ensure_grouped(serial)
    parallel = _connection()
    _ingest_and_index(parallel, CORPUS)
    monkeypatch.setattr(dedup, "_PARALLEL_SPANS", 0)
    monkeypatch.setattr(dedup, "GROUPING_WORKERS", 2)
    # Recomputing signatures exercises the signature task as well.
    parallel.execute(
        "UPDATE occurrence_spans SET left_minhash = NULL, right_minhash = NULL, "
        "context_hash = NULL"
    )

    ensure_grouped(parallel)

    assert _labels(parallel) == _labels(serial)
