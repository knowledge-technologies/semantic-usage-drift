"""Forget-and-rescan: text or title edits drop derived rows; metadata edits keep them."""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pandas as pd
from refactor_fixture import HashEmbedder

import tracecc.occurrences as occurrences_module
from tracecc.db import ensure_schema
from tracecc.indexing import run_occurrence_indexing_pipeline
from tracecc.ingest import ingest_corpus
from tracecc.occurrence_pipeline import embed_word_occurrences
from tracecc.resolution import CONCEPT_OCCURRENCES, ensure_concept_occurrences
from tracecc.rules import rules_from_lines

TEXT = (
    "Scientists presented new climate measurements from the polar stations showing "
    "faster warming than the models had predicted for the decade."
)
NEAR_COPY = (
    "Scientists presented new climate measurements from the polar stations, showing "
    "faster warming than models had predicted for this decade."
)
CLIMATE = ["-*", "+climate:concept=climate"]


def _connection() -> duckdb.DuckDBPyConnection:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    return connection


def _ingest(connection, path: Path, rows: list[dict[str, str]]):
    pd.DataFrame(rows).to_csv(path, index=False)
    return ingest_corpus(connection, path, id_col="document_id", text_col="text")


def _index_and_embed(connection, rules: list[str] = CLIMATE) -> int:
    run_occurrence_indexing_pipeline(connection, rules_from_lines(rules))
    return embed_word_occurrences(connection, HashEmbedder(), model_name="fake", dimension=8)


def _spans(connection) -> list[tuple]:
    return connection.execute(
        """
        SELECT o.document_id, o.matched_text, e.occurrence_id IS NOT NULL
        FROM occurrence_spans o LEFT JOIN occurrence_embeddings e USING (occurrence_id)
        ORDER BY o.document_id, o.char_start
        """
    ).fetchall()


def _representatives(connection) -> list[str]:
    ensure_concept_occurrences(connection)
    return [
        str(row[0])
        for row in connection.execute(
            f"SELECT document_id FROM {CONCEPT_OCCURRENCES} WHERE representative ORDER BY 1"
        ).fetchall()
    ]


def test_editing_a_group_anchor_forgets_its_rows_and_regroups_once(
    tmp_path: Path, monkeypatch
) -> None:
    connection = _connection()
    rows = [
        {"document_id": "first", "text": TEXT},
        {"document_id": "second", "text": NEAR_COPY},
    ]
    _ingest(connection, tmp_path / "corpus.csv", rows)
    # A context deny of another concept stores context matches for both documents.
    rules = [*CLIMATE, "-polar:concept=other,scope=document"]
    _index_and_embed(connection, rules)
    assert _representatives(connection) == ["first"]
    assert connection.execute("SELECT count(*) FROM context_matches").fetchone() == (2,)

    result = _ingest(
        connection, tmp_path / "update.csv", [{**rows[0], "text": "A new climate story."}]
    )

    assert result.forgotten == 1
    assert _spans(connection) == [("second", "climate", False)]
    assert connection.execute(
        "SELECT document_id FROM context_matches UNION ALL SELECT document_id "
        "FROM scanned_documents ORDER BY 1"
    ).fetchall() == [("second",), ("second",)]
    # The remaining member lost its anchor and is regrouped by the next run.
    assert connection.execute(
        "SELECT count(*) FROM occurrence_spans WHERE near_duplicate_id IS NULL"
    ).fetchone() == (1,)
    calls: list[int] = []
    real_group = occurrences_module.group_occurrences

    def counting_group(*args, **kwargs):
        calls.append(1)
        return real_group(*args, **kwargs)

    monkeypatch.setattr(occurrences_module, "group_occurrences", counting_group)
    # The edited document is scanned as new input; the copy now represents the old group.
    assert _index_and_embed(connection, rules) == 2
    assert _representatives(connection) == ["first", "second"]
    assert len(calls) == 1
    # Unchanged indexing afterwards neither scans nor regroups.
    assert _index_and_embed(connection, rules) == 0
    assert len(calls) == 1


def test_text_edit_forgets_and_metadata_edit_keeps_derived_rows(tmp_path: Path) -> None:
    connection = _connection()
    row = {"document_id": "d", "text": TEXT, "outlet": "A"}
    _ingest(connection, tmp_path / "corpus.csv", [row])
    _index_and_embed(connection)
    before = connection.execute("SELECT occurrence_id FROM occurrence_embeddings").fetchall()

    assert _ingest(connection, tmp_path / "meta.csv", [{**row, "outlet": "B"}]).forgotten == 0
    assert connection.execute(
        "SELECT occurrence_id FROM occurrence_embeddings"
    ).fetchall() == before
    assert json.loads(
        connection.execute("SELECT metadata FROM documents").fetchone()[0]
    )["outlet"] == "B"

    assert _ingest(connection, tmp_path / "text.csv", [{**row, "text": NEAR_COPY}]).forgotten == 1
    assert _spans(connection) == []
    assert _index_and_embed(connection) == 1
    assert connection.execute(
        "SELECT occurrence_id FROM occurrence_embeddings"
    ).fetchall() != before
