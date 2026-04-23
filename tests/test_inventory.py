from pathlib import Path

import duckdb
import pandas as pd

from tracecc.db import ensure_schema
from tracecc.inventory import build_sense_inventory, render_sense_inventory_html
from tracecc.visualize import write_snippet_report


def _insert_occurrence(
    connection: duckdb.DuckDBPyConnection,
    *,
    occurrence_id: str,
    document_id: str,
    timestamp: str,
    vector: list[float],
    context_text: str,
    concept_id: str = "sense",
) -> None:
    connection.execute(
        """
        INSERT INTO occurrences (
            occurrence_id,
            document_id,
            concept_id,
            term,
            char_start,
            char_end,
            context_text,
            timestamp
        )
        VALUES (?, ?, ?, ?, 0, 1, ?, ?)
        """,
        [occurrence_id, document_id, concept_id, concept_id, context_text, timestamp],
    )
    connection.execute(
        """
        INSERT INTO vectors (
            occurrence_id,
            concept_id,
            document_id,
            timestamp,
            model_name,
            dimension,
            vector
        )
        VALUES (?, ?, ?, ?, 'fake', ?, ?)
        """,
        [occurrence_id, concept_id, document_id, timestamp, len(vector), vector],
    )


def _period_row() -> pd.Series:
    return pd.Series(
        {
            "concept_id": "sense",
            "window_start": pd.Timestamp("2020-02-01"),
            "window_end": pd.Timestamp("2020-02-02"),
            "comparison_start": pd.Timestamp("2020-01-01"),
            "comparison_end": pd.Timestamp("2020-01-02"),
        }
    )


def _snippet_rows() -> pd.DataFrame:
    rows = []
    for side, timestamp, snippet in [
        ("baseline", "2020-01-01", "baseline example"),
        ("current", "2020-02-01", "current example"),
    ]:
        rows.append(
            {
                "concept_id": "sense",
                "window_start": "2020-02-01",
                "window_end": "2020-02-02",
                "comparison_start": "2020-01-01",
                "comparison_end": "2020-01-02",
                "drift_score": 0.9,
                "score": 0.9,
                "side": side,
                "occurrence_id": f"{side}-1",
                "document_id": f"doc-{side}",
                "timestamp": timestamp,
                "term": "sense",
                "snippet": snippet,
                "contribution_score": 0.5,
                "rank": 1,
            }
        )
    return pd.DataFrame(rows)


def test_build_sense_inventory_produces_inventory() -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    for occurrence_id, document_id, timestamp, vector, context_text in [
        ("b1", "doc-b1", "2020-01-01", [1.0, 0.0], "baseline alpha"),
        ("b2", "doc-b2", "2020-01-01", [0.0, 1.0], "baseline beta"),
        ("c1", "doc-c1", "2020-02-01", [1.0, 0.0], "current alpha"),
        ("c2", "doc-c2", "2020-02-01", [0.0, 1.0], "current beta"),
    ]:
        _insert_occurrence(
            connection,
            occurrence_id=occurrence_id,
            document_id=document_id,
            timestamp=timestamp,
            vector=vector,
            context_text=context_text,
        )

    inventory = build_sense_inventory(
        connection,
        _period_row(),
        sample_fraction=1.0,
        min_sample=1,
        max_sample=10,
        mutual_k=1,
        tiny_fraction=0.0,
        seed=7,
    )

    assert inventory is not None
    assert inventory.baseline is not None
    assert inventory.current is not None
    assert render_sense_inventory_html(inventory)


def test_write_snippet_report_renders_inventory(tmp_path: Path) -> None:
    db_path = tmp_path / "inventory.duckdb"
    connection = duckdb.connect(str(db_path))
    ensure_schema(connection)
    for occurrence_id, document_id, timestamp, vector, context_text in [
        ("b1", "doc-b1", "2020-01-01", [1.0, 0.0], "baseline alpha"),
        ("c1", "doc-c1", "2020-02-01", [0.0, 1.0], "current beta"),
    ]:
        _insert_occurrence(
            connection,
            occurrence_id=occurrence_id,
            document_id=document_id,
            timestamp=timestamp,
            vector=vector,
            context_text=context_text,
        )
    connection.close()

    snippets_path = tmp_path / "snippets.csv"
    output_path = tmp_path / "report.html"
    _snippet_rows().to_csv(snippets_path, index=False)

    write_snippet_report(snippets_path, output_path, db=db_path, top_periods=1, top_snippets=1)

    content = output_path.read_text(encoding="utf-8")
    assert "Sense inventory" in content
