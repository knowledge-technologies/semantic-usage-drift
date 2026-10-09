from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
import pytest

from tracecc.axis import parse_axis
from tracecc.db import ensure_schema
from tracecc.indexing import run_occurrence_indexing_pipeline
from tracecc.inventory.manual import _key, analyze_manual_selection, merge_intervals
from tracecc.report_data import prepare_report_inputs
from tracecc.rules import rules_from_lines

BASELINE = [{"start_date": "1997-01-01", "end_date": "1997-12-31"}]
CURRENT = [{"start_date": "2018-01-01", "end_date": "2018-12-31"}]


def _manual_connection() -> duckdb.DuckDBPyConnection:
    """Six 1997 and six 2018 documents with distinct contexts, plus one reprint."""
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    rng = np.random.default_rng(3)
    vocabulary = [f"{stem}{suffix}" for stem in "bcdfgklmnprstvz" for suffix in ("ar", "en", "ol")]
    documents = []
    for year in (1997, 2018):
        for index in range(6):
            words = rng.choice(vocabulary, size=8, replace=False)
            body = " ".join([*words[:4], "val", *words[4:]])
            documents.append((f"{year}-{index}", f"{year}-0{index + 1}-15", body))
    # A reprint of the first 1997 text is not a separate observation.
    documents.append(("1997-reprint", "1997-09-01", documents[0][2]))
    connection.executemany(
        """
        INSERT INTO documents (document_id, metadata, body, source_file)
        VALUES (?, json_object('date', CAST(? AS TEXT)), ?, 'test')
        """,
        documents,
    )
    run_occurrence_indexing_pipeline(connection, rules_from_lines(["-*", "+val:concept=val"]))
    connection.execute(
        """
        INSERT INTO occurrence_embeddings (occurrence_id, model_name, dimension, vector)
        SELECT occurrence_id, 'fake', 3,
               CASE WHEN document_id LIKE '1997%' THEN [1.0, 0.1, 0.0]
                    ELSE [0.0, 0.1, 1.0] END
        FROM occurrence_spans
        """
    )
    return connection


def test_manual_selection_compares_balanced_period_samples() -> None:
    connection = _manual_connection()

    analysis = analyze_manual_selection(
        connection,
        prepare_report_inputs(connection, axis=parse_axis("$.date:date")),
        concept_id="val",
        baseline_periods=BASELINE,
        current_periods=CURRENT,
        sample_fraction=1.0,
        min_sample=1,
        max_sample=100,
        snippet_top=2,
        snippet_context_words=3,
    )

    assert analysis.baseline.occurrence_count == 6
    assert analysis.current.occurrence_count == 6
    assert analysis.baseline.sampled_count == analysis.current.sampled_count == 6
    assert sum(c.baseline_size for c in analysis.communities) == 6
    assert sum(c.current_size for c in analysis.communities) == 6
    assert set(analysis.snippets["side"]) == {"baseline", "current"}
    assert all("val" in snippet for snippet in analysis.snippets["snippet"])
    assert "1997-reprint" not in set(analysis.snippets["document_id"])
    connection.close()


def test_manual_selection_validates_periods() -> None:
    connection = _manual_connection()
    inputs = prepare_report_inputs(connection, axis=parse_axis("$.date:date"))

    with pytest.raises(ValueError, match="must not overlap"):
        analyze_manual_selection(
            connection, inputs, concept_id="val", baseline_periods=BASELINE,
            current_periods=BASELINE,
        )
    with pytest.raises(ValueError, match="baseline selection is empty"):
        analyze_manual_selection(
            connection, inputs, concept_id="val", baseline_periods=[], current_periods=CURRENT
        )
    connection.close()


def test_merge_intervals_merges_overlapping_inclusive_days() -> None:
    merged = merge_intervals(
        [
            {"start_date": "2020-01-05", "end_date": "2020-01-10"},
            {"start_date": "2020-01-01", "end_date": "2020-01-04"},
            {"start_date": "2020-02-01", "end_date": "2020-02-01"},
        ]
    )

    assert [(item.start, item.end) for item in merged] == [
        (pd.Timestamp("2020-01-01"), pd.Timestamp("2020-01-11")),
        (pd.Timestamp("2020-02-01"), pd.Timestamp("2020-02-02")),
    ]
    assert merged[0].display_end == "2020-01-10"


@pytest.mark.parametrize("year", [1600, 2300])
def test_timestamp_comparison_keeps_microsecond_precision(year: int) -> None:
    start = pd.Timestamp(f"{year}-01-01 09:00:00.000001")
    end = pd.Timestamp(f"{year}-01-01 10:00:01.000002")

    assert _key(end) - _key(start) == 3_601_000_001
    assert _key(pd.Timestamp(f"{year}-01-02")) > _key(end)


@pytest.mark.parametrize("year", [1600, 2300])
def test_merge_intervals_outside_nanosecond_range(year: int) -> None:
    merged = merge_intervals([
        {"start_date": f"{year}-01-05", "end_date": f"{year}-01-10"},
        {"start_date": f"{year}-01-01", "end_date": f"{year}-01-04"},
    ])

    assert len(merged) == 1
    assert merged[0].display_start == f"{year}-01-01"
    assert merged[0].display_end == f"{year}-01-10"
    with pytest.raises(ValueError, match="must be on or after"):
        merge_intervals([
            {"start_date": f"{year}-02-01", "end_date": f"{year}-01-31"},
        ])


def test_manual_selection_compares_historical_periods() -> None:
    connection = _manual_connection()
    connection.execute("""
        UPDATE documents
        SET metadata = json_object('date', replace(
            replace(metadata->>'date', '1997', '1600'), '2018', '1650'
        ))
    """)
    inputs = prepare_report_inputs(connection, axis=parse_axis("$.date:date"))
    baseline = [{"start_date": "1600-01-01", "end_date": "1600-12-31"}]
    current = [{"start_date": "1650-01-01", "end_date": "1650-12-31"}]

    analysis = analyze_manual_selection(
        connection, inputs, concept_id="val", baseline_periods=baseline,
        current_periods=current, sample_fraction=1.0, min_sample=1, max_sample=100,
    )
    assert analysis.baseline.occurrence_count == analysis.current.occurrence_count == 6
    with pytest.raises(ValueError, match="must not overlap"):
        analyze_manual_selection(
            connection, inputs, concept_id="val", baseline_periods=baseline,
            current_periods=baseline,
        )
    connection.close()


def test_manual_selection_on_positions_never_uses_dates() -> None:
    connection = _manual_connection()
    inputs = prepare_report_inputs(connection)

    analysis = analyze_manual_selection(
        connection,
        inputs,
        concept_id="val",
        baseline_periods=[{"start_position": 1, "end_position": 6}],
        current_periods=[{"start_position": 7, "end_position": 12}],
        sample_fraction=1.0,
        min_sample=1,
        max_sample=100,
        snippet_top=1,
    )

    assert analysis.baseline.occurrence_count == analysis.current.occurrence_count == 6
    assert analysis.baseline.intervals[0].display_end == "6"
    assert "timestamp" not in analysis.snippets.columns
    assert analysis.snippets["bin_label"].str.startswith("position").all()
    assert analysis.snippets["passage_value"].tolist() == analysis.snippets[
        "coordinate_value"
    ].tolist()
    with pytest.raises(ValueError, match="baseline selection is empty"):
        analyze_manual_selection(
            connection, inputs, concept_id="val", baseline_periods=BASELINE,
            current_periods=CURRENT,
        )
    connection.close()
