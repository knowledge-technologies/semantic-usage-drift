import duckdb
import pandas as pd
import pytest

from tracecc.db import ensure_schema
from tracecc.explorer_data import (
    analyze_manual_selection,
    concept_multiscale_scores,
    concept_timeline,
    merge_intervals,
    search_terms,
    smooth_series,
)


def _insert_occurrence(
    connection: duckdb.DuckDBPyConnection,
    *,
    occurrence_id: str,
    document_id: str,
    timestamp: str,
    vector: list[float],
    term: str = "sense",
    concept_id: str = "sense",
) -> None:
    connection.execute(
        """
        INSERT INTO documents (document_id, timestamp, text, metadata, source_file)
        VALUES (?, ?, ?, '{}', 'test.csv')
        """,
        [document_id, timestamp, f"{term} example in {document_id}"],
    )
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
        VALUES (?, ?, ?, ?, 0, ?, ?, ?)
        """,
        [
            occurrence_id,
            document_id,
            concept_id,
            term,
            len(term),
            f"{term} context {document_id}",
            timestamp,
        ],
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


def test_merge_intervals_merges_overlapping_and_adjacent_days() -> None:
    merged = merge_intervals(
        [
            {"start_date": "2020-01-03", "end_date": "2020-01-03"},
            {"start_date": "2020-01-01", "end_date": "2020-01-02"},
            {"start_date": "2020-01-04", "end_date": "2020-01-05"},
        ]
    )

    assert [(interval.display_start, interval.display_end) for interval in merged] == [
        ("2020-01-01", "2020-01-05")
    ]


def test_concept_timeline_returns_daily_counts() -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    _insert_occurrence(
        connection,
        occurrence_id="o1",
        document_id="d1",
        timestamp="2020-01-01",
        vector=[1.0, 0.0],
    )
    _insert_occurrence(
        connection,
        occurrence_id="o2",
        document_id="d2",
        timestamp="2020-01-01",
        vector=[1.0, 0.0],
    )
    _insert_occurrence(
        connection,
        occurrence_id="o3",
        document_id="d3",
        timestamp="2020-01-02",
        vector=[0.0, 1.0],
    )

    timeline = concept_timeline(connection, concept_id="sense")

    assert timeline.to_dict("records") == [
        {"day": pd.Timestamp("2020-01-01"), "occurrence_count": 2},
        {"day": pd.Timestamp("2020-01-02"), "occurrence_count": 1},
    ]


def test_concept_multiscale_scores_returns_full_intervals_and_timeline_anchor() -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    connection.execute(
        """
        INSERT INTO drift_scores (
            concept_id,
            window_start,
            window_end,
            comparison_start,
            comparison_end,
            score,
            weighted_score,
            left_impurity,
            right_impurity,
            left_count,
            right_count,
            min_support,
            scale,
            method
        )
        VALUES (
            'sense',
            '2020-01-01',
            '2020-01-15',
            '2020-01-15',
            '2020-01-29',
            0.2,
            0.8,
            0.0,
            0.0,
            12,
            14,
            10,
            '14D',
            'prototype32_adjacent'
        )
        """
    )

    scores = concept_multiscale_scores(connection, concept_id="sense")

    assert list(scores.columns) == [
        "concept_id",
        "window_start",
        "window_end",
        "comparison_start",
        "comparison_end",
        "score",
        "weighted_score",
        "min_support",
        "scale",
        "method",
        "timeline_x",
    ]
    assert scores.iloc[0]["window_end"] == pd.Timestamp("2020-01-15")
    assert scores.iloc[0]["comparison_end"] == pd.Timestamp("2020-01-29")
    assert scores.iloc[0]["timeline_x"] == pd.Timestamp("2020-01-15")


def test_search_terms_falls_back_to_occurrences_without_targets() -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    _insert_occurrence(
        connection,
        occurrence_id="o1",
        document_id="d1",
        timestamp="2020-01-01",
        vector=[1.0, 0.0],
        term="social work",
        concept_id="social_work",
    )

    options = search_terms(connection, query="social", limit=10)

    assert options == [
        {
            "label": "social work [social_work] (1 occurrences)",
            "value": "social_work",
        }
    ]


def test_search_terms_returns_one_option_per_concept_with_total_count() -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    connection.execute(
        """
        INSERT INTO targets (concept_id, term, normalized_term)
        VALUES
            ('val', 'val', 'val'),
            ('val', 'valu', 'valu'),
            ('val', 'valoma', 'valoma')
        """
    )
    _insert_occurrence(
        connection,
        occurrence_id="o1",
        document_id="d1",
        timestamp="2020-01-01",
        vector=[1.0, 0.0],
        term="val",
        concept_id="val",
    )
    _insert_occurrence(
        connection,
        occurrence_id="o2",
        document_id="d2",
        timestamp="2020-01-02",
        vector=[1.0, 0.0],
        term="valu",
        concept_id="val",
    )

    options = search_terms(connection, query="val", limit=10)

    assert options == [
        {
            "label": "val [val] (2 occurrences)",
            "value": "val",
        }
    ]


def test_manual_selection_rejects_cross_side_overlap() -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)

    with pytest.raises(ValueError, match="must not overlap"):
        analyze_manual_selection(
            connection,
            concept_id="sense",
            baseline_periods=[{"start_date": "2020-01-01", "end_date": "2020-01-03"}],
            current_periods=[{"start_date": "2020-01-03", "end_date": "2020-01-04"}],
        )


def test_manual_selection_balances_samples_and_emits_snippets() -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    connection.execute(
        """
        INSERT INTO targets (concept_id, term, normalized_term)
        VALUES ('sense', 'sense', 'sense')
        """
    )
    for index in range(3):
        _insert_occurrence(
            connection,
            occurrence_id=f"b{index}",
            document_id=f"db{index}",
            timestamp=f"2020-01-0{index + 1}",
            vector=[1.0, 0.0],
        )
    for index in range(6):
        _insert_occurrence(
            connection,
            occurrence_id=f"c{index}",
            document_id=f"dc{index}",
            timestamp=f"2020-02-0{(index % 6) + 1}",
            vector=[0.0, 1.0],
        )

    result = analyze_manual_selection(
        connection,
        concept_id="sense",
        baseline_periods=[{"start_date": "2020-01-01", "end_date": "2020-01-03"}],
        current_periods=[
            {"start_date": "2020-02-01", "end_date": "2020-02-02"},
            {"start_date": "2020-02-04", "end_date": "2020-02-06"},
        ],
        sample_fraction=1.0,
        min_sample=1,
        max_sample=20,
        mutual_k=2,
        snippet_top=2,
        snippet_context_words=3,
        vector_dim=2,
        precision="float32",
    )

    assert result.baseline.occurrence_count == 3
    assert result.current.occurrence_count == 5
    assert result.baseline.sampled_count == 3
    assert result.current.sampled_count == 3
    assert result.communities
    assert set(result.snippets["side"]) == {"baseline", "current"}
    assert result.snippets["rank"].max() == 2


def test_concept_multiscale_scores_uses_adjacent_anchor_for_timeline_x() -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    connection.execute(
        """
        INSERT INTO drift_scores (
            concept_id,
            window_start,
            window_end,
            comparison_start,
            comparison_end,
            score,
            left_count,
            right_count,
            min_support,
            method
        )
        VALUES
            (
                'sense', '2020-02-01', '2020-02-02', '2020-01-01', '2020-01-02',
                0.4, 10, 10, 10, 'prototype32_adjacent'
            ),
            (
                'sense', '2020-03-01', '2020-03-02', '2020-02-01', '2020-02-02',
                0.2, 10, 10, 20, 'prototype32_event'
            )
        """
    )

    frame = concept_multiscale_scores(connection, concept_id="sense")

    assert frame["timeline_x"].tolist() == [
        pd.Timestamp("2020-01-01"),
        pd.Timestamp("2020-03-01"),
    ]


def test_smooth_series_preserves_length() -> None:
    series = pd.Series([1.0, 3.0, 5.0, 7.0])

    smoothed = smooth_series(series)

    assert len(smoothed) == len(series)
    assert smoothed.iloc[0] > 0.0
