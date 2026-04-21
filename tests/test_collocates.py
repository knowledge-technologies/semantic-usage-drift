from collections import Counter
from typing import cast

import duckdb
import numpy as np
import pandas as pd

from tracecc.collocates import (
    CollocatePrefixIndex,
    collocate_counts,
    extract_collocates,
    high_drift_periods,
    interval_collocate_counts,
    keyness_records,
    normalize_collocate_periods,
    tokenize,
)
from tracecc.db import ensure_schema


def test_high_drift_periods_uses_per_concept_percentile() -> None:
    scores = pd.DataFrame(
        [
            {"concept_id": "a", "score": 1.0},
            {"concept_id": "a", "score": 2.0},
            {"concept_id": "a", "score": 10.0},
            {"concept_id": "b", "score": 100.0},
            {"concept_id": "b", "score": 200.0},
            {"concept_id": "b", "score": 1000.0},
        ]
    )

    periods = high_drift_periods(scores, percentile=0.5)

    assert list(zip(periods["concept_id"], periods["score"], strict=True)) == [
        ("a", 10.0),
        ("b", 1000.0),
    ]


def test_normalize_collocate_periods_swaps_adjacent_scores_to_current_after_baseline() -> None:
    scores = pd.DataFrame(
        [
            {
                "concept_id": "patient",
                "window_start": pd.Timestamp("2020-01-01"),
                "window_end": pd.Timestamp("2020-02-01"),
                "comparison_start": pd.Timestamp("2020-02-01"),
                "comparison_end": pd.Timestamp("2020-03-01"),
                "score": 1.0,
                "method": "srp_race_mom_adjacent",
            }
        ]
    )

    normalized = normalize_collocate_periods(scores)

    assert normalized.iloc[0]["comparison_start"] == pd.Timestamp("2020-01-01")
    assert normalized.iloc[0]["comparison_end"] == pd.Timestamp("2020-02-01")
    assert normalized.iloc[0]["window_start"] == pd.Timestamp("2020-02-01")
    assert normalized.iloc[0]["window_end"] == pd.Timestamp("2020-03-01")


def test_tokenize_filters_stopwords_and_punctuation() -> None:
    assert tokenize("The patient, and illness!") == ["patient", "illness"]


def test_tokenize_filters_short_collocate_fragments() -> None:
    assert tokenize("don\u2019t it\u2019s I\u2019d D. M.D. medicine") == ["medicine"]


def test_collocate_counts_excludes_target_tokens() -> None:
    contexts = pd.DataFrame({"context_text": ["patient suffered fever", "patient reported fever"]})

    counts = collocate_counts(
        contexts,
        target_terms={"patient"},
        stopwords=frozenset(),
    )

    assert counts["patient"] == 0
    assert counts["fever"] == 2


def test_prefix_interval_counts_match_direct_half_open_counts() -> None:
    contexts = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-03"]),
            "context_text": [
                "patient received care",
                "patient had fever",
                "patient fever worsened",
                "patient received medicine",
            ],
        }
    )
    index = CollocatePrefixIndex(
        contexts,
        target_terms={"patient"},
        stopwords=frozenset(),
    )
    start = cast(pd.Timestamp, pd.Timestamp("2020-01-02"))
    end = cast(pd.Timestamp, pd.Timestamp("2020-01-03"))

    counts = interval_collocate_counts(
        index,
        start=start,
        end=end,
        cache={},
    )
    direct = collocate_counts(
        cast(
            pd.DataFrame,
            contexts[
                (contexts["timestamp"] >= pd.Timestamp("2020-01-02"))
                & (contexts["timestamp"] < pd.Timestamp("2020-01-03"))
            ],
        ),
        target_terms={"patient"},
        stopwords=frozenset(),
    )

    assert counts == direct
    assert counts == Counter({"had": 1, "fever": 1})


def test_keyness_keeps_both_current_and_baseline_specific_collocates() -> None:
    rows = keyness_records(
        current=Counter({"fever": 5, "care": 2}),
        baseline=Counter({"fever": 1, "care": 10}),
        min_count=1,
        top=5,
    )

    fever = next(row for row in rows if row["collocate"] == "fever")
    assert cast(float, fever["keyness"]) > 0
    care = next(row for row in rows if row["collocate"] == "care")
    assert cast(float, care["keyness"]) < 0


def test_extract_collocates_from_high_drift_period() -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    connection.execute(
        """
        INSERT INTO targets (concept_id, term, normalized_term)
        VALUES ('patient', 'patient', 'patient')
        """
    )
    rows = [
        ("b1", "patient", "patient received care", "2020-01-01"),
        ("b2", "patient", "patient received care", "2020-01-02"),
        ("c1", "patient", "patient had fever", "2020-02-01"),
        ("c2", "patient", "patient fever worsened", "2020-02-02"),
    ]
    for occurrence_id, concept_id, context_text, timestamp in rows:
        connection.execute(
            """
            INSERT INTO occurrences (
                occurrence_id, document_id, concept_id, term, char_start, char_end,
                context_text, timestamp
            )
            VALUES (?, ?, ?, 'patient', 0, 7, ?, ?)
            """,
            [occurrence_id, f"doc-{occurrence_id}", concept_id, context_text, timestamp],
        )
    scores = pd.DataFrame(
        [
            {
                "concept_id": "patient",
                "window_start": pd.Timestamp("2020-02-01"),
                "window_end": pd.Timestamp("2020-03-01"),
                "comparison_start": pd.Timestamp("2020-01-01"),
                "comparison_end": pd.Timestamp("2020-02-01"),
                "score": 1.0,
            },
            {
                "concept_id": "patient",
                "window_start": pd.Timestamp("2020-01-01"),
                "window_end": pd.Timestamp("2020-02-01"),
                "comparison_start": pd.Timestamp("2019-01-01"),
                "comparison_end": pd.Timestamp("2020-01-01"),
                "score": 0.1,
            },
        ]
    )

    periods, collocates = extract_collocates(
        connection,
        scores,
        percentile=0.5,
        top=5,
        min_count=1,
        use_stopwords=True,
    )

    assert len(periods) == 1
    assert "fever" in set(collocates["collocate"])
    assert "care" in set(collocates["collocate"])
    assert np.isclose(collocates.iloc[0]["drift_score"], 1.0)
