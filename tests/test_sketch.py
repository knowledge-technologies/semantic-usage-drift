from collections import Counter
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from tracecc.db import ensure_schema
from tracecc.sketch import (
    build_sketches,
    cosine_distance,
    detect_drift,
    normalized_l1_against_baseline,
    normalized_l1_distance,
    vector_signatures,
)


def _insert_vector(
    connection: duckdb.DuckDBPyConnection,
    occurrence_id: str,
    timestamp: str,
    vector: list[float],
) -> None:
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
        VALUES (?, 'concept', ?, ?, 'fake', ?, ?)
        """,
        [occurrence_id, f"doc-{occurrence_id}", timestamp, len(vector), vector],
    )


def test_vector_signatures_are_deterministic() -> None:
    hyperplanes = np.ones((2, 3, 2))

    signatures = vector_signatures([1.0, -0.5], hyperplanes)

    assert signatures == ["111", "111"]


def test_cosine_distance() -> None:
    assert cosine_distance({"a": 1}, {"a": 1}) == 0.0
    assert np.isclose(cosine_distance({"a": 1}, {"b": 1}), 1.0)


def test_normalized_l1_distance_ignores_scale() -> None:
    assert normalized_l1_distance({"a": 1}, {"a": 100}) == 0.0
    assert normalized_l1_distance({"a": 1}, {"b": 1}) == 1.0


def test_normalized_l1_against_baseline_matches_full_distance() -> None:
    baseline = {"a": 10, "b": 30, "c": 60}
    current = {"a": 4, "d": 6}

    assert np.isclose(
        normalized_l1_against_baseline(baseline, current),
        normalized_l1_distance(baseline, current),
    )


def test_build_sketches_and_detect_drift(tmp_path: Path) -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    _insert_vector(connection, "a", "2020-01-01", [1.0, 0.0])
    _insert_vector(connection, "b", "2020-01-02", [1.0, 0.0])
    _insert_vector(connection, "c", "2020-01-03", [-1.0, 0.0])
    _insert_vector(connection, "d", "2020-01-04", [-1.0, 0.0])

    sketch_count = build_sketches(connection, num_tables=4, num_bits=8, seed=7)
    scores = detect_drift(
        connection,
        window="2D",
        num_tables=4,
        num_bits=8,
        seed=7,
        out_dir=tmp_path,
    )

    assert sketch_count > 0
    assert not scores.empty
    assert Path(tmp_path / "drift_scores.csv").exists()
    assert Path(tmp_path / "drift_scores.parquet").exists()
    assert connection.execute("SELECT count(*) FROM drift_scores").fetchone() == (len(scores),)


def test_detect_drift_against_previous_baseline(tmp_path: Path) -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    _insert_vector(connection, "a", "2020-01-01", [1.0, 0.0])
    _insert_vector(connection, "b", "2020-01-02", [1.0, 0.0])
    _insert_vector(connection, "c", "2020-01-03", [-1.0, 0.0])
    _insert_vector(connection, "d", "2020-01-04", [-1.0, 0.0])
    build_sketches(connection, num_tables=4, num_bits=8, seed=7)

    scores = detect_drift(
        connection,
        window="2D",
        num_tables=4,
        num_bits=8,
        seed=7,
        out_dir=tmp_path,
        baseline="previous",
    )

    assert not scores.empty
    assert set(scores["method"]) == {"lsh_previous_normalized_l1"}
    assert (scores["left_count"] > scores["right_count"]).any()


def test_previous_baseline_scores_match_naive_aggregation() -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    _insert_vector(connection, "a", "2020-01-01", [1.0, 0.0])
    _insert_vector(connection, "b", "2020-01-02", [1.0, 0.0])
    _insert_vector(connection, "c", "2020-01-03", [-1.0, 0.0])
    _insert_vector(connection, "d", "2020-01-04", [-1.0, 0.0])
    build_sketches(connection, num_tables=4, num_bits=8, seed=7)

    scores = detect_drift(
        connection,
        window="2D",
        num_tables=4,
        num_bits=8,
        seed=7,
        baseline="previous",
    )
    sketches = connection.execute(
        """
        SELECT temporal_unit, table_index, signature, count
        FROM sketches
        WHERE concept_id = 'concept'
        """
    ).fetchdf()
    sketches["temporal_unit"] = pd.to_datetime(sketches["temporal_unit"])

    for row in scores.itertuples(index=False, name=None):
        concept_id, window_start, window_end, *_rest = row
        score = row[5]
        previous = sketches[sketches["temporal_unit"] < window_start]
        current = sketches[
            (sketches["temporal_unit"] >= window_start) & (sketches["temporal_unit"] < window_end)
        ]
        previous_counts: Counter[str] = Counter()
        current_counts: Counter[str] = Counter()
        for _date, table, signature, count in previous.itertuples(index=False, name=None):
            previous_counts[f"{table}:{signature}"] += int(count)
        for _date, table, signature, count in current.itertuples(index=False, name=None):
            current_counts[f"{table}:{signature}"] += int(count)
        assert concept_id == "concept"
        assert np.isclose(score, normalized_l1_distance(previous_counts, current_counts))


def test_detect_drift_empty_sketches() -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)

    scores = detect_drift(connection)

    assert isinstance(scores, pd.DataFrame)
    assert scores.empty
