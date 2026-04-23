from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from tracecc.db import ensure_schema
from tracecc.sketch import (
    build_prototype_sketches,
    build_sketches,
    cosine_distance,
    dense_race_score,
    detect_drift,
    detect_prototype_drift,
    l2_normalize_prefix,
    median_of_means,
    normalized_l1_against_baseline,
    normalized_l1_distance,
    prototype_apd_left_right,
    prototype_apd_right_right,
    prototype_metrics,
    prototype_score,
    resolve_drift_events,
    squared_l2_distance,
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


def test_l2_normalize_prefix_slices_before_normalizing() -> None:
    normalized = l2_normalize_prefix([3.0, 4.0, 100.0], vector_dim=2)

    assert np.allclose(normalized, [0.6, 0.8])


def test_dense_race_score_uses_median_of_means() -> None:
    left = np.array([[1, 0], [1, 0], [0, 1], [0, 1]])
    right = np.array([[1, 0], [0, 1], [1, 0], [0, 1]])
    row_scores = [
        squared_l2_distance(left_row, right_row, left_n=1, right_n=1)
        for left_row, right_row in zip(left, right, strict=True)
    ]

    assert dense_race_score(left, right, left_n=1, right_n=1, mom_groups=2) == median_of_means(
        row_scores,
        groups=2,
    )


def test_prototype_score_uses_mean_vectors() -> None:
    left = np.array([2.0, 0.0])
    right = np.array([0.0, 2.0])

    assert prototype_score(left, right, left_n=2, right_n=2) == 1.0


def test_prototype_score_does_not_renormalize_interval_means() -> None:
    left = np.array([2.0, 0.0])
    right = np.array([1.0, 1.0])

    assert prototype_score(left, right, left_n=2, right_n=2) == 0.25


def test_prototype_apd_uses_interval_means() -> None:
    left = np.array([2.0, 0.0])
    right = np.array([1.0, 1.0])

    assert prototype_apd_left_right(left, right, left_n=2, right_n=2) == 0.5
    assert prototype_apd_right_right(right, right_n=2) == 0.5


def test_prototype_metrics_return_score_and_apd_diagnostics() -> None:
    left = np.array([2.0, 0.0])
    right = np.array([1.0, 1.0])

    metrics = prototype_metrics(left, right, left_n=2, right_n=2)

    assert metrics == {
        "score": 0.25,
        "apd_left_right": 0.5,
        "apd_right_right": 0.5,
    }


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

    sketch_count = build_sketches(
        connection,
        num_rows=4,
        num_bits=2,
        vector_dim=2,
        seed=7,
    )
    scores = detect_drift(
        connection,
        window="2D",
        num_rows=4,
        num_bits=2,
        vector_dim=2,
        mom_groups=2,
        seed=7,
        out_dir=tmp_path,
        min_supports=[1],
    )

    assert sketch_count > 0
    assert connection.execute("SELECT count(*) FROM race_atom_k2").fetchone() == (16,)
    assert connection.execute("SELECT count(*) FROM race_prefix_k2").fetchone() == (16,)
    assert not scores.empty
    assert set(scores["method"]) == {"srp_race_mom_adjacent"}
    assert set(scores["min_support"]) == {1}
    assert Path(tmp_path / "drift_scores.csv").exists()
    assert Path(tmp_path / "drift_scores.parquet").exists()
    assert connection.execute("SELECT count(*) FROM drift_scores").fetchone() == (len(scores),)


def test_detect_drift_against_expanding_previous_baseline(tmp_path: Path) -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    _insert_vector(connection, "a", "2020-01-01", [1.0, 0.0])
    _insert_vector(connection, "b", "2020-01-02", [1.0, 0.0])
    _insert_vector(connection, "c", "2020-01-03", [-1.0, 0.0])
    _insert_vector(connection, "d", "2020-01-04", [-1.0, 0.0])
    build_sketches(connection, num_rows=4, num_bits=2, vector_dim=2, seed=7)

    scores = detect_drift(
        connection,
        window="2D",
        num_rows=4,
        num_bits=2,
        vector_dim=2,
        mom_groups=2,
        seed=7,
        out_dir=tmp_path,
        baseline="previous",
        min_supports=[0],
    )

    assert not scores.empty
    assert set(scores["method"]) == {"srp_race_mom_expanding_previous"}
    assert (scores["left_count"] > scores["right_count"]).any()


def test_build_prototype_sketches_and_detect_drift(tmp_path: Path) -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    _insert_vector(connection, "a", "2020-01-01", [1.0, 0.0])
    _insert_vector(connection, "b", "2020-01-02", [1.0, 0.0])
    _insert_vector(connection, "c", "2020-01-03", [-1.0, 0.0])
    _insert_vector(connection, "d", "2020-01-04", [-1.0, 0.0])

    sketch_count = build_prototype_sketches(connection, vector_dim=2, precision="float16")
    scores = detect_prototype_drift(
        connection,
        window="2D",
        vector_dim=2,
        precision="float16",
        out_dir=tmp_path,
        min_supports=[1],
    )

    assert sketch_count == 4
    assert connection.execute("SELECT count(*) FROM prototype_atom_d2").fetchone() == (4,)
    assert connection.execute("SELECT count(*) FROM prototype_prefix_d2").fetchone() == (4,)
    assert not scores.empty
    assert set(scores["method"]) == {"prototype2_adjacent"}
    assert set(scores["min_support"]) == {1}
    assert Path(tmp_path / "drift_scores.csv").exists()
    assert Path(tmp_path / "drift_scores.parquet").exists()


def test_detect_drift_expands_current_window_for_support() -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    _insert_vector(connection, "a", "2020-01-01", [1.0, 0.0])
    _insert_vector(connection, "b", "2020-01-02", [-1.0, 0.0])
    _insert_vector(connection, "c", "2020-01-03", [-1.0, 0.0])
    _insert_vector(connection, "d", "2020-01-04", [-1.0, 0.0])
    build_sketches(connection, num_rows=4, num_bits=2, vector_dim=2, seed=7)

    scores = detect_drift(
        connection,
        window="1D",
        num_rows=4,
        num_bits=2,
        vector_dim=2,
        mom_groups=2,
        seed=7,
        baseline="previous",
        min_current_count=2,
        window_step="1D",
        max_window="3D",
    )
    expanded = scores[scores["window_start"] == pd.Timestamp("2020-01-02")]

    assert not expanded.empty
    assert expanded.iloc[0]["window_end"] == pd.Timestamp("2020-01-04")
    assert expanded.iloc[0]["right_count"] == 2


def test_detect_drift_skips_windows_without_support() -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    _insert_vector(connection, "a", "2020-01-01", [1.0, 0.0])
    _insert_vector(connection, "b", "2020-01-02", [-1.0, 0.0])
    _insert_vector(connection, "c", "2020-01-03", [-1.0, 0.0])
    build_sketches(connection, num_rows=4, num_bits=2, vector_dim=2, seed=7)

    scores = detect_drift(
        connection,
        window="1D",
        num_rows=4,
        num_bits=2,
        vector_dim=2,
        mom_groups=2,
        seed=7,
        baseline="previous",
        min_current_count=10,
        window_step="1D",
        max_window="2D",
    )

    assert scores.empty


def test_expanding_previous_baseline_starts_after_baseline_support() -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    _insert_vector(connection, "a", "2020-01-01", [1.0, 0.0])
    _insert_vector(connection, "b", "2020-01-02", [1.0, 0.0])
    _insert_vector(connection, "c", "2020-01-03", [-1.0, 0.0])
    _insert_vector(connection, "d", "2020-01-04", [-1.0, 0.0])
    build_sketches(connection, num_rows=4, num_bits=2, vector_dim=2, seed=7)

    scores = detect_drift(
        connection,
        window="1D",
        num_rows=4,
        num_bits=2,
        vector_dim=2,
        mom_groups=2,
        seed=7,
        baseline="previous",
        min_current_count=1,
        min_baseline_count=2,
        window_step="1D",
        max_window="1D",
    )

    assert not scores.empty
    assert scores["left_count"].min() >= 2
    assert scores["comparison_end"].min() == pd.Timestamp("2020-01-03")


def test_adjacent_baseline_requires_baseline_support() -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    _insert_vector(connection, "a", "2020-01-01", [1.0, 0.0])
    _insert_vector(connection, "b", "2020-01-02", [-1.0, 0.0])
    _insert_vector(connection, "c", "2020-01-03", [-1.0, 0.0])
    build_sketches(connection, num_rows=4, num_bits=2, vector_dim=2, seed=7)

    scores = detect_drift(
        connection,
        window="1D",
        num_rows=4,
        num_bits=2,
        vector_dim=2,
        mom_groups=2,
        seed=7,
        baseline="adjacent",
        min_current_count=1,
        min_baseline_count=2,
        window_step="1D",
        max_window="1D",
    )

    assert scores.empty


def test_adjacent_baseline_expands_previous_window_for_support() -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    _insert_vector(connection, "a", "2020-01-01", [1.0, 0.0])
    _insert_vector(connection, "b", "2020-01-02", [1.0, 0.0])
    _insert_vector(connection, "c", "2020-01-03", [-1.0, 0.0])
    _insert_vector(connection, "d", "2020-01-04", [-1.0, 0.0])
    build_sketches(connection, num_rows=4, num_bits=2, vector_dim=2, seed=7)

    scores = detect_drift(
        connection,
        window="1D",
        num_rows=4,
        num_bits=2,
        vector_dim=2,
        mom_groups=2,
        seed=7,
        baseline="adjacent",
        min_current_count=1,
        min_baseline_count=2,
        window_step="1D",
        max_window="2D",
    )
    expanded = scores[scores["comparison_start"] == pd.Timestamp("2020-01-03")]

    assert not expanded.empty
    assert expanded.iloc[0]["window_start"] == pd.Timestamp("2020-01-01")
    assert expanded.iloc[0]["left_count"] == 2


def test_detect_drift_emits_one_series_per_support_scale() -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    for index, timestamp in enumerate(pd.date_range("2020-01-01", periods=6, freq="D")):
        vector = [1.0, 0.0] if index < 3 else [-1.0, 0.0]
        _insert_vector(connection, f"occ-{index}", str(timestamp.date()), vector)
    build_sketches(connection, num_rows=4, num_bits=2, vector_dim=2, seed=7)

    scores = detect_drift(
        connection,
        window="2D",
        num_rows=4,
        num_bits=2,
        vector_dim=2,
        mom_groups=2,
        seed=7,
        baseline="adjacent",
        min_supports=[1, 2],
        window_step="1D",
        max_window="2D",
    )

    assert not scores.empty
    assert set(scores["method"]) == {"srp_race_mom_adjacent"}
    assert set(scores["min_support"]) == {1, 2}
    assert scores.groupby("min_support").size().min() > 0


def test_prefix_counts_match_atomic_counts() -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    _insert_vector(connection, "a", "2020-01-01", [1.0, 0.0])
    _insert_vector(connection, "b", "2020-01-02", [1.0, 0.0])
    _insert_vector(connection, "c", "2020-01-03", [-1.0, 0.0])
    _insert_vector(connection, "d", "2020-01-04", [-1.0, 0.0])
    build_sketches(connection, num_rows=4, num_bits=2, vector_dim=2, seed=7)

    final_prefix = connection.execute(
        """
        SELECT row_id, cum_n, cum_counts
        FROM race_prefix_k2
        WHERE concept_id = 'concept' AND atom_end = '2020-01-05'
        ORDER BY row_id
        """
    ).fetchall()

    assert len(final_prefix) == 4
    for _row_id, cum_n, cum_counts in final_prefix:
        assert cum_n == 4
        assert sum(cum_counts) == 4


def test_detect_drift_empty_sketches() -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)

    scores = detect_drift(connection)

    assert isinstance(scores, pd.DataFrame)
    assert scores.empty


def test_resolve_drift_events_collapses_overlapping_windows(tmp_path: Path) -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    for index, timestamp in enumerate(pd.date_range("2020-01-01", periods=4, freq="D")):
        _insert_vector(connection, f"left-{index}", str(timestamp.date()), [1.0, 0.0])
    for index, timestamp in enumerate(pd.date_range("2020-01-05", periods=4, freq="D")):
        _insert_vector(connection, f"right-{index}", str(timestamp.date()), [-1.0, 0.0])
    build_sketches(connection, num_rows=4, num_bits=2, vector_dim=2, seed=7)
    raw_scores = pd.DataFrame(
        [
            {
                "concept_id": "concept",
                "window_start": "2020-01-03",
                "window_end": "2020-01-07",
                "comparison_start": "2020-01-01",
                "comparison_end": "2020-01-03",
                "score": 0.9,
                "left_count": 2,
                "right_count": 4,
                "method": "srp_race_mom_expanding_previous",
            },
            {
                "concept_id": "concept",
                "window_start": "2020-01-04",
                "window_end": "2020-01-08",
                "comparison_start": "2020-01-01",
                "comparison_end": "2020-01-04",
                "score": 0.8,
                "left_count": 3,
                "right_count": 4,
                "method": "srp_race_mom_expanding_previous",
            },
            {
                "concept_id": "concept",
                "window_start": "2020-02-01",
                "window_end": "2020-02-02",
                "comparison_start": "2020-01-30",
                "comparison_end": "2020-02-01",
                "score": 0.1,
                "left_count": 1,
                "right_count": 1,
                "method": "srp_race_mom_expanding_previous",
            },
        ]
    )

    events = resolve_drift_events(
        connection,
        raw_scores,
        method="race",
        merge_days="7D",
        search_step="1D",
        window="2D",
        window_step="1D",
        max_window="4D",
        min_support=2,
        num_rows=4,
        num_bits=2,
        vector_dim=2,
        mom_groups=2,
        seed=7,
        out_dir=tmp_path,
    )

    assert len(events) == 1
    assert events.iloc[0]["method"] == "srp_race_mom_event"
    assert events.iloc[0]["source_window_count"] == 2
    assert events.iloc[0]["left_count"] >= 2
    assert events.iloc[0]["right_count"] >= 2
    assert Path(tmp_path / "events.csv").exists()
    assert Path(tmp_path / "event_scores.csv").exists()
    written = pd.read_csv(tmp_path / "event_scores.csv")
    assert "source_score_max" in written.columns


def test_resolve_drift_events_supports_prototype_method() -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    for index, timestamp in enumerate(pd.date_range("2020-01-01", periods=4, freq="D")):
        _insert_vector(connection, f"left-{index}", str(timestamp.date()), [1.0, 0.0])
    for index, timestamp in enumerate(pd.date_range("2020-01-05", periods=4, freq="D")):
        _insert_vector(connection, f"right-{index}", str(timestamp.date()), [-1.0, 0.0])
    build_prototype_sketches(connection, vector_dim=2, precision="float16")
    raw_scores = pd.DataFrame(
        [
            {
                "concept_id": "concept",
                "window_start": "2020-01-03",
                "window_end": "2020-01-07",
                "comparison_start": "2020-01-01",
                "comparison_end": "2020-01-03",
                "score": 0.9,
                "left_count": 2,
                "right_count": 4,
                "method": "prototype2_expanding_previous",
            },
            {
                "concept_id": "concept",
                "window_start": "2020-02-01",
                "window_end": "2020-02-02",
                "comparison_start": "2020-01-30",
                "comparison_end": "2020-02-01",
                "score": 0.1,
                "left_count": 1,
                "right_count": 1,
                "method": "prototype2_expanding_previous",
            },
        ]
    )

    events = resolve_drift_events(
        connection,
        raw_scores,
        method="prototype",
        resolver="alarm-boundary",
        merge_days="7D",
        search_step="1D",
        window="2D",
        window_step="1D",
        max_window="4D",
        min_support=2,
        vector_dim=2,
        precision="float16",
    )

    assert len(events) == 1
    assert events.iloc[0]["method"] == "prototype2_event"
    assert events.iloc[0]["left_count"] >= 2
    assert events.iloc[0]["right_count"] >= 2
    assert events.iloc[0]["score"] > 0.0
    assert events.iloc[0]["apd_left_right"] > 0.0
    assert events.iloc[0]["apd_right_right"] >= 0.0


def test_resolve_drift_events_supports_multiscale_ruptures() -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    for index, timestamp in enumerate(pd.date_range("2020-01-01", periods=6, freq="D")):
        _insert_vector(connection, f"left-{index}", str(timestamp.date()), [1.0, 0.0])
    for index, timestamp in enumerate(pd.date_range("2020-01-07", periods=6, freq="D")):
        _insert_vector(connection, f"right-{index}", str(timestamp.date()), [-1.0, 0.0])
    build_prototype_sketches(connection, vector_dim=2, precision="float16")
    rows: list[dict[str, object]] = []
    anchors = pd.date_range("2020-01-01", periods=6, freq="D")
    scores_by_anchor = [0.02, 0.03, 0.9, 0.85, 0.04, 0.03]
    for support in [10, 20]:
        for anchor, score in zip(anchors, scores_by_anchor, strict=True):
            rows.append(
                {
                    "concept_id": "concept",
                    "window_start": anchor - pd.Timedelta(days=1),
                    "window_end": anchor,
                    "comparison_start": anchor,
                    "comparison_end": anchor + pd.Timedelta(days=1),
                    "score": score if support == 20 else score * 0.8,
                    "left_count": support,
                    "right_count": support,
                    "min_support": support,
                    "method": "prototype32_adjacent",
                }
            )
    raw_scores = pd.DataFrame(rows)

    events = resolve_drift_events(
        connection,
        raw_scores,
        method="prototype",
        resolver="multiscale-ruptures",
        vector_dim=2,
        precision="float16",
    )

    assert len(events) == 1
    assert events.iloc[0]["method"] == "ruptures_score_segment"
    assert events.iloc[0]["window_start"] == pd.Timestamp("2020-01-03")
    assert events.iloc[0]["comparison_end"] == pd.Timestamp("2020-01-03")
    assert events.iloc[0]["apd_left_right"] >= 0.0
    assert events.iloc[0]["apd_right_right"] >= 0.0


def test_resolve_drift_events_defaults_to_prototype_vector_segments() -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    for index, timestamp in enumerate(pd.date_range("2020-01-01", periods=4, freq="D")):
        _insert_vector(connection, f"left-{index}", str(timestamp.date()), [1.0, 0.0])
    for index, timestamp in enumerate(pd.date_range("2020-01-05", periods=4, freq="D")):
        _insert_vector(connection, f"right-{index}", str(timestamp.date()), [-1.0, 0.0])
    build_prototype_sketches(connection, vector_dim=2, precision="float16")
    raw_scores = pd.DataFrame(
        [
            {
                "concept_id": "concept",
                "window_start": "2020-01-01",
                "window_end": "2020-01-03",
                "comparison_start": "2019-12-01",
                "comparison_end": "2020-01-01",
                "score": 0.1,
                "left_count": 2,
                "right_count": 2,
                "method": "prototype2_expanding_previous",
            },
            {
                "concept_id": "concept",
                "window_start": "2020-01-05",
                "window_end": "2020-01-07",
                "comparison_start": "2020-01-01",
                "comparison_end": "2020-01-05",
                "score": 0.9,
                "left_count": 4,
                "right_count": 2,
                "method": "prototype2_expanding_previous",
            },
        ]
    )

    events = resolve_drift_events(
        connection,
        raw_scores,
        method="prototype",
        min_support=1,
        event_min_support=1,
        vector_dim=2,
        precision="float16",
    )

    assert len(events) == 1
    assert events.iloc[0]["method"] == "prototype_vector_segment"
    assert events.iloc[0]["comparison_start"] == pd.Timestamp("2020-01-01")
    assert events.iloc[0]["comparison_end"] == pd.Timestamp("2020-01-05")
    assert events.iloc[0]["window_start"] == pd.Timestamp("2020-01-05")
    assert events.iloc[0]["window_end"] == pd.Timestamp("2020-01-09")
    assert events.iloc[0]["score"] > 1.0
    assert events.iloc[0]["apd_left_right"] > 1.0
    assert events.iloc[0]["apd_right_right"] == 0.0


def test_prototype_segments_report_high_transition_without_drift_alarm() -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    for index, timestamp in enumerate(pd.date_range("2020-01-01", periods=4, freq="D")):
        _insert_vector(connection, f"before-{index}", str(timestamp.date()), [1.0, 0.0])
    for index, timestamp in enumerate(pd.date_range("2020-01-05", periods=4, freq="D")):
        _insert_vector(connection, f"after-{index}", str(timestamp.date()), [-1.0, 0.0])
    build_prototype_sketches(connection, vector_dim=2, precision="float16")
    raw_scores = pd.DataFrame(
        [
            {
                "concept_id": "concept",
                "window_start": "2020-01-05",
                "window_end": "2020-01-07",
                "comparison_start": "2020-01-01",
                "comparison_end": "2020-01-05",
                "score": 0.1,
                "left_count": 4,
                "right_count": 2,
                "method": "prototype2_expanding_previous",
            },
            {
                "concept_id": "concept",
                "window_start": "2020-02-01",
                "window_end": "2020-02-02",
                "comparison_start": "2020-01-01",
                "comparison_end": "2020-02-01",
                "score": 0.2,
                "left_count": 8,
                "right_count": 1,
                "method": "prototype2_expanding_previous",
            },
        ]
    )

    events = resolve_drift_events(
        connection,
        raw_scores,
        method="prototype",
        min_support=1,
        event_min_support=1,
        vector_dim=2,
        precision="float16",
    )

    assert len(events) == 1
    assert events.iloc[0]["boundary_status"] == "segmented_transition_alarm"
    assert events.iloc[0]["event_date"] == pd.Timestamp("2020-01-05")
    assert events.iloc[0]["source_score_max"] == 0.1
    assert events.iloc[0]["score"] > 1.0


def test_resolve_expanding_previous_events_searches_inside_current_window_cluster() -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    for index, timestamp in enumerate(pd.date_range("2020-01-01", periods=6, freq="D")):
        _insert_vector(connection, f"left-{index}", str(timestamp.date()), [1.0, 0.0])
    for index, timestamp in enumerate(pd.date_range("2020-01-07", periods=6, freq="D")):
        _insert_vector(connection, f"right-{index}", str(timestamp.date()), [-1.0, 0.0])
    build_sketches(connection, num_rows=4, num_bits=2, vector_dim=2, seed=7)
    raw_scores = pd.DataFrame(
        [
            {
                "concept_id": "concept",
                "window_start": "2020-01-07",
                "window_end": "2020-01-13",
                "comparison_start": "2020-01-01",
                "comparison_end": "2020-01-07",
                "score": 0.9,
                "left_count": 6,
                "right_count": 6,
                "method": "srp_race_mom_expanding_previous",
            },
            {
                "concept_id": "concept",
                "window_start": "2020-01-08",
                "window_end": "2020-01-13",
                "comparison_start": "2020-01-01",
                "comparison_end": "2020-01-08",
                "score": 0.8,
                "left_count": 7,
                "right_count": 5,
                "method": "srp_race_mom_expanding_previous",
            },
            {
                "concept_id": "concept",
                "window_start": "2020-02-01",
                "window_end": "2020-02-02",
                "comparison_start": "2020-01-01",
                "comparison_end": "2020-02-01",
                "score": 0.1,
                "left_count": 12,
                "right_count": 0,
                "method": "srp_race_mom_expanding_previous",
            },
        ]
    )

    events = resolve_drift_events(
        connection,
        raw_scores,
        method="race",
        merge_days="7D",
        search_step="1D",
        window="2D",
        window_step="1D",
        max_window="6D",
        min_support=2,
        num_rows=4,
        num_bits=2,
        vector_dim=2,
        mom_groups=2,
        seed=7,
    )

    assert len(events) == 1
    assert events.iloc[0]["event_date"] >= pd.Timestamp("2020-01-07")
    assert events.iloc[0]["event_date"] < pd.Timestamp("2020-01-13")


def test_resolve_events_can_start_before_alarm_window() -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    for index, timestamp in enumerate(pd.date_range("2020-01-01", periods=5, freq="D")):
        _insert_vector(connection, f"before-{index}", str(timestamp.date()), [1.0, 0.0])
    for index, timestamp in enumerate(pd.date_range("2020-01-06", periods=5, freq="D")):
        _insert_vector(connection, f"during-{index}", str(timestamp.date()), [-1.0, 0.0])
    for index, timestamp in enumerate(pd.date_range("2020-01-11", periods=5, freq="D")):
        _insert_vector(connection, f"after-{index}", str(timestamp.date()), [1.0, 0.0])
    build_sketches(connection, num_rows=4, num_bits=2, vector_dim=2, seed=7)
    raw_scores = pd.DataFrame(
        [
            {
                "concept_id": "concept",
                "window_start": "2020-01-08",
                "window_end": "2020-01-11",
                "comparison_start": "2020-01-01",
                "comparison_end": "2020-01-08",
                "score": 0.9,
                "left_count": 7,
                "right_count": 3,
                "method": "srp_race_mom_expanding_previous",
            },
            {
                "concept_id": "concept",
                "window_start": "2020-02-01",
                "window_end": "2020-02-02",
                "comparison_start": "2020-01-01",
                "comparison_end": "2020-02-01",
                "score": 0.1,
                "left_count": 15,
                "right_count": 0,
                "method": "srp_race_mom_expanding_previous",
            },
        ]
    )

    events = resolve_drift_events(
        connection,
        raw_scores,
        method="race",
        merge_days="7D",
        search_step="1D",
        window="2D",
        window_step="1D",
        max_window="5D",
        min_support=2,
        num_rows=4,
        num_bits=2,
        vector_dim=2,
        mom_groups=2,
        seed=7,
    )

    assert len(events) == 1
    assert events.iloc[0]["event_start"] < pd.Timestamp("2020-01-08")
    assert events.iloc[0]["window_start"] == events.iloc[0]["event_start"]
    assert events.iloc[0]["comparison_start"] == pd.Timestamp("2020-01-01")
    assert events.iloc[0]["comparison_end"] == events.iloc[0]["event_start"]


def test_resolve_events_can_localize_single_occurrence_evidence() -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    for index, timestamp in enumerate(pd.date_range("2020-01-01", periods=5, freq="D")):
        _insert_vector(connection, f"before-{index}", str(timestamp.date()), [1.0, 0.0])
    _insert_vector(connection, "spike", "2020-01-06", [-1.0, 0.0])
    for index, timestamp in enumerate(pd.date_range("2020-01-07", periods=5, freq="D")):
        _insert_vector(connection, f"after-{index}", str(timestamp.date()), [1.0, 0.0])
    build_sketches(connection, num_rows=4, num_bits=2, vector_dim=2, seed=7)
    raw_scores = pd.DataFrame(
        [
            {
                "concept_id": "concept",
                "window_start": "2020-01-06",
                "window_end": "2020-01-11",
                "comparison_start": "2020-01-01",
                "comparison_end": "2020-01-06",
                "score": 0.9,
                "left_count": 5,
                "right_count": 5,
                "method": "srp_race_mom_expanding_previous",
            },
            {
                "concept_id": "concept",
                "window_start": "2020-02-01",
                "window_end": "2020-02-02",
                "comparison_start": "2020-01-01",
                "comparison_end": "2020-02-01",
                "score": 0.1,
                "left_count": 11,
                "right_count": 0,
                "method": "srp_race_mom_expanding_previous",
            },
        ]
    )

    events = resolve_drift_events(
        connection,
        raw_scores,
        method="race",
        merge_days="7D",
        search_step="1D",
        window="1D",
        window_step="1D",
        max_window="5D",
        min_support=3,
        boundary_min_support=1,
        event_min_support=1,
        num_rows=4,
        num_bits=2,
        vector_dim=2,
        mom_groups=2,
        seed=7,
    )

    assert len(events) == 1
    assert events.iloc[0]["event_end"] < pd.Timestamp("2020-01-11")
    assert events.iloc[0]["right_count"] == 1
    assert events.iloc[0]["end_left_count"] == 1
    assert events.iloc[0]["boundary_min_support"] == 1
    assert events.iloc[0]["event_min_support"] == 1


def test_resolve_events_emits_open_end_for_permanent_change() -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    for index, timestamp in enumerate(pd.date_range("2020-01-01", periods=5, freq="D")):
        _insert_vector(connection, f"before-{index}", str(timestamp.date()), [1.0, 0.0])
    for index, timestamp in enumerate(pd.date_range("2020-01-06", periods=10, freq="D")):
        _insert_vector(connection, f"after-{index}", str(timestamp.date()), [-1.0, 0.0])
    build_sketches(connection, num_rows=4, num_bits=2, vector_dim=2, seed=7)
    raw_scores = pd.DataFrame(
        [
            {
                "concept_id": "concept",
                "window_start": "2020-01-08",
                "window_end": "2020-01-11",
                "comparison_start": "2020-01-01",
                "comparison_end": "2020-01-08",
                "score": 0.9,
                "left_count": 7,
                "right_count": 3,
                "method": "srp_race_mom_expanding_previous",
            },
            {
                "concept_id": "concept",
                "window_start": "2020-02-01",
                "window_end": "2020-02-02",
                "comparison_start": "2020-01-01",
                "comparison_end": "2020-02-01",
                "score": 0.1,
                "left_count": 15,
                "right_count": 0,
                "method": "srp_race_mom_expanding_previous",
            },
        ]
    )

    events = resolve_drift_events(
        connection,
        raw_scores,
        method="race",
        merge_days="7D",
        search_step="1D",
        window="2D",
        window_step="1D",
        max_window="5D",
        min_support=2,
        num_rows=4,
        num_bits=2,
        vector_dim=2,
        mom_groups=2,
        seed=7,
    )

    assert len(events) == 1
    assert events.iloc[0]["boundary_status"] == "open_end"
    assert events.iloc[0]["event_end"] == pd.Timestamp("2020-01-16")


def test_resolve_events_do_not_reuse_prior_event_start() -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    for index, timestamp in enumerate(pd.date_range("2020-01-01", periods=5, freq="D")):
        _insert_vector(connection, f"a-{index}", str(timestamp.date()), [1.0, 0.0])
    for index, timestamp in enumerate(pd.date_range("2020-01-06", periods=5, freq="D")):
        _insert_vector(connection, f"b-{index}", str(timestamp.date()), [-1.0, 0.0])
    for index, timestamp in enumerate(pd.date_range("2020-01-11", periods=5, freq="D")):
        _insert_vector(connection, f"c-{index}", str(timestamp.date()), [1.0, 0.0])
    for index, timestamp in enumerate(pd.date_range("2020-02-01", periods=5, freq="D")):
        _insert_vector(connection, f"d-{index}", str(timestamp.date()), [-1.0, 0.0])
    for index, timestamp in enumerate(pd.date_range("2020-02-06", periods=5, freq="D")):
        _insert_vector(connection, f"e-{index}", str(timestamp.date()), [1.0, 0.0])
    build_sketches(connection, num_rows=4, num_bits=2, vector_dim=2, seed=7)
    raw_scores = pd.DataFrame(
        [
            {
                "concept_id": "concept",
                "window_start": "2020-01-08",
                "window_end": "2020-01-11",
                "comparison_start": "2020-01-01",
                "comparison_end": "2020-01-08",
                "score": 0.9,
                "left_count": 7,
                "right_count": 3,
                "method": "srp_race_mom_expanding_previous",
            },
            {
                "concept_id": "concept",
                "window_start": "2020-02-03",
                "window_end": "2020-02-06",
                "comparison_start": "2020-01-01",
                "comparison_end": "2020-02-03",
                "score": 0.8,
                "left_count": 18,
                "right_count": 3,
                "method": "srp_race_mom_expanding_previous",
            },
            {
                "concept_id": "concept",
                "window_start": "2020-03-01",
                "window_end": "2020-03-02",
                "comparison_start": "2020-01-01",
                "comparison_end": "2020-03-01",
                "score": 0.1,
                "left_count": 20,
                "right_count": 0,
                "method": "srp_race_mom_expanding_previous",
            },
        ]
    )

    events = resolve_drift_events(
        connection,
        raw_scores,
        method="race",
        merge_days="10D",
        search_step="1D",
        window="2D",
        window_step="1D",
        max_window="5D",
        min_support=2,
        num_rows=4,
        num_bits=2,
        vector_dim=2,
        mom_groups=2,
        seed=7,
    )

    assert len(events) == 2
    assert events.iloc[1]["event_start"] >= events.iloc[0]["event_end"]
