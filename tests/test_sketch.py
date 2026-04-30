from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest
import tracecc.segments as segments_module
import tracecc.sketch as sketch_module

from tracecc.db import ensure_schema
from tracecc.sketch import (
    DEFAULT_PROTOTYPE_PRECISION,
    DEFAULT_SEGMENT_KEY,
    DRIFT_COLUMNS,
    EVENT_COLUMNS,
    _find_lowest_impurity_subinterval,
    _load_event_prefix_rows,
    _merge_semantically_continuous_events,
    _prototype_prefix_map,
    _prototype_support_aware_end,
    _prototype_support_aware_start,
    _refine_multiscale_event_borders,
    _strongest_score_midpoint,
    build_prototype_sketches,
    cosine_distance,
    detect_prototype_drift,
    l2_normalize_prefix,
    normalized_l1_against_baseline,
    normalized_l1_distance,
    parse_window_spec,
    prototype_apd_left_right,
    prototype_apd_right_right,
    prototype_metrics,
    prototype_score,
    resolve_drift_events,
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


def test_l2_normalize_prefix_slices_before_normalizing() -> None:
    normalized = l2_normalize_prefix([3.0, 4.0, 100.0], vector_dim=2)

    assert np.allclose(normalized, [0.6, 0.8])


def test_prototype_score_uses_mean_vectors() -> None:
    left = np.array([2.0, 0.0])
    right = np.array([0.0, 2.0])

    assert prototype_score(left, right, left_n=2, right_n=2) == 1.0


def test_prototype_metrics_return_score_and_apd_diagnostics() -> None:
    left = np.array([2.0, 0.0])
    right = np.array([1.0, 1.0])

    assert prototype_apd_left_right(left, right, left_n=2, right_n=2) == 0.5
    assert prototype_apd_right_right(right, right_n=2) == 0.5
    assert prototype_metrics(left, right, left_n=2, right_n=2) == {
        "score": 0.25,
        "apd_left_right": 0.5,
        "apd_right_right": 0.5,
    }


def test_sparse_distance_helpers_ignore_scale() -> None:
    assert cosine_distance({"a": 1}, {"a": 1}) == 0.0
    assert np.isclose(cosine_distance({"a": 1}, {"b": 1}), 1.0)
    assert normalized_l1_distance({"a": 1}, {"a": 100}) == 0.0
    assert normalized_l1_distance({"a": 1}, {"b": 1}) == 1.0
    assert np.isclose(
        normalized_l1_against_baseline({"a": 10, "b": 30, "c": 60}, {"a": 4, "d": 6}),
        normalized_l1_distance({"a": 10, "b": 30, "c": 60}, {"a": 4, "d": 6}),
    )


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


def test_detect_prototype_drift_expands_current_window_for_support() -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    _insert_vector(connection, "a", "2020-01-01", [1.0, 0.0])
    _insert_vector(connection, "b", "2020-01-02", [-1.0, 0.0])
    _insert_vector(connection, "c", "2020-01-03", [-1.0, 0.0])
    _insert_vector(connection, "d", "2020-01-04", [-1.0, 0.0])
    build_prototype_sketches(connection, vector_dim=2, precision="float16")

    scores = detect_prototype_drift(
        connection,
        window="1D",
        vector_dim=2,
        precision="float16",
        baseline="adjacent",
        min_current_count=2,
        window_step="1D",
        max_window="3D",
    )
    expanded = scores[scores["window_start"] == pd.Timestamp("2020-01-02")]

    assert not expanded.empty
    assert expanded.iloc[0]["window_end"] == pd.Timestamp("2020-01-03")
    assert expanded.iloc[0]["right_count"] == 2


def test_prototype_support_aware_end_aligns_to_window_step() -> None:
    rows = pd.DataFrame(
        [
            {"atom_end": "2020-01-02", "cum_n": 1, "cum_vector_sum": [1.0, 0.0]},
            {"atom_end": "2020-01-03", "cum_n": 2, "cum_vector_sum": [2.0, 0.0]},
            {"atom_end": "2020-01-04", "cum_n": 3, "cum_vector_sum": [3.0, 0.0]},
        ]
    )
    prefix_data = _prototype_prefix_map(rows, vector_dim=2)

    end, supported = _prototype_support_aware_end(
        prefix_data.prefixes,
        prefix_dates=prefix_data.dates,
        prefix_counts=prefix_data.counts,
        start=pd.Timestamp("2020-01-01"),
        initial_delta=pd.Timedelta("1D"),
        min_count=2,
        step_delta=pd.Timedelta("2D"),
        max_delta=pd.Timedelta("3D"),
    )

    assert supported
    assert end == pd.Timestamp("2020-01-04")


def test_prototype_support_aware_start_uses_limit_tail_when_needed() -> None:
    rows = pd.DataFrame(
        [
            {"atom_end": "2020-01-01 18:00:00", "cum_n": 1, "cum_vector_sum": [1.0, 0.0]},
            {"atom_end": "2020-01-02 12:00:00", "cum_n": 2, "cum_vector_sum": [2.0, 0.0]},
            {"atom_end": "2020-01-03 12:00:00", "cum_n": 3, "cum_vector_sum": [3.0, 0.0]},
        ]
    )
    prefix_data = _prototype_prefix_map(rows, vector_dim=2)

    start, supported = _prototype_support_aware_start(
        prefix_data.prefixes,
        prefix_dates=prefix_data.dates,
        prefix_counts=prefix_data.counts,
        end=pd.Timestamp("2020-01-04"),
        initial_delta=pd.Timedelta("1D"),
        min_count=3,
        step_delta=pd.Timedelta("1D"),
        max_delta=pd.Timedelta("2.5D"),
    )

    assert supported
    assert start == pd.Timestamp("2020-01-01 12:00:00")


def test_detect_prototype_drift_rejects_non_adjacent_baseline() -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)

    with pytest.raises(ValueError, match="baseline must be 'adjacent'"):
        detect_prototype_drift(connection, baseline="expanding-previous")


def test_resolve_drift_events_supports_multiscale_ruptures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    for index, timestamp in enumerate(pd.date_range("2019-01-01", periods=220, freq="D")):
        _insert_vector(connection, f"left-{index}", str(timestamp.date()), [1.0, 0.0])
    for index, timestamp in enumerate(pd.date_range("2019-08-09", periods=220, freq="D")):
        _insert_vector(connection, f"right-{index}", str(timestamp.date()), [-1.0, 0.0])
    build_prototype_sketches(connection, vector_dim=2, precision="float16")
    raw_scores = pd.DataFrame(
        [
            {
                "concept_id": "concept",
                "window_start": pd.Timestamp("2019-07-01"),
                "window_end": pd.Timestamp("2019-07-15"),
                "comparison_start": pd.Timestamp("2019-07-15"),
                "comparison_end": pd.Timestamp("2019-07-29"),
                "score": 0.5,
                "left_count": 10,
                "right_count": 10,
                "min_support": 10,
                "method": "prototype32_adjacent",
            }
        ]
    )

    multiscale_scores = pd.DataFrame(
        [
            {
                "concept_id": "concept",
                "window_start": pd.Timestamp("2019-07-01"),
                "window_end": pd.Timestamp("2019-08-01"),
                "comparison_start": pd.Timestamp("2019-06-01"),
                "comparison_end": pd.Timestamp("2019-07-01"),
                "score": 0.5,
                "weighted_score": 0.5,
                "left_count": 10,
                "right_count": 10,
                "min_support": 10,
                "scale": "30D",
            }
        ]
    )

    def fake_detect_prototype_drift(*_args: object, **_kwargs: object) -> pd.DataFrame:
        return multiscale_scores.copy()

    def fake_load_event_prefix_rows(*_args: object, **_kwargs: object) -> pd.DataFrame:
        return pd.DataFrame()

    def fake_attach_prototype_score_semantics(
        scores: pd.DataFrame, **_kwargs: object
    ) -> pd.DataFrame:
        return scores.copy()

    def fake_segment_drift_timeline(
        _scores: pd.DataFrame, **_kwargs: object
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        events = pd.DataFrame(
            [
                {
                    "concept_id": "concept",
                    "window_start": pd.Timestamp("2019-07-01"),
                    "window_end": pd.Timestamp("2019-08-01"),
                    "comparison_start": pd.Timestamp("2019-06-01"),
                    "comparison_end": pd.Timestamp("2019-07-01"),
                    "score": 0.5,
                    "weighted_score": 0.5,
                    "left_count": 10,
                    "right_count": 10,
                    "min_support": 10,
                    "method": "multiscale_score_region",
                    "scale": "30D",
                    "source_window_count": 1,
                    "source_score_max": 0.5,
                    "source_score_median": 0.5,
                    "source_score_mean": 0.5,
                    "source_score_prominence": 0.5,
                    "source_prominence_area": 0.5,
                    "evidence_mode": "score_region_topology",
                    "episode_segment_start": 0,
                    "episode_segment_end": 0,
                    "episode_alarm_count": 1,
                    "pelt_alarm_segment_count": 1,
                    "pelt_support_score": 1.0,
                    "pelt_boundary_aligned_start": True,
                    "pelt_boundary_aligned_end": True,
                    "apd_left_right": 0.0,
                    "apd_right_right": 0.0,
                }
            ]
        )
        return pd.DataFrame(), events, events.copy()

    monkeypatch.setattr(sketch_module, "detect_prototype_drift", fake_detect_prototype_drift)
    monkeypatch.setattr(sketch_module, "_load_event_prefix_rows", fake_load_event_prefix_rows)
    monkeypatch.setattr(
        sketch_module,
        "_attach_prototype_score_semantics",
        fake_attach_prototype_score_semantics,
    )
    monkeypatch.setattr(segments_module, "segment_drift_timeline", fake_segment_drift_timeline)

    events = resolve_drift_events(
        connection,
        raw_scores,
        resolver="multiscale-ruptures",
        vector_dim=2,
        precision="float16",
    )

    assert not events.empty
    assert set(events["scale"]).issubset({"30D", "6M", "2Y"})
    assert set(events["method"]) == {"multiscale_score_region"}
    assert set(events["evidence_mode"]) == {"score_region_topology"}
    assert {"episode_segment_start", "episode_segment_end", "pelt_support_score"}.issubset(
        events.columns
    )
    assert {"apd_left_right", "apd_right_right"}.issubset(events.columns)
    assert bool((events["apd_left_right"].dropna() >= 0.0).all())
    assert bool((events["apd_right_right"].dropna() >= 0.0).all())


def test_resolve_drift_events_ignores_ruptures_penalty(monkeypatch: pytest.MonkeyPatch) -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    raw_scores = pd.DataFrame(
        [
            {
                "concept_id": "concept",
                "window_start": pd.Timestamp("2019-07-01"),
                "window_end": pd.Timestamp("2019-07-15"),
                "comparison_start": pd.Timestamp("2019-07-15"),
                "comparison_end": pd.Timestamp("2019-07-29"),
                "score": 0.5,
                "left_count": 10,
                "right_count": 10,
                "min_support": 10,
                "method": "prototype32_adjacent",
            }
        ]
    )
    multiscale_scores = pd.DataFrame(
        [
            {
                "concept_id": "concept",
                "window_start": pd.Timestamp("2019-07-01"),
                "window_end": pd.Timestamp("2019-08-01"),
                "comparison_start": pd.Timestamp("2019-06-01"),
                "comparison_end": pd.Timestamp("2019-07-01"),
                "score": 0.5,
                "weighted_score": 0.5,
                "left_count": 10,
                "right_count": 10,
                "min_support": 10,
                "scale": "30D",
            }
        ]
    )
    captured: dict[str, float | None] = {"penalty": None}

    def fake_detect_prototype_drift(*_args: object, **_kwargs: object) -> pd.DataFrame:
        return multiscale_scores.copy()

    def fake_load_event_prefix_rows(*_args: object, **_kwargs: object) -> pd.DataFrame:
        return pd.DataFrame()

    def fake_attach_prototype_score_semantics(
        scores: pd.DataFrame, **_kwargs: object
    ) -> pd.DataFrame:
        return scores.copy()

    def fake_segment_drift_timeline(
        scores: pd.DataFrame, **kwargs: object
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        captured["penalty"] = kwargs.get("penalty")
        event_rows = pd.DataFrame(
            [
                {
                    "concept_id": "concept",
                    "window_start": pd.Timestamp("2019-07-01"),
                    "window_end": pd.Timestamp("2019-08-01"),
                    "comparison_start": pd.Timestamp("2019-06-01"),
                    "comparison_end": pd.Timestamp("2019-07-01"),
                    "score": 0.5,
                    "weighted_score": 0.5,
                    "left_count": 10,
                    "right_count": 10,
                    "min_support": 10,
                    "method": "multiscale_score_region",
                    "scale": "30D",
                    "source_window_count": 1,
                    "source_score_max": 0.5,
                    "source_score_median": 0.5,
                    "source_score_mean": 0.5,
                    "source_score_prominence": 0.5,
                    "source_prominence_area": 0.5,
                    "evidence_mode": "score_region_topology",
                    "episode_segment_start": 1,
                    "episode_segment_end": 1,
                    "episode_alarm_count": 1,
                    "pelt_alarm_segment_count": 1,
                    "pelt_support_score": 1.0,
                    "pelt_boundary_aligned_start": True,
                    "pelt_boundary_aligned_end": True,
                    "apd_left_right": 0.0,
                    "apd_right_right": 0.0,
                }
            ]
        )
        return pd.DataFrame(), event_rows, event_rows.copy()

    monkeypatch.setattr(sketch_module, "detect_prototype_drift", fake_detect_prototype_drift)
    monkeypatch.setattr(sketch_module, "_load_event_prefix_rows", fake_load_event_prefix_rows)
    monkeypatch.setattr(
        sketch_module,
        "_attach_prototype_score_semantics",
        fake_attach_prototype_score_semantics,
    )
    monkeypatch.setattr(
        sketch_module,
        "_merge_semantically_continuous_events",
        lambda events, **_kwargs: events,
    )
    monkeypatch.setattr(
        sketch_module,
        "_annotate_prototype_event_metrics",
        lambda _connection, events, **_kwargs: events,
    )
    monkeypatch.setattr(segments_module, "segment_drift_timeline", fake_segment_drift_timeline)

    events = resolve_drift_events(
        connection,
        raw_scores,
        resolver="multiscale-ruptures",
        ruptures_penalty=0.25,
        vector_dim=2,
        precision="float16",
    )

    assert not events.empty
    assert captured["penalty"] is None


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


def test_merge_semantically_continuous_events_merges_matching_bursts() -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    for day in ["2020-01-01", "2020-01-02", "2020-01-11", "2020-01-12"]:
        _insert_vector(connection, f"base-{day}", day, [1.0, 0.0])
    for day in ["2020-01-04", "2020-01-05", "2020-01-14", "2020-01-15"]:
        _insert_vector(connection, f"burst-{day}", day, [0.0, 1.0])
    build_prototype_sketches(connection, vector_dim=2, precision=DEFAULT_PROTOTYPE_PRECISION)
    prefix_rows = _load_event_prefix_rows(
        connection,
        concept_ids=["concept"],
        segment_key=DEFAULT_SEGMENT_KEY,
        vector_dim=2,
        precision=DEFAULT_PROTOTYPE_PRECISION,
    )
    events = pd.DataFrame.from_records(
        [
            _event_row(
                window_start="2020-01-04",
                window_end="2020-01-06",
                comparison_start="2020-01-01",
                comparison_end="2020-01-03",
            ),
            _event_row(
                window_start="2020-01-14",
                window_end="2020-01-16",
                comparison_start="2020-01-11",
                comparison_end="2020-01-13",
            ),
        ],
        columns=EVENT_COLUMNS,
    )

    merged = _merge_semantically_continuous_events(events, prefix_rows=prefix_rows, vector_dim=2)

    assert len(merged) == 1
    assert merged.iloc[0]["window_start"] == pd.Timestamp("2020-01-04")
    assert merged.iloc[0]["window_end"] == pd.Timestamp("2020-01-16")


def test_merge_semantically_continuous_events_keeps_distinct_bursts_separate() -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    for day in ["2020-01-01", "2020-01-02", "2020-01-11", "2020-01-12"]:
        _insert_vector(connection, f"base-{day}", day, [1.0, 0.0])
    for day in ["2020-01-04", "2020-01-05"]:
        _insert_vector(connection, f"burst-a-{day}", day, [0.0, 1.0])
    for day in ["2020-01-14", "2020-01-15"]:
        _insert_vector(connection, f"burst-b-{day}", day, [0.0, -1.0])
    build_prototype_sketches(connection, vector_dim=2, precision=DEFAULT_PROTOTYPE_PRECISION)
    prefix_rows = _load_event_prefix_rows(
        connection,
        concept_ids=["concept"],
        segment_key=DEFAULT_SEGMENT_KEY,
        vector_dim=2,
        precision=DEFAULT_PROTOTYPE_PRECISION,
    )
    events = pd.DataFrame.from_records(
        [
            _event_row(
                window_start="2020-01-04",
                window_end="2020-01-06",
                comparison_start="2020-01-01",
                comparison_end="2020-01-03",
            ),
            _event_row(
                window_start="2020-01-14",
                window_end="2020-01-16",
                comparison_start="2020-01-11",
                comparison_end="2020-01-13",
            ),
        ],
        columns=EVENT_COLUMNS,
    )

    merged = _merge_semantically_continuous_events(events, prefix_rows=prefix_rows, vector_dim=2)

    assert len(merged) == 2


def test_merge_semantically_continuous_events_prefers_matching_current_prototypes() -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    for day in ["2020-01-01", "2020-01-02"]:
        _insert_vector(connection, f"base-a-{day}", day, [1.0, 0.0])
    for day in ["2020-01-11", "2020-01-12"]:
        _insert_vector(connection, f"base-b-{day}", day, [0.0, -1.0])
    for day in ["2020-01-04", "2020-01-05", "2020-01-14", "2020-01-15"]:
        _insert_vector(connection, f"burst-{day}", day, [0.0, 1.0])
    build_prototype_sketches(connection, vector_dim=2, precision=DEFAULT_PROTOTYPE_PRECISION)
    prefix_rows = _load_event_prefix_rows(
        connection,
        concept_ids=["concept"],
        segment_key=DEFAULT_SEGMENT_KEY,
        vector_dim=2,
        precision=DEFAULT_PROTOTYPE_PRECISION,
    )
    events = pd.DataFrame.from_records(
        [
            _event_row(
                window_start="2020-01-04",
                window_end="2020-01-06",
                comparison_start="2020-01-01",
                comparison_end="2020-01-03",
            ),
            _event_row(
                window_start="2020-01-14",
                window_end="2020-01-16",
                comparison_start="2020-01-11",
                comparison_end="2020-01-13",
            ),
        ],
        columns=EVENT_COLUMNS,
    )

    merged = _merge_semantically_continuous_events(events, prefix_rows=prefix_rows, vector_dim=2)

    assert len(merged) == 1


def test_merge_semantically_continuous_events_uses_transition_gap_not_localized_overlap() -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    for day in ["2020-01-01", "2020-01-02", "2020-10-01", "2020-10-02"]:
        _insert_vector(connection, f"base-{day}", day, [1.0, 0.0])
    for day in ["2020-01-04", "2020-01-05", "2020-10-04", "2020-10-05"]:
        _insert_vector(connection, f"burst-{day}", day, [0.0, 1.0])
    build_prototype_sketches(connection, vector_dim=2, precision=DEFAULT_PROTOTYPE_PRECISION)
    prefix_rows = _load_event_prefix_rows(
        connection,
        concept_ids=["concept"],
        segment_key=DEFAULT_SEGMENT_KEY,
        vector_dim=2,
        precision=DEFAULT_PROTOTYPE_PRECISION,
    )
    events = pd.DataFrame.from_records(
        [
            _event_row(
                window_start="2020-01-04",
                window_end="2020-08-01",
                comparison_start="2020-01-01",
                comparison_end="2020-01-03",
            ),
            _event_row(
                window_start="2020-07-20",
                window_end="2020-10-06",
                comparison_start="2020-10-01",
                comparison_end="2020-10-03",
            ),
        ],
        columns=EVENT_COLUMNS,
    )

    merged = _merge_semantically_continuous_events(events, prefix_rows=prefix_rows, vector_dim=2)

    assert len(merged) == 2


def _event_row(
    *,
    window_start: str,
    window_end: str,
    comparison_start: str,
    comparison_end: str,
) -> dict[str, object]:
    start = pd.Timestamp(window_start)
    end = pd.Timestamp(window_end)
    return {
        "concept_id": "concept",
        "window_start": start,
        "window_end": end,
        "comparison_start": pd.Timestamp(comparison_start),
        "comparison_end": pd.Timestamp(comparison_end),
        "score": 0.5,
        "left_count": 10,
        "right_count": 10,
        "min_support": 10,
        "method": "score_region_segment",
        "event_date": start,
        "event_start": start,
        "event_end": end,
        "boundary_status": "bounded",
        "start_boundary_score": 0.0,
        "end_boundary_score": 0.0,
        "boundary_floor": 0.0,
        "boundary_min_support": 10,
        "event_min_support": 10,
        "start_left_count": 10,
        "start_right_count": 10,
        "end_left_count": 10,
        "end_right_count": 10,
        "source_window_count": 2,
        "source_score_max": 0.5,
        "source_score_median": 0.5,
        "apd_left_right": np.nan,
        "apd_right_right": np.nan,
    }


def test_refine_multiscale_event_borders_shrinks_to_coherent_subinterval() -> None:
    rows = []
    cum_sum = np.zeros(2, dtype=np.float32)
    cum_n = 0
    for i in range(40):
        atom_end = pd.Timestamp("2019-12-23") + pd.Timedelta(days=i)
        if i < 10:
            daily = np.array([0.0, 1.0], dtype=np.float32)
        elif i < 25:
            daily = np.array([1.0, 0.0], dtype=np.float32)
        else:
            daily = (
                np.array([1.0, 0.0], dtype=np.float32)
                if i % 2 == 0
                else np.array([0.0, 1.0], dtype=np.float32)
            )
        cum_sum = cum_sum + daily
        cum_n += 1
        rows.append(
            {
                "atom_end": atom_end,
                "cum_n": cum_n,
                "cum_vector_sum": cum_sum.tolist(),
            }
        )
    prefix_data = _prototype_prefix_map(pd.DataFrame(rows), vector_dim=2)
    prefix_groups = {"concept": prefix_data}

    multiscale_scores = pd.DataFrame(
        [
            {
                "concept_id": "concept",
                "window_start": pd.Timestamp("2020-01-07"),
                "window_end": pd.Timestamp("2020-01-11"),
                "score": 0.9,
                "weighted_score": 0.9,
            }
        ]
    )

    original_start = pd.Timestamp("2020-01-02")
    original_end = pd.Timestamp("2020-01-31")
    events = pd.DataFrame(
        [
            {
                "concept_id": "concept",
                "window_start": original_start,
                "window_end": original_end,
                "comparison_start": pd.Timestamp("2019-12-26"),
                "comparison_end": original_start,
                "score": 0.5,
                "weighted_score": 5.0,
                "left_impurity": 0.0,
                "right_impurity": 0.3,
                "left_count": 7,
                "right_count": 29,
                "min_support": 3,
                "scale": "30D",
                "method": "multiscale_score_region",
                "source_window_count": 30,
                "source_score_max": 0.9,
                "source_score_mean": 0.5,
                "source_score_median": 0.5,
            }
        ]
    )

    refined = _refine_multiscale_event_borders(
        events,
        multiscale_scores=multiscale_scores,
        prefix_groups=prefix_groups,
        vector_dim=2,
        event_min_support=3,
        initial_delta=pd.Timedelta("7D"),
        support_step_delta=pd.Timedelta("7D"),
        max_delta=None,
    )

    assert not refined.empty
    r = refined.iloc[0]
    assert pd.Timestamp(r["window_start"]) == original_start
    assert pd.Timestamp(r["window_end"]) == pd.Timestamp("2020-01-16")
    anchor_mid = pd.Timestamp("2020-01-09")
    assert pd.Timestamp(r["window_start"]) <= anchor_mid < pd.Timestamp(r["window_end"])
    assert pd.Timestamp(r["comparison_end"]) == pd.Timestamp(r["window_start"])
    assert r["score"] != 0.5
    assert r["right_impurity"] == 0.0
    assert int(r["right_count"]) == 14
    assert int(r["left_count"]) >= 3


def test_find_lowest_impurity_subinterval_prefers_higher_contrast_on_tie() -> None:
    rows = []
    cum_sum = np.zeros(2, dtype=np.float32)
    cum_n = 0
    for i in range(20):
        atom_end = pd.Timestamp("2020-01-01") + pd.Timedelta(days=i)
        daily = np.array([1.0, 0.0], dtype=np.float32)
        cum_sum = cum_sum + daily
        cum_n += 1
        rows.append(
            {
                "atom_end": atom_end,
                "cum_n": cum_n,
                "cum_vector_sum": cum_sum.tolist(),
            }
        )
    prefix_data = _prototype_prefix_map(pd.DataFrame(rows), vector_dim=2)
    original_start = pd.Timestamp("2020-01-06")
    original_end = pd.Timestamp("2020-01-19")
    anchor_mid = pd.Timestamp("2020-01-12")

    contrast_values = {
        (
            pd.Timestamp("2020-01-06"),
            pd.Timestamp("2020-01-18"),
        ): 0.20,
        (
            pd.Timestamp("2020-01-07"),
            pd.Timestamp("2020-01-18"),
        ): 0.80,
    }

    def _contrast(start: pd.Timestamp, end: pd.Timestamp) -> float:
        return contrast_values.get((start, end), float("-inf"))

    best = _find_lowest_impurity_subinterval(
        prefix_data,
        original_start,
        original_end,
        anchor_mid,
        vector_dim=2,
        event_min_support=3,
        contrast_fn=_contrast,
    )

    assert best is not None
    assert best == (pd.Timestamp("2020-01-07"), pd.Timestamp("2020-01-18"))


def test_refine_multiscale_event_borders_requires_anchor_midpoint() -> None:
    rows = []
    cum_sum = np.zeros(2, dtype=np.float32)
    cum_n = 0
    for i in range(40):
        atom_end = pd.Timestamp("2019-12-23") + pd.Timedelta(days=i)
        if i < 10:
            daily = np.array([0.0, 1.0], dtype=np.float32)
        elif i < 20:
            daily = np.array([1.0, 0.0], dtype=np.float32)
        elif i < 30:
            daily = (
                np.array([1.0, 0.0], dtype=np.float32)
                if i % 2 == 0
                else np.array([0.0, 1.0], dtype=np.float32)
            )
        else:
            daily = np.array([1.0, 0.0], dtype=np.float32)
        cum_sum = cum_sum + daily
        cum_n += 1
        rows.append(
            {
                "atom_end": atom_end,
                "cum_n": cum_n,
                "cum_vector_sum": cum_sum.tolist(),
            }
        )
    prefix_data = _prototype_prefix_map(pd.DataFrame(rows), vector_dim=2)
    prefix_groups = {"concept": prefix_data}

    multiscale_scores = pd.DataFrame(
        [
            {
                "concept_id": "concept",
                "window_start": pd.Timestamp("2020-01-04"),
                "window_end": pd.Timestamp("2020-01-08"),
                "score": 0.9,
                "weighted_score": 0.9,
            }
        ]
    )

    original_start = pd.Timestamp("2020-01-02")
    original_end = pd.Timestamp("2020-01-31")
    events = pd.DataFrame(
        [
            {
                "concept_id": "concept",
                "window_start": original_start,
                "window_end": original_end,
                "comparison_start": pd.Timestamp("2019-12-26"),
                "comparison_end": original_start,
                "score": 0.5,
                "weighted_score": 5.0,
                "left_impurity": 0.0,
                "right_impurity": 0.3,
                "left_count": 7,
                "right_count": 29,
                "min_support": 3,
                "scale": "30D",
                "method": "multiscale_score_region",
                "source_window_count": 30,
                "source_score_max": 0.9,
                "source_score_mean": 0.5,
                "source_score_median": 0.5,
            }
        ]
    )

    refined = _refine_multiscale_event_borders(
        events,
        multiscale_scores=multiscale_scores,
        prefix_groups=prefix_groups,
        vector_dim=2,
        event_min_support=3,
        initial_delta=pd.Timedelta("7D"),
        support_step_delta=pd.Timedelta("7D"),
        max_delta=None,
    )

    assert not refined.empty
    refined_end = pd.Timestamp(refined.iloc[0]["window_end"])
    refined_start = pd.Timestamp(refined.iloc[0]["window_start"])
    anchor_mid = pd.Timestamp("2020-01-06")
    assert refined_start <= anchor_mid < refined_end
    max_shrink_end = pd.Timestamp("2020-01-31") - pd.Timedelta(days=15)
    assert refined_end >= max_shrink_end


def test_refine_multiscale_event_borders_preserves_bounds_without_support() -> None:
    prefix_rows = pd.DataFrame(
        [
            {
                "atom_end": pd.Timestamp("2020-01-02"),
                "cum_n": 1,
                "cum_vector_sum": [1.0, 0.0],
            },
            {
                "atom_end": pd.Timestamp("2020-01-03"),
                "cum_n": 2,
                "cum_vector_sum": [2.0, 0.0],
            },
        ]
    )
    prefix_data = _prototype_prefix_map(prefix_rows, vector_dim=2)
    prefix_groups = {"concept": prefix_data}

    multiscale_scores = pd.DataFrame(
        [
            {
                "concept_id": "concept",
                "window_start": pd.Timestamp("2020-01-02"),
                "window_end": pd.Timestamp("2020-01-03"),
                "score": 0.5,
                "weighted_score": 0.5,
            }
        ]
    )

    original_start = pd.Timestamp("2020-01-02")
    original_end = pd.Timestamp("2020-01-03")
    events = pd.DataFrame(
        [
            {
                "concept_id": "concept",
                "window_start": original_start,
                "window_end": original_end,
                "comparison_start": pd.Timestamp("2019-12-26"),
                "comparison_end": original_start,
                "score": 0.5,
                "weighted_score": 0.5,
                "left_impurity": 0.0,
                "right_impurity": 0.0,
                "left_count": 7,
                "right_count": 1,
                "min_support": 10,
                "scale": "30D",
                "method": "multiscale_score_region",
                "source_window_count": 1,
                "source_score_max": 0.5,
                "source_score_mean": 0.5,
                "source_score_median": 0.5,
            }
        ]
    )

    refined = _refine_multiscale_event_borders(
        events,
        multiscale_scores=multiscale_scores,
        prefix_groups=prefix_groups,
        vector_dim=2,
        event_min_support=10,
        initial_delta=pd.Timedelta("7D"),
        support_step_delta=pd.Timedelta("7D"),
        max_delta=None,
    )

    assert not refined.empty
    assert pd.Timestamp(refined.iloc[0]["window_start"]) == original_start
    assert pd.Timestamp(refined.iloc[0]["window_end"]) == original_end


def test_refine_multiscale_event_borders_prefers_short_window_when_fully_coherent() -> None:
    rows = []
    cum_sum = np.zeros(2, dtype=np.float32)
    cum_n = 0
    for i in range(30):
        atom_end = pd.Timestamp("2020-01-02") + pd.Timedelta(days=i)
        daily = np.array([1.0, 0.0], dtype=np.float32)
        cum_sum = cum_sum + daily
        cum_n += 1
        rows.append(
            {
                "atom_end": atom_end,
                "cum_n": cum_n,
                "cum_vector_sum": cum_sum.tolist(),
            }
        )
    prefix_data = _prototype_prefix_map(pd.DataFrame(rows), vector_dim=2)
    prefix_groups = {"concept": prefix_data}

    midpoint = pd.Timestamp("2020-01-16")
    multiscale_scores = pd.DataFrame(
        [
            {
                "concept_id": "concept",
                "window_start": pd.Timestamp("2020-01-14"),
                "window_end": pd.Timestamp("2020-01-18"),
                "score": 0.9,
                "weighted_score": 0.9,
            }
        ]
    )

    original_start = pd.Timestamp("2020-01-02")
    original_end = pd.Timestamp("2020-01-31")
    events = pd.DataFrame(
        [
            {
                "concept_id": "concept",
                "window_start": original_start,
                "window_end": original_end,
                "comparison_start": pd.Timestamp("2019-12-26"),
                "comparison_end": original_start,
                "score": 0.5,
                "weighted_score": 5.0,
                "left_impurity": 0.0,
                "right_impurity": 0.3,
                "left_count": 7,
                "right_count": 29,
                "min_support": 3,
                "scale": "30D",
                "method": "multiscale_score_region",
                "source_window_count": 30,
                "source_score_max": 0.9,
                "source_score_mean": 0.5,
                "source_score_median": 0.5,
            }
        ]
    )

    refined = _refine_multiscale_event_borders(
        events,
        multiscale_scores=multiscale_scores,
        prefix_groups=prefix_groups,
        vector_dim=2,
        event_min_support=3,
        initial_delta=pd.Timedelta("7D"),
        support_step_delta=pd.Timedelta("7D"),
        max_delta=None,
    )

    assert not refined.empty
    refined_start = pd.Timestamp(refined.iloc[0]["window_start"])
    refined_end = pd.Timestamp(refined.iloc[0]["window_end"])
    assert refined_start == pd.Timestamp("2020-01-14")
    assert refined_end == pd.Timestamp("2020-01-17")
    assert refined_start <= midpoint < refined_end


def test_refine_multiscale_event_borders_respects_max_shrink_per_scale() -> None:
    rows = []
    cum_sum = np.zeros(2, dtype=np.float32)
    cum_n = 0
    base = pd.Timestamp("2017-01-01")
    for i in range(900):
        atom_end = base + pd.Timedelta(days=i)
        if 100 <= i < 130:
            daily = np.array([1.0, 0.0], dtype=np.float32)
        elif 400 <= i < 500:
            daily = np.array([1.0, 0.0], dtype=np.float32)
        else:
            daily = np.array([0.0, 1.0], dtype=np.float32)
        cum_sum = cum_sum + daily
        cum_n += 1
        rows.append(
            {
                "atom_end": atom_end,
                "cum_n": cum_n,
                "cum_vector_sum": cum_sum.tolist(),
            }
        )
    prefix_data = _prototype_prefix_map(pd.DataFrame(rows), vector_dim=2)
    prefix_groups = {"concept": prefix_data}

    anchor_date = base + pd.Timedelta(days=450)
    multiscale_scores = pd.DataFrame(
        [
            {
                "concept_id": "concept",
                "window_start": anchor_date - pd.Timedelta(days=2),
                "window_end": anchor_date + pd.Timedelta(days=2),
                "score": 0.9,
                "weighted_score": 0.9,
            }
        ]
    )

    original_start = base + pd.Timedelta(days=200)
    original_end = base + pd.Timedelta(days=800)
    events = pd.DataFrame(
        [
            {
                "concept_id": "concept",
                "window_start": original_start,
                "window_end": original_end,
                "comparison_start": base + pd.Timedelta(days=100),
                "comparison_end": original_start,
                "score": 0.5,
                "weighted_score": 5.0,
                "left_impurity": 0.0,
                "right_impurity": 0.3,
                "left_count": 100,
                "right_count": 600,
                "min_support": 10,
                "scale": "2Y",
                "method": "multiscale_score_region",
                "source_window_count": 600,
                "source_score_max": 0.9,
                "source_score_mean": 0.5,
                "source_score_median": 0.5,
            }
        ]
    )

    refined = _refine_multiscale_event_borders(
        events,
        multiscale_scores=multiscale_scores,
        prefix_groups=prefix_groups,
        vector_dim=2,
        event_min_support=10,
        initial_delta=pd.Timedelta("30D"),
        support_step_delta=pd.Timedelta("7D"),
        max_delta=None,
    )

    assert not refined.empty
    r = refined.iloc[0]
    refined_start = pd.Timestamp(r["window_start"])
    refined_end = pd.Timestamp(r["window_end"])
    _, scale_delta = parse_window_spec("2Y")
    half_scale = scale_delta / 2
    assert refined_start >= original_start
    assert refined_start <= original_start + half_scale + pd.Timedelta(days=1)
    assert refined_end <= original_end
    assert refined_end >= original_end - half_scale - pd.Timedelta(days=1)
