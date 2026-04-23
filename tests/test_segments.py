from pathlib import Path

import pandas as pd

from tracecc.segments import _mark_prominent_segments, segment_drift_timeline, write_segment_outputs


def test_segment_drift_timeline_marks_high_drift_segments() -> None:
    scores = pd.DataFrame(
        {
            "concept_id": ["concept"] * 6,
            "window_start": pd.date_range("2020-01-01", periods=6, freq="D"),
            "window_end": pd.date_range("2020-01-02", periods=6, freq="D"),
            "comparison_start": pd.date_range("2019-12-01", periods=6, freq="D"),
            "comparison_end": pd.date_range("2020-01-01", periods=6, freq="D"),
            "score": [0.02, 0.03, 0.9, 0.85, 0.04, 0.03],
            "left_count": [10] * 6,
            "right_count": [10] * 6,
            "method": ["srp_race_mom_previous"] * 6,
        }
    )

    segments, events = segment_drift_timeline(scores, algorithm="binseg", n_bkps=2, min_size=2)

    assert len(segments) == 3
    assert segments["contains_alarm"].tolist() == [False, True, False]
    assert len(events) == 1
    assert events.iloc[0]["comparison_start"] == pd.Timestamp("2020-01-01")
    assert events.iloc[0]["comparison_end"] == pd.Timestamp("2020-01-03")
    assert events.iloc[0]["window_start"] == pd.Timestamp("2020-01-03")
    assert events.iloc[0]["window_end"] == pd.Timestamp("2020-01-05")
    assert events.iloc[0]["score"] == 0.9
    assert events.iloc[0]["method"] == "ruptures_score_segment"


def test_segment_drift_timeline_can_expand_event_onset_into_ramp() -> None:
    scores = pd.DataFrame(
        {
            "concept_id": ["concept"] * 6,
            "window_start": pd.date_range("2020-01-01", periods=6, freq="D"),
            "window_end": pd.date_range("2020-01-02", periods=6, freq="D"),
            "comparison_start": pd.date_range("2019-12-01", periods=6, freq="D"),
            "comparison_end": pd.date_range("2020-01-01", periods=6, freq="D"),
            "score": [0.02, 0.05, 0.14, 0.22, 0.24, 0.03],
            "left_count": [10] * 6,
            "right_count": [10] * 6,
            "method": ["srp_race_mom_previous"] * 6,
        }
    )

    _segments, events = segment_drift_timeline(
        scores, algorithm="binseg", n_bkps=2, min_size=2, event_onset_ratio=0.5
    )

    assert events.iloc[0]["anchor_start"] == pd.Timestamp("2020-01-03")
    assert events.iloc[0]["comparison_end"] == pd.Timestamp("2020-01-03")


def test_segment_drift_timeline_can_use_alarm_anchor_evidence() -> None:
    scores = pd.DataFrame(
        {
            "concept_id": ["concept"] * 6,
            "window_start": pd.date_range("2020-01-01", periods=6, freq="D"),
            "window_end": pd.date_range("2020-01-11", periods=6, freq="D"),
            "comparison_start": pd.date_range("2019-12-01", periods=6, freq="D"),
            "comparison_end": pd.date_range("2020-01-01", periods=6, freq="D"),
            "score": [0.02, 0.03, 0.9, 0.85, 0.04, 0.03],
            "left_count": [10] * 6,
            "right_count": [10] * 6,
            "method": ["srp_race_mom_previous"] * 6,
        }
    )

    _segments, events = segment_drift_timeline(
        scores, algorithm="binseg", n_bkps=2, min_size=2, evidence_mode="alarm-anchors"
    )

    assert events.iloc[0]["window_start"] == pd.Timestamp("2020-01-03")
    assert events.iloc[0]["window_end"] == pd.Timestamp("2020-01-04")
    assert events.iloc[0]["support_end"] == pd.Timestamp("2020-01-14")
    assert events.iloc[0]["evidence_mode"] == "alarm-anchors"


def test_segment_drift_timeline_multiscale_uses_support_columns() -> None:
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
    scores = pd.DataFrame(rows)

    segments, events = segment_drift_timeline(
        scores,
        algorithm="binseg",
        n_bkps=2,
        min_size=2,
        multiscale=True,
    )

    assert len(segments) == 3
    assert segments["contains_alarm"].tolist() == [False, True, False]
    assert len(events) == 1
    assert events.iloc[0]["window_start"] == pd.Timestamp("2020-01-03")
    assert events.iloc[0]["comparison_end"] == pd.Timestamp("2020-01-03")
    assert events.iloc[0]["min_support"] == 20
    assert events.iloc[0]["source_window_count"] == 2
    assert events.iloc[0]["source_score_max"] == 0.9


def test_segment_drift_timeline_prominence_selects_broad_plateau() -> None:
    scores = pd.DataFrame(
        {
            "concept_id": ["concept"] * 6,
            "window_start": pd.date_range("2020-01-01", periods=6, freq="D"),
            "window_end": pd.date_range("2020-01-02", periods=6, freq="D"),
            "comparison_start": pd.date_range("2019-12-01", periods=6, freq="D"),
            "comparison_end": pd.date_range("2020-01-01", periods=6, freq="D"),
            "score": [0.10, 0.10, 0.14, 0.14, 0.10, 0.10],
            "left_count": [10] * 6,
            "right_count": [10] * 6,
            "method": ["srp_race_mom_previous"] * 6,
        }
    )

    _segments, events = segment_drift_timeline(scores, algorithm="binseg", n_bkps=2, min_size=2)

    assert len(events) == 1
    assert events.iloc[0]["window_start"] == pd.Timestamp("2020-01-03")
    assert events.iloc[0]["window_end"] == pd.Timestamp("2020-01-05")
    assert events.iloc[0]["source_score_prominence"] > 0.0
    assert events.iloc[0]["source_prominence_area"] > events.iloc[0]["source_score_prominence"]


def test_mark_prominent_segments_uses_area_for_sustained_hump() -> None:
    segments = pd.DataFrame(
        [
            {
                "concept_id": "concept",
                "segment_id": 0,
                "segment_start": pd.Timestamp("2018-03-31"),
                "segment_end": pd.Timestamp("2019-03-23"),
                "row_start": 0,
                "row_end": 18,
                "n_points": 18,
                "score_mean": 0.021739,
                "score_median": 0.021739,
                "score_max": 0.039708,
                "score_min": 0.0,
                "threshold": 0.0,
                "score_prominence": 0.0,
                "prominence_area": 0.0,
                "contains_alarm": False,
                "alarm_count": 0,
                "right_count_max": 44,
                "left_count_max": 42,
            },
            {
                "concept_id": "concept",
                "segment_id": 1,
                "segment_start": pd.Timestamp("2019-03-23"),
                "segment_end": pd.Timestamp("2019-06-27"),
                "row_start": 18,
                "row_end": 21,
                "n_points": 3,
                "score_mean": 0.038575,
                "score_median": 0.038575,
                "score_max": 0.050642,
                "score_min": 0.0,
                "threshold": 0.0,
                "score_prominence": 0.0,
                "prominence_area": 0.0,
                "contains_alarm": False,
                "alarm_count": 0,
                "right_count_max": 44,
                "left_count_max": 42,
            },
            {
                "concept_id": "concept",
                "segment_id": 2,
                "segment_start": pd.Timestamp("2019-06-27"),
                "segment_end": pd.Timestamp("2019-09-22"),
                "row_start": 21,
                "row_end": 24,
                "n_points": 3,
                "score_mean": 0.022707,
                "score_median": 0.022707,
                "score_max": 0.024618,
                "score_min": 0.0,
                "threshold": 0.0,
                "score_prominence": 0.0,
                "prominence_area": 0.0,
                "contains_alarm": False,
                "alarm_count": 0,
                "right_count_max": 43,
                "left_count_max": 43,
            },
            {
                "concept_id": "concept",
                "segment_id": 3,
                "segment_start": pd.Timestamp("2019-09-22"),
                "segment_end": pd.Timestamp("2020-06-21"),
                "row_start": 24,
                "row_end": 35,
                "n_points": 11,
                "score_mean": 0.032686,
                "score_median": 0.032686,
                "score_max": 0.039020,
                "score_min": 0.0,
                "threshold": 0.0,
                "score_prominence": 0.0,
                "prominence_area": 0.0,
                "contains_alarm": False,
                "alarm_count": 0,
                "right_count_max": 46,
                "left_count_max": 44,
            },
            {
                "concept_id": "concept",
                "segment_id": 4,
                "segment_start": pd.Timestamp("2020-06-21"),
                "segment_end": pd.Timestamp("2021-04-21"),
                "row_start": 35,
                "row_end": 97,
                "n_points": 62,
                "score_mean": 0.009016,
                "score_median": 0.009016,
                "score_max": 0.018719,
                "score_min": 0.0,
                "threshold": 0.0,
                "score_prominence": 0.0,
                "prominence_area": 0.0,
                "contains_alarm": False,
                "alarm_count": 0,
                "right_count_max": 53,
                "left_count_max": 55,
            },
        ]
    )

    marked = _mark_prominent_segments(segments, prominence_fraction=0.10)

    assert bool(marked.iloc[1]["contains_alarm"])
    assert bool(marked.iloc[3]["contains_alarm"])


def test_segment_outputs_are_written(tmp_path: Path) -> None:
    segments = pd.DataFrame(
        [
            {
                "concept_id": "concept",
                "segment_id": 0,
                "segment_start": pd.Timestamp("2020-01-01"),
                "segment_end": pd.Timestamp("2020-01-02"),
                "row_start": 0,
                "row_end": 1,
                "n_points": 1,
                "score_mean": 0.1,
                "score_median": 0.1,
                "score_max": 0.1,
                "score_min": 0.1,
                "threshold": 0.1,
                "contains_alarm": False,
                "alarm_count": 0,
                "right_count_max": 10,
                "left_count_max": 10,
            }
        ]
    )
    events = pd.DataFrame(
        [
            {
                "concept_id": "concept",
                "window_start": pd.Timestamp("2020-01-02"),
                "window_end": pd.Timestamp("2020-01-03"),
                "comparison_start": pd.Timestamp("2020-01-01"),
                "comparison_end": pd.Timestamp("2020-01-02"),
                "score": 0.2,
                "left_count": 10,
                "right_count": 10,
                "method": "ruptures_score_segment",
            }
        ]
    )

    write_segment_outputs(segments=segments, events=events, out_dir=tmp_path)

    assert (tmp_path / "segments.csv").exists()
    assert (tmp_path / "segments.parquet").exists()
    assert (tmp_path / "event_scores.csv").exists()
    assert (tmp_path / "event_scores.parquet").exists()
