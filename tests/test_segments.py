from pathlib import Path

import pandas as pd

from tracecc.segments import segment_drift_timeline, write_segment_outputs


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

    segments, events = segment_drift_timeline(
        scores,
        percentile=0.8,
        algorithm="binseg",
        n_bkps=2,
        min_size=2,
    )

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
        scores,
        percentile=0.8,
        algorithm="binseg",
        n_bkps=2,
        min_size=2,
        event_onset_ratio=0.5,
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
        scores,
        percentile=0.8,
        algorithm="binseg",
        n_bkps=2,
        min_size=2,
        evidence_mode="alarm-anchors",
    )

    assert events.iloc[0]["window_start"] == pd.Timestamp("2020-01-03")
    assert events.iloc[0]["window_end"] == pd.Timestamp("2020-01-04")
    assert events.iloc[0]["support_end"] == pd.Timestamp("2020-01-14")
    assert events.iloc[0]["evidence_mode"] == "alarm-anchors"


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
