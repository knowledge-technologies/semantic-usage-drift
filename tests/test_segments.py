from pathlib import Path

import numpy as np
import pandas as pd

from tracecc.segments import (
    _default_penalty,
    _WeightedImpurityCost,
    _event_rows_from_segments,
    _mark_prominent_segments,
    _merge_semantically_similar_events,
    _multiscale_concept_timeline,
    _multiscale_episode_ranges,
    segment_drift_timeline,
    write_segment_outputs,
)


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
            "method": ["prototype32_adjacent"] * 6,
        }
    )

    segments, events = segment_drift_timeline(scores, algorithm="binseg", n_bkps=2, min_size=2)

    assert len(segments) == 3
    assert segments["contains_alarm"].tolist() == [False, True, False]
    assert len(events) == 1
    assert events.iloc[0]["comparison_start"] == pd.Timestamp("2020-01-01")
    assert events.iloc[0]["comparison_end"] == pd.Timestamp("2020-01-02")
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
            "method": ["prototype32_adjacent"] * 6,
        }
    )

    _segments, events = segment_drift_timeline(
        scores, algorithm="binseg", n_bkps=2, min_size=2, event_onset_ratio=0.5
    )

    assert events.iloc[0]["anchor_start"] == pd.Timestamp("2020-01-03")
    assert events.iloc[0]["comparison_end"] == pd.Timestamp("2020-01-02")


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
            "method": ["prototype32_adjacent"] * 6,
        }
    )

    _segments, events = segment_drift_timeline(
        scores, algorithm="binseg", n_bkps=2, min_size=2, evidence_mode="alarm-anchors"
    )

    assert events.iloc[0]["window_start"] == pd.Timestamp("2020-01-03")
    assert events.iloc[0]["window_end"] == pd.Timestamp("2020-01-04")
    assert events.iloc[0]["support_end"] == pd.Timestamp("2020-01-14")
    assert events.iloc[0]["evidence_mode"] == "alarm-anchors"


def test_segment_drift_timeline_multiscale_segments_one_scale_independently() -> None:
    scores = pd.DataFrame(
        {
            "concept_id": ["concept"] * 6,
            "window_start": pd.date_range("2020-01-01", periods=6, freq="D"),
            "window_end": pd.date_range("2020-01-02", periods=6, freq="D"),
            "comparison_start": pd.date_range("2019-12-01", periods=6, freq="D"),
            "comparison_end": pd.date_range("2020-01-01", periods=6, freq="D"),
            "score": [0.02, 0.03, 0.9, 0.85, 0.04, 0.03],
            "weighted_score": [0.1, 0.15, 4.5, 4.25, 0.2, 0.15],
            "left_impurity": [0.1] * 6,
            "right_impurity": [0.1] * 6,
            "left_count": [10] * 6,
            "right_count": [10] * 6,
            "min_support": [10] * 6,
            "scale": ["14D"] * 6,
            "method": ["prototype32_adjacent"] * 6,
        }
    )

    segments, events = segment_drift_timeline(
        scores,
        algorithm="pelt",
        min_size=2,
        multiscale=True,
    )

    assert not segments.empty
    assert set(segments["scale"]) == {"14D"}
    assert events.empty


def test_segment_drift_timeline_multiscale_requires_pelt() -> None:
    scores = pd.DataFrame(
        [
            {
                "concept_id": "concept",
                "window_start": pd.Timestamp("2020-01-01"),
                "window_end": pd.Timestamp("2020-01-10"),
                "comparison_start": pd.Timestamp("2020-01-10"),
                "comparison_end": pd.Timestamp("2020-01-20"),
                "score": 0.8,
                "weighted_score": 4.0,
                "left_impurity": 0.1,
                "right_impurity": 0.1,
                "left_count": 10,
                "right_count": 10,
                "min_support": 10,
                "scale": "30D",
                "method": "prototype32_adjacent",
            },
            {
                "concept_id": "concept",
                "window_start": pd.Timestamp("2020-01-07"),
                "window_end": pd.Timestamp("2020-01-10"),
                "comparison_start": pd.Timestamp("2020-01-10"),
                "comparison_end": pd.Timestamp("2020-01-14"),
                "score": 0.9,
                "weighted_score": 9.0,
                "left_impurity": 0.1,
                "right_impurity": 0.1,
                "left_count": 20,
                "right_count": 20,
                "min_support": 20,
                "scale": "14D",
                "method": "prototype32_adjacent",
            },
            {
                "concept_id": "concept",
                "window_start": pd.Timestamp("2019-12-01"),
                "window_end": pd.Timestamp("2020-01-01"),
                "comparison_start": pd.Timestamp("2020-01-01"),
                "comparison_end": pd.Timestamp("2020-01-05"),
                "score": 0.02,
                "weighted_score": 0.1,
                "left_impurity": 0.1,
                "right_impurity": 0.1,
                "left_count": 10,
                "right_count": 10,
                "min_support": 10,
                "scale": "30D",
                "method": "prototype32_adjacent",
            },
            {
                "concept_id": "concept",
                "window_start": pd.Timestamp("2019-12-28"),
                "window_end": pd.Timestamp("2020-01-01"),
                "comparison_start": pd.Timestamp("2020-01-01"),
                "comparison_end": pd.Timestamp("2020-01-03"),
                "score": 0.03,
                "weighted_score": 0.3,
                "left_impurity": 0.1,
                "right_impurity": 0.1,
                "left_count": 20,
                "right_count": 20,
                "min_support": 20,
                "scale": "14D",
                "method": "prototype32_adjacent",
            },
        ]
    )

    try:
        segment_drift_timeline(
            scores,
            algorithm="binseg",
            n_bkps=1,
            min_size=1,
            multiscale=True,
            smooth=1,
        )
    except ValueError as error:
        assert "multiscale segmentation requires algorithm='pelt'" in str(error)
    else:
        raise AssertionError("expected multiscale binseg to be rejected")


def test_multiscale_concept_timeline_uses_adjacent_transition_anchor() -> None:
    rows: list[dict[str, object]] = []
    anchors = pd.date_range("2020-01-01", periods=3, freq="D")
    for support in [10, 20]:
        for anchor, score in zip(anchors, [0.2, 0.5, 0.3], strict=True):
            rows.append(
                {
                    "concept_id": "concept",
                    "window_start": anchor - pd.Timedelta(days=2),
                    "window_end": anchor,
                    "comparison_start": anchor,
                    "comparison_end": anchor + pd.Timedelta(days=3),
                    "score": score,
                    "left_count": support,
                    "right_count": support,
                    "min_support": support,
                    "method": "prototype32_adjacent",
                }
            )
    ordered, signal = _multiscale_concept_timeline(pd.DataFrame(rows))

    assert ordered["window_start"].tolist() == [
        pd.Timestamp("2020-01-01"),
        pd.Timestamp("2020-01-02"),
        pd.Timestamp("2020-01-03"),
    ]
    assert signal.shape == (3, 2)


def test_multiscale_episode_ranges_include_elevated_left_shoulder() -> None:
    segments = pd.DataFrame(
        [
            _segment_row(0, "2020-01-01", "2020-02-01", 4, 0.02, False, 0.00, 0.00),
            _segment_row(1, "2020-02-01", "2020-03-01", 4, 0.05, False, 0.00, 0.00),
            _segment_row(2, "2020-03-01", "2020-04-01", 4, 0.08, True, 0.02, 0.08),
            _segment_row(3, "2020-04-01", "2020-05-01", 4, 0.04, False, 0.00, 0.00),
        ]
    )

    episodes = _multiscale_episode_ranges(segments)

    assert episodes == [(1, 3, [2])]


def test_multiscale_episode_ranges_split_across_shallow_dip() -> None:
    segments = pd.DataFrame(
        [
            _segment_row(0, "2020-01-01", "2020-02-01", 4, 0.02, False, 0.00, 0.00),
            _segment_row(1, "2020-02-01", "2020-03-01", 4, 0.10, True, 0.03, 0.12),
            _segment_row(2, "2020-03-01", "2020-03-15", 4, 0.04, False, 0.00, 0.00),
            _segment_row(3, "2020-03-15", "2020-04-15", 4, 0.09, True, 0.02, 0.09),
            _segment_row(4, "2020-04-15", "2020-05-15", 4, 0.05, False, 0.00, 0.00),
        ]
    )

    episodes = _multiscale_episode_ranges(segments)

    assert episodes == [(1, 2, [1]), (2, 4, [3])]


def test_multiscale_episode_ranges_split_long_bimodal_gap_above_reference() -> None:
    segments = pd.DataFrame(
        [
            _segment_row(
                0, "2020-01-01", "2020-02-01", 4, 0.010, False, 0.00, 0.00, reference=0.010
            ),
            _segment_row(
                1, "2020-02-01", "2020-03-01", 4, 0.120, True, 0.05, 0.20, reference=0.010
            ),
            _segment_row(
                2, "2020-03-01", "2020-04-01", 4, 0.017, False, 0.00, 0.00, reference=0.010
            ),
            _segment_row(
                3, "2020-04-01", "2020-05-01", 4, 0.080, True, 0.03, 0.10, reference=0.010
            ),
            _segment_row(
                4, "2020-05-01", "2020-06-01", 4, 0.030, False, 0.00, 0.00, reference=0.010
            ),
        ]
    )

    episodes = _multiscale_episode_ranges(segments)

    assert episodes == [(1, 1, [1]), (2, 4, [3])]


def test_multiscale_episode_ranges_do_not_chain_short_bridges() -> None:
    segments = pd.DataFrame(
        [
            _segment_row(0, "2020-01-01", "2020-02-01", 4, 0.020, False, 0.00, 0.00),
            _segment_row(1, "2020-02-01", "2020-03-01", 4, 0.120, True, 0.05, 0.20),
            _segment_row(2, "2020-03-01", "2020-03-10", 4, 0.040, False, 0.00, 0.00),
            _segment_row(3, "2020-03-10", "2020-04-01", 4, 0.100, True, 0.04, 0.16),
            _segment_row(4, "2020-04-01", "2020-04-10", 4, 0.040, False, 0.00, 0.00),
            _segment_row(5, "2020-04-10", "2020-05-01", 4, 0.090, True, 0.03, 0.12),
        ]
    )

    episodes = _multiscale_episode_ranges(segments)

    assert episodes == [(1, 2, [1]), (2, 4, [3]), (5, 5, [5])]


def test_multiscale_episode_ranges_split_across_deep_dip() -> None:
    segments = pd.DataFrame(
        [
            _segment_row(0, "2020-01-01", "2020-02-01", 4, 0.02, False, 0.00, 0.00),
            _segment_row(1, "2020-02-01", "2020-03-01", 4, 0.10, True, 0.03, 0.12),
            _segment_row(2, "2020-03-01", "2020-04-01", 4, 0.02, False, 0.00, 0.00),
            _segment_row(3, "2020-04-01", "2020-05-01", 4, 0.09, True, 0.02, 0.09),
            _segment_row(4, "2020-05-01", "2020-06-01", 4, 0.05, False, 0.00, 0.00),
        ]
    )

    episodes = _multiscale_episode_ranges(segments)

    assert episodes == [(1, 1, [1]), (3, 4, [3])]


def test_multiscale_episode_ranges_do_not_merge_bimodal_gap_below_threshold() -> None:
    segments = pd.DataFrame(
        [
            _segment_row(
                0, "2020-01-01", "2020-02-01", 4, 0.010, False, 0.00, 0.00, reference=0.010
            ),
            _segment_row(
                1, "2020-02-01", "2020-03-01", 4, 0.120, True, 0.05, 0.20, reference=0.010
            ),
            _segment_row(
                2, "2020-03-01", "2020-04-01", 4, 0.012, False, 0.00, 0.00, reference=0.010
            ),
            _segment_row(
                3, "2020-04-01", "2020-05-01", 4, 0.080, True, 0.03, 0.10, reference=0.010
            ),
            _segment_row(
                4, "2020-05-01", "2020-06-01", 4, 0.030, False, 0.00, 0.00, reference=0.010
            ),
        ]
    )

    episodes = _multiscale_episode_ranges(segments)

    assert episodes == [(1, 1, [1]), (3, 4, [3])]


def test_multiscale_episode_ranges_keep_area_based_alarm_seed() -> None:
    segments = pd.DataFrame(
        [
            _segment_row(0, "2020-01-01", "2020-02-01", 12, 0.014, False, 0.00, 0.00),
            _segment_row(1, "2020-02-01", "2020-03-01", 24, 0.024, False, 0.00, 0.00),
            _segment_row(2, "2020-03-01", "2020-04-01", 11, 0.033, True, 0.008, 0.096),
            _segment_row(3, "2020-04-01", "2020-05-01", 20, 0.009, False, 0.00, 0.00),
        ]
    )

    episodes = _multiscale_episode_ranges(segments)

    assert episodes == [(1, 2, [2])]


def test_segment_drift_timeline_prominence_selects_broad_plateau() -> None:
    scores = pd.DataFrame(
        {
            "concept_id": ["concept"] * 6,
            "window_start": pd.date_range("2020-01-01", periods=6, freq="7D"),
            "window_end": pd.date_range("2020-01-08", periods=6, freq="7D"),
            "comparison_start": pd.date_range("2019-12-01", periods=6, freq="7D"),
            "comparison_end": pd.date_range("2020-01-01", periods=6, freq="7D"),
            "score": [0.10, 0.10, 0.14, 0.14, 0.10, 0.10],
            "left_count": [10] * 6,
            "right_count": [10] * 6,
            "method": ["prototype32_adjacent"] * 6,
        }
    )

    _segments, events = segment_drift_timeline(scores, algorithm="binseg", n_bkps=2, min_size=2)

    assert len(events) == 1
    assert events.iloc[0]["window_start"] == pd.Timestamp("2020-01-15")
    assert events.iloc[0]["window_end"] == pd.Timestamp("2020-01-29")
    assert events.iloc[0]["source_score_prominence"] > 0.0
    assert events.iloc[0]["source_prominence_area"] > events.iloc[0]["source_score_prominence"]


def test_segment_drift_timeline_multiscale_builds_episode_from_adjacent_peaks() -> None:
    scores = pd.DataFrame(
        {
            "concept_id": ["concept"] * 10,
            "window_start": pd.date_range("2020-01-01", periods=10, freq="D"),
            "window_end": pd.date_range("2020-01-02", periods=10, freq="D"),
            "comparison_start": pd.date_range("2019-12-01", periods=10, freq="D"),
            "comparison_end": pd.date_range("2020-01-01", periods=10, freq="D"),
            "score": [0.02, 0.03, 0.09, 0.11, 0.045, 0.10, 0.095, 0.05, 0.03, 0.02],
            "weighted_score": [0.1, 0.15, 0.45, 0.55, 0.225, 0.5, 0.475, 0.25, 0.15, 0.1],
            "left_impurity": [0.1] * 10,
            "right_impurity": [0.1] * 10,
            "left_count": [10] * 10,
            "right_count": [10] * 10,
            "min_support": [10] * 10,
            "scale": ["30D"] * 10,
            "method": ["prototype32_adjacent"] * 10,
        }
    )

    segments, events = segment_drift_timeline(
        scores,
        algorithm="pelt",
        min_size=2,
        multiscale=True,
    )

    assert not segments.empty
    assert set(segments["scale"]) == {"30D"}
    assert set(events.columns).issuperset({"scale", "support_start", "support_end"})


def test_segment_drift_timeline_multiscale_uses_anchor_time_for_event_boundary() -> None:
    scores = pd.DataFrame(
        {
            "concept_id": ["concept"] * 6,
            "window_start": pd.to_datetime(
                [
                    "2021-01-01",
                    "2021-01-15",
                    "2021-02-01",
                    "2021-07-01",
                    "2021-08-01",
                    "2021-09-01",
                ]
            ),
            "window_end": pd.to_datetime(
                [
                    "2021-03-01",
                    "2021-03-15",
                    "2021-04-01",
                    "2022-04-09",
                    "2022-05-01",
                    "2022-06-01",
                ]
            ),
            "comparison_start": pd.to_datetime(
                [
                    "2020-08-01",
                    "2020-08-15",
                    "2020-09-01",
                    "2020-10-23",
                    "2020-11-01",
                    "2020-12-01",
                ]
            ),
            "comparison_end": pd.to_datetime(
                [
                    "2021-01-01",
                    "2021-01-15",
                    "2021-02-01",
                    "2021-07-01",
                    "2021-08-01",
                    "2021-09-01",
                ]
            ),
            "score": [0.01, 0.01, 0.01, 0.08, 0.08, 0.08],
            "weighted_score": [0.05, 0.05, 0.05, 0.40, 0.40, 0.40],
            "left_impurity": [0.1] * 6,
            "right_impurity": [0.1] * 6,
            "left_count": [10] * 6,
            "right_count": [10] * 6,
            "min_support": [10] * 6,
            "scale": ["180D"] * 6,
            "method": ["prototype32_adjacent"] * 6,
        }
    )

    _segments, events = segment_drift_timeline(
        scores,
        algorithm="pelt",
        penalty=1e-4,
        min_size=2,
        multiscale=True,
    )

    assert len(events) == 1
    assert events.iloc[0]["anchor_start"] == pd.Timestamp("2021-07-16 12:00:00")


def test_event_rows_from_segments_compare_second_mode_against_intervening_segment() -> None:
    scores = pd.DataFrame(
        {
            "concept_id": ["concept"] * 10,
            "window_start": pd.date_range("2020-01-01", periods=10, freq="D"),
            "window_end": pd.date_range("2020-01-02", periods=10, freq="D"),
            "comparison_start": pd.date_range("2019-12-01", periods=10, freq="D"),
            "comparison_end": pd.date_range("2020-01-01", periods=10, freq="D"),
            "score": [0.02, 0.02, 0.10, 0.10, 0.03, 0.03, 0.09, 0.09, 0.02, 0.02],
            "weighted_score": [0.10, 0.10, 0.50, 0.50, 0.15, 0.15, 0.45, 0.45, 0.10, 0.10],
            "left_impurity": [0.1] * 10,
            "right_impurity": [0.1] * 10,
            "left_count": [10] * 10,
            "right_count": [10] * 10,
            "min_support": [10] * 10,
            "scale": ["30D"] * 10,
            "method": ["prototype32_adjacent"] * 10,
        }
    )
    segments = pd.DataFrame(
        [
            _segment_row(0, "2020-01-01", "2020-01-03", 2, 0.10, False, 0.0, 0.0),
            _segment_row(1, "2020-01-03", "2020-01-05", 2, 0.50, True, 0.2, 0.4),
            _segment_row(2, "2020-01-05", "2020-01-07", 2, 0.15, False, 0.0, 0.0),
            _segment_row(3, "2020-01-07", "2020-01-09", 2, 0.45, True, 0.15, 0.3),
            _segment_row(4, "2020-01-09", "2020-01-11", 2, 0.10, False, 0.0, 0.0),
        ]
    )

    events = _event_rows_from_segments(
        "concept",
        scores,
        segments,
        event_stat="max",
        event_onset_ratio=None,
        evidence_mode="anchor",
        multiscale=False,
    )

    assert len(events) == 2
    assert events[0]["comparison_start"] == pd.Timestamp("2020-01-01")
    assert events[0]["comparison_end"] == pd.Timestamp("2020-01-02")
    assert events[1]["comparison_start"] == pd.Timestamp("2020-01-05")
    assert events[1]["comparison_end"] == pd.Timestamp("2020-01-06")


def test_event_rows_split_assigned_and_overlap_scores() -> None:
    scores = pd.DataFrame(
        {
            "concept_id": ["concept"] * 5,
            "window_start": pd.to_datetime(
                [
                    "2020-01-01",
                    "2020-01-02",
                    "2020-01-03",
                    "2020-01-04",
                    "2020-01-05",
                ]
            ),
            "window_end": pd.to_datetime(
                [
                    "2020-01-04",
                    "2020-01-05",
                    "2020-01-06",
                    "2020-01-07",
                    "2020-01-08",
                ]
            ),
            "comparison_start": pd.date_range("2019-12-01", periods=5, freq="D"),
            "comparison_end": pd.date_range("2020-01-01", periods=5, freq="D"),
            "score": [0.02, 0.50, 0.40, 0.39, 0.04],
            "weighted_score": [0.10, 0.95, 0.40, 0.39, 0.88],
            "left_impurity": [0.1] * 5,
            "right_impurity": [0.1] * 5,
            "left_count": [10] * 5,
            "right_count": [10] * 5,
            "min_support": [10] * 5,
            "scale": ["30D"] * 5,
            "method": ["prototype32_adjacent"] * 5,
        }
    )
    segments = pd.DataFrame(
        [
            _segment_row(0, "2020-01-01", "2020-01-03", 2, 0.10, False, 0.0, 0.0),
            _segment_row(1, "2020-01-03", "2020-01-05", 2, 0.40, True, 0.2, 0.4),
            _segment_row(2, "2020-01-05", "2020-01-06", 1, 0.04, False, 0.0, 0.0),
        ]
    )

    events = _event_rows_from_segments(
        "concept",
        scores,
        segments,
        event_stat="max",
        event_onset_ratio=None,
        evidence_mode="peak-row",
        multiscale=False,
    )

    assert len(events) == 1
    event = events[0]
    assert event["assigned_window_count"] == 2
    assert event["overlap_window_count"] == 5
    assert event["assigned_score_max"] == 0.4
    assert event["overlap_score_max"] == 0.95
    assert event["source_score_max"] == 0.95
    assert event["window_start"] == pd.Timestamp("2020-01-02")
    assert event["window_end"] == pd.Timestamp("2020-01-05")


def test_merge_semantically_similar_events_keeps_distinct_adjacent_events_separate() -> None:
    events = [
        {
            "concept_id": "concept",
            "scale": "30D",
            "window_start": pd.Timestamp("2020-01-03"),
            "window_end": pd.Timestamp("2020-01-05"),
            "comparison_start": pd.Timestamp("2020-01-01"),
            "comparison_end": pd.Timestamp("2020-01-03"),
            "anchor_start": pd.Timestamp("2020-01-03"),
            "anchor_end": pd.Timestamp("2020-01-05"),
            "evidence_start": pd.Timestamp("2020-01-03"),
            "evidence_end": pd.Timestamp("2020-01-05"),
            "support_start": pd.Timestamp("2020-01-01"),
            "support_end": pd.Timestamp("2020-01-05"),
            "left_impurity": 0.1,
            "right_impurity": 0.1,
            "left_count": 10,
            "right_count": 10,
            "min_support": 10,
            "score": 0.5,
            "weighted_score": 0.5,
            "assigned_window_count": 2,
            "overlap_window_count": 2,
            "assigned_score_max": 0.5,
            "overlap_score_max": 0.5,
            "source_window_count": 2,
            "source_score_max": 0.5,
            "source_score_median": 0.5,
            "source_score_mean": 0.5,
            "source_score_prominence": 0.2,
            "source_prominence_area": 0.4,
            "_semantic_current_signature": np.array([1.0, 0.0]),
            "_semantic_delta_signature": np.array([1.0, 0.0]),
        },
        {
            "concept_id": "concept",
            "scale": "30D",
            "window_start": pd.Timestamp("2020-01-07"),
            "window_end": pd.Timestamp("2020-01-09"),
            "comparison_start": pd.Timestamp("2020-01-05"),
            "comparison_end": pd.Timestamp("2020-01-07"),
            "anchor_start": pd.Timestamp("2020-01-07"),
            "anchor_end": pd.Timestamp("2020-01-09"),
            "evidence_start": pd.Timestamp("2020-01-07"),
            "evidence_end": pd.Timestamp("2020-01-09"),
            "support_start": pd.Timestamp("2020-01-05"),
            "support_end": pd.Timestamp("2020-01-09"),
            "left_impurity": 0.1,
            "right_impurity": 0.1,
            "left_count": 10,
            "right_count": 10,
            "min_support": 10,
            "score": 0.45,
            "weighted_score": 0.45,
            "assigned_window_count": 2,
            "overlap_window_count": 2,
            "assigned_score_max": 0.45,
            "overlap_score_max": 0.45,
            "source_window_count": 2,
            "source_score_max": 0.45,
            "source_score_median": 0.45,
            "source_score_mean": 0.45,
            "source_score_prominence": 0.15,
            "source_prominence_area": 0.3,
            "_semantic_current_signature": np.array([0.0, 1.0]),
            "_semantic_delta_signature": np.array([0.0, 1.0]),
        },
    ]

    merged = _merge_semantically_similar_events(events)

    assert len(merged) == 2


def test_merge_semantically_similar_events_merges_matching_adjacent_events() -> None:
    events = [
        {
            "concept_id": "concept",
            "scale": "30D",
            "window_start": pd.Timestamp("2020-01-03"),
            "window_end": pd.Timestamp("2020-01-05"),
            "comparison_start": pd.Timestamp("2020-01-01"),
            "comparison_end": pd.Timestamp("2020-01-03"),
            "anchor_start": pd.Timestamp("2020-01-03"),
            "anchor_end": pd.Timestamp("2020-01-05"),
            "evidence_start": pd.Timestamp("2020-01-03"),
            "evidence_end": pd.Timestamp("2020-01-05"),
            "support_start": pd.Timestamp("2020-01-01"),
            "support_end": pd.Timestamp("2020-01-05"),
            "left_impurity": 0.1,
            "right_impurity": 0.1,
            "left_count": 10,
            "right_count": 10,
            "min_support": 10,
            "score": 0.5,
            "weighted_score": 0.5,
            "assigned_window_count": 2,
            "overlap_window_count": 2,
            "assigned_score_max": 0.5,
            "overlap_score_max": 0.5,
            "source_window_count": 2,
            "source_score_max": 0.5,
            "source_score_median": 0.5,
            "source_score_mean": 0.5,
            "source_score_prominence": 0.2,
            "source_prominence_area": 0.4,
            "_semantic_current_signature": np.array([1.0, 0.0]),
            "_semantic_delta_signature": np.array([1.0, 0.0]),
        },
        {
            "concept_id": "concept",
            "scale": "30D",
            "window_start": pd.Timestamp("2020-01-07"),
            "window_end": pd.Timestamp("2020-01-09"),
            "comparison_start": pd.Timestamp("2020-01-05"),
            "comparison_end": pd.Timestamp("2020-01-07"),
            "anchor_start": pd.Timestamp("2020-01-07"),
            "anchor_end": pd.Timestamp("2020-01-09"),
            "evidence_start": pd.Timestamp("2020-01-07"),
            "evidence_end": pd.Timestamp("2020-01-09"),
            "support_start": pd.Timestamp("2020-01-05"),
            "support_end": pd.Timestamp("2020-01-09"),
            "left_impurity": 0.1,
            "right_impurity": 0.1,
            "left_count": 10,
            "right_count": 10,
            "min_support": 10,
            "score": 0.45,
            "weighted_score": 0.45,
            "assigned_window_count": 2,
            "overlap_window_count": 2,
            "assigned_score_max": 0.45,
            "overlap_score_max": 0.45,
            "source_window_count": 2,
            "source_score_max": 0.45,
            "source_score_median": 0.45,
            "source_score_mean": 0.45,
            "source_score_prominence": 0.15,
            "source_prominence_area": 0.3,
            "_semantic_current_signature": np.array([0.9999, 0.0001]),
            "_semantic_delta_signature": np.array([0.9999, 0.0001]),
        },
    ]

    merged = _merge_semantically_similar_events(events)

    assert len(merged) == 1
    assert merged[0]["comparison_start"] == pd.Timestamp("2020-01-01")
    assert merged[0]["window_end"] == pd.Timestamp("2020-01-09")
    assert merged[0]["assigned_window_count"] == 4
    assert merged[0]["overlap_window_count"] == 4
    assert merged[0]["assigned_score_max"] == 0.5
    assert merged[0]["overlap_score_max"] == 0.5
    assert merged[0]["source_window_count"] == 4


def test_default_penalty_for_custom_cost_uses_robust_feature_scale() -> None:
    signal = pd.DataFrame(
        {
            "score": [0.010, 0.012, 0.040, 0.038, 0.011, 0.010],
            "weighted_score": [0.10, 0.12, 0.40, 0.38, 0.11, 0.10],
            "left_impurity": [0.10, 0.11, 0.12, 0.12, 0.11, 0.10],
            "right_impurity": [0.10, 0.11, 0.12, 0.12, 0.11, 0.10],
            "left_count": [10, 50, 90, 130, 170, 210],
            "right_count": [12, 52, 92, 132, 172, 212],
        }
    ).to_numpy(dtype=float)

    penalty = _default_penalty(signal, custom_cost=True)
    naive_penalty = float(np.log(len(signal)) * np.var(signal))

    assert penalty > 0.0
    assert penalty < naive_penalty


def test_default_penalty_with_semantic_vectors_uses_custom_cost_scale() -> None:
    signal = np.array(
        [
            [0.20, 0.10, 0.10, 10.0, 12.0],
            [0.20, 0.10, 0.10, 10.0, 12.0],
            [0.20, 0.10, 0.10, 10.0, 12.0],
            [0.20, 0.10, 0.10, 10.0, 12.0],
        ],
        dtype=float,
    )
    semantic = np.array(
        [
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 1.0],
        ],
        dtype=float,
    )

    penalty = _default_penalty(
        signal,
        custom_cost=True,
        semantic_current_vectors=semantic,
        semantic_delta_vectors=semantic,
    )

    assert penalty > 0.0
    assert penalty < 100.0


def test_weighted_impurity_cost_tracks_weighted_score_feature() -> None:
    base = np.array(
        [
            [0.10, 0.10, 0.10, 10.0, 12.0],
            [0.12, 0.10, 0.10, 20.0, 22.0],
            [0.40, 0.10, 0.10, 30.0, 32.0],
            [0.38, 0.10, 0.10, 40.0, 42.0],
        ],
        dtype=float,
    )
    base_semantic = np.array(
        [
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 1.0],
        ],
        dtype=float,
    )
    altered = base.copy()
    altered[:, 0] = [10.0, 20.0, 30.0, 40.0]

    base_cost = _WeightedImpurityCost(
        semantic_current_vectors=base_semantic,
        semantic_delta_vectors=base_semantic,
    ).fit(base).error(0, len(base))
    altered_cost = _WeightedImpurityCost(
        semantic_current_vectors=base_semantic,
        semantic_delta_vectors=base_semantic,
    ).fit(altered).error(0, len(altered))

    assert base_cost != altered_cost


def test_weighted_impurity_cost_adds_prefix_computable_semantic_scatter() -> None:
    signal = np.array(
        [
            [0.20, 0.10, 0.10, 10.0, 12.0],
            [0.20, 0.10, 0.10, 10.0, 12.0],
            [0.20, 0.10, 0.10, 10.0, 12.0],
            [0.20, 0.10, 0.10, 10.0, 12.0],
        ],
        dtype=float,
    )
    semantic = np.array(
        [
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 1.0],
        ],
        dtype=float,
    )
    cost = _WeightedImpurityCost(
        semantic_current_vectors=semantic,
        semantic_delta_vectors=semantic,
    ).fit(signal)

    unsplit = cost.error(0, len(signal))
    split = cost.error(0, 2) + cost.error(2, len(signal))

    assert unsplit > 0.0
    assert split < unsplit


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
    assert "reference" in marked.columns
    assert float(marked["reference"].iloc[0]) > 0.0


def test_mark_prominent_segments_allows_prominent_downstep_alarm() -> None:
    segments = pd.DataFrame(
        [
            _segment_row(0, "2020-01-01", "2020-02-01", 4, 0.002063, False, 0.0, 0.0),
            _segment_row(1, "2020-02-01", "2020-03-01", 4, 0.004739, False, 0.0, 0.0),
            _segment_row(2, "2020-03-01", "2020-04-01", 4, 0.002950, False, 0.0, 0.0),
        ]
    )

    marked = _mark_prominent_segments(segments, prominence_fraction=0.10)

    assert bool(marked.iloc[1]["contains_alarm"])
    assert bool(marked.iloc[2]["contains_alarm"])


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


def _segment_row(
    segment_id: int,
    segment_start: str,
    segment_end: str,
    n_points: int,
    score_mean: float,
    contains_alarm: bool,
    score_prominence: float,
    prominence_area: float,
    reference: float = 0.0,
) -> dict[str, object]:
    return {
        "concept_id": "concept",
        "segment_id": segment_id,
        "segment_start": pd.Timestamp(segment_start),
        "segment_end": pd.Timestamp(segment_end),
        "row_start": segment_id * n_points,
        "row_end": (segment_id + 1) * n_points,
        "n_points": n_points,
        "score_mean": score_mean,
        "score_median": score_mean,
        "score_max": score_mean,
        "score_min": score_mean,
        "threshold": 0.01,
        "reference": reference,
        "score_prominence": score_prominence,
        "prominence_area": prominence_area,
        "contains_alarm": contains_alarm,
        "alarm_count": int(contains_alarm),
        "right_count_max": 10,
        "left_count_max": 10,
    }
