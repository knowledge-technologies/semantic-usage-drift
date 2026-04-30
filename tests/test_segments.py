from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tracecc.segments import (
    _coarse_score_region_ranges,
    _default_penalty,
    _dedupe_overlapping_candidates,
    _WeightedImpurityCost,
    _effective_smooth_for_scale,
    _event_candidate_rows_from_regions,
    _event_candidate_rows_from_segments,
    _event_candidate_rows_from_episodes,
    _event_rows_from_segments,
    _finalize_event_rows_from_candidates,
    _mark_prominent_segments,
    _merge_semantically_similar_events,
    _multiscale_concept_timeline,
    _multiscale_episode_ranges,
    _split_multipeak_score_regions,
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

    segments, events = segment_drift_timeline(scores, penalty=1e-4, min_size=2)

    assert len(segments) == 3
    assert segments["contains_alarm"].tolist() == [False, True, False]
    assert len(events) == 1
    assert events.iloc[0]["comparison_start"] == pd.Timestamp("2020-01-01 00:00:00")
    assert events.iloc[0]["comparison_end"] == pd.Timestamp("2020-01-02 12:00:00")
    assert events.iloc[0]["window_start"] == pd.Timestamp("2020-01-03 00:00:00")
    assert events.iloc[0]["window_end"] == pd.Timestamp("2020-01-05 00:00:00")
    assert events.iloc[0]["score"] == 0.9
    assert events.iloc[0]["method"] == "multiscale_score_region"


def test_segment_drift_timeline_uses_detected_segment_boundaries() -> None:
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

    _segments, events = segment_drift_timeline(scores, penalty=1e-4, min_size=2)

    assert events.empty


def test_segment_drift_timeline_summarizes_from_segment_rows_only() -> None:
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

    _segments, events = segment_drift_timeline(scores, penalty=1e-4, min_size=2)

    assert events.iloc[0]["window_start"] == pd.Timestamp("2020-01-03 00:00:00")
    assert events.iloc[0]["window_end"] == pd.Timestamp("2020-01-14 00:00:00")
    assert events.iloc[0]["source_window_count"] == 2
    assert events.iloc[0]["source_score_max"] == 0.9


def test_segment_drift_timeline_segments_one_scale_independently() -> None:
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

    segments, events = segment_drift_timeline(scores, algorithm="pelt", min_size=2)

    assert not segments.empty
    assert set(segments["scale"]) == {"14D"}
    assert len(events) == 1
    assert events.iloc[0]["method"] == "multiscale_score_region"


def test_segment_drift_timeline_rejects_non_pelt_algorithm() -> None:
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
            min_size=1,
            smooth=1,
        )
    except ValueError as error:
        assert "algorithm must be 'pelt'" in str(error)
    else:
        raise AssertionError("expected non-pelt segmentation to be rejected")


def test_segment_drift_timeline_rejects_fixed_breakpoint_mode() -> None:
    scores = pd.DataFrame(
        {
            "concept_id": ["concept"] * 4,
            "window_start": pd.date_range("2020-01-01", periods=4, freq="D"),
            "window_end": pd.date_range("2020-01-02", periods=4, freq="D"),
            "comparison_start": pd.date_range("2019-12-01", periods=4, freq="D"),
            "comparison_end": pd.date_range("2020-01-01", periods=4, freq="D"),
            "score": [0.02, 0.03, 0.9, 0.04],
            "left_count": [10] * 4,
            "right_count": [10] * 4,
            "method": ["prototype32_adjacent"] * 4,
        }
    )

    try:
        segment_drift_timeline(scores, n_bkps=1, min_size=1)
    except ValueError as error:
        assert "fixed n_bkps segmentation is no longer supported" in str(error)
    else:
        raise AssertionError("expected fixed-breakpoint segmentation to be rejected")


def test_multiscale_concept_timeline_uses_current_interval_start() -> None:
    rows: list[dict[str, object]] = []
    boundaries = pd.date_range("2020-01-01", periods=3, freq="D")
    for support in [10, 20]:
        for boundary, score in zip(boundaries, [0.2, 0.5, 0.3], strict=True):
            rows.append(
                {
                    "concept_id": "concept",
                    "window_start": boundary - pd.Timedelta(days=2),
                    "window_end": boundary,
                    "comparison_start": boundary,
                    "comparison_end": boundary + pd.Timedelta(days=3),
                    "score": score,
                    "left_count": support,
                    "right_count": support,
                    "min_support": support,
                    "method": "prototype32_adjacent",
                }
            )
    ordered, signal = _multiscale_concept_timeline(pd.DataFrame(rows))

    assert ordered["window_start"].tolist() == [
        pd.Timestamp("2019-12-31"),
        pd.Timestamp("2020-01-01"),
        pd.Timestamp("2020-01-02"),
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


def test_multiscale_episode_ranges_do_not_chain_multiple_calm_segments() -> None:
    segments = pd.DataFrame(
        [
            _segment_row(0, "2020-01-01", "2020-02-01", 4, 0.10, False, 0.00, 0.00),
            _segment_row(1, "2020-02-01", "2020-03-01", 4, 0.40, True, 0.05, 0.20),
            _segment_row(2, "2020-03-01", "2020-04-01", 4, 0.26, False, 0.00, 0.00),
            _segment_row(3, "2020-04-01", "2020-05-01", 4, 0.25, False, 0.00, 0.00),
            _segment_row(4, "2020-05-01", "2020-06-01", 4, 1.71, True, 0.20, 0.80),
            _segment_row(5, "2020-06-01", "2020-07-01", 4, 0.24, False, 0.00, 0.00),
        ]
    )

    episodes = _multiscale_episode_ranges(segments)

    assert episodes == [(1, 2, [1]), (4, 4, [4])]


def test_multiscale_episode_ranges_use_frontier_peak_not_distant_extreme() -> None:
    segments = pd.DataFrame(
        [
            _segment_row(0, "2020-01-01", "2020-02-01", 4, 0.10, False, 0.00, 0.00),
            _segment_row(1, "2020-02-01", "2020-03-01", 4, 0.32, True, 0.04, 0.10),
            _segment_row(2, "2020-03-01", "2020-04-01", 4, 0.13, False, 0.00, 0.00),
            _segment_row(3, "2020-04-01", "2020-05-01", 4, 1.71, True, 0.20, 0.80),
            _segment_row(4, "2020-05-01", "2020-06-01", 4, 0.20, False, 0.00, 0.00),
        ]
    )

    episodes = _multiscale_episode_ranges(segments)

    assert episodes == [(1, 2, [1]), (3, 3, [3])]


def test_merge_semantically_similar_events_keeps_overlapping_shoulder_only_candidates_separate() -> None:
    events = [
        {
            "concept_id": "concept",
            "scale": "2Y",
            "window_start": pd.Timestamp("2020-02-01"),
            "window_end": pd.Timestamp("2020-04-01"),
            "score": 0.26,
            "weighted_score": 0.26,
            "min_support": 10,
            "right_count": 10,
            "source_window_count": 2,
            "source_score_max": 0.26,
            "source_score_median": 0.19,
            "source_score_mean": 0.19,
            "source_score_prominence": 0.03,
            "source_prominence_area": 0.10,
            "_episode_alarm_indices": (1,),
            "_semantic_current_signature": np.array([1.0, 0.0]),
            "_semantic_delta_signature": np.array([1.0, 0.0]),
        },
        {
            "concept_id": "concept",
            "scale": "2Y",
            "window_start": pd.Timestamp("2020-03-01"),
            "window_end": pd.Timestamp("2020-05-01"),
            "score": 0.25,
            "weighted_score": 0.25,
            "min_support": 10,
            "right_count": 10,
            "source_window_count": 2,
            "source_score_max": 0.25,
            "source_score_median": 0.185,
            "source_score_mean": 0.185,
            "source_score_prominence": 0.03,
            "source_prominence_area": 0.10,
            "_episode_alarm_indices": (3,),
            "_semantic_current_signature": np.array([0.9999, 0.0001]),
            "_semantic_delta_signature": np.array([0.9999, 0.0001]),
        },
    ]

    merged = _merge_semantically_similar_events(events)

    assert len(merged) == 2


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

    _segments, events = segment_drift_timeline(scores, penalty=1e-4, min_size=2)

    assert len(events) == 1
    assert events.iloc[0]["window_start"] == pd.Timestamp("2020-01-15 00:00:00")
    assert events.iloc[0]["window_end"] == pd.Timestamp("2020-01-29 00:00:00")
    assert events.iloc[0]["source_score_prominence"] > 0.0
    assert events.iloc[0]["source_prominence_area"] > events.iloc[0]["source_score_prominence"]


def test_segment_drift_timeline_builds_episode_from_adjacent_peaks_per_scale() -> None:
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

    segments, events = segment_drift_timeline(scores, algorithm="pelt", min_size=2)

    assert not segments.empty
    assert set(segments["scale"]) == {"30D"}
    assert set(events.columns).issuperset(
        {
            "scale",
            "source_window_count",
            "source_score_max",
            "evidence_mode",
            "pelt_support_score",
        }
    )


def test_region_candidates_span_full_region_and_carry_pelt_evidence() -> None:
    scores = pd.DataFrame(
        {
            "concept_id": ["concept"] * 8,
            "window_start": pd.date_range("2020-01-01", periods=8, freq="D"),
            "window_end": pd.date_range("2020-01-02", periods=8, freq="D"),
            "comparison_start": pd.date_range("2019-12-01", periods=8, freq="D"),
            "comparison_end": pd.date_range("2020-01-01", periods=8, freq="D"),
            "score": [0.02, 0.03, 0.10, 0.11, 0.05, 0.09, 0.08, 0.02],
            "weighted_score": [0.1, 0.15, 0.5, 0.55, 0.25, 0.45, 0.4, 0.1],
            "left_impurity": [0.1] * 8,
            "right_impurity": [0.1] * 8,
            "left_count": [10] * 8,
            "right_count": [10] * 8,
            "min_support": [10] * 8,
            "scale": ["30D"] * 8,
            "method": ["prototype32_adjacent"] * 8,
        }
    )
    segments = pd.DataFrame(
        [
            _segment_row(0, "2020-01-01", "2020-01-03", 2, 0.10, False, 0.0, 0.0),
            _segment_row(1, "2020-01-03", "2020-01-05", 2, 0.50, True, 0.2, 0.4),
            _segment_row(2, "2020-01-05", "2020-01-07", 2, 0.25, False, 0.0, 0.0),
            _segment_row(3, "2020-01-07", "2020-01-09", 2, 0.45, True, 0.15, 0.3),
        ]
    )

    candidates = _event_candidate_rows_from_regions(
        "concept",
        scores,
        segments,
        [(2, 6)],
        event_stat="max",
    )

    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate["window_start"] == pd.Timestamp("2020-01-03")
    assert candidate["window_end"] == pd.Timestamp("2020-01-08")
    assert candidate["source_window_count"] == 5
    assert candidate["method"] == "multiscale_score_region"
    assert candidate["evidence_mode"] == "score_region_topology"
    assert candidate["episode_segment_start"] == 1
    assert candidate["episode_segment_end"] == 3
    assert candidate["episode_alarm_count"] == 2
    assert candidate["pelt_alarm_segment_count"] == 2
    assert 0.0 < candidate["pelt_support_score"] <= 1.0
    assert candidate["pelt_boundary_aligned_start"] is True
    assert candidate["pelt_boundary_aligned_end"] is False


def test_region_candidates_do_not_expand_to_monolithic_pelt_segment() -> None:
    scores = pd.DataFrame(
        {
            "concept_id": ["concept"] * 8,
            "window_start": pd.date_range("2020-01-01", periods=8, freq="D"),
            "window_end": pd.date_range("2020-01-02", periods=8, freq="D"),
            "comparison_start": pd.date_range("2019-12-01", periods=8, freq="D"),
            "comparison_end": pd.date_range("2019-12-02", periods=8, freq="D"),
            "score": [0.02, 0.03, 0.8, 0.75, 0.04, 0.03, 0.02, 0.01],
            "weighted_score": [0.02, 0.03, 0.8, 0.75, 0.04, 0.03, 0.02, 0.01],
            "left_impurity": [0.1] * 8,
            "right_impurity": [0.1] * 8,
            "left_count": [10] * 8,
            "right_count": [10] * 8,
            "min_support": [10] * 8,
            "scale": ["30D"] * 8,
            "method": ["prototype32_adjacent"] * 8,
        }
    )
    segments = pd.DataFrame(
        [
            {
                **_segment_row(0, "2019-01-01", "2022-01-01", 8, 0.2, False, 0.0, 0.0),
                "row_start": 0,
                "row_end": 8,
            }
        ]
    )

    candidates = _event_candidate_rows_from_regions(
        "concept",
        scores,
        segments,
        [(2, 3)],
        event_stat="max",
    )

    assert len(candidates) == 1
    assert candidates[0]["window_start"] == pd.Timestamp("2020-01-03")
    assert candidates[0]["window_end"] == pd.Timestamp("2020-01-05")
    assert candidates[0]["pelt_boundary_aligned_start"] is False
    assert candidates[0]["pelt_boundary_aligned_end"] is False


def test_coarse_score_region_ranges_detect_pre_pelt_excursion() -> None:
    scores = pd.DataFrame(
        {
            "concept_id": ["concept"] * 12,
            "window_start": pd.date_range("2020-01-01", periods=12, freq="MS"),
            "window_end": pd.date_range("2020-02-01", periods=12, freq="MS"),
            "comparison_start": pd.date_range("2019-01-01", periods=12, freq="MS"),
            "comparison_end": pd.date_range("2019-02-01", periods=12, freq="MS"),
            "score": [0.02] * 12,
            "weighted_score": [0.10, 0.11, 0.10, 0.12, 0.52, 0.58, 0.55, 0.14, 0.10, 0.11, 0.10, 0.09],
            "left_impurity": [0.1] * 12,
            "right_impurity": [0.1] * 12,
            "left_count": [10] * 12,
            "right_count": [10] * 12,
            "min_support": [10] * 12,
            "scale": ["30D"] * 12,
            "method": ["prototype32_adjacent"] * 12,
        }
    )

    regions = _coarse_score_region_ranges(scores)

    assert regions == [(3, 7)]


def test_split_multipeak_score_regions_splits_broad_region_on_valley() -> None:
    scores = pd.DataFrame(
        {
            "concept_id": ["concept"] * 10,
            "window_start": pd.date_range("2020-01-01", periods=10, freq="180D"),
            "window_end": pd.date_range("2020-06-29", periods=10, freq="180D"),
            "comparison_start": pd.date_range("2019-01-01", periods=10, freq="180D"),
            "comparison_end": pd.date_range("2019-06-30", periods=10, freq="180D"),
            "score": [0.02] * 10,
            "weighted_score": [0.10, 0.12, 0.62, 0.68, 0.28, 0.31, 0.74, 0.79, 0.15, 0.11],
            "left_impurity": [0.1] * 10,
            "right_impurity": [0.1] * 10,
            "left_count": [10] * 10,
            "right_count": [10] * 10,
            "min_support": [10] * 10,
            "scale": ["6M"] * 10,
            "method": ["prototype32_adjacent"] * 10,
        }
    )
    segments = pd.DataFrame(
        [
            _segment_row(0, "2020-01-01", "2020-06-29", 2, 0.11, False, 0.0, 0.0),
            _segment_row(1, "2020-06-29", "2021-06-24", 2, 0.65, True, 0.2, 0.6),
            _segment_row(2, "2021-06-24", "2022-06-19", 2, 0.30, False, 0.0, 0.0),
            _segment_row(3, "2022-06-19", "2023-06-14", 2, 0.76, True, 0.2, 0.7),
            _segment_row(4, "2023-06-14", "2023-12-11", 2, 0.13, False, 0.0, 0.0),
        ]
    )

    regions = _split_multipeak_score_regions(scores, segments, [(2, 7)])

    assert regions == [(2, 3), (4, 7)]


def test_split_multipeak_score_regions_uses_local_prominence_on_elevated_baseline() -> None:
    scores = pd.DataFrame(
        {
            "concept_id": ["concept"] * 9,
            "window_start": pd.date_range("2020-01-01", periods=9, freq="180D"),
            "window_end": pd.date_range("2020-06-29", periods=9, freq="180D"),
            "comparison_start": pd.date_range("2019-01-01", periods=9, freq="180D"),
            "comparison_end": pd.date_range("2019-06-30", periods=9, freq="180D"),
            "score": [0.02] * 9,
            "weighted_score": [0.20, 0.45, 0.72, 0.50, 0.26, 0.66, 0.57, 0.39, 0.22],
            "left_impurity": [0.1] * 9,
            "right_impurity": [0.1] * 9,
            "left_count": [10] * 9,
            "right_count": [10] * 9,
            "min_support": [10] * 9,
            "scale": ["6M"] * 9,
            "method": ["prototype32_adjacent"] * 9,
        }
    )
    segments = pd.DataFrame(
        [
            _segment_row(0, "2020-01-01", "2020-12-26", 3, 0.41, True, 0.2, 0.6),
            _segment_row(1, "2020-12-26", "2021-06-24", 1, 0.48, False, 0.0, 0.0),
            _segment_row(2, "2021-06-24", "2022-06-19", 3, 0.57, True, 0.2, 0.7),
            _segment_row(3, "2022-06-19", "2022-12-16", 2, 0.31, False, 0.0, 0.0),
        ]
    )

    regions = _split_multipeak_score_regions(scores, segments, [(1, 7)])

    assert regions == [(1, 3), (4, 7)]


def test_split_multipeak_score_regions_does_not_require_pelt_split_support() -> None:
    scores = pd.DataFrame(
        {
            "concept_id": ["concept"] * 9,
            "window_start": pd.date_range("2020-01-01", periods=9, freq="180D"),
            "window_end": pd.date_range("2020-06-29", periods=9, freq="180D"),
            "comparison_start": pd.date_range("2019-01-01", periods=9, freq="180D"),
            "comparison_end": pd.date_range("2019-06-30", periods=9, freq="180D"),
            "score": [0.02] * 9,
            "weighted_score": [0.20, 0.45, 0.72, 0.50, 0.26, 0.66, 0.57, 0.39, 0.22],
            "left_impurity": [0.1] * 9,
            "right_impurity": [0.1] * 9,
            "left_count": [10] * 9,
            "right_count": [10] * 9,
            "min_support": [10] * 9,
            "scale": ["6M"] * 9,
            "method": ["prototype32_adjacent"] * 9,
        }
    )
    segments = pd.DataFrame(
        [
            {
                **_segment_row(0, "2020-01-01", "2023-01-01", 9, 0.4, False, 0.0, 0.0),
                "row_start": 0,
                "row_end": 9,
            }
        ]
    )

    regions = _split_multipeak_score_regions(scores, segments, [(1, 7)])

    assert regions == [(1, 3), (4, 7)]


def test_dedupe_overlapping_candidates_keeps_semantically_distinct_overlap() -> None:
    candidates = [
        {
            "concept_id": "concept",
            "scale": "30D",
            "window_start": pd.Timestamp("2020-01-03"),
            "window_end": pd.Timestamp("2020-01-09"),
            "score": 0.6,
            "source_window_count": 6,
            "_semantic_current_signature": np.array([1.0, 0.0]),
            "_semantic_delta_signature": np.array([1.0, 0.0]),
        },
        {
            "concept_id": "concept",
            "scale": "30D",
            "window_start": pd.Timestamp("2020-01-04"),
            "window_end": pd.Timestamp("2020-01-08"),
            "score": 0.55,
            "source_window_count": 5,
            "_semantic_current_signature": np.array([0.0, 1.0]),
            "_semantic_delta_signature": np.array([0.0, 1.0]),
        },
    ]

    deduped = _dedupe_overlapping_candidates(candidates)

    assert len(deduped) == 2


def test_dedupe_overlapping_candidates_drops_near_duplicate_overlap() -> None:
    candidates = [
        {
            "concept_id": "concept",
            "scale": "30D",
            "window_start": pd.Timestamp("2020-01-03"),
            "window_end": pd.Timestamp("2020-01-09"),
            "score": 0.6,
            "source_window_count": 6,
            "_semantic_current_signature": np.array([1.0, 0.0]),
            "_semantic_delta_signature": np.array([1.0, 0.0]),
        },
        {
            "concept_id": "concept",
            "scale": "30D",
            "window_start": pd.Timestamp("2020-01-04"),
            "window_end": pd.Timestamp("2020-01-08"),
            "score": 0.55,
            "source_window_count": 5,
            "_semantic_current_signature": np.array([0.9999, 0.0001]),
            "_semantic_delta_signature": np.array([0.9999, 0.0001]),
        },
    ]

    deduped = _dedupe_overlapping_candidates(candidates)

    assert len(deduped) == 1
    assert deduped[0]["window_start"] == pd.Timestamp("2020-01-03")


def test_segment_drift_timeline_uses_breakpoint_for_event_boundary() -> None:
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

    _segments, events = segment_drift_timeline(scores, algorithm="pelt", penalty=1e-4, min_size=2)

    assert events.empty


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
    )

    assert len(events) == 2
    assert events[0]["comparison_start"] == pd.Timestamp("2020-01-01")
    assert events[0]["comparison_end"] == pd.Timestamp("2020-01-03")
    assert events[1]["comparison_start"] == pd.Timestamp("2020-01-05")
    assert events[1]["comparison_end"] == pd.Timestamp("2020-01-07")


def test_event_rows_use_only_segment_assigned_scores() -> None:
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
    )

    assert len(events) == 1
    event = events[0]
    assert event["source_window_count"] == 2
    assert event["source_score_max"] == 0.4
    assert event["source_score_mean"] == pytest.approx(0.395)
    assert event["source_score_median"] == pytest.approx(0.395)
    assert event["window_start"] == pd.Timestamp("2020-01-03")
    assert event["window_end"] == pd.Timestamp("2020-01-05")


def test_event_rows_normalize_baseline_span_for_short_baseline() -> None:
    scores = pd.DataFrame(
        {
            "concept_id": ["concept"] * 6,
            "window_start": pd.to_datetime(
                [
                    "2020-01-01",
                    "2020-02-01",
                    "2020-03-01",
                    "2020-04-01",
                    "2020-07-01",
                    "2020-08-01",
                ]
            ),
            "window_end": pd.to_datetime(
                [
                    "2020-02-01",
                    "2020-03-01",
                    "2020-04-01",
                    "2020-05-01",
                    "2021-01-01",
                    "2021-02-01",
                ]
            ),
            "comparison_start": pd.date_range("2019-01-01", periods=6, freq="MS"),
            "comparison_end": pd.date_range("2019-02-01", periods=6, freq="MS"),
            "score": [0.02, 0.02, 0.02, 0.02, 0.50, 0.55],
            "weighted_score": [0.10, 0.10, 0.10, 0.10, 0.50, 0.55],
            "left_impurity": [0.1] * 6,
            "right_impurity": [0.1] * 6,
            "left_count": [10] * 6,
            "right_count": [10] * 6,
            "min_support": [10] * 6,
            "scale": ["180D"] * 6,
            "method": ["prototype32_adjacent"] * 6,
        }
    )
    segments = pd.DataFrame(
        [
            {**_segment_row(0, "2020-01-01", "2020-02-01", 1, 0.02, False, 0.0, 0.0), "row_start": 0, "row_end": 1},
            {**_segment_row(1, "2020-02-01", "2020-03-01", 1, 0.02, False, 0.0, 0.0), "row_start": 1, "row_end": 2},
            {**_segment_row(2, "2020-03-01", "2020-04-01", 1, 0.02, False, 0.0, 0.0), "row_start": 2, "row_end": 3},
            {**_segment_row(3, "2020-04-01", "2020-05-01", 1, 0.02, False, 0.0, 0.0), "row_start": 3, "row_end": 4},
            {**_segment_row(4, "2020-07-01", "2021-01-01", 2, 0.50, True, 0.2, 20.0), "row_start": 4, "row_end": 6},
        ]
    )

    events = _event_rows_from_segments("concept", scores, segments, event_stat="max")

    assert len(events) == 1
    assert events[0]["comparison_start"] == pd.Timestamp("2020-01-01")
    assert events[0]["comparison_end"] == pd.Timestamp("2020-05-01")


def test_event_rows_trim_overlong_baseline_span() -> None:
    scores = pd.DataFrame(
        {
            "concept_id": ["concept"] * 5,
            "window_start": pd.to_datetime(
                [
                    "2010-01-01",
                    "2014-01-01",
                    "2018-01-01",
                    "2020-01-01",
                    "2020-02-01",
                ]
            ),
            "window_end": pd.to_datetime(
                [
                    "2014-01-01",
                    "2018-01-01",
                    "2020-01-01",
                    "2020-02-01",
                    "2020-03-01",
                ]
            ),
            "comparison_start": pd.date_range("2009-01-01", periods=5, freq="YS"),
            "comparison_end": pd.date_range("2009-02-01", periods=5, freq="YS"),
            "score": [0.02, 0.02, 0.02, 0.12, 0.11],
            "weighted_score": [0.10, 0.10, 0.10, 0.12, 0.11],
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
            _segment_row(0, "2010-01-01", "2020-01-01", 3, 0.02, False, 0.0, 0.0),
            _segment_row(1, "2020-01-01", "2020-03-01", 2, 0.12, True, 0.05, 7.2),
        ]
    )

    events = _event_rows_from_segments("concept", scores, segments, event_stat="max")

    assert len(events) == 1
    assert events[0]["comparison_start"] == pd.Timestamp("2019-09-03")
    assert events[0]["comparison_end"] == pd.Timestamp("2020-01-01")


def test_merge_semantically_similar_events_keeps_distinct_adjacent_events_separate() -> None:
    events = [
        {
            "concept_id": "concept",
            "scale": "30D",
            "window_start": pd.Timestamp("2020-01-03"),
            "window_end": pd.Timestamp("2020-01-05"),
            "comparison_start": pd.Timestamp("2020-01-01"),
            "comparison_end": pd.Timestamp("2020-01-03"),
            "left_impurity": 0.1,
            "right_impurity": 0.1,
            "left_count": 10,
            "right_count": 10,
            "min_support": 10,
            "score": 0.5,
            "weighted_score": 0.5,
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
            "left_impurity": 0.1,
            "right_impurity": 0.1,
            "left_count": 10,
            "right_count": 10,
            "min_support": 10,
            "score": 0.45,
            "weighted_score": 0.45,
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
            "left_impurity": 0.1,
            "right_impurity": 0.1,
            "left_count": 10,
            "right_count": 10,
            "min_support": 10,
            "score": 0.5,
            "weighted_score": 0.5,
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
            "left_impurity": 0.1,
            "right_impurity": 0.1,
            "left_count": 10,
            "right_count": 10,
            "min_support": 10,
            "score": 0.45,
            "weighted_score": 0.45,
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
    assert merged[0]["source_window_count"] == 4


def test_merge_semantically_similar_events_keeps_row_gap_regions_separate() -> None:
    events = [
        {
            "concept_id": "concept",
            "scale": "6M",
            "window_start": pd.Timestamp("2020-01-01"),
            "window_end": pd.Timestamp("2020-09-01"),
            "comparison_start": pd.Timestamp("2019-01-01"),
            "comparison_end": pd.Timestamp("2020-01-01"),
            "left_impurity": 0.1,
            "right_impurity": 0.1,
            "left_count": 10,
            "right_count": 10,
            "min_support": 10,
            "score": 0.5,
            "weighted_score": 0.5,
            "source_window_count": 8,
            "source_score_max": 0.5,
            "source_score_median": 0.4,
            "source_score_mean": 0.35,
            "source_score_prominence": 0.2,
            "source_prominence_area": 0.8,
            "_semantic_current_signature": np.array([1.0, 0.0]),
            "_semantic_delta_signature": np.array([1.0, 0.0]),
            "_region_row_start": 10,
            "_region_row_end": 18,
        },
        {
            "concept_id": "concept",
            "scale": "6M",
            "window_start": pd.Timestamp("2020-08-15"),
            "window_end": pd.Timestamp("2021-05-01"),
            "comparison_start": pd.Timestamp("2020-02-15"),
            "comparison_end": pd.Timestamp("2020-08-15"),
            "left_impurity": 0.1,
            "right_impurity": 0.1,
            "left_count": 10,
            "right_count": 10,
            "min_support": 10,
            "score": 0.48,
            "weighted_score": 0.48,
            "source_window_count": 8,
            "source_score_max": 0.48,
            "source_score_median": 0.39,
            "source_score_mean": 0.34,
            "source_score_prominence": 0.19,
            "source_prominence_area": 0.7,
            "_semantic_current_signature": np.array([0.9999, 0.0001]),
            "_semantic_delta_signature": np.array([0.9999, 0.0001]),
            "_region_row_start": 24,
            "_region_row_end": 32,
        },
    ]

    merged = _merge_semantically_similar_events(events)

    assert len(merged) == 2


def test_merge_semantically_similar_events_uses_scale_aware_gap_limit() -> None:
    events = [
        {
            "concept_id": "concept",
            "scale": "2Y",
            "window_start": pd.Timestamp("2017-09-01"),
            "window_end": pd.Timestamp("2018-09-01"),
            "comparison_start": pd.Timestamp("2017-01-01"),
            "comparison_end": pd.Timestamp("2017-09-01"),
            "left_impurity": 0.1,
            "right_impurity": 0.1,
            "left_count": 10,
            "right_count": 10,
            "min_support": 10,
            "score": 1.98,
            "weighted_score": 1.98,
            "source_window_count": 2,
            "source_score_max": 1.98,
            "source_score_median": 1.98,
            "source_score_mean": 1.98,
            "source_score_prominence": 0.8,
            "source_prominence_area": 20.0,
            "_semantic_current_signature": np.array([1.0, 0.0]),
            "_semantic_delta_signature": np.array([1.0, 0.0]),
        },
        {
            "concept_id": "concept",
            "scale": "2Y",
            "window_start": pd.Timestamp("2018-11-01"),
            "window_end": pd.Timestamp("2019-10-01"),
            "comparison_start": pd.Timestamp("2018-09-01"),
            "comparison_end": pd.Timestamp("2018-11-01"),
            "left_impurity": 0.1,
            "right_impurity": 0.1,
            "left_count": 10,
            "right_count": 10,
            "min_support": 10,
            "score": 1.77,
            "weighted_score": 1.77,
            "source_window_count": 2,
            "source_score_max": 1.77,
            "source_score_median": 1.77,
            "source_score_mean": 1.77,
            "source_score_prominence": 0.7,
            "source_prominence_area": 18.0,
            "_semantic_current_signature": np.array([0.9999, 0.0001]),
            "_semantic_delta_signature": np.array([0.9999, 0.0001]),
        },
    ]

    merged = _merge_semantically_similar_events(events)

    assert len(merged) == 1


def test_finalize_event_rows_selects_baseline_after_semantic_merge() -> None:
    scores = pd.DataFrame(
        {
            "concept_id": ["concept"] * 8,
            "window_start": pd.to_datetime(
                [
                    "2020-01-01",
                    "2020-02-01",
                    "2020-03-01",
                    "2020-04-01",
                    "2020-05-01",
                    "2020-06-01",
                    "2020-07-01",
                    "2020-08-01",
                ]
            ),
            "window_end": pd.to_datetime(
                [
                    "2020-02-01",
                    "2020-03-01",
                    "2020-04-01",
                    "2020-05-01",
                    "2020-06-01",
                    "2020-07-01",
                    "2020-08-01",
                    "2020-09-01",
                ]
            ),
            "comparison_start": pd.date_range("2019-01-01", periods=8, freq="MS"),
            "comparison_end": pd.date_range("2019-02-01", periods=8, freq="MS"),
            "score": [0.02, 0.02, 0.55, 0.56, 0.03, 0.54, 0.53, 0.02],
            "weighted_score": [0.10, 0.10, 0.55, 0.56, 0.12, 0.54, 0.53, 0.10],
            "left_impurity": [0.1] * 8,
            "right_impurity": [0.1] * 8,
            "left_count": [10] * 8,
            "right_count": [10] * 8,
            "min_support": [10] * 8,
            "scale": ["2Y"] * 8,
            "method": ["prototype32_adjacent"] * 8,
            "_semantic_current_mean": [
                np.array([0.0, 1.0]),
                np.array([0.0, 1.0]),
                np.array([1.0, 0.0]),
                np.array([1.0, 0.0]),
                np.array([0.8, 0.2]),
                np.array([0.9999, 0.0001]),
                np.array([0.9999, 0.0001]),
                np.array([0.0, 1.0]),
            ],
            "_semantic_delta_mean": [
                np.array([0.0, 1.0]),
                np.array([0.0, 1.0]),
                np.array([1.0, 0.0]),
                np.array([1.0, 0.0]),
                np.array([0.8, 0.2]),
                np.array([0.9999, 0.0001]),
                np.array([0.9999, 0.0001]),
                np.array([0.0, 1.0]),
            ],
        }
    )
    segments = pd.DataFrame(
        [
            _segment_row(0, "2020-01-01", "2020-03-01", 2, 0.10, False, 0.0, 0.0),
            _segment_row(1, "2020-03-01", "2020-05-01", 2, 0.56, True, 0.2, 12.0),
            _segment_row(2, "2020-05-01", "2020-06-01", 1, 0.12, False, 0.0, 0.0),
            _segment_row(3, "2020-06-01", "2020-08-01", 2, 0.54, True, 0.2, 11.0),
            _segment_row(4, "2020-08-01", "2020-09-01", 1, 0.10, False, 0.0, 0.0),
        ]
    )

    candidates = _event_candidate_rows_from_segments("concept", scores, segments, event_stat="max")
    merged = _merge_semantically_similar_events(candidates)
    events = _finalize_event_rows_from_candidates(scores, segments, merged)

    assert len(events) == 1
    assert events[0]["comparison_start"] == pd.Timestamp("2020-01-01")
    assert events[0]["comparison_end"] == pd.Timestamp("2020-03-01")
    assert events[0]["window_start"] == pd.Timestamp("2020-03-01")
    assert events[0]["window_end"] == pd.Timestamp("2020-08-01")


def test_finalize_event_rows_uses_first_alarm_index_for_episode_baseline() -> None:
    scores = pd.DataFrame(
        {
            "concept_id": ["concept"] * 6,
            "window_start": pd.to_datetime(
                [
                    "2020-01-01",
                    "2020-02-01",
                    "2020-03-01",
                    "2020-04-01",
                    "2020-05-01",
                    "2020-06-01",
                ]
            ),
            "window_end": pd.to_datetime(
                [
                    "2020-02-01",
                    "2020-03-01",
                    "2020-04-01",
                    "2020-05-01",
                    "2020-06-01",
                    "2020-07-01",
                ]
            ),
            "comparison_start": pd.date_range("2019-01-01", periods=6, freq="MS"),
            "comparison_end": pd.date_range("2019-02-01", periods=6, freq="MS"),
            "score": [0.02, 0.50, 0.03, 0.55, 0.56, 0.02],
            "weighted_score": [0.10, 0.50, 0.12, 0.55, 0.56, 0.10],
            "left_impurity": [0.1] * 6,
            "right_impurity": [0.1] * 6,
            "left_count": [10] * 6,
            "right_count": [10] * 6,
            "min_support": [10] * 6,
            "scale": ["2Y"] * 6,
            "method": ["prototype32_adjacent"] * 6,
        }
    )
    segments = pd.DataFrame(
        [
            _segment_row(0, "2020-01-01", "2020-02-01", 1, 0.10, False, 0.0, 0.0),
            _segment_row(1, "2020-02-01", "2020-03-01", 1, 0.50, True, 0.2, 5.0),
            _segment_row(2, "2020-03-01", "2020-04-01", 1, 0.12, False, 0.0, 0.0),
            _segment_row(3, "2020-04-01", "2020-06-01", 2, 0.56, True, 0.2, 10.0),
            _segment_row(4, "2020-06-01", "2020-07-01", 1, 0.10, False, 0.0, 0.0),
        ]
    )

    candidates = [
        {
            "concept_id": "concept",
            "window_start": pd.Timestamp("2020-03-01"),
            "window_end": pd.Timestamp("2020-06-01"),
            "score": 0.56,
            "weighted_score": 0.56,
            "right_impurity": 0.1,
            "right_count": 10,
            "min_support": 10,
            "scale": "2Y",
            "method": "multiscale_score_region",
            "source_window_count": 3,
            "source_score_max": 0.56,
            "source_score_median": 0.55,
            "source_score_mean": 0.41,
            "source_score_prominence": 0.2,
            "source_prominence_area": 10.0,
            "_segment_start_index": 2,
            "_segment_end_index": 3,
            "_episode_alarm_indices": (3,),
        }
    ]

    events = _finalize_event_rows_from_candidates(scores, segments, candidates)

    assert len(events) == 1
    assert events[0]["comparison_end"] <= events[0]["window_start"]
    assert events[0]["comparison_start"] < events[0]["comparison_end"]


def test_finalize_event_rows_falls_back_to_pre_event_rows_when_calm_prefix_missing() -> None:
    scores = pd.DataFrame(
        {
            "concept_id": ["concept"] * 6,
            "window_start": pd.to_datetime(
                [
                    "2020-01-01",
                    "2020-02-01",
                    "2020-03-01",
                    "2020-04-01",
                    "2020-05-01",
                    "2020-06-01",
                ]
            ),
            "window_end": pd.to_datetime(
                [
                    "2020-02-01",
                    "2020-03-01",
                    "2020-04-01",
                    "2020-05-01",
                    "2020-06-01",
                    "2020-07-01",
                ]
            ),
            "comparison_start": pd.date_range("2019-01-01", periods=6, freq="MS"),
            "comparison_end": pd.date_range("2019-02-01", periods=6, freq="MS"),
            "score": [0.02, 0.50, 0.02, 0.03, 0.55, 0.56],
            "weighted_score": [0.10, 0.50, 0.10, 0.12, 0.55, 0.56],
            "left_impurity": [0.1] * 6,
            "right_impurity": [0.1] * 6,
            "left_count": [10] * 6,
            "right_count": [10] * 6,
            "min_support": [10] * 6,
            "scale": ["2Y"] * 6,
            "method": ["prototype32_adjacent"] * 6,
        }
    )
    segments = pd.DataFrame(
        [
            _segment_row(0, "2020-01-01", "2020-02-01", 1, 0.10, False, 0.0, 0.0),
            _segment_row(1, "2020-02-01", "2020-03-01", 1, 0.50, True, 0.2, 5.0),
            _segment_row(2, "2020-03-01", "2020-05-01", 2, 0.11, False, 0.0, 0.0),
            _segment_row(3, "2020-05-01", "2020-07-01", 2, 0.56, True, 0.2, 10.0),
        ]
    )

    candidates = [
        {
            "concept_id": "concept",
            "window_start": pd.Timestamp("2020-05-01"),
            "window_end": pd.Timestamp("2020-07-01"),
            "score": 0.56,
            "weighted_score": 0.56,
            "right_impurity": 0.1,
            "right_count": 10,
            "min_support": 10,
            "scale": "2Y",
            "method": "multiscale_score_region",
            "source_window_count": 2,
            "source_score_max": 0.56,
            "source_score_median": 0.555,
            "source_score_mean": 0.555,
            "source_score_prominence": 0.2,
            "source_prominence_area": 10.0,
            "_segment_start_index": 3,
            "_segment_end_index": 3,
            "_episode_alarm_indices": (3,),
        }
    ]

    events = _finalize_event_rows_from_candidates(scores, segments, candidates)

    assert len(events) == 1
    assert events[0]["comparison_end"] == pd.Timestamp("2020-05-01")
    assert events[0]["comparison_start"] <= pd.Timestamp("2020-03-01")


def test_finalize_event_rows_hinted_baseline_does_not_overlap_current_window() -> None:
    scores = pd.DataFrame(
        {
            "concept_id": ["concept"] * 5,
            "window_start": pd.to_datetime(
                [
                    "2020-01-01",
                    "2020-02-01",
                    "2020-03-01",
                    "2020-04-01",
                    "2020-05-01",
                ]
            ),
            "window_end": pd.to_datetime(
                [
                    "2020-02-01",
                    "2020-03-01",
                    "2020-04-01",
                    "2020-05-01",
                    "2020-06-01",
                ]
            ),
            "comparison_start": pd.to_datetime(
                [
                    "2019-08-01",
                    "2019-09-01",
                    "2019-10-01",
                    "2020-02-01",
                    "2020-03-01",
                ]
            ),
            "comparison_end": pd.to_datetime(
                [
                    "2019-09-01",
                    "2019-10-01",
                    "2019-11-01",
                    "2020-04-15",
                    "2020-05-15",
                ]
            ),
            "score": [0.02, 0.03, 0.04, 0.55, 0.56],
            "weighted_score": [0.10, 0.12, 0.13, 0.55, 0.56],
            "left_impurity": [0.1] * 5,
            "right_impurity": [0.1] * 5,
            "left_count": [10] * 5,
            "right_count": [10] * 5,
            "min_support": [10] * 5,
            "scale": ["2Y"] * 5,
            "method": ["prototype32_adjacent"] * 5,
        }
    )
    segments = pd.DataFrame(
        [
            _segment_row(0, "2020-04-01", "2020-06-01", 2, 0.56, True, 0.2, 10.0),
        ]
    )
    candidates = [
        {
            "concept_id": "concept",
            "window_start": pd.Timestamp("2020-04-01"),
            "window_end": pd.Timestamp("2020-06-01"),
            "score": 0.56,
            "weighted_score": 0.56,
            "right_impurity": 0.1,
            "right_count": 10,
            "min_support": 10,
            "scale": "2Y",
            "method": "multiscale_score_region",
            "source_window_count": 2,
            "source_score_max": 0.56,
            "source_score_median": 0.555,
            "source_score_mean": 0.555,
            "source_score_prominence": 0.2,
            "source_prominence_area": 10.0,
            "_segment_start_index": 0,
            "_segment_end_index": 0,
            "_comparison_start_hint": pd.Timestamp("2020-02-01"),
            "_comparison_end_hint": pd.Timestamp("2020-05-15"),
        }
    ]

    events = _finalize_event_rows_from_candidates(scores, segments, candidates)

    assert len(events) == 1
    assert events[0]["comparison_end"] <= events[0]["window_start"]


def test_finalize_event_rows_interval_baseline_does_not_overlap_current_window() -> None:
    scores = pd.DataFrame(
        {
            "concept_id": ["concept"] * 5,
            "window_start": pd.to_datetime(
                [
                    "2020-01-01",
                    "2020-02-01",
                    "2020-03-01",
                    "2020-04-01",
                    "2020-05-01",
                ]
            ),
            "window_end": pd.to_datetime(
                [
                    "2020-02-15",
                    "2020-03-15",
                    "2020-04-15",
                    "2020-05-15",
                    "2020-06-15",
                ]
            ),
            "comparison_start": pd.to_datetime(
                [
                    "2019-08-01",
                    "2019-09-01",
                    "2019-10-01",
                    "2019-11-01",
                    "2019-12-01",
                ]
            ),
            "comparison_end": pd.to_datetime(
                [
                    "2019-09-01",
                    "2019-10-01",
                    "2019-11-01",
                    "2019-12-01",
                    "2020-01-01",
                ]
            ),
            "score": [0.02, 0.03, 0.04, 0.55, 0.56],
            "weighted_score": [0.10, 0.12, 0.13, 0.55, 0.56],
            "left_impurity": [0.1] * 5,
            "right_impurity": [0.1] * 5,
            "left_count": [10] * 5,
            "right_count": [10] * 5,
            "min_support": [10] * 5,
            "scale": ["2Y"] * 5,
            "method": ["prototype32_adjacent"] * 5,
        }
    )
    segments = pd.DataFrame(
        [
            _segment_row(0, "2020-01-01", "2020-04-01", 3, 0.12, False, 0.0, 0.0),
            _segment_row(1, "2020-04-01", "2020-06-15", 2, 0.56, True, 0.2, 10.0),
        ]
    )
    candidates = [
        {
            "concept_id": "concept",
            "window_start": pd.Timestamp("2020-04-01"),
            "window_end": pd.Timestamp("2020-06-15"),
            "score": 0.56,
            "weighted_score": 0.56,
            "right_impurity": 0.1,
            "right_count": 10,
            "min_support": 10,
            "scale": "2Y",
            "method": "multiscale_score_region",
            "source_window_count": 2,
            "source_score_max": 0.56,
            "source_score_median": 0.555,
            "source_score_mean": 0.555,
            "source_score_prominence": 0.2,
            "source_prominence_area": 10.0,
            "_segment_start_index": 1,
            "_segment_end_index": 1,
            "_episode_alarm_indices": (1,),
        }
    ]

    events = _finalize_event_rows_from_candidates(scores, segments, candidates)

    assert len(events) == 1
    assert events[0]["comparison_end"] <= events[0]["window_start"]


def test_effective_smooth_for_scale_reduces_short_scale_smoothing() -> None:
    assert _effective_smooth_for_scale("30D", 3) == 1
    assert _effective_smooth_for_scale("180D", 3) == 2
    assert _effective_smooth_for_scale("2Y", 3) == 3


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


def test_default_penalty_downweights_noisy_semantic_variance() -> None:
    n_points = 366
    score = np.full(n_points, 0.10, dtype=float)
    score[60:70] = 0.50
    left = np.full(n_points, 28.0, dtype=float)
    right = np.full(n_points, 25.0, dtype=float)
    left[: n_points // 8] = 10.0
    right[: n_points // 8] = 12.0
    signal = np.column_stack(
        [
            score,
            np.full(n_points, 0.10, dtype=float),
            np.full(n_points, 0.10, dtype=float),
            left,
            right,
        ]
    )
    noisy_semantic = np.zeros((n_points, 2), dtype=float)
    noisy_semantic[np.arange(n_points), np.arange(n_points) % 2] = 1.0
    coherent_semantic = np.zeros((n_points, 2), dtype=float)
    coherent_semantic[: n_points // 2, 0] = 1.0
    coherent_semantic[n_points // 2 :, 1] = 1.0

    score_only_penalty = float(np.log(n_points) * n_points * np.var(signal[:, 0]))
    noisy_penalty = _default_penalty(
        signal,
        custom_cost=True,
        semantic_current_vectors=noisy_semantic,
        semantic_delta_vectors=noisy_semantic,
    )
    coherent_penalty = _default_penalty(
        signal,
        custom_cost=True,
        semantic_current_vectors=coherent_semantic,
        semantic_delta_vectors=coherent_semantic,
    )

    assert noisy_penalty < score_only_penalty * 1.05
    assert coherent_penalty > noisy_penalty * 10.0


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
    left = np.array([10.0, 12.0, 28.0, 28.0], dtype=float)
    right = np.array([12.0, 14.0, 25.0, 25.0], dtype=float)
    signal = np.array(
        [
            [0.20, 0.10, 0.10, left[0], right[0]],
            [0.20, 0.10, 0.10, left[1], right[1]],
            [0.20, 0.10, 0.10, left[2], right[2]],
            [0.20, 0.10, 0.10, left[3], right[3]],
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


def test_weighted_impurity_cost_downweights_point_to_point_semantic_noise() -> None:
    signal = np.array(
        [
            [0.20, 0.10, 0.10, 10.0, 12.0],
            [0.20, 0.10, 0.10, 11.0, 12.0],
            [0.20, 0.10, 0.10, 28.0, 25.0],
            [0.20, 0.10, 0.10, 28.0, 25.0],
            [0.20, 0.10, 0.10, 28.0, 25.0],
            [0.20, 0.10, 0.10, 28.0, 25.0],
        ],
        dtype=float,
    )
    noisy_semantic = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [0.0, 1.0],
        ],
        dtype=float,
    )
    coherent_semantic = np.array(
        [
            [1.0, 0.0],
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 1.0],
            [0.0, 1.0],
        ],
        dtype=float,
    )

    noisy_cost = _WeightedImpurityCost(
        semantic_current_vectors=noisy_semantic,
        semantic_delta_vectors=noisy_semantic,
    ).fit(signal)
    coherent_cost = _WeightedImpurityCost(
        semantic_current_vectors=coherent_semantic,
        semantic_delta_vectors=coherent_semantic,
    ).fit(signal)

    assert noisy_cost.error(0, len(signal)) < coherent_cost.error(0, len(signal))
    assert (
        coherent_cost.error(0, 3) + coherent_cost.error(3, len(signal))
        < coherent_cost.error(0, len(signal))
    )


def test_default_penalty_downweights_semantics_at_minimum_support() -> None:
    n_points = 366
    semantic = np.zeros((n_points, 2), dtype=float)
    semantic[: n_points // 2, 0] = 1.0
    semantic[n_points // 2 :, 1] = 1.0
    low_left = np.where(np.arange(n_points) % 3 == 0, 10.0, 11.0)
    low_right = np.where(np.arange(n_points) % 4 == 0, 10.0, 11.0)
    low_support_signal = np.column_stack(
        [
            np.full(n_points, 0.10, dtype=float),
            np.full(n_points, 0.10, dtype=float),
            np.full(n_points, 0.10, dtype=float),
            low_left,
            low_right,
        ]
    )
    high_support_signal = low_support_signal.copy()
    high_support_signal[n_points // 4 :, 3] = 28.0
    high_support_signal[n_points // 4 :, 4] = 25.0

    low_penalty = _default_penalty(
        low_support_signal,
        custom_cost=True,
        semantic_current_vectors=semantic,
        semantic_delta_vectors=semantic,
    )
    high_penalty = _default_penalty(
        high_support_signal,
        custom_cost=True,
        semantic_current_vectors=semantic,
        semantic_delta_vectors=semantic,
    )

    assert high_penalty > low_penalty * 10.0


def test_default_penalty_interpolates_score_scale_by_support() -> None:
    n_points = 366
    semantic = np.zeros((n_points, 2), dtype=float)
    semantic[: n_points // 2, 0] = 1.0
    semantic[n_points // 2 :, 1] = 1.0
    low_left = np.where(np.arange(n_points) % 3 == 0, 10.0, 11.0)
    low_right = np.where(np.arange(n_points) % 4 == 0, 10.0, 11.0)
    high_left = low_left.copy()
    high_right = low_right.copy()
    high_left[n_points // 4 :] = 28.0
    high_right[n_points // 4 :] = 25.0
    low_signal = np.column_stack(
        [
            np.full(n_points, 4.0, dtype=float),
            np.full(n_points, 0.10, dtype=float),
            np.full(n_points, 0.10, dtype=float),
            low_left,
            low_right,
        ]
    )
    high_signal = np.column_stack(
        [
            np.full(n_points, 4.0, dtype=float),
            np.full(n_points, 0.10, dtype=float),
            np.full(n_points, 0.10, dtype=float),
            high_left,
            high_right,
        ]
    )
    low_signal[60:70, 0] = 8.0
    high_signal[60:70, 0] = 8.0
    raw_score_variance = 0.008

    low_penalty = _default_penalty(
        low_signal,
        custom_cost=True,
        semantic_current_vectors=semantic,
        semantic_delta_vectors=semantic,
        raw_score_variance=raw_score_variance,
    )
    high_penalty = _default_penalty(
        high_signal,
        custom_cost=True,
        semantic_current_vectors=semantic,
        semantic_delta_vectors=semantic,
        raw_score_variance=raw_score_variance,
    )
    raw_scale_penalty = float(np.log(n_points) * n_points * raw_score_variance)

    assert low_penalty < raw_scale_penalty * 1.5
    assert high_penalty > low_penalty * 10.0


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
                "method": "score_region_segment",
            }
        ]
    )

    candidates = events.assign(
        candidate_status="finalized",
        baseline_status="selected",
        rejection_reason="",
        region_row_start=1,
        region_row_end=1,
        pelt_split_support_count=0,
    )

    write_segment_outputs(segments=segments, events=events, candidates=candidates, out_dir=tmp_path)

    assert (tmp_path / "segments.csv").exists()
    assert (tmp_path / "segments.parquet").exists()
    assert (tmp_path / "event_scores.csv").exists()
    assert (tmp_path / "event_scores.parquet").exists()
    assert (tmp_path / "candidate_event_scores.csv").exists()
    assert (tmp_path / "candidate_event_scores.parquet").exists()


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
