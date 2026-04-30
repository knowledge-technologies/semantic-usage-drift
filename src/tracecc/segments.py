"""Timeline segmentation for drift-event reports."""

from __future__ import annotations

from numbers import Real
from pathlib import Path
from typing import cast, overload, Literal

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from tracecc.sketch import DRIFT_COLUMNS, parse_window_spec

SEGMENT_COLUMNS = [
    "concept_id",
    "segment_id",
    "segment_start",
    "segment_end",
    "row_start",
    "row_end",
    "n_points",
    "score_mean",
    "score_median",
    "score_max",
    "score_min",
    "threshold",
    "reference",
    "score_prominence",
    "prominence_area",
    "contains_alarm",
    "alarm_count",
    "right_count_max",
    "left_count_max",
]

SEGMENT_EVENT_EXTRA_COLUMNS = [
    "source_window_count",
    "source_score_max",
    "source_score_median",
    "source_score_mean",
    "source_score_prominence",
    "source_prominence_area",
    "evidence_mode",
    "episode_segment_start",
    "episode_segment_end",
    "episode_alarm_count",
    "pelt_alarm_segment_count",
    "pelt_support_score",
    "pelt_boundary_aligned_start",
    "pelt_boundary_aligned_end",
    "topology_support_score",
]

CANDIDATE_EVENT_EXTRA_COLUMNS = [
    *SEGMENT_EVENT_EXTRA_COLUMNS,
    "candidate_status",
    "baseline_status",
    "rejection_reason",
    "region_row_start",
    "region_row_end",
    "pelt_split_support_count",
    "split_support_count",
]

EPISODE_EXPAND_RATIO = 0.10
EPISODE_BRIDGE_RATIO = 0.10
COARSE_REGION_THRESHOLD_MAD = 2.0
COARSE_REGION_EDGE_RATIO = 0.35
COARSE_REGION_MAX_GAP_SCALE_FRACTION = 0.5
COARSE_REGION_MIN_DURATION_SCALE_FRACTION = 0.5
COARSE_REGION_SPLIT_VALLEY_RATIO = 0.45
COARSE_REGION_SPLIT_PEAK_MARGIN_MAD = 0.5
COARSE_REGION_FIND_PEAKS_PROMINENCE_MAD = 1.0
COARSE_REGION_FIND_PEAKS_PROMINENCE_LIFT_RATIO = 0.2
CUSTOM_COST_PENALTY_MULTIPLIER = 0.4
SEMANTIC_COST_PENALTY_MULTIPLIER = 1.0
SEMANTIC_COST_COHERENCE_POWER = 2.0
SEMANTIC_SUPPORT_WEIGHT_POWER = 2.0
SEMANTIC_EVENT_MERGE_MAX_GAP_DAYS = 60.0
SEMANTIC_EVENT_MERGE_CURRENT_SIMILARITY = 0.97
SEMANTIC_EVENT_MERGE_STRONG_CURRENT_SIMILARITY = 0.985
SEMANTIC_EVENT_MERGE_DELTA_SIMILARITY = 0.95
EVENT_BASELINE_MIN_SCALE_FRACTION = 0.5
EVENT_BASELINE_MAX_SCALE_FRACTION = 2.0
EVENT_BASELINE_MIN_EVENT_FRACTION = 0.5
EVENT_BASELINE_MAX_EVENT_FRACTION = 2.0
SHORT_SCALE_MAX_DAYS = 45.0
MID_SCALE_MAX_DAYS = 365.2425


@overload
def segment_drift_timeline(
    scores: pd.DataFrame,
    *,
    concept_id: str | None = None,
    model: str = "l2",
    algorithm: str = "pelt",
    penalty: float | None = None,
    n_bkps: int | None = None,
    min_size: int = 2,
    jump: int = 1,
    smooth: int = 1,
    event_stat: str = "max",
    prominence_fraction: float = 0.10,
    include_candidates: Literal[False] = False,
) -> tuple[pd.DataFrame, pd.DataFrame]: ...


@overload
def segment_drift_timeline(
    scores: pd.DataFrame,
    *,
    concept_id: str | None = None,
    model: str = "l2",
    algorithm: str = "pelt",
    penalty: float | None = None,
    n_bkps: int | None = None,
    min_size: int = 2,
    jump: int = 1,
    smooth: int = 1,
    event_stat: str = "max",
    prominence_fraction: float = 0.10,
    include_candidates: Literal[True],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]: ...


def segment_drift_timeline(
    scores: pd.DataFrame,
    *,
    concept_id: str | None = None,
    model: str = "l2",
    algorithm: str = "pelt",
    penalty: float | None = None,
    n_bkps: int | None = None,
    min_size: int = 2,
    jump: int = 1,
    smooth: int = 1,
    event_stat: str = "max",
    prominence_fraction: float = 0.10,
    include_candidates: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame] | tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Segment per-concept drift score timelines and return segments plus event rows."""
    if min_size <= 0:
        raise ValueError("min_size must be positive")
    if jump <= 0:
        raise ValueError("jump must be positive")
    if smooth <= 0:
        raise ValueError("smooth must be positive")
    if n_bkps is not None and n_bkps < 0:
        raise ValueError("n_bkps must be non-negative")
    if algorithm != "pelt":
        raise ValueError("algorithm must be 'pelt' (accepted as a compatibility no-op)")
    if n_bkps is not None:
        raise ValueError("fixed n_bkps segmentation is no longer supported")
    if event_stat not in {"max", "mean", "median"}:
        raise ValueError("event_stat must be 'max', 'mean', or 'median'")
    if prominence_fraction < 0.0:
        raise ValueError("prominence_fraction must be non-negative")

    frame = _normalize_scores(scores)
    if concept_id is not None:
        frame = cast(pd.DataFrame, frame[frame["concept_id"].astype(str).eq(str(concept_id))])
    if frame.empty:
        empty_segments = pd.DataFrame(columns=SEGMENT_COLUMNS)
        empty_events = pd.DataFrame(columns=[*DRIFT_COLUMNS, *SEGMENT_EVENT_EXTRA_COLUMNS])
        if include_candidates:
            return empty_segments, empty_events, pd.DataFrame(
                columns=[*DRIFT_COLUMNS, *CANDIDATE_EVENT_EXTRA_COLUMNS],
            )
        return empty_segments, empty_events

    segment_frames: list[pd.DataFrame] = []
    event_rows: list[dict[str, object]] = []
    candidate_rows: list[dict[str, object]] = []
    for concept_value, concept_scores in frame.groupby("concept_id", sort=True):
        for scale, scale_scores in _scale_timeline_frames(concept_scores).items():
            if scale_scores.empty:
                continue
            ordered = scale_scores.sort_values(["window_start", "window_end"]).reset_index(
                drop=True
            )
            if ordered.empty:
                continue
            region_ranges = _coarse_score_region_ranges(ordered)
            split_ranges = _split_multipeak_score_regions(
                ordered,
                pd.DataFrame(columns=SEGMENT_COLUMNS),
                region_ranges,
            )
            segments = _score_region_diagnostic_segments(
                ordered,
                split_ranges,
                prominence_fraction=prominence_fraction,
            )
            if segments.empty:
                continue
            segments["scale"] = scale
            segment_frames.append(segments)
            scale_event_candidates = _event_candidate_rows_from_regions(
                str(concept_value),
                ordered,
                segments,
                split_ranges,
                event_stat=event_stat,
            )
            merged_candidates = _merge_semantically_similar_events(scale_event_candidates)
            merged_candidates = _dedupe_overlapping_candidates(merged_candidates)
            candidate_rows.extend(
                _candidate_event_rows_with_baseline_status(
                    ordered,
                    segments,
                    merged_candidates,
                )
            )
            event_rows.extend(
                _finalize_event_rows_from_candidates(
                    ordered,
                    segments,
                    merged_candidates,
                )
            )

    segment_result = (
        pd.concat(segment_frames, ignore_index=True)
        if segment_frames
        else pd.DataFrame(columns=SEGMENT_COLUMNS)
    )
    event_result = pd.DataFrame.from_records(
        event_rows,
        columns=[*DRIFT_COLUMNS, *SEGMENT_EVENT_EXTRA_COLUMNS],
    )
    if not include_candidates:
        return segment_result, event_result
    candidate_result = pd.DataFrame.from_records(
        candidate_rows,
        columns=[*DRIFT_COLUMNS, *CANDIDATE_EVENT_EXTRA_COLUMNS],
    )
    return segment_result, event_result, candidate_result


def write_segment_outputs(
    *,
    segments: pd.DataFrame,
    events: pd.DataFrame,
    candidates: pd.DataFrame | None = None,
    out_dir: Path,
) -> None:
    """Write segment and event-score outputs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    segments.to_csv(out_dir / "segments.csv", index=False)
    segments.to_parquet(out_dir / "segments.parquet", index=False)
    events.to_csv(out_dir / "event_scores.csv", index=False)
    events.to_parquet(out_dir / "event_scores.parquet", index=False)
    if candidates is not None:
        candidates.to_csv(out_dir / "candidate_event_scores.csv", index=False)
        candidates.to_parquet(out_dir / "candidate_event_scores.parquet", index=False)


def _normalize_scores(scores: pd.DataFrame) -> pd.DataFrame:
    scores = scores.copy()
    if "weighted_score" not in scores.columns:
        scores["weighted_score"] = scores["score"]
    if "left_impurity" not in scores.columns:
        scores["left_impurity"] = 0.0
    if "right_impurity" not in scores.columns:
        scores["right_impurity"] = 0.0
    if "min_support" not in scores.columns:
        scores["min_support"] = 0
    if "scale" not in scores.columns:
        scores["scale"] = ""
    required = set(DRIFT_COLUMNS)
    missing = required.difference(scores.columns)
    if missing:
        missing_text = ", ".join(sorted(missing))
        raise ValueError(f"missing score columns: {missing_text}")
    frame = scores.copy()
    frame["concept_id"] = frame["concept_id"].astype(str)
    frame["method"] = frame["method"].astype(str)
    for column in ["window_start", "window_end", "comparison_start", "comparison_end"]:
        frame[column] = pd.to_datetime(frame[column])
    frame["score"] = frame["score"].astype(float)
    frame["left_count"] = frame["left_count"].astype(int)
    frame["right_count"] = frame["right_count"].astype(int)
    frame["min_support"] = frame["min_support"].fillna(0).astype(int)
    frame["weighted_score"] = frame["weighted_score"].astype(float)
    frame["left_impurity"] = frame["left_impurity"].astype(float)
    frame["right_impurity"] = frame["right_impurity"].astype(float)
    frame["scale"] = frame["scale"].fillna("").astype(str)
    return frame


def _segment_concept_scores(
    scores: pd.DataFrame,
    *,
    model: str,
    algorithm: str,
    penalty: float | None,
    n_bkps: int | None,
    min_size: int,
    jump: int,
    smooth: int,
    signal: np.ndarray | None = None,
    prominence_fraction: float,
    custom_cost: bool,
) -> pd.DataFrame:
    score_column = cast(pd.Series, scores["weighted_score"])
    anchors = _score_anchor_values(scores)
    prepared_signal = (
        _signal(score_column, smooth=smooth) if signal is None else _smooth_signal(signal, smooth)
    )
    semantic_current_vectors = _semantic_vector_matrix(scores, column="_semantic_current_mean")
    semantic_delta_vectors = _semantic_vector_matrix(scores, column="_semantic_delta_mean")
    raw_score_variance = float(np.var(cast(pd.Series, scores["weighted_score"]).astype(float)))
    breakpoints = _ruptures_breakpoints(
        prepared_signal,
        model=model,
        algorithm=algorithm,
        penalty=penalty,
        n_bkps=n_bkps,
        min_size=min_size,
        jump=jump,
        custom_cost=custom_cost,
        semantic_current_vectors=semantic_current_vectors,
        semantic_delta_vectors=semantic_delta_vectors,
        raw_score_variance=raw_score_variance,
    )
    bounds = _breakpoint_bounds(len(scores), breakpoints)
    rows: list[dict[str, object]] = []
    for segment_id, (start_index, end_index) in enumerate(bounds):
        segment_scores = scores.iloc[start_index:end_index]
        if segment_scores.empty:
            continue
        score_series = cast(pd.Series, segment_scores["weighted_score"])
        rows.append(
            {
                "concept_id": str(segment_scores.iloc[0]["concept_id"]),
                "segment_id": segment_id,
                "segment_start": cast(pd.Timestamp, anchors.iloc[start_index]),
                "segment_end": cast(pd.Timestamp, anchors.iloc[end_index - 1]),
                "row_start": start_index,
                "row_end": end_index,
                "n_points": len(segment_scores),
                "score_mean": float(score_series.mean()),
                "score_median": float(score_series.median()),
                "score_max": float(score_series.max()),
                "score_min": float(score_series.min()),
                "threshold": np.nan,
                "reference": np.nan,
                "score_prominence": np.nan,
                "prominence_area": np.nan,
                "contains_alarm": False,
                "alarm_count": 0,
                "right_count_max": int(cast(pd.Series, segment_scores["right_count"]).max()),
                "left_count_max": int(cast(pd.Series, segment_scores["left_count"]).max()),
            }
        )
    result = pd.DataFrame.from_records(rows, columns=SEGMENT_COLUMNS)
    return _mark_prominent_segments(result, prominence_fraction=prominence_fraction)


def _score_region_diagnostic_segments(
    scores: pd.DataFrame,
    regions: list[tuple[int, int]],
    *,
    prominence_fraction: float,
) -> pd.DataFrame:
    """Build diagnostic segments from score-region topology."""
    if scores.empty:
        return pd.DataFrame(columns=SEGMENT_COLUMNS)
    anchors = _score_anchor_values(scores)
    smoothed = _coarse_region_signal(scores)
    baseline = float(np.median(smoothed)) if len(smoothed) else 0.0
    mad = max(
        float(np.median(np.abs(smoothed - baseline))) if len(smoothed) else 0.0,
        1e-8,
    )
    threshold = baseline + (COARSE_REGION_THRESHOLD_MAD * mad)
    active = np.zeros(len(scores), dtype=bool)
    for start, end in regions:
        active[max(0, start) : min(len(scores), end + 1)] = True

    rows: list[dict[str, object]] = []
    for segment_id, (is_active, start_index, end_index) in enumerate(_boolean_runs(active)):
        segment_scores = scores.iloc[start_index:end_index]
        if segment_scores.empty:
            continue
        score_series = cast(pd.Series, segment_scores["weighted_score"]).astype(float)
        prominence = max(0.0, float(score_series.max()) - baseline) if is_active else 0.0
        segment_start = cast(pd.Timestamp, anchors.iloc[start_index])
        segment_end = cast(pd.Timestamp, anchors.iloc[end_index - 1])
        duration_days = max(
            1.0,
            float((segment_end - segment_start).total_seconds() / 86400.0),
        )
        rows.append(
            {
                "concept_id": str(segment_scores.iloc[0]["concept_id"]),
                "segment_id": segment_id,
                "segment_start": segment_start,
                "segment_end": segment_end,
                "row_start": start_index,
                "row_end": end_index,
                "n_points": len(segment_scores),
                "score_mean": float(score_series.mean()),
                "score_median": float(score_series.median()),
                "score_max": float(score_series.max()),
                "score_min": float(score_series.min()),
                "threshold": threshold,
                "reference": baseline,
                "score_prominence": prominence,
                "prominence_area": prominence * duration_days,
                "contains_alarm": bool(is_active),
                "alarm_count": 1 if is_active else 0,
                "right_count_max": int(cast(pd.Series, segment_scores["right_count"]).max()),
                "left_count_max": int(cast(pd.Series, segment_scores["left_count"]).max()),
            }
        )
    result = pd.DataFrame.from_records(rows, columns=SEGMENT_COLUMNS)
    if not rows:
        return result
    if not bool(cast(pd.Series, result["contains_alarm"]).any()):
        return _mark_prominent_segments(result, prominence_fraction=prominence_fraction)
    return result


def _signal(scores: pd.Series, *, smooth: int) -> np.ndarray:
    values = scores.astype(float)
    if smooth > 1:
        values = values.rolling(smooth, center=True, min_periods=1).median()
    return values.to_numpy(dtype=float).reshape(-1, 1)


def _window_midpoint_values(scores: pd.DataFrame) -> pd.Series:
    starts = pd.to_datetime(cast(pd.Series, scores["window_start"]))
    ends = pd.to_datetime(cast(pd.Series, scores["window_end"]))
    return starts + ((ends - starts) / 2)


def _score_anchor_values(scores: pd.DataFrame) -> pd.Series:
    if "_timeline_x" in scores.columns:
        return pd.to_datetime(cast(pd.Series, scores["_timeline_x"]))
    return _window_midpoint_values(scores)


def _mark_prominent_segments(
    segments: pd.DataFrame,
    *,
    prominence_fraction: float,
) -> pd.DataFrame:
    if segments.empty:
        return segments
    result = segments.copy()
    means = cast(pd.Series, result["score_mean"]).astype(float).reset_index(drop=True)
    score_range = float(means.max() - means.min())
    segment_median = float(means.median())
    segment_mad = float((means - segment_median).abs().median())
    reference = max(0.0, segment_median - segment_mad)
    min_prominence = score_range * prominence_fraction
    time_days = (
        (result["segment_end"] - result["segment_start"]).dt.total_seconds() / 86400.0
    )
    typical_time_days = float(time_days.clip(lower=1.0).median())
    if not np.isfinite(typical_time_days) or typical_time_days <= 0.0:
        typical_time_days = 1.0
    min_prominence_area = min_prominence * typical_time_days
    contains_alarm = [False] * len(result)
    prominences = [0.0] * len(result)
    prominence_areas = [0.0] * len(result)
    for index in range(1, len(result)):
        current_mean = float(means.iloc[index])
        neighbor_floor = reference
        prominence = current_mean - neighbor_floor
        prominences[index] = max(0.0, prominence)
        prominence_areas[index] = prominences[index] * max(1.0, float(time_days.iloc[index]))
        contains_alarm[index] = (
            prominence >= min_prominence or prominence_areas[index] >= min_prominence_area
        )
    result["threshold"] = min_prominence
    result["reference"] = reference
    result["score_prominence"] = prominences
    result["prominence_area"] = prominence_areas
    result["contains_alarm"] = contains_alarm
    result["alarm_count"] = [1 if value else 0 for value in contains_alarm]
    return result


def _multiscale_concept_timeline(scores: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    anchored = scores.copy()
    anchored["_raw_window_start"] = pd.to_datetime(cast(pd.Series, anchored["window_start"]))
    anchored["_multiscale_anchor"] = _multiscale_anchor_values(anchored)
    grouped = anchored.groupby("_multiscale_anchor", sort=True)
    rows: list[dict[str, object]] = []
    signal_rows: list[list[float]] = []
    supports = sorted(int(value) for value in anchored["min_support"].unique())
    for _anchor, anchor_rows in grouped:
        score_by_support = (
            anchor_rows.groupby("min_support")["score"].max().reindex(supports).astype(float)
        )
        signal_rows.append(score_by_support.tolist())
        peak = cast(pd.Series, anchor_rows.sort_values("score", ascending=False).iloc[0])
        rows.append(
            {
                "concept_id": str(peak["concept_id"]),
                "window_start": cast(pd.Timestamp, peak["_multiscale_anchor"]),
                "window_end": cast(pd.Timestamp, anchor_rows["window_end"].max()),
                "comparison_start": cast(pd.Timestamp, anchor_rows["comparison_start"].min()),
                "comparison_end": cast(pd.Timestamp, anchor_rows["comparison_end"].max()),
                "_onset_start": cast(pd.Timestamp, peak["_multiscale_anchor"]),
                "_support_start": cast(pd.Timestamp, anchor_rows["_raw_window_start"].min()),
                "score": float(cast(pd.Series, anchor_rows["score"]).max()),
                "left_count": int(cast(pd.Series, anchor_rows["left_count"]).max()),
                "right_count": int(cast(pd.Series, anchor_rows["right_count"]).max()),
                "min_support": int(peak["min_support"]),
                "method": "multiscale_ruptures_source",
            }
        )
    ordered = pd.DataFrame.from_records(rows)
    signal = np.asarray(signal_rows, dtype=float)
    if signal.size:
        column_medians = np.nanmedian(signal, axis=0)
        column_medians = np.where(np.isnan(column_medians), 0.0, column_medians)
        missing = np.isnan(signal)
        if bool(missing.any()):
            signal[missing] = np.take(column_medians, np.where(missing)[1])
    return ordered, signal


def _scale_timeline_frames(scores: pd.DataFrame) -> dict[str, pd.DataFrame]:
    frame = scores.copy()
    frame["_timeline_x"] = _multiscale_anchor_values(frame)
    if "scale" not in frame.columns or not cast(pd.Series, frame["scale"]).astype(str).str.len().any():
        durations = pd.to_datetime(cast(pd.Series, frame["comparison_end"])) - pd.to_datetime(
            cast(pd.Series, frame["comparison_start"])
        )
        frame["scale"] = durations.map(lambda value: f"{int(value / pd.Timedelta(days=1))}D")
    result: dict[str, pd.DataFrame] = {}
    for scale, scale_rows in frame.groupby("scale", sort=False):
        ordered = cast(
            pd.DataFrame,
            scale_rows.sort_values("_timeline_x").reset_index(drop=True),
        )
        result[str(scale)] = ordered
    return result


def _multiscale_anchor_values(scores: pd.DataFrame) -> pd.Series:
    return _window_midpoint_values(scores)

def _smooth_signal(signal: np.ndarray, smooth: int) -> np.ndarray:
    if smooth <= 1:
        return signal
    return (
        pd.DataFrame(signal)
        .rolling(smooth, center=True, min_periods=1)
        .median()
        .to_numpy(dtype=float)
    )


def _multiscale_signal_features(scores: pd.DataFrame) -> np.ndarray:
    weighted_signal = _normalized_weighted_signal(scores)
    return np.column_stack(
        [
            weighted_signal,
            cast(pd.Series, scores["left_impurity"]).astype(float).to_numpy(),
            cast(pd.Series, scores["right_impurity"]).astype(float).to_numpy(),
            cast(pd.Series, scores["left_count"]).astype(float).to_numpy(),
            cast(pd.Series, scores["right_count"]).astype(float).to_numpy(),
        ]
    )


class _WeightedImpurityCost:
    model = "weighted_impurity"

    def __init__(
        self,
        *,
        semantic_current_vectors: np.ndarray | None = None,
        semantic_delta_vectors: np.ndarray | None = None,
    ) -> None:
        self.semantic_current_vectors = semantic_current_vectors
        self.semantic_delta_vectors = semantic_delta_vectors

    def fit(self, signal: np.ndarray) -> "_WeightedImpurityCost":
        self.signal = np.asarray(signal, dtype=float)
        self._semantic_support_weight = _semantic_support_weight(self.signal)
        self._semantic_current_cost_weight = _semantic_coherence_weight(
            self.semantic_current_vectors
        )
        self._semantic_delta_cost_weight = _semantic_coherence_weight(
            self.semantic_delta_vectors
        )
        weighted_score = self.signal[:, 0]
        left_impurity = self.signal[:, 1]
        right_impurity = self.signal[:, 2]
        left_count = np.maximum(self.signal[:, 3], 1.0)
        right_count = np.maximum(self.signal[:, 4], 1.0)
        effective_weight = np.maximum(
            (left_count * right_count) / np.maximum(left_count + right_count, 1.0),
            1e-8,
        )
        left_density = left_impurity / left_count
        right_density = right_impurity / right_count
        impurity_density = 0.5 * (left_density + right_density)
        coherence = np.clip(1.0 - impurity_density, 1e-6, 1.0)
        reliability = effective_weight * coherence
        self._prefix_w = np.concatenate([[0.0], np.cumsum(reliability)])
        self._prefix_y = np.concatenate([[0.0], np.cumsum(reliability * weighted_score)])
        self._prefix_y2 = np.concatenate(
            [[0.0], np.cumsum(reliability * weighted_score * weighted_score)]
        )
        self._prefix_semantic_current = _semantic_prefix_sums(
            reliability,
            self.semantic_current_vectors,
        )
        self._prefix_semantic_current_sq = _semantic_prefix_norm_sums(
            reliability,
            self.semantic_current_vectors,
        )
        self._prefix_semantic_delta = _semantic_prefix_sums(
            reliability,
            self.semantic_delta_vectors,
        )
        self._prefix_semantic_delta_sq = _semantic_prefix_norm_sums(
            reliability,
            self.semantic_delta_vectors,
        )
        return self

    def error(self, start: int, end: int) -> float:
        weight = self._prefix_w[end] - self._prefix_w[start]
        if weight <= 0.0 or end - start <= 1:
            return 0.0
        score_sum = self._prefix_y[end] - self._prefix_y[start]
        score_sq_sum = self._prefix_y2[end] - self._prefix_y2[start]
        score_cost = score_sq_sum - (score_sum * score_sum / weight)
        current_cost = _semantic_scatter_cost(
            prefix_sums=self._prefix_semantic_current,
            prefix_norm_sums=self._prefix_semantic_current_sq,
            start=start,
            end=end,
            weight=weight,
        )
        delta_cost = _semantic_scatter_cost(
            prefix_sums=self._prefix_semantic_delta,
            prefix_norm_sums=self._prefix_semantic_delta_sq,
            start=start,
            end=end,
            weight=weight,
        )
        semantic_cost = (
            self._semantic_support_weight
            * (
                self._semantic_current_cost_weight * current_cost
                + self._semantic_delta_cost_weight * delta_cost
            )
        )
        return float(max(0.0, score_cost) + semantic_cost)


def _ruptures_breakpoints(
    signal: np.ndarray,
    *,
    model: str,
    algorithm: str,
    penalty: float | None,
    n_bkps: int | None,
    min_size: int,
    jump: int,
    custom_cost: bool,
    semantic_current_vectors: np.ndarray | None = None,
    semantic_delta_vectors: np.ndarray | None = None,
    raw_score_variance: float | None = None,
) -> list[int]:
    n_points = int(signal.shape[0])
    if n_points == 0:
        return []
    if n_points < max(2, min_size * 2):
        return [n_points]

    cost = (
        _WeightedImpurityCost(
            semantic_current_vectors=semantic_current_vectors,
            semantic_delta_vectors=semantic_delta_vectors,
        ).fit(signal)
        if custom_cost
        else None
    )

    _ = (model, algorithm, penalty, jump, raw_score_variance)
    max_splits = 0 if n_bkps is None else max(0, min(n_bkps, (n_points // min_size) - 1))
    if max_splits == 0:
        return [n_points]
    if cost is not None:
        cost.fit(signal)

        def scatter(start: int, end: int) -> float:
            return cost.error(start, end)

    else:

        def scatter(start: int, end: int) -> float:
            values = signal[start:end]
            if len(values) <= 1:
                return 0.0
            center = np.mean(values, axis=0)
            return float(np.sum((values - center) ** 2))

    intervals = [(0, n_points)]
    for _split_index in range(max_splits):
        best: tuple[float, int, int, int] | None = None
        for interval_index, (start, end) in enumerate(intervals):
            if end - start < min_size * 2:
                continue
            parent = scatter(start, end)
            for split in range(start + min_size, end - min_size + 1):
                gain = parent - scatter(start, split) - scatter(split, end)
                if best is None or gain > best[0]:
                    best = (gain, interval_index, start, split)
        if best is None or best[0] <= 0.0:
            break
        _gain, interval_index, _start, split = best
        start, end = intervals.pop(interval_index)
        intervals.insert(interval_index, (split, end))
        intervals.insert(interval_index, (start, split))
    return [end for _start, end in intervals]


def _default_penalty(
    signal: np.ndarray,
    *,
    custom_cost: bool = False,
    semantic_current_vectors: np.ndarray | None = None,
    semantic_delta_vectors: np.ndarray | None = None,
    raw_score_variance: float | None = None,
) -> float:
    array = np.asarray(signal, dtype=float)
    if array.ndim == 1:
        array = array.reshape(-1, 1)
    n_points = max(int(signal.shape[0]), 2)
    if custom_cost and (
        semantic_current_vectors is not None or semantic_delta_vectors is not None
    ):
        semantic_support = _semantic_support_weight(array)
        normalized_score_variance = float(np.var(array[:, 0]))
        score_variance = _effective_score_penalty_variance(
            normalized_score_variance,
            raw_score_variance=raw_score_variance,
            semantic_support=semantic_support,
        )
        semantic_variance = 0.0
        for vectors in (semantic_current_vectors, semantic_delta_vectors):
            if vectors is None:
                continue
            semantic_variance += semantic_support * _semantic_penalty_variance(vectors)
        return max(
            1e-8,
            np.log(n_points)
            * n_points
            * max(score_variance + semantic_variance, 1e-8)
            * SEMANTIC_COST_PENALTY_MULTIPLIER,
        )
    if custom_cost and array.shape[1] > 1:
        variances = np.var(array, axis=0)
        stable = variances[np.isfinite(variances) & (variances > 1e-12)]
        if stable.size == 0:
            feature_scale = 1e-8
        else:
            # Use a geometric mean so high-variance count features cannot fully dominate
            # the default penalty for the weighted multifeature cost.
            feature_scale = float(np.exp(np.mean(np.log(np.maximum(stable, 1e-8)))))
        return max(
            1e-8,
            np.log(n_points)
            * max(feature_scale, 1e-8)
            * n_points
            * CUSTOM_COST_PENALTY_MULTIPLIER,
        )
    variance = float(np.var(array))
    return max(1e-8, np.log(n_points) * max(variance, 1e-8))


def _effective_score_penalty_variance(
    normalized_score_variance: float,
    *,
    raw_score_variance: float | None,
    semantic_support: float,
) -> float:
    normalized = max(float(normalized_score_variance), 1e-8)
    if raw_score_variance is None or not np.isfinite(raw_score_variance):
        return normalized
    raw = max(float(raw_score_variance), 1e-8)
    if raw >= normalized:
        return raw
    return raw + semantic_support * (normalized - raw)


def _semantic_penalty_variance(vectors: np.ndarray) -> float:
    array = np.asarray(vectors, dtype=float)
    if array.ndim != 2 or array.size == 0:
        return 0.0
    finite = array[np.all(np.isfinite(array), axis=1)]
    if finite.size == 0:
        return 0.0
    variance = float(np.sum(np.var(finite, axis=0)))
    return variance * _semantic_coherence_weight(finite)


def _semantic_support_weight(signal: np.ndarray) -> float:
    array = np.asarray(signal, dtype=float)
    if array.ndim != 2 or array.shape[1] < 5 or len(array) == 0:
        return 1.0
    left = np.maximum(array[:, 3], 1.0)
    right = np.maximum(array[:, 4], 1.0)
    effective = (left * right) / np.maximum(left + right, 1.0)
    effective = effective[np.isfinite(effective)]
    if effective.size == 0:
        return 1.0
    floor = float(np.quantile(effective, 0.1))
    median = float(np.median(effective))
    if median <= floor:
        return 0.0
    margin = (median - floor) / max(floor, 1.0)
    return float(np.clip(margin, 0.0, 1.0) ** SEMANTIC_SUPPORT_WEIGHT_POWER)


def _semantic_coherence_weight(*vector_sets: np.ndarray | None) -> float:
    coherences = [
        coherence
        for vectors in vector_sets
        if (coherence := _semantic_adjacent_coherence(vectors)) is not None
    ]
    if not coherences:
        return 0.0
    coherence = float(np.mean(coherences))
    return float(np.clip(coherence, 0.0, 1.0) ** SEMANTIC_COST_COHERENCE_POWER)


def _semantic_adjacent_coherence(vectors: np.ndarray | None) -> float | None:
    if vectors is None:
        return None
    array = np.asarray(vectors, dtype=float)
    if array.ndim != 2 or len(array) < 2:
        return None
    left = array[:-1]
    right = array[1:]
    valid = np.all(np.isfinite(left), axis=1) & np.all(np.isfinite(right), axis=1)
    if not bool(np.any(valid)):
        return None
    left = left[valid]
    right = right[valid]
    left_norm = np.linalg.norm(left, axis=1)
    right_norm = np.linalg.norm(right, axis=1)
    nonzero = (left_norm > 1e-12) & (right_norm > 1e-12)
    if not bool(np.any(nonzero)):
        return None
    similarities = np.sum(left[nonzero] * right[nonzero], axis=1) / (
        left_norm[nonzero] * right_norm[nonzero]
    )
    similarities = similarities[np.isfinite(similarities)]
    if similarities.size == 0:
        return None
    return float(np.mean(np.clip(similarities, 0.0, 1.0)))


def _semantic_vector_matrix(scores: pd.DataFrame, *, column: str) -> np.ndarray | None:
    if column not in scores.columns:
        return None
    values = list(scores[column])
    if not values:
        return None
    first = values[0]
    if first is None:
        return None
    matrix = np.vstack([np.asarray(value, dtype=float) for value in values])
    return matrix if matrix.size else None


def _normalized_weighted_signal(scores: pd.DataFrame) -> np.ndarray:
    weighted = cast(pd.Series, scores["weighted_score"]).astype(float).to_numpy()
    positive = weighted[weighted > 0.0]
    if positive.size == 0:
        return weighted
    scale = float(np.quantile(positive, 0.75))
    if not np.isfinite(scale) or scale <= 0.0:
        scale = float(np.max(positive))
    if not np.isfinite(scale) or scale <= 0.0:
        scale = 1.0
    return weighted / scale


def _semantic_prefix_sums(weights: np.ndarray, vectors: np.ndarray | None) -> np.ndarray | None:
    if vectors is None:
        return None
    weighted = vectors * weights[:, None]
    return np.vstack([np.zeros((1, weighted.shape[1]), dtype=float), np.cumsum(weighted, axis=0)])


def _semantic_prefix_norm_sums(weights: np.ndarray, vectors: np.ndarray | None) -> np.ndarray | None:
    if vectors is None:
        return None
    weighted_norms = weights * np.sum(vectors * vectors, axis=1)
    return np.concatenate([[0.0], np.cumsum(weighted_norms)])


def _semantic_scatter_cost(
    *,
    prefix_sums: np.ndarray | None,
    prefix_norm_sums: np.ndarray | None,
    start: int,
    end: int,
    weight: float,
) -> float:
    if prefix_sums is None or prefix_norm_sums is None or weight <= 0.0:
        return 0.0
    segment_sum = prefix_sums[end] - prefix_sums[start]
    segment_norm_sum = float(prefix_norm_sums[end] - prefix_norm_sums[start])
    segment_scatter = segment_norm_sum - (float(np.dot(segment_sum, segment_sum)) / weight)
    return float(max(0.0, segment_scatter))


def _breakpoint_bounds(n_points: int, breakpoints: list[int]) -> list[tuple[int, int]]:
    bounds: list[tuple[int, int]] = []
    start = 0
    for raw_end in breakpoints:
        end = min(max(int(raw_end), start), n_points)
        if end > start:
            bounds.append((start, end))
        start = end
    if start < n_points:
        bounds.append((start, n_points))
    return bounds


def _event_rows_from_segments(
    concept_id: str,
    scores: pd.DataFrame,
    segments: pd.DataFrame,
    *,
    event_stat: str,
) -> list[dict[str, object]]:
    candidates = _event_candidate_rows_from_segments(
        concept_id,
        scores,
        segments,
        event_stat=event_stat,
    )
    return _finalize_event_rows_from_candidates(scores, segments, candidates)


def _event_candidate_rows_from_segments(
    concept_id: str,
    scores: pd.DataFrame,
    segments: pd.DataFrame,
    *,
    event_stat: str,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    ordered_segments = segments.sort_values("segment_id").reset_index(drop=True)
    for index in range(1, len(ordered_segments)):
        current = ordered_segments.iloc[index]
        if not bool(current["contains_alarm"]):
            continue
        current_start_index = _int_cell(cast(object, current["row_start"]))
        current_end_index = _int_cell(cast(object, current["row_end"]))
        current_rows = scores.iloc[current_start_index:current_end_index]
        current_start = _timestamp_cell(cast(object, current["segment_start"]))
        current_end = _timestamp_cell(cast(object, current["segment_end"]))
        score_series = cast(pd.Series, current_rows["weighted_score"]).astype(float)
        semantic_current_signature, semantic_delta_signature = _event_semantic_signatures(
            current_rows
        )
        rows.append(
            {
                "concept_id": concept_id,
                "window_start": current_start,
                "window_end": current_end,
                "score": _period_event_score(current_rows, current, event_stat=event_stat),
                "weighted_score": float(score_series.max()),
                "right_impurity": float(
                    cast(pd.Series, current_rows.get("right_impurity", pd.Series([0.0]))).astype(
                        float
                    ).max()
                ),
                "right_count": _max_count(current_rows, fallback=int(current["right_count_max"])),
                "min_support": _max_count(current_rows, fallback=0, column="min_support"),
                "scale": str(current_rows.iloc[0].get("scale", "")),
                "method": "score_region_segment",
                "source_window_count": len(current_rows),
                "source_score_max": float(score_series.max()),
                "source_score_median": float(score_series.median()),
                "source_score_mean": float(score_series.mean()),
                "source_score_prominence": _float_cell(
                    cast(object, current.get("score_prominence", np.nan))
                ),
                "source_prominence_area": _float_cell(
                    cast(object, current.get("prominence_area", np.nan))
                ),
                "_semantic_current_signature": semantic_current_signature,
                "_semantic_delta_signature": semantic_delta_signature,
                "_segment_start_index": index,
                "_segment_end_index": index,
            }
        )
    return rows


def _event_candidate_rows_from_episodes(
    concept_id: str,
    scores: pd.DataFrame,
    segments: pd.DataFrame,
    episodes: list[tuple[int, int, list[int]]],
    *,
    event_stat: str,
) -> list[dict[str, object]]:
    if not episodes:
        return []
    rows: list[dict[str, object]] = []
    ordered_segments = segments.sort_values("segment_id").reset_index(drop=True)
    for start_index, end_index, alarm_indices in episodes:
        if start_index < 0 or end_index >= len(ordered_segments) or start_index > end_index:
            continue
        segment_slice = ordered_segments.iloc[start_index : end_index + 1]
        row_start = _int_cell(cast(object, segment_slice.iloc[0]["row_start"]))
        row_end = _int_cell(cast(object, segment_slice.iloc[-1]["row_end"]))
        current_rows = scores.iloc[row_start:row_end]
        if current_rows.empty:
            continue
        score_series = cast(pd.Series, current_rows["weighted_score"]).astype(float)
        semantic_current_signature, semantic_delta_signature = _event_semantic_signatures(
            current_rows
        )
        alarm_segments = ordered_segments.iloc[alarm_indices] if alarm_indices else ordered_segments.iloc[0:0]
        alarm_prominence_area = float(
            cast(pd.Series, alarm_segments.get("prominence_area", pd.Series(dtype=float)))
            .fillna(0.0)
            .astype(float)
            .sum()
        )
        rows.append(
            {
                "concept_id": concept_id,
                "window_start": _timestamp_cell(cast(object, segment_slice.iloc[0]["segment_start"])),
                "window_end": _timestamp_cell(cast(object, segment_slice.iloc[-1]["segment_end"])),
                "score": _period_event_score(current_rows, segment_slice.iloc[0], event_stat=event_stat),
                "weighted_score": float(score_series.max()),
                "right_impurity": float(
                    cast(pd.Series, current_rows.get("right_impurity", pd.Series([0.0]))).astype(
                        float
                    ).max()
                ),
                "right_count": _max_count(
                    current_rows,
                    fallback=int(cast(pd.Series, segment_slice["right_count_max"]).max()),
                ),
                "min_support": _max_count(current_rows, fallback=0, column="min_support"),
                "scale": str(current_rows.iloc[0].get("scale", "")),
                "method": "score_region_episode",
                "source_window_count": len(current_rows),
                "source_score_max": float(score_series.max()),
                "source_score_median": float(score_series.median()),
                "source_score_mean": float(score_series.mean()),
                "source_score_prominence": float(
                    cast(pd.Series, segment_slice.get("score_prominence", pd.Series(dtype=float)))
                    .fillna(0.0)
                    .astype(float)
                    .max()
                ),
                "source_prominence_area": alarm_prominence_area,
                "evidence_mode": "score_region_topology",
                "episode_segment_start": start_index,
                "episode_segment_end": end_index,
                "episode_alarm_count": len(alarm_indices),
                "pelt_alarm_segment_count": len(alarm_indices),
                "pelt_support_score": _episode_pelt_support_score(
                    segment_slice=segment_slice,
                    alarm_indices=alarm_indices,
                ),
                "pelt_boundary_aligned_start": True,
                "pelt_boundary_aligned_end": True,
                "topology_support_score": _episode_pelt_support_score(
                    segment_slice=segment_slice,
                    alarm_indices=alarm_indices,
                ),
                "_episode_alarm_indices": tuple(sorted(alarm_indices)),
                "_semantic_current_signature": semantic_current_signature,
                "_semantic_delta_signature": semantic_delta_signature,
                "_segment_start_index": start_index,
                "_segment_end_index": end_index,
            }
        )
    return rows


def _event_candidate_rows_from_regions(
    concept_id: str,
    scores: pd.DataFrame,
    segments: pd.DataFrame,
    regions: list[tuple[int, int]],
    *,
    event_stat: str,
) -> list[dict[str, object]]:
    if not regions:
        return []
    rows: list[dict[str, object]] = []
    ordered_segments = segments.sort_values("segment_id").reset_index(drop=True)
    for region_start, region_end in regions:
        if region_start < 0 or region_end >= len(scores) or region_start > region_end:
            continue
        current_rows = scores.iloc[region_start : region_end + 1]
        if current_rows.empty:
            continue
        support_segments, support_indices, alarm_indices = _supporting_segments_for_region(
            ordered_segments,
            row_start=region_start,
            row_end=region_end,
        )
        if support_segments.empty:
            continue
        snapped_start, snapped_end = _refine_region_boundaries(
            current_rows=current_rows,
            support_segments=support_segments,
        )
        score_series = cast(pd.Series, current_rows["weighted_score"]).astype(float)
        semantic_current_signature, semantic_delta_signature = _event_semantic_signatures(
            current_rows
        )
        alarm_segments = (
            ordered_segments.iloc[list(alarm_indices)]
            if alarm_indices
            else ordered_segments.iloc[0:0]
        )
        alarm_prominence_area = float(
            cast(pd.Series, alarm_segments.get("prominence_area", pd.Series(dtype=float)))
            .fillna(0.0)
            .astype(float)
            .sum()
        )
        relative_alarm_indices = [
            index
            for index, segment_index in enumerate(support_indices)
            if segment_index in alarm_indices
        ]
        rows.append(
            {
                "concept_id": concept_id,
                "window_start": snapped_start,
                "window_end": snapped_end,
                "score": _period_event_score(current_rows, support_segments.iloc[0], event_stat=event_stat),
                "weighted_score": float(score_series.max()),
                "right_impurity": float(
                    cast(pd.Series, current_rows.get("right_impurity", pd.Series([0.0]))).astype(
                        float
                    ).max()
                ),
                "right_count": _max_count(
                    current_rows,
                    fallback=int(cast(pd.Series, support_segments["right_count_max"]).max()),
                ),
                "min_support": _max_count(current_rows, fallback=0, column="min_support"),
                "scale": str(current_rows.iloc[0].get("scale", "")),
                "method": "multiscale_score_region",
                "source_window_count": len(current_rows),
                "source_score_max": float(score_series.max()),
                "source_score_median": float(score_series.median()),
                "source_score_mean": float(score_series.mean()),
                "source_score_prominence": float(
                    cast(pd.Series, support_segments.get("score_prominence", pd.Series(dtype=float)))
                    .fillna(0.0)
                    .astype(float)
                    .max()
                ),
                "source_prominence_area": alarm_prominence_area,
                "evidence_mode": "score_region_topology",
                "episode_segment_start": support_indices[0],
                "episode_segment_end": support_indices[-1],
                "episode_alarm_count": len(alarm_indices),
                "pelt_alarm_segment_count": len(alarm_indices),
                "pelt_support_score": _episode_pelt_support_score(
                    segment_slice=support_segments,
                    alarm_indices=relative_alarm_indices,
                ),
                "pelt_boundary_aligned_start": snapped_start
                == _timestamp_cell(cast(object, support_segments.iloc[0]["segment_start"])),
                "pelt_boundary_aligned_end": snapped_end
                == _timestamp_cell(cast(object, support_segments.iloc[-1]["segment_end"])),
                "topology_support_score": _episode_pelt_support_score(
                    segment_slice=support_segments,
                    alarm_indices=relative_alarm_indices,
                ),
                "_episode_alarm_indices": tuple(sorted(alarm_indices)),
                "_comparison_start_hint": pd.to_datetime(
                    cast(pd.Series, current_rows["comparison_start"])
                ).min(),
                "_comparison_end_hint": pd.to_datetime(
                    cast(pd.Series, current_rows["comparison_end"])
                ).max(),
                "_region_row_start": region_start,
                "_region_row_end": region_end,
                "_semantic_current_signature": semantic_current_signature,
                "_semantic_delta_signature": semantic_delta_signature,
                "_segment_start_index": support_indices[0],
                "_segment_end_index": support_indices[-1],
            }
        )
    return rows


def _finalize_event_rows_from_candidates(
    scores: pd.DataFrame,
    segments: pd.DataFrame,
    candidates: list[dict[str, object]],
) -> list[dict[str, object]]:
    if not candidates:
        return []
    ordered_segments = segments.sort_values("segment_id").reset_index(drop=True)
    rows: list[dict[str, object]] = []
    for candidate in candidates:
        baseline = _select_event_baseline(
            scores,
            ordered_segments,
            event=candidate,
        )
        if baseline is None:
            continue
        comparison_start, comparison_end, baseline_rows = baseline
        current_rows = _rows_overlapping_interval(
            scores,
            start=_timestamp_cell(cast(object, candidate["window_start"])),
            end=_timestamp_cell(cast(object, candidate["window_end"])),
        )
        if current_rows.empty:
            continue
        row = candidate.copy()
        row["comparison_start"] = comparison_start
        row["comparison_end"] = comparison_end
        row["left_impurity"] = float(
            cast(pd.Series, baseline_rows.get("right_impurity", pd.Series([0.0]))).astype(
                float
            ).max()
        )
        row["right_impurity"] = float(
            cast(pd.Series, current_rows.get("right_impurity", pd.Series([0.0]))).astype(float).max()
        )
        row["left_count"] = _max_count(baseline_rows, fallback=0)
        row["right_count"] = _max_count(
            current_rows,
            fallback=int(candidate.get("right_count", 0)),
        )
        rows.append(row)
    return rows


def _candidate_event_rows_with_baseline_status(
    scores: pd.DataFrame,
    segments: pd.DataFrame,
    candidates: list[dict[str, object]],
) -> list[dict[str, object]]:
    if not candidates:
        return []
    ordered_segments = segments.sort_values("segment_id").reset_index(drop=True)
    rows: list[dict[str, object]] = []
    for candidate in candidates:
        row = candidate.copy()
        row["region_row_start"] = int(row.get("_region_row_start", -1))
        row["region_row_end"] = int(row.get("_region_row_end", -1))
        row["pelt_split_support_count"] = int(row.get("_pelt_split_support_count", 0))
        row["split_support_count"] = int(row.get("_split_support_count", row["pelt_split_support_count"]))
        baseline = _select_event_baseline(
            scores,
            ordered_segments,
            event=candidate,
        )
        if baseline is None:
            row["candidate_status"] = "rejected"
            row["baseline_status"] = "missing"
            row["rejection_reason"] = "missing_baseline"
            rows.append(_public_candidate_event_row(row))
            continue

        comparison_start, comparison_end, baseline_rows = baseline
        current_rows = _rows_overlapping_interval(
            scores,
            start=_timestamp_cell(cast(object, candidate["window_start"])),
            end=_timestamp_cell(cast(object, candidate["window_end"])),
        )
        if current_rows.empty:
            row["candidate_status"] = "rejected"
            row["baseline_status"] = "unavailable"
            row["rejection_reason"] = "missing_current_rows"
            rows.append(_public_candidate_event_row(row))
            continue

        row["candidate_status"] = "finalized"
        row["baseline_status"] = "selected"
        row["rejection_reason"] = ""
        row["comparison_start"] = comparison_start
        row["comparison_end"] = comparison_end
        row["left_impurity"] = float(
            cast(pd.Series, baseline_rows.get("right_impurity", pd.Series([0.0]))).astype(
                float
            ).max()
        )
        row["right_impurity"] = float(
            cast(pd.Series, current_rows.get("right_impurity", pd.Series([0.0]))).astype(float).max()
        )
        row["left_count"] = _max_count(baseline_rows, fallback=0)
        row["right_count"] = _max_count(
            current_rows,
            fallback=int(candidate.get("right_count", 0)),
        )
        rows.append(_public_candidate_event_row(row))
    return rows


def _public_candidate_event_row(row: dict[str, object]) -> dict[str, object]:
    return {
        column: row.get(column, np.nan)
        for column in [*DRIFT_COLUMNS, *CANDIDATE_EVENT_EXTRA_COLUMNS]
    }


def _event_semantic_signatures(
    rows: pd.DataFrame,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    return (
        _weighted_semantic_signature(rows, column="_semantic_current_mean"),
        _weighted_semantic_signature(rows, column="_semantic_delta_mean"),
    )


def _weighted_semantic_signature(rows: pd.DataFrame, *, column: str) -> np.ndarray | None:
    if rows.empty or column not in rows.columns:
        return None
    values = list(rows[column])
    if not values or any(value is None for value in values):
        return None
    matrix = np.vstack([np.asarray(value, dtype=float) for value in values])
    if matrix.size == 0:
        return None
    weights = cast(pd.Series, rows["weighted_score"]).astype(float).to_numpy()
    weights = np.where(np.isfinite(weights) & (weights > 0.0), weights, 0.0)
    if float(np.sum(weights)) <= 0.0:
        weights = np.ones(len(matrix), dtype=float)
    return np.average(matrix, axis=0, weights=weights)


def _merge_semantically_similar_events(
    events: list[dict[str, object]],
) -> list[dict[str, object]]:
    if len(events) < 2:
        return events
    ordered = sorted(
        events,
        key=lambda event: (
            str(event.get("concept_id", "")),
            str(event.get("scale", "")),
            _timestamp_cell(cast(object, event["window_start"])),
        ),
    )
    merged: list[dict[str, object]] = [ordered[0].copy()]
    for candidate in ordered[1:]:
        current = merged[-1]
        if _should_merge_semantic_event_pair(current, candidate):
            merged[-1] = _merge_semantic_event_pair(current, candidate)
            continue
        merged.append(candidate.copy())
    return merged


def _should_merge_semantic_event_pair(
    left: dict[str, object],
    right: dict[str, object],
) -> bool:
    if str(left.get("concept_id", "")) != str(right.get("concept_id", "")):
        return False
    if str(left.get("scale", "")) != str(right.get("scale", "")):
        return False
    left_event_end = _timestamp_cell(cast(object, left["window_end"]))
    right_event_start = _timestamp_cell(cast(object, right["window_start"]))
    gap_days = max(
        0.0,
        float((right_event_start - left_event_end).total_seconds() / 86400.0),
    )
    if gap_days > _semantic_event_merge_gap_days(str(left.get("scale", ""))):
        return False
    left_current = cast(np.ndarray | None, left.get("_semantic_current_signature"))
    right_current = cast(np.ndarray | None, right.get("_semantic_current_signature"))
    left_delta = cast(np.ndarray | None, left.get("_semantic_delta_signature"))
    right_delta = cast(np.ndarray | None, right.get("_semantic_delta_signature"))
    current_similarity = _cosine_similarity(left_current, right_current)
    delta_similarity = _cosine_similarity(left_delta, right_delta)
    similar = current_similarity >= SEMANTIC_EVENT_MERGE_STRONG_CURRENT_SIMILARITY or (
        current_similarity >= SEMANTIC_EVENT_MERGE_CURRENT_SIMILARITY
        and delta_similarity >= SEMANTIC_EVENT_MERGE_DELTA_SIMILARITY
    )
    if not similar:
        return False
    if _candidates_separated_by_region_gap(left, right):
        return False
    if _long_duration_merge(left, right) and current_similarity < SEMANTIC_EVENT_MERGE_STRONG_CURRENT_SIMILARITY:
        return False
    if _events_temporally_overlap(left, right) and not _events_share_alarm_support(left, right):
        return False
    return True


def _merge_semantic_event_pair(
    left: dict[str, object],
    right: dict[str, object],
) -> dict[str, object]:
    merged = left.copy()
    for column in [
        "evidence_start",
        "evidence_end",
        "support_start",
        "support_end",
        "evidence_mode",
        "assigned_window_count",
        "overlap_window_count",
        "assigned_score_max",
        "overlap_score_max",
    ]:
        merged.pop(column, None)
    left_windows = int(left.get("source_window_count", 0))
    right_windows = int(right.get("source_window_count", 0))
    total_windows = max(1, left_windows + right_windows)
    merged["window_end"] = right["window_end"]
    merged["score"] = max(float(left["score"]), float(right["score"]))
    merged["weighted_score"] = max(float(left["weighted_score"]), float(right["weighted_score"]))
    if "left_count" in left or "left_count" in right:
        merged["left_count"] = max(int(left.get("left_count", 0)), int(right.get("left_count", 0)))
    merged["right_count"] = max(int(left.get("right_count", 0)), int(right.get("right_count", 0)))
    merged["min_support"] = min(int(left["min_support"]), int(right["min_support"]))
    if "left_impurity" in left or "left_impurity" in right:
        merged["left_impurity"] = max(
            float(left.get("left_impurity", 0.0)),
            float(right.get("left_impurity", 0.0)),
        )
    merged["right_impurity"] = max(float(left["right_impurity"]), float(right["right_impurity"]))
    merged["source_window_count"] = total_windows
    merged["source_score_max"] = max(
        float(left.get("source_score_max", 0.0)),
        float(right.get("source_score_max", 0.0)),
    )
    merged["source_score_median"] = float(
        np.median(
            [
                float(left.get("source_score_median", 0.0)),
                float(right.get("source_score_median", 0.0)),
            ]
        )
    )
    merged["source_score_mean"] = (
        (float(left.get("source_score_mean", 0.0)) * left_windows)
        + (float(right.get("source_score_mean", 0.0)) * right_windows)
    ) / float(total_windows)
    merged["source_score_prominence"] = max(
        float(left.get("source_score_prominence", 0.0)),
        float(right.get("source_score_prominence", 0.0)),
    )
    merged["source_prominence_area"] = float(left.get("source_prominence_area", 0.0)) + float(
        right.get("source_prominence_area", 0.0)
    )
    if "episode_segment_start" in left or "episode_segment_start" in right:
        merged["episode_segment_start"] = min(
            int(left.get("episode_segment_start", left.get("_segment_start_index", 0))),
            int(right.get("episode_segment_start", right.get("_segment_start_index", 0))),
        )
        merged["episode_segment_end"] = max(
            int(left.get("episode_segment_end", left.get("_segment_end_index", 0))),
            int(right.get("episode_segment_end", right.get("_segment_end_index", 0))),
        )
        merged["episode_alarm_count"] = int(left.get("episode_alarm_count", 0)) + int(
            right.get("episode_alarm_count", 0)
        )
        merged["pelt_alarm_segment_count"] = int(left.get("pelt_alarm_segment_count", 0)) + int(
            right.get("pelt_alarm_segment_count", 0)
        )
        merged["pelt_support_score"] = min(
            1.0,
            (
                (float(left.get("pelt_support_score", 0.0)) * left_windows)
                + (float(right.get("pelt_support_score", 0.0)) * right_windows)
            )
            / float(total_windows),
        )
        merged["pelt_boundary_aligned_start"] = bool(
            left.get("pelt_boundary_aligned_start", True)
        )
        merged["pelt_boundary_aligned_end"] = bool(right.get("pelt_boundary_aligned_end", True))
        merged["topology_support_score"] = min(
            1.0,
            (
                (float(left.get("topology_support_score", left.get("pelt_support_score", 0.0))) * left_windows)
                + (float(right.get("topology_support_score", right.get("pelt_support_score", 0.0))) * right_windows)
            )
            / float(total_windows),
        )
        merged["evidence_mode"] = str(
            left.get("evidence_mode", right.get("evidence_mode", "score_region_topology"))
        )
    left_alarm_indices = tuple(int(value) for value in cast(tuple[int, ...], left.get("_episode_alarm_indices", ())))
    right_alarm_indices = tuple(int(value) for value in cast(tuple[int, ...], right.get("_episode_alarm_indices", ())))
    if left_alarm_indices or right_alarm_indices:
        merged["_episode_alarm_indices"] = tuple(sorted(set(left_alarm_indices).union(right_alarm_indices)))
    left_signature = cast(np.ndarray | None, left.get("_semantic_current_signature"))
    right_signature = cast(np.ndarray | None, right.get("_semantic_current_signature"))
    merged["_semantic_current_signature"] = _merge_signature_vectors(
        left_signature,
        right_signature,
        left_weight=left_windows,
        right_weight=right_windows,
    )
    left_delta_signature = cast(np.ndarray | None, left.get("_semantic_delta_signature"))
    right_delta_signature = cast(np.ndarray | None, right.get("_semantic_delta_signature"))
    merged["_semantic_delta_signature"] = _merge_signature_vectors(
        left_delta_signature,
        right_delta_signature,
        left_weight=left_windows,
        right_weight=right_windows,
    )
    merged["_segment_start_index"] = min(
        int(left.get("_segment_start_index", 0)),
        int(right.get("_segment_start_index", 0)),
    )
    merged["_segment_end_index"] = max(
        int(left.get("_segment_end_index", 0)),
        int(right.get("_segment_end_index", 0)),
    )
    if "_region_row_start" in left or "_region_row_start" in right:
        merged["_region_row_start"] = min(
            int(left.get("_region_row_start", left.get("_segment_start_index", 0))),
            int(right.get("_region_row_start", right.get("_segment_start_index", 0))),
        )
        merged["_region_row_end"] = max(
            int(left.get("_region_row_end", left.get("_segment_end_index", 0))),
            int(right.get("_region_row_end", right.get("_segment_end_index", 0))),
        )
    return merged


def _dedupe_overlapping_candidates(candidates: list[dict[str, object]]) -> list[dict[str, object]]:
    if len(candidates) < 2:
        return candidates
    ordered = sorted(
        candidates,
        key=lambda event: (
            str(event.get("concept_id", "")),
            str(event.get("scale", "")),
            -float(event.get("score", 0.0)),
            -int(event.get("source_window_count", 0)),
            _timestamp_cell(cast(object, event["window_start"])),
        ),
    )
    kept: list[dict[str, object]] = []
    for candidate in ordered:
        duplicate = False
        for current in kept:
            if _near_duplicate_candidate(current, candidate):
                duplicate = True
                break
        if not duplicate:
            kept.append(candidate)
    return sorted(
        kept,
        key=lambda event: (
            str(event.get("concept_id", "")),
            str(event.get("scale", "")),
            _timestamp_cell(cast(object, event["window_start"])),
        ),
    )


def _dedupe_overlapping_episode_candidates(
    candidates: list[dict[str, object]],
) -> list[dict[str, object]]:
    return _dedupe_overlapping_candidates(candidates)


def _near_duplicate_candidate(left: dict[str, object], right: dict[str, object]) -> bool:
    if str(left.get("concept_id", "")) != str(right.get("concept_id", "")):
        return False
    if str(left.get("scale", "")) != str(right.get("scale", "")):
        return False
    if _temporal_overlap_ratio(left, right) < 0.8:
        return False
    left_current = cast(np.ndarray | None, left.get("_semantic_current_signature"))
    right_current = cast(np.ndarray | None, right.get("_semantic_current_signature"))
    left_delta = cast(np.ndarray | None, left.get("_semantic_delta_signature"))
    right_delta = cast(np.ndarray | None, right.get("_semantic_delta_signature"))
    current_similarity = _cosine_similarity(left_current, right_current)
    delta_similarity = _cosine_similarity(left_delta, right_delta)
    return current_similarity >= SEMANTIC_EVENT_MERGE_CURRENT_SIMILARITY and (
        delta_similarity >= SEMANTIC_EVENT_MERGE_DELTA_SIMILARITY
        or current_similarity >= SEMANTIC_EVENT_MERGE_STRONG_CURRENT_SIMILARITY
    )


def _temporal_overlap_ratio(
    left: dict[str, object],
    right: dict[str, object],
) -> float:
    left_start = _timestamp_cell(cast(object, left["window_start"]))
    left_end = _timestamp_cell(cast(object, left["window_end"]))
    right_start = _timestamp_cell(cast(object, right["window_start"]))
    right_end = _timestamp_cell(cast(object, right["window_end"]))
    overlap = min(left_end, right_end) - max(left_start, right_start)
    if overlap <= pd.Timedelta(0):
        return 0.0
    left_duration = max(pd.Timedelta(days=1), left_end - left_start)
    right_duration = max(pd.Timedelta(days=1), right_end - right_start)
    return float(overlap / min(left_duration, right_duration))


def _events_temporally_overlap(
    left: dict[str, object],
    right: dict[str, object],
) -> bool:
    left_start = _timestamp_cell(cast(object, left["window_start"]))
    left_end = _timestamp_cell(cast(object, left["window_end"]))
    right_start = _timestamp_cell(cast(object, right["window_start"]))
    right_end = _timestamp_cell(cast(object, right["window_end"]))
    return min(left_end, right_end) > max(left_start, right_start)


def _events_share_alarm_support(
    left: dict[str, object],
    right: dict[str, object],
) -> bool:
    left_alarm_indices = {
        int(value) for value in cast(tuple[int, ...], left.get("_episode_alarm_indices", ()))
    }
    right_alarm_indices = {
        int(value) for value in cast(tuple[int, ...], right.get("_episode_alarm_indices", ()))
    }
    if not left_alarm_indices or not right_alarm_indices:
        return True
    return bool(left_alarm_indices.intersection(right_alarm_indices))


def _candidates_separated_by_region_gap(
    left: dict[str, object],
    right: dict[str, object],
) -> bool:
    left_row_end = left.get("_region_row_end")
    right_row_start = right.get("_region_row_start")
    if left_row_end is None or right_row_start is None:
        return False
    return int(right_row_start) - int(left_row_end) > 1


def _long_duration_merge(left: dict[str, object], right: dict[str, object]) -> bool:
    scale_days = _scale_duration_days(str(left.get("scale", "")))
    if scale_days is None:
        return False
    merged_start = min(
        _timestamp_cell(cast(object, left["window_start"])),
        _timestamp_cell(cast(object, right["window_start"])),
    )
    merged_end = max(
        _timestamp_cell(cast(object, left["window_end"])),
        _timestamp_cell(cast(object, right["window_end"])),
    )
    return (merged_end - merged_start) > pd.Timedelta(days=scale_days * 2.0)


def _merge_signature_vectors(
    left: np.ndarray | None,
    right: np.ndarray | None,
    *,
    left_weight: int,
    right_weight: int,
) -> np.ndarray | None:
    if left is None:
        return right
    if right is None:
        return left
    total = max(1, left_weight + right_weight)
    return ((left * left_weight) + (right * right_weight)) / float(total)


def _cosine_similarity(left: np.ndarray | None, right: np.ndarray | None) -> float:
    if left is None or right is None:
        return -1.0
    left_norm = float(np.linalg.norm(left))
    right_norm = float(np.linalg.norm(right))
    if left_norm == 0.0 or right_norm == 0.0:
        return -1.0
    return float(np.dot(left, right) / (left_norm * right_norm))


def _effective_smooth_for_scale(scale: str, smooth: int) -> int:
    if smooth <= 1:
        return 1
    scale_days = _scale_duration_days(scale)
    if scale_days is None:
        return smooth
    if scale_days <= SHORT_SCALE_MAX_DAYS:
        return 1
    if scale_days <= MID_SCALE_MAX_DAYS:
        return max(1, smooth - 1)
    return smooth


def _select_event_baseline(
    scores: pd.DataFrame,
    segments: pd.DataFrame,
    *,
    event: dict[str, object],
) -> tuple[pd.Timestamp, pd.Timestamp, pd.DataFrame] | None:
    start_segment_index = _baseline_anchor_segment_index(event)
    event_start = _timestamp_cell(cast(object, event["window_start"]))
    event_end = _timestamp_cell(cast(object, event["window_end"]))
    scale = str(event.get("scale", ""))
    event_min_support = max(1, int(event.get("min_support", 0)))
    event_duration = max(pd.Timedelta(days=1), event_end - event_start)
    scale_duration_days = _scale_duration_days(scale)
    scale_duration = (
        _scale_duration_timedelta(scale) if scale_duration_days is not None else event_duration
    )
    min_duration = max(
        pd.Timedelta(days=1),
        scale_duration * EVENT_BASELINE_MIN_SCALE_FRACTION,
        event_duration * EVENT_BASELINE_MIN_EVENT_FRACTION,
    )
    max_duration = max(
        min_duration,
        scale_duration * EVENT_BASELINE_MAX_SCALE_FRACTION,
        event_duration * EVENT_BASELINE_MAX_EVENT_FRACTION,
    )

    if start_segment_index <= 0 or start_segment_index >= len(segments):
        hinted = _hinted_event_baseline(
            scores,
            event=event,
            max_duration=max_duration,
            event_min_support=event_min_support,
        )
        if hinted is not None:
            return hinted
        return _fallback_baseline_before_event_start(
            scores,
            event_start=event_start,
            max_duration=max_duration,
            min_duration=min_duration,
            event_min_support=event_min_support,
        )

    calm_start_index = start_segment_index - 1
    if bool(segments.iloc[calm_start_index]["contains_alarm"]):
        hinted = _hinted_event_baseline(
            scores,
            event=event,
            max_duration=max_duration,
            event_min_support=event_min_support,
        )
        if hinted is not None:
            return hinted
        return _fallback_baseline_before_event_start(
            scores,
            event_start=event_start,
            max_duration=max_duration,
            min_duration=min_duration,
            event_min_support=event_min_support,
        )
    baseline_start = _timestamp_cell(cast(object, segments.iloc[calm_start_index]["segment_start"]))
    comparison_end = min(
        _timestamp_cell(cast(object, segments.iloc[calm_start_index]["segment_end"])),
        event_start,
    )
    for index in range(calm_start_index - 1, -1, -1):
        candidate = segments.iloc[index]
        if bool(candidate["contains_alarm"]):
            break
        baseline_start = _timestamp_cell(cast(object, candidate["segment_start"]))

    available_duration = comparison_end - baseline_start
    if available_duration <= pd.Timedelta(0):
        hinted = _hinted_event_baseline(
            scores,
            event=event,
            max_duration=max_duration,
            event_min_support=event_min_support,
        )
        if hinted is not None:
            return hinted
        return _fallback_baseline_before_event_start(
            scores,
            event_start=event_start,
            max_duration=max_duration,
            min_duration=min_duration,
            event_min_support=event_min_support,
        )

    primary = _baseline_rows_for_interval(
        scores,
        interval_start=baseline_start,
        interval_end=comparison_end,
        max_duration=max_duration,
        event_min_support=event_min_support,
    )
    if primary is not None:
        return primary

    hinted = _hinted_event_baseline(
        scores,
        event=event,
        max_duration=max_duration,
        event_min_support=event_min_support,
    )
    if hinted is not None:
        return hinted

    return _fallback_event_baseline(
        scores,
        segments,
        start_segment_index=start_segment_index,
        max_duration=max_duration,
        min_duration=min_duration,
        event_min_support=event_min_support,
    )


def _fallback_baseline_before_event_start(
    scores: pd.DataFrame,
    *,
    event_start: pd.Timestamp,
    max_duration: pd.Timedelta,
    min_duration: pd.Timedelta,
    event_min_support: int,
) -> tuple[pd.Timestamp, pd.Timestamp, pd.DataFrame] | None:
    prior_rows = _rows_strictly_before_interval(scores, end=event_start)
    if prior_rows.empty:
        return None
    earliest_start = pd.to_datetime(cast(pd.Series, prior_rows["window_start"])).min()
    selected_start = max(earliest_start, event_start - max_duration)
    if event_start - selected_start < min_duration and earliest_start < event_start:
        selected_start = earliest_start
    baseline_rows = _rows_overlapping_interval(
        prior_rows,
        start=selected_start,
        end=event_start,
    )
    if baseline_rows.empty:
        return None
    if _max_count(baseline_rows, fallback=0) < event_min_support:
        return None
    return selected_start, event_start, baseline_rows


def _hinted_event_baseline(
    scores: pd.DataFrame,
    *,
    event: dict[str, object],
    max_duration: pd.Timedelta,
    event_min_support: int,
) -> tuple[pd.Timestamp, pd.Timestamp, pd.DataFrame] | None:
    event_start = _timestamp_cell(cast(object, event["window_start"]))
    hint_start = cast(pd.Timestamp | None, event.get("_comparison_start_hint"))
    hint_end = cast(pd.Timestamp | None, event.get("_comparison_end_hint"))
    if hint_start is None or hint_end is None:
        return None
    interval_end = min(hint_end, event_start)
    if interval_end <= hint_start:
        return None
    return _baseline_rows_for_interval(
        scores,
        interval_start=hint_start,
        interval_end=interval_end,
        max_duration=max_duration,
        event_min_support=event_min_support,
    )


def _baseline_anchor_segment_index(event: dict[str, object]) -> int:
    alarm_indices = tuple(int(value) for value in cast(tuple[int, ...], event.get("_episode_alarm_indices", ())))
    if alarm_indices:
        return min(alarm_indices)
    return int(event.get("_segment_start_index", -1))


def _baseline_rows_for_interval(
    scores: pd.DataFrame,
    *,
    interval_start: pd.Timestamp,
    interval_end: pd.Timestamp,
    max_duration: pd.Timedelta,
    event_min_support: int,
) -> tuple[pd.Timestamp, pd.Timestamp, pd.DataFrame] | None:
    selected_start = max(interval_start, interval_end - max_duration)
    candidate_rows = _rows_overlapping_interval(
        scores,
        start=selected_start,
        end=interval_end,
    )
    if candidate_rows.empty:
        return None
    if selected_start <= interval_start:
        selected_start = pd.to_datetime(cast(pd.Series, candidate_rows["window_start"])).min()
    baseline_rows = _rows_overlapping_interval(
        scores,
        start=selected_start,
        end=interval_end,
    )
    if baseline_rows.empty:
        return None
    if _max_count(baseline_rows, fallback=0) < event_min_support:
        return None
    return selected_start, interval_end, baseline_rows


def _fallback_event_baseline(
    scores: pd.DataFrame,
    segments: pd.DataFrame,
    *,
    start_segment_index: int,
    max_duration: pd.Timedelta,
    min_duration: pd.Timedelta,
    event_min_support: int,
) -> tuple[pd.Timestamp, pd.Timestamp, pd.DataFrame] | None:
    fallback_end = _timestamp_cell(cast(object, segments.iloc[start_segment_index]["segment_start"]))
    prior_rows = _rows_strictly_before_interval(scores, end=fallback_end)
    if prior_rows.empty:
        return None
    earliest_start = pd.to_datetime(cast(pd.Series, prior_rows["window_start"])).min()
    selected_start = max(earliest_start, fallback_end - max_duration)
    if fallback_end - selected_start < min_duration and earliest_start < fallback_end:
        selected_start = earliest_start
    baseline_rows = _rows_overlapping_interval(
        prior_rows,
        start=selected_start,
        end=fallback_end,
    )
    if baseline_rows.empty:
        return None
    if _max_count(baseline_rows, fallback=0) < event_min_support:
        return None
    return selected_start, fallback_end, baseline_rows


def _rows_overlapping_interval(rows: pd.DataFrame, *, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    if rows.empty:
        return rows
    starts = pd.to_datetime(cast(pd.Series, rows["window_start"]))
    ends = pd.to_datetime(cast(pd.Series, rows["window_end"]))
    return cast(pd.DataFrame, rows[(starts < end) & (ends > start)])


def _rows_strictly_before_interval(rows: pd.DataFrame, *, end: pd.Timestamp) -> pd.DataFrame:
    if rows.empty:
        return rows
    row_ends = pd.to_datetime(cast(pd.Series, rows["window_end"]))
    return cast(pd.DataFrame, rows[row_ends <= end])


def _semantic_event_merge_gap_days(scale: str) -> float:
    scale_days = _scale_duration_days(scale)
    if scale_days is None:
        return SEMANTIC_EVENT_MERGE_MAX_GAP_DAYS
    return min(90.0, max(14.0, scale_days / 3.0))


def _scale_duration_timedelta(scale: str) -> pd.Timedelta:
    try:
        _label, delta = parse_window_spec(scale)
    except ValueError:
        return pd.Timedelta(days=30)
    return delta


def _scale_duration_days(scale: str) -> float | None:
    try:
        _label, delta = parse_window_spec(scale)
    except ValueError:
        return None
    return max(1.0, delta / pd.Timedelta(days=1))


def _multiscale_episode_ranges(segments: pd.DataFrame) -> list[tuple[int, int, list[int]]]:
    if segments.empty:
        return []
    ordered = segments.sort_values("segment_id").reset_index(drop=True)
    alarm_indices = [
        index for index in range(len(ordered)) if bool(ordered.iloc[index]["contains_alarm"])
    ]
    seed_order = sorted(
        alarm_indices,
        key=lambda index: (
            -_float_cell(cast(object, ordered.iloc[index].get("prominence_area", 0.0))),
            index,
        ),
    )
    consumed: set[int] = set()
    episodes: list[tuple[int, int, list[int]]] = []
    for seed_index in seed_order:
        if seed_index in consumed:
            continue
        start_index = seed_index
        end_index = seed_index
        alarm_members = {seed_index}
        bridge_used_left = False
        bridge_used_right = False
        while True:
            expanded = False
            left = _expand_episode_side(
                ordered,
                start_index=start_index,
                end_index=end_index,
                alarm_indices=alarm_members,
                direction=-1,
                bridge_used=bridge_used_left,
            )
            if left is not None:
                start_index, end_index, alarm_members, bridge_added = left
                bridge_used_left = bridge_used_left or bridge_added
                expanded = True
            right = _expand_episode_side(
                ordered,
                start_index=start_index,
                end_index=end_index,
                alarm_indices=alarm_members,
                direction=1,
                bridge_used=bridge_used_right,
            )
            if right is not None:
                start_index, end_index, alarm_members, bridge_added = right
                bridge_used_right = bridge_used_right or bridge_added
                expanded = True
            if not expanded:
                break
        consumed.update(alarm_members)
        episodes.append((start_index, end_index, sorted(alarm_members)))
    return _coalesce_overlapping_episodes(
        ordered,
        sorted(episodes, key=lambda episode: episode[0]),
    )


def _coalesce_overlapping_episodes(
    _segments: pd.DataFrame,
    episodes: list[tuple[int, int, list[int]]],
) -> list[tuple[int, int, list[int]]]:
    if not episodes:
        return []
    merged: list[tuple[int, int, list[int]]] = [episodes[0]]
    for start_index, end_index, alarm_indices in episodes[1:]:
        previous_start, previous_end, previous_alarms = merged[-1]
        if start_index <= previous_end:
            combined_alarms = sorted(set(previous_alarms).union(alarm_indices))
            overlap = set(range(start_index, previous_end + 1))
            if not overlap.intersection(combined_alarms):
                merged.append((start_index, end_index, alarm_indices))
                continue
            merged[-1] = (
                previous_start,
                max(previous_end, end_index),
                combined_alarms,
            )
            continue
        merged.append((start_index, end_index, alarm_indices))
    return merged


def _expand_episode_side(
    segments: pd.DataFrame,
    *,
    start_index: int,
    end_index: int,
    alarm_indices: set[int],
    direction: int,
    bridge_used: bool,
) -> tuple[int, int, set[int], bool] | None:
    candidate = start_index - 1 if direction < 0 else end_index + 1
    if candidate < 0 or candidate >= len(segments):
        return None
    proposal = _episode_thresholds(
        segments,
        start_index=min(start_index, candidate),
        end_index=max(end_index, candidate),
        alarm_indices=alarm_indices,
        direction=direction,
    )
    if proposal is not None:
        _baseline_index, floor, _bridge_floor = proposal
        candidate_mean = _float_cell(cast(object, segments.iloc[candidate]["score_mean"]))
        candidate_is_alarm = bool(segments.iloc[candidate]["contains_alarm"])
        if candidate_mean >= floor:
            if candidate_is_alarm and not _adjacent_to_alarm(candidate, alarm_indices):
                return None
            if not candidate_is_alarm and not _adjacent_to_alarm(candidate, alarm_indices):
                return None
            updated = set(alarm_indices)
            if candidate_is_alarm:
                updated.add(candidate)
            return (
                min(start_index, candidate),
                max(end_index, candidate),
                updated,
                False,
            )

    if bridge_used:
        return None
    bridge = candidate - 1 if direction < 0 else candidate + 1
    if bridge < 0 or bridge >= len(segments):
        return None
    bridge_is_alarm = bool(segments.iloc[bridge]["contains_alarm"])
    if bridge_is_alarm:
        return None
    proposed_start = min(start_index, candidate, bridge)
    proposed_end = max(end_index, candidate, bridge)
    updated = set(alarm_indices)
    proposal = _episode_thresholds(
        segments,
        start_index=proposed_start,
        end_index=proposed_end,
        alarm_indices=updated,
        direction=direction,
    )
    if proposal is None:
        return None
    _baseline_index, floor, bridge_floor = proposal
    candidate_mean = _float_cell(cast(object, segments.iloc[candidate]["score_mean"]))
    bridge_mean = _float_cell(cast(object, segments.iloc[bridge]["score_mean"]))
    if (
        candidate_mean >= bridge_floor
        and (bool(segments.iloc[bridge]["contains_alarm"]) or bridge_mean >= floor)
    ):
        return (proposed_start, proposed_end, updated, True)
    return None


def _adjacent_to_alarm(index: int, alarm_indices: set[int]) -> bool:
    return index - 1 in alarm_indices or index + 1 in alarm_indices


def _episode_thresholds(
    segments: pd.DataFrame,
    *,
    start_index: int,
    end_index: int,
    alarm_indices: set[int],
    direction: int,
) -> tuple[int, float, float] | None:
    baseline_index = _episode_baseline_index(segments, start_index)
    if baseline_index is None or not alarm_indices:
        return None
    baseline_mean = _float_cell(cast(object, segments.iloc[baseline_index]["score_mean"]))
    frontier_alarm_index = (
        min(alarm_indices)
        if direction < 0
        else max(alarm_indices)
    )
    peak_mean = _float_cell(cast(object, segments.iloc[frontier_alarm_index]["score_mean"]))
    peak_lift = peak_mean - baseline_mean
    if peak_lift <= 0.0:
        return None
    return (
        baseline_index,
        baseline_mean + (EPISODE_EXPAND_RATIO * peak_lift),
        baseline_mean + (EPISODE_BRIDGE_RATIO * peak_lift),
    )


def _episode_baseline_index(segments: pd.DataFrame, start_index: int) -> int | None:
    for index in range(start_index - 1, -1, -1):
        if not bool(segments.iloc[index]["contains_alarm"]):
            return index
    return start_index - 1 if start_index > 0 else None


def _period_event_score(
    rows: pd.DataFrame,
    segment: pd.Series,
    *,
    event_stat: str,
) -> float:
    if rows.empty:
        return _segment_event_score(segment, event_stat=event_stat)
    score_column = cast(pd.Series, rows["weighted_score"])
    if event_stat == "mean":
        return float(score_column.mean())
    if event_stat == "median":
        return float(score_column.median())
    return float(score_column.max())


def _coarse_score_region_ranges(scores: pd.DataFrame) -> list[tuple[int, int]]:
    if scores.empty:
        return []
    smoothed = _coarse_region_signal(scores)
    baseline = float(np.median(smoothed))
    mad = max(float(np.median(np.abs(smoothed - baseline))), 1e-8)
    threshold = baseline + (COARSE_REGION_THRESHOLD_MAD * mad)
    active = smoothed >= threshold
    if not bool(np.any(active)):
        return []
    scale = str(scores.iloc[0].get("scale", ""))
    scale_duration = _scale_duration_timedelta(scale)
    active = _bridge_short_score_gaps(
        scores,
        active,
        max_gap=scale_duration * COARSE_REGION_MAX_GAP_SCALE_FRACTION,
    )
    active = _drop_tiny_score_runs(
        scores,
        smoothed,
        active,
        threshold=threshold,
        baseline=baseline,
        min_duration=scale_duration * COARSE_REGION_MIN_DURATION_SCALE_FRACTION,
    )
    if not bool(np.any(active)):
        return []
    shoulder_threshold = baseline + (COARSE_REGION_EDGE_RATIO * (threshold - baseline))
    return _expand_score_regions(
        scores,
        smoothed,
        active,
        shoulder_threshold=shoulder_threshold,
    )


def _coarse_region_signal(scores: pd.DataFrame) -> np.ndarray:
    weighted = cast(pd.Series, scores["weighted_score"]).astype(float)
    scale = str(scores.iloc[0].get("scale", "")) if not scores.empty else ""
    scale_days = _scale_duration_days(scale)
    window = 1
    if scale_days is not None and scale_days > SHORT_SCALE_MAX_DAYS:
        window = 3
    if scale_days is not None and scale_days > MID_SCALE_MAX_DAYS:
        window = 5
    if window <= 1:
        return weighted.to_numpy()
    return (
        weighted.rolling(window=window, min_periods=1, center=True).mean().astype(float).to_numpy()
    )


def _bridge_short_score_gaps(
    scores: pd.DataFrame,
    active: np.ndarray,
    *,
    max_gap: pd.Timedelta,
) -> np.ndarray:
    bridged = active.copy()
    for value, start, end in _boolean_runs(active):
        if value or start == 0 or end == len(active):
            continue
        if not active[start - 1] or not active[end]:
            continue
        gap_start = _timestamp_cell(cast(object, scores.iloc[start]["window_start"]))
        gap_end = _timestamp_cell(cast(object, scores.iloc[end - 1]["window_end"]))
        if gap_end - gap_start <= max_gap:
            bridged[start:end] = True
    return bridged


def _drop_tiny_score_runs(
    scores: pd.DataFrame,
    smoothed: np.ndarray,
    active: np.ndarray,
    *,
    threshold: float,
    baseline: float,
    min_duration: pd.Timedelta,
) -> np.ndarray:
    kept = active.copy()
    strong_peak_threshold = threshold + (
        COARSE_REGION_SPLIT_PEAK_MARGIN_MAD * max(threshold - baseline, 0.0)
    )
    for value, start, end in _boolean_runs(active):
        if not value:
            continue
        run_start = _timestamp_cell(cast(object, scores.iloc[start]["window_start"]))
        run_end = _timestamp_cell(cast(object, scores.iloc[end - 1]["window_end"]))
        duration = run_end - run_start
        run_peak = float(np.max(smoothed[start:end]))
        if duration >= min_duration or run_peak >= strong_peak_threshold or (end - start) >= 2:
            continue
        kept[start:end] = False
    return kept


def _expand_score_regions(
    scores: pd.DataFrame,
    smoothed: np.ndarray,
    active: np.ndarray,
    *,
    shoulder_threshold: float,
) -> list[tuple[int, int]]:
    regions: list[tuple[int, int]] = []
    for value, start, end in _boolean_runs(active):
        if not value:
            continue
        region_start = start
        region_end = end - 1
        while region_start > 0 and smoothed[region_start - 1] >= shoulder_threshold:
            region_start -= 1
        while region_end + 1 < len(smoothed) and smoothed[region_end + 1] >= shoulder_threshold:
            region_end += 1
        if regions and region_start <= regions[-1][1]:
            previous_start, previous_end = regions[-1]
            regions[-1] = (previous_start, max(previous_end, region_end))
            continue
        regions.append((region_start, region_end))
    return regions


def _split_multipeak_score_regions(
    scores: pd.DataFrame,
    segments: pd.DataFrame,
    regions: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    smoothed = _coarse_region_signal(scores)
    baseline = float(np.median(smoothed)) if len(smoothed) else 0.0
    mad = max(float(np.median(np.abs(smoothed - baseline))) if len(smoothed) else 0.0, 1e-8)
    threshold = baseline + (COARSE_REGION_THRESHOLD_MAD * mad)
    split_regions: list[tuple[int, int]] = []
    for start, end in regions:
        split_regions.extend(
            _split_single_score_region(
                segments,
                smoothed,
                start=start,
                end=end,
                baseline=baseline,
                threshold=threshold,
            )
        )
    return split_regions


def _split_single_score_region(
    segments: pd.DataFrame,
    signal: np.ndarray,
    *,
    start: int,
    end: int,
    baseline: float,
    threshold: float,
) -> list[tuple[int, int]]:
    if end - start < 3:
        return [(start, end)]
    region_floor = _region_local_floor(signal, start=start, end=end)
    region_excess = np.maximum(signal[start : end + 1] - region_floor, 0.0)
    peak_candidates = _region_peak_candidates(
        signal,
        start=start,
        end=end,
        threshold=threshold,
        region_floor=region_floor,
    )
    if len(peak_candidates) < 2:
        return [(start, end)]
    split_points: list[int] = []
    for (left_peak, _), (right_peak, _) in zip(peak_candidates, peak_candidates[1:]):
        valley_index = left_peak + int(np.argmin(signal[left_peak : right_peak + 1]))
        valley_excess = float(region_excess[valley_index - start])
        smaller_peak_excess = min(
            float(region_excess[left_peak - start]),
            float(region_excess[right_peak - start]),
        )
        valley_limit = COARSE_REGION_SPLIT_VALLEY_RATIO * max(smaller_peak_excess, 1e-8)
        if valley_excess > valley_limit:
            continue
        split_points.append(valley_index)
    if not split_points:
        return [(start, end)]
    ranges: list[tuple[int, int]] = []
    current_start = start
    for split_point in split_points:
        left_end = max(current_start, split_point - 1)
        if left_end >= current_start:
            ranges.append((current_start, left_end))
        current_start = split_point
    if current_start <= end:
        ranges.append((current_start, end))
    return [region for region in ranges if region[1] >= region[0]]


def _region_local_floor(
    signal: np.ndarray,
    *,
    start: int,
    end: int,
) -> np.ndarray:
    region_signal = pd.Series(signal[start : end + 1], dtype=float)
    window = min(max(3, (len(region_signal) // 3) | 1), 9)
    return (
        region_signal.rolling(window=window, min_periods=1, center=True)
        .quantile(0.35)
        .astype(float)
        .to_numpy()
    )


def _region_peak_candidates(
    signal: np.ndarray,
    *,
    start: int,
    end: int,
    threshold: float,
    region_floor: np.ndarray | None = None,
) -> list[tuple[int, float]]:
    region_signal = signal[start : end + 1]
    if len(region_signal) == 0:
        return []
    if region_floor is None:
        region_floor = _region_local_floor(signal, start=start, end=end)
    region_excess = np.maximum(region_signal - region_floor, 0.0)
    baseline = float(np.median(region_signal))
    region_peak = float(np.max(region_signal))
    region_mad = max(float(np.median(np.abs(region_signal - baseline))), 1e-8)
    prominence_floor = max(
        COARSE_REGION_FIND_PEAKS_PROMINENCE_MAD * region_mad,
        COARSE_REGION_FIND_PEAKS_PROMINENCE_LIFT_RATIO * max(region_peak - baseline, 0.0),
        1e-8,
    )
    min_distance = max(1, len(region_signal) // 6)
    peaks, properties = find_peaks(
        region_excess,
        prominence=prominence_floor,
        distance=min_distance,
        width=1,
        plateau_size=1,
    )
    results = [
        (start + int(index), float(prominence))
        for index, prominence in zip(peaks.tolist(), properties.get("prominences", []))
    ]
    if results:
        return results
    dominant_index = int(np.argmax(region_signal))
    if float(region_signal[dominant_index]) >= threshold:
        return [(start + dominant_index, float(region_excess[dominant_index]))]
    return []


def _local_region_split_supported_by_segments(segments: pd.DataFrame, *, split_row: int) -> bool:
    ordered_segments = segments.sort_values("segment_id").reset_index(drop=True)
    left = cast(
        pd.DataFrame,
        ordered_segments[cast(pd.Series, ordered_segments["row_end"]).astype(int) <= split_row],
    )
    right = cast(
        pd.DataFrame,
        ordered_segments[cast(pd.Series, ordered_segments["row_start"]).astype(int) >= split_row],
    )
    if left.empty or right.empty:
        return False
    return bool(cast(pd.Series, left["contains_alarm"]).any()) and bool(
        cast(pd.Series, right["contains_alarm"]).any()
    )


def _boolean_runs(values: np.ndarray) -> list[tuple[bool, int, int]]:
    if len(values) == 0:
        return []
    runs: list[tuple[bool, int, int]] = []
    start = 0
    current = bool(values[0])
    for index in range(1, len(values)):
        value = bool(values[index])
        if value == current:
            continue
        runs.append((current, start, index))
        start = index
        current = value
    runs.append((current, start, len(values)))
    return runs


def _supporting_segments_for_region(
    segments: pd.DataFrame,
    *,
    row_start: int,
    row_end: int,
) -> tuple[pd.DataFrame, list[int], list[int]]:
    overlap_mask = (
        cast(pd.Series, segments["row_end"]).astype(int).gt(row_start)
        & cast(pd.Series, segments["row_start"]).astype(int).le(row_end)
    )
    support_segments = cast(pd.DataFrame, segments[overlap_mask]).copy()
    if support_segments.empty:
        return support_segments, [], []
    support_indices = support_segments.index.astype(int).tolist()
    alarm_indices = [
        index for index in support_indices if bool(segments.iloc[index]["contains_alarm"])
    ]
    return support_segments.reset_index(drop=True), support_indices, alarm_indices


def _refine_region_boundaries(
    *,
    current_rows: pd.DataFrame,
    support_segments: pd.DataFrame,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    row_start = _timestamp_cell(cast(object, current_rows.iloc[0]["window_start"]))
    row_end = _timestamp_cell(cast(object, current_rows.iloc[-1]["window_end"]))
    return row_start, row_end


def _max_count(rows: pd.DataFrame, *, fallback: int, column: str = "right_count") -> int:
    if rows.empty:
        return fallback
    return int(cast(pd.Series, rows[column]).max())


def _segment_event_score(row: pd.Series, *, event_stat: str) -> float:
    if event_stat == "mean":
        return _float_cell(cast(object, row["score_mean"]))
    if event_stat == "median":
        return _float_cell(cast(object, row["score_median"]))
    return _float_cell(cast(object, row["score_max"]))


def _episode_pelt_support_score(
    *,
    segment_slice: pd.DataFrame,
    alarm_indices: list[int],
) -> float:
    total_segments = max(1, len(segment_slice))
    alarm_fraction = len(alarm_indices) / float(total_segments)
    durations = (
        pd.to_datetime(cast(pd.Series, segment_slice["segment_end"]))
        - pd.to_datetime(cast(pd.Series, segment_slice["segment_start"]))
    ).dt.total_seconds() / 86400.0
    references = cast(pd.Series, segment_slice.get("reference", pd.Series([0.0] * len(segment_slice)))).fillna(0.0).astype(float)
    means = cast(pd.Series, segment_slice["score_mean"]).astype(float)
    episode_lift_area = float(np.maximum(means.to_numpy() - references.to_numpy(), 0.0).dot(np.maximum(durations.to_numpy(), 1.0)))
    alarm_area = float(
        cast(pd.Series, segment_slice.get("prominence_area", pd.Series([0.0] * len(segment_slice))))
        .fillna(0.0)
        .astype(float)
        .sum()
    )
    concentration = 0.0 if episode_lift_area <= 0.0 else min(1.0, alarm_area / episode_lift_area)
    edge_bonus = 0.1 if bool(segment_slice.iloc[0]["contains_alarm"]) and bool(segment_slice.iloc[-1]["contains_alarm"]) else 0.0
    return min(1.0, (0.6 * alarm_fraction) + (0.3 * concentration) + edge_bonus)


def _float_cell(value: object) -> float:
    if isinstance(value, Real):
        return float(value)
    return float(str(value))


def _int_cell(value: object) -> int:
    if isinstance(value, Real):
        return int(float(value))
    return int(str(value))


def _timestamp_cell(value: object) -> pd.Timestamp:
    return cast(pd.Timestamp, pd.Timestamp(str(value)))
