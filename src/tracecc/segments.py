"""Timeline segmentation for drift-event reports."""

from __future__ import annotations

from numbers import Real
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

from tracecc.sketch import DRIFT_COLUMNS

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
    "anchor_start",
    "anchor_end",
    "evidence_start",
    "evidence_end",
    "support_start",
    "support_end",
    "comparison_anchor_start",
    "comparison_anchor_end",
    "evidence_mode",
    "source_window_count",
    "source_score_max",
    "source_score_median",
    "source_score_mean",
    "source_score_prominence",
    "source_prominence_area",
]

EPISODE_EXPAND_RATIO = 0.10
EPISODE_BRIDGE_RATIO = 0.10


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
    event_onset_ratio: float | None = None,
    evidence_mode: str = "anchor",
    multiscale: bool = False,
    prominence_fraction: float = 0.10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Segment per-concept drift score timelines and return segments plus event rows."""
    if min_size <= 0:
        raise ValueError("min_size must be positive")
    if jump <= 0:
        raise ValueError("jump must be positive")
    if smooth <= 0:
        raise ValueError("smooth must be positive")
    if n_bkps is not None and n_bkps < 0:
        raise ValueError("n_bkps must be non-negative")
    if algorithm not in {"pelt", "binseg"}:
        raise ValueError("algorithm must be 'pelt' or 'binseg'")
    if event_stat not in {"max", "mean", "median"}:
        raise ValueError("event_stat must be 'max', 'mean', or 'median'")
    if event_onset_ratio is not None and event_onset_ratio < 0.0:
        raise ValueError("event_onset_ratio must be non-negative")
    if evidence_mode not in {"anchor", "alarm-anchors", "peak-day", "peak-row"}:
        raise ValueError(
            "evidence_mode must be 'anchor', 'alarm-anchors', 'peak-day', or 'peak-row'"
        )
    if prominence_fraction < 0.0:
        raise ValueError("prominence_fraction must be non-negative")

    frame = _normalize_scores(scores)
    if concept_id is not None:
        frame = cast(pd.DataFrame, frame[frame["concept_id"].astype(str).eq(str(concept_id))])
    if frame.empty:
        return (
            pd.DataFrame(columns=SEGMENT_COLUMNS),
            pd.DataFrame(columns=[*DRIFT_COLUMNS, *SEGMENT_EVENT_EXTRA_COLUMNS]),
        )

    segment_frames: list[pd.DataFrame] = []
    event_rows: list[dict[str, object]] = []
    for concept_value, concept_scores in frame.groupby("concept_id", sort=True):
        if multiscale:
            ordered, signal = _multiscale_concept_timeline(concept_scores)
        else:
            ordered = concept_scores.sort_values(["window_start", "window_end"]).reset_index(
                drop=True
            )
            signal = None
        if ordered.empty:
            continue
        segments = _segment_concept_scores(
            ordered,
            model=model,
            algorithm=algorithm,
            penalty=penalty,
            n_bkps=n_bkps,
            min_size=min_size,
            jump=jump,
            smooth=smooth,
            signal=signal,
            prominence_fraction=prominence_fraction,
        )
        if segments.empty:
            continue
        segment_frames.append(segments)
        event_rows.extend(
            _event_rows_from_segments(
                str(concept_value),
                ordered,
                segments,
                event_stat=event_stat,
                event_onset_ratio=event_onset_ratio,
                evidence_mode=evidence_mode,
                multiscale=multiscale,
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
    return segment_result, event_result


def write_segment_outputs(
    *,
    segments: pd.DataFrame,
    events: pd.DataFrame,
    out_dir: Path,
) -> None:
    """Write segment and event-score outputs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    segments.to_csv(out_dir / "segments.csv", index=False)
    segments.to_parquet(out_dir / "segments.parquet", index=False)
    events.to_csv(out_dir / "event_scores.csv", index=False)
    events.to_parquet(out_dir / "event_scores.parquet", index=False)


def _normalize_scores(scores: pd.DataFrame) -> pd.DataFrame:
    if "min_support" not in scores.columns:
        scores = scores.copy()
        scores["min_support"] = 0
    required = set(DRIFT_COLUMNS)
    missing = required.difference(scores.columns)
    if missing:
        missing_text = ", ".join(sorted(missing))
        raise ValueError(f"missing score columns: {missing_text}")
    frame = scores.loc[:, DRIFT_COLUMNS].copy()
    frame["concept_id"] = frame["concept_id"].astype(str)
    frame["method"] = frame["method"].astype(str)
    for column in ["window_start", "window_end", "comparison_start", "comparison_end"]:
        frame[column] = pd.to_datetime(frame[column])
    frame["score"] = frame["score"].astype(float)
    frame["left_count"] = frame["left_count"].astype(int)
    frame["right_count"] = frame["right_count"].astype(int)
    frame["min_support"] = frame["min_support"].fillna(0).astype(int)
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
) -> pd.DataFrame:
    score_column = cast(pd.Series, scores["score"])
    breakpoints = _ruptures_breakpoints(
        _signal(score_column, smooth=smooth) if signal is None else _smooth_signal(signal, smooth),
        model=model,
        algorithm=algorithm,
        penalty=penalty,
        n_bkps=n_bkps,
        min_size=min_size,
        jump=jump,
    )
    bounds = _breakpoint_bounds(len(scores), breakpoints)
    rows: list[dict[str, object]] = []
    for segment_id, (start_index, end_index) in enumerate(bounds):
        segment_scores = scores.iloc[start_index:end_index]
        if segment_scores.empty:
            continue
        next_start = (
            cast(pd.Timestamp, scores.iloc[end_index]["window_start"])
            if end_index < len(scores)
            else cast(pd.Timestamp, segment_scores["window_end"].max())
        )
        score_series = cast(pd.Series, segment_scores["score"])
        rows.append(
            {
                "concept_id": str(segment_scores.iloc[0]["concept_id"]),
                "segment_id": segment_id,
                "segment_start": cast(pd.Timestamp, segment_scores.iloc[0]["window_start"]),
                "segment_end": next_start,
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


def _signal(scores: pd.Series, *, smooth: int) -> np.ndarray:
    values = scores.astype(float)
    if smooth > 1:
        values = values.rolling(smooth, center=True, min_periods=1).median()
    return values.to_numpy(dtype=float).reshape(-1, 1)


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
        previous_mean = float(means.iloc[index - 1])
        current_mean = float(means.iloc[index])
        neighbor_floor = reference
        prominence = current_mean - neighbor_floor
        prominences[index] = max(0.0, prominence)
        prominence_areas[index] = prominences[index] * max(1.0, float(time_days.iloc[index]))
        contains_alarm[index] = current_mean > previous_mean and (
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
                "_onset_start": cast(pd.Timestamp, anchor_rows["_raw_window_start"].max()),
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


def _multiscale_anchor_values(scores: pd.DataFrame) -> pd.Series:
    window_start = pd.to_datetime(cast(pd.Series, scores["window_start"]))
    if "method" not in scores.columns or "comparison_start" not in scores.columns:
        return window_start
    methods = cast(pd.Series, scores["method"]).astype(str)
    adjacent = methods.str.endswith("_adjacent")
    window_end = pd.to_datetime(cast(pd.Series, scores["window_end"]))
    comparison_start = pd.to_datetime(cast(pd.Series, scores["comparison_start"]))
    transition_midpoint = window_end + ((comparison_start - window_end) / 2)
    return cast(pd.Series, window_start.mask(adjacent, transition_midpoint))

def _smooth_signal(signal: np.ndarray, smooth: int) -> np.ndarray:
    if smooth <= 1:
        return signal
    return (
        pd.DataFrame(signal)
        .rolling(smooth, center=True, min_periods=1)
        .median()
        .to_numpy(dtype=float)
    )


def _ruptures_breakpoints(
    signal: np.ndarray,
    *,
    model: str,
    algorithm: str,
    penalty: float | None,
    n_bkps: int | None,
    min_size: int,
    jump: int,
) -> list[int]:
    n_points = int(signal.shape[0])
    if n_points == 0:
        return []
    if n_points < max(2, min_size * 2):
        return [n_points]

    import ruptures as rpt

    if n_bkps is not None:
        max_bkps = max(0, (n_points // min_size) - 1)
        requested_bkps = min(n_bkps, max_bkps)
        if requested_bkps == 0:
            return [n_points]
        estimator = rpt.Binseg(model=model, min_size=min_size, jump=jump).fit(signal)
        return cast(list[int], estimator.predict(n_bkps=requested_bkps))

    effective_penalty = _default_penalty(signal) if penalty is None else penalty
    estimator = rpt.Pelt(model=model, min_size=min_size, jump=jump).fit(signal)
    return estimator.predict(pen=effective_penalty)


def _default_penalty(signal: np.ndarray) -> float:
    variance = float(np.var(signal))
    n_points = max(int(signal.shape[0]), 2)
    return max(1e-8, np.log(n_points) * max(variance, 1e-8))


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
    event_onset_ratio: float | None,
    evidence_mode: str,
    multiscale: bool,
) -> list[dict[str, object]]:
    if multiscale:
        return _multiscale_event_rows_from_segments(
            concept_id,
            scores,
            segments,
            event_stat=event_stat,
            evidence_mode=evidence_mode,
        )
    rows: list[dict[str, object]] = []
    ordered_segments = segments.sort_values("segment_id").reset_index(drop=True)
    for index in range(1, len(ordered_segments)):
        current = ordered_segments.iloc[index]
        if not bool(current["contains_alarm"]):
            continue
        baseline = ordered_segments.iloc[index - 1]
        event_start_index = _expanded_event_start_index(
            scores,
            current,
            previous=baseline,
            event_onset_ratio=event_onset_ratio,
        )
        baseline_rows = scores.iloc[int(baseline["row_start"]) : event_start_index]
        event_rows = scores.iloc[event_start_index : int(current["row_end"])]
        anchor_start = _timestamp_cell(cast(object, scores.iloc[event_start_index]["window_start"]))
        anchor_end = _timestamp_cell(cast(object, current["segment_end"]))
        comparison_anchor_start = _timestamp_cell(cast(object, baseline["segment_start"]))
        comparison_anchor_end = anchor_start
        evidence_start, evidence_end = _event_evidence_interval(
            event_rows,
            current,
            anchor_start=anchor_start,
            anchor_end=anchor_end,
            mode=evidence_mode,
        )
        support_start = _min_timestamp(event_rows, "window_start")
        support_end = _max_timestamp(event_rows, "window_end")
        score_series = cast(pd.Series, event_rows["score"]).astype(float)
        rows.append(
            {
                "concept_id": concept_id,
                "window_start": evidence_start,
                "window_end": evidence_end,
                "comparison_start": comparison_anchor_start,
                "comparison_end": comparison_anchor_end,
                "score": _period_event_score(event_rows, current, event_stat=event_stat),
                "left_count": _max_count(baseline_rows, fallback=int(baseline["right_count_max"])),
                "right_count": _max_count(event_rows, fallback=int(current["right_count_max"])),
                "min_support": _max_count(event_rows, fallback=0, column="min_support"),
                "method": "ruptures_score_segment",
                "anchor_start": anchor_start,
                "anchor_end": anchor_end,
                "evidence_start": evidence_start,
                "evidence_end": evidence_end,
                "support_start": support_start,
                "support_end": support_end,
                "comparison_anchor_start": comparison_anchor_start,
                "comparison_anchor_end": comparison_anchor_end,
                "evidence_mode": evidence_mode,
                "source_window_count": len(event_rows),
                "source_score_max": float(score_series.max()),
                "source_score_median": float(score_series.median()),
                "source_score_mean": float(score_series.mean()),
                "source_score_prominence": _float_cell(
                    cast(object, current.get("score_prominence", np.nan))
                ),
                "source_prominence_area": _float_cell(
                    cast(object, current.get("prominence_area", np.nan))
                ),
            }
        )
    return rows


def _multiscale_event_rows_from_segments(
    concept_id: str,
    scores: pd.DataFrame,
    segments: pd.DataFrame,
    *,
    event_stat: str,
    evidence_mode: str,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    ordered_segments = segments.sort_values("segment_id").reset_index(drop=True)
    for start_index, end_index, alarm_indices in _multiscale_episode_ranges(ordered_segments):
        baseline_index = _episode_baseline_index(ordered_segments, start_index)
        if baseline_index is None:
            continue
        baseline = ordered_segments.iloc[baseline_index]
        start_segment = ordered_segments.iloc[start_index]
        end_segment = ordered_segments.iloc[end_index]
        event_start_row = _int_cell(cast(object, start_segment["row_start"]))
        event_end_row = _int_cell(cast(object, end_segment["row_end"]))
        baseline_rows = scores.iloc[
            _int_cell(cast(object, baseline["row_start"])) : event_start_row
        ]
        event_rows = scores.iloc[event_start_row:event_end_row]
        start_row = scores.iloc[event_start_row]
        transition_start = _timestamp_cell(cast(object, start_row["window_start"]))
        anchor_start = _timestamp_cell(
            cast(object, start_row.get("_onset_start", start_row["window_start"]))
        )
        anchor_end = _timestamp_cell(cast(object, end_segment["segment_end"]))
        comparison_anchor_start = _timestamp_cell(cast(object, baseline["segment_start"]))
        comparison_anchor_end = transition_start
        evidence_start, evidence_end = _event_evidence_interval(
            event_rows,
            ordered_segments.iloc[alarm_indices[0]],
            anchor_start=anchor_start,
            anchor_end=anchor_end,
            mode=evidence_mode,
        )
        support_start = _timestamp_cell(
            cast(
                object,
                cast(pd.Series, event_rows.get("_support_start", event_rows["window_start"])).min(),
            )
        )
        support_end = _max_timestamp(event_rows, "window_end")
        score_series = cast(pd.Series, event_rows["score"]).astype(float)
        alarm_segments = ordered_segments.iloc[alarm_indices]
        rows.append(
            {
                "concept_id": concept_id,
                "window_start": evidence_start,
                "window_end": evidence_end,
                "comparison_start": comparison_anchor_start,
                "comparison_end": comparison_anchor_end,
                "score": _period_event_score(
                    event_rows,
                    ordered_segments.iloc[alarm_indices[0]],
                    event_stat=event_stat,
                ),
                "left_count": _max_count(baseline_rows, fallback=int(baseline["right_count_max"])),
                "right_count": _max_count(event_rows, fallback=int(end_segment["right_count_max"])),
                "min_support": _max_count(event_rows, fallback=0, column="min_support"),
                "method": "ruptures_score_segment",
                "anchor_start": anchor_start,
                "anchor_end": anchor_end,
                "evidence_start": evidence_start,
                "evidence_end": evidence_end,
                "support_start": support_start,
                "support_end": support_end,
                "comparison_anchor_start": comparison_anchor_start,
                "comparison_anchor_end": comparison_anchor_end,
                "evidence_mode": evidence_mode,
                "source_window_count": len(event_rows),
                "source_score_max": float(score_series.max()),
                "source_score_median": float(score_series.median()),
                "source_score_mean": float(score_series.mean()),
                "source_score_prominence": float(
                    cast(pd.Series, alarm_segments["score_prominence"]).astype(float).max()
                ),
                "source_prominence_area": float(
                    cast(pd.Series, alarm_segments["prominence_area"]).astype(float).max()
                ),
            }
        )
    return rows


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
        while True:
            expanded = False
            left = _expand_episode_side(
                ordered,
                start_index=start_index,
                end_index=end_index,
                alarm_indices=alarm_members,
                direction=-1,
            )
            if left is not None:
                start_index, end_index, alarm_members = left
                expanded = True
            right = _expand_episode_side(
                ordered,
                start_index=start_index,
                end_index=end_index,
                alarm_indices=alarm_members,
                direction=1,
            )
            if right is not None:
                start_index, end_index, alarm_members = right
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
) -> tuple[int, int, set[int]] | None:
    candidate = start_index - 1 if direction < 0 else end_index + 1
    if candidate < 0 or candidate >= len(segments):
        return None
    proposal = _episode_thresholds(
        segments,
        start_index=min(start_index, candidate),
        end_index=max(end_index, candidate),
        alarm_indices=alarm_indices,
    )
    if proposal is not None:
        _baseline_index, floor, _bridge_floor = proposal
        candidate_mean = _float_cell(cast(object, segments.iloc[candidate]["score_mean"]))
        if candidate_mean >= floor:
            candidate_is_alarm = bool(segments.iloc[candidate]["contains_alarm"])
            if candidate_is_alarm and not _adjacent_to_alarm(candidate, alarm_indices):
                return None
            updated = set(alarm_indices)
            if candidate_is_alarm:
                updated.add(candidate)
            return (
                min(start_index, candidate),
                max(end_index, candidate),
                updated,
            )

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
        return (proposed_start, proposed_end, updated)
    return None


def _adjacent_to_alarm(index: int, alarm_indices: set[int]) -> bool:
    return index - 1 in alarm_indices or index + 1 in alarm_indices


def _episode_thresholds(
    segments: pd.DataFrame,
    *,
    start_index: int,
    end_index: int,
    alarm_indices: set[int],
) -> tuple[int, float, float] | None:
    baseline_index = _episode_baseline_index(segments, start_index)
    if baseline_index is None or not alarm_indices:
        return None
    baseline_mean = _float_cell(cast(object, segments.iloc[baseline_index]["score_mean"]))
    peak_mean = max(
        _float_cell(cast(object, segments.iloc[index]["score_mean"]))
        for index in alarm_indices
        if start_index <= index <= end_index
    )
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


def _event_evidence_interval(
    rows: pd.DataFrame,
    segment: pd.Series,
    *,
    anchor_start: pd.Timestamp,
    anchor_end: pd.Timestamp,
    mode: str,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    if rows.empty:
        return anchor_start, anchor_end
    if mode == "anchor":
        return anchor_start, anchor_end
    if mode == "peak-row":
        peak = rows.sort_values("score", ascending=False).iloc[0]
        return _timestamp_cell(cast(object, peak["window_start"])), _timestamp_cell(
            cast(object, peak["window_end"])
        )
    if mode == "peak-day":
        peak = rows.sort_values("score", ascending=False).iloc[0]
        peak_start = _timestamp_cell(cast(object, peak["window_start"]))
        return peak_start, _next_anchor_end(rows, peak_start)
    if mode == "alarm-anchors":
        threshold = _float_cell(cast(object, segment["score_mean"]))
        alarm_rows = cast(pd.DataFrame, rows[cast(pd.Series, rows["score"]) > threshold])
        if alarm_rows.empty:
            return anchor_start, anchor_end
        start = _min_timestamp(alarm_rows, "window_start")
        return start, _next_anchor_end(rows, _max_timestamp(alarm_rows, "window_start"))
    raise ValueError(f"unsupported evidence mode: {mode}")


def _next_anchor_end(rows: pd.DataFrame, anchor_start: pd.Timestamp) -> pd.Timestamp:
    starts = sorted(pd.to_datetime(cast(pd.Series, rows["window_start"])).unique())
    for value in starts:
        timestamp = cast(pd.Timestamp, pd.Timestamp(str(value)))
        if timestamp > anchor_start:
            return timestamp
    return cast(pd.Timestamp, anchor_start + pd.Timedelta(days=1))


def _expanded_event_start_index(
    scores: pd.DataFrame,
    current: pd.Series,
    *,
    previous: pd.Series,
    event_onset_ratio: float | None,
) -> int:
    start_index = _int_cell(cast(object, current["row_start"]))
    if event_onset_ratio is None:
        return start_index
    previous_start = _int_cell(cast(object, previous["row_start"]))
    floor = _float_cell(cast(object, current["score_mean"])) * event_onset_ratio
    candidate = start_index
    score_column = cast(pd.Series, scores["score"])
    while candidate > previous_start:
        previous_score = float(score_column.iloc[candidate - 1])
        if previous_score < floor:
            break
        candidate -= 1
    return candidate


def _period_event_score(
    rows: pd.DataFrame,
    segment: pd.Series,
    *,
    event_stat: str,
) -> float:
    if rows.empty:
        return _segment_event_score(segment, event_stat=event_stat)
    score_column = cast(pd.Series, rows["score"])
    if event_stat == "mean":
        return float(score_column.mean())
    if event_stat == "median":
        return float(score_column.median())
    return float(score_column.max())


def _max_count(rows: pd.DataFrame, *, fallback: int, column: str = "right_count") -> int:
    if rows.empty:
        return fallback
    return int(cast(pd.Series, rows[column]).max())


def _min_timestamp(rows: pd.DataFrame, column: str) -> pd.Timestamp:
    if rows.empty:
        raise ValueError("cannot derive timestamp from empty rows")
    return cast(pd.Timestamp, cast(pd.Series, rows[column]).min())


def _max_timestamp(rows: pd.DataFrame, column: str) -> pd.Timestamp:
    if rows.empty:
        raise ValueError("cannot derive timestamp from empty rows")
    return cast(pd.Timestamp, cast(pd.Series, rows[column]).max())


def _segment_event_score(row: pd.Series, *, event_stat: str) -> float:
    if event_stat == "mean":
        return _float_cell(cast(object, row["score_mean"]))
    if event_stat == "median":
        return _float_cell(cast(object, row["score_median"]))
    return _float_cell(cast(object, row["score_max"]))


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
