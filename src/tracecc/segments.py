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
]


def segment_drift_timeline(
    scores: pd.DataFrame,
    *,
    percentile: float = 0.9,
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
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Segment per-concept drift score timelines and return segments plus event rows."""
    if not 0.0 < percentile < 1.0:
        raise ValueError("percentile must be between 0 and 1")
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
        ordered = concept_scores.sort_values(["window_start", "window_end"]).reset_index(drop=True)
        segments = _segment_concept_scores(
            ordered,
            percentile=percentile,
            model=model,
            algorithm=algorithm,
            penalty=penalty,
            n_bkps=n_bkps,
            min_size=min_size,
            jump=jump,
            smooth=smooth,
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
    return frame


def _segment_concept_scores(
    scores: pd.DataFrame,
    *,
    percentile: float,
    model: str,
    algorithm: str,
    penalty: float | None,
    n_bkps: int | None,
    min_size: int,
    jump: int,
    smooth: int,
) -> pd.DataFrame:
    score_column = cast(pd.Series, scores["score"])
    threshold = float(score_column.quantile(percentile))
    breakpoints = _ruptures_breakpoints(
        _signal(score_column, smooth=smooth),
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
        alarm_mask = score_series > threshold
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
                "threshold": threshold,
                "contains_alarm": bool(alarm_mask.any()),
                "alarm_count": int(alarm_mask.sum()),
                "right_count_max": int(cast(pd.Series, segment_scores["right_count"]).max()),
                "left_count_max": int(cast(pd.Series, segment_scores["left_count"]).max()),
            }
        )
    return pd.DataFrame.from_records(rows, columns=SEGMENT_COLUMNS)


def _signal(scores: pd.Series, *, smooth: int) -> np.ndarray:
    values = scores.astype(float)
    if smooth > 1:
        values = values.rolling(smooth, center=True, min_periods=1).median()
    return values.to_numpy(dtype=float).reshape(-1, 1)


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
) -> list[dict[str, object]]:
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
            }
        )
    return rows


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
        threshold = _float_cell(cast(object, segment["threshold"]))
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
    floor = _float_cell(cast(object, current["threshold"])) * event_onset_ratio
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


def _max_count(rows: pd.DataFrame, *, fallback: int) -> int:
    if rows.empty:
        return fallback
    return int(cast(pd.Series, rows["right_count"]).max())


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
