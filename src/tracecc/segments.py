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

    frame = _normalize_scores(scores)
    if concept_id is not None:
        frame = cast(pd.DataFrame, frame[frame["concept_id"].astype(str).eq(str(concept_id))])
    if frame.empty:
        return (
            pd.DataFrame(columns=SEGMENT_COLUMNS),
            pd.DataFrame(columns=DRIFT_COLUMNS),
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
            )
        )

    segment_result = (
        pd.concat(segment_frames, ignore_index=True)
        if segment_frames
        else pd.DataFrame(columns=SEGMENT_COLUMNS)
    )
    event_result = pd.DataFrame.from_records(event_rows, columns=DRIFT_COLUMNS)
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
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    ordered_segments = segments.sort_values("segment_id").reset_index(drop=True)
    for index in range(1, len(ordered_segments)):
        current = ordered_segments.iloc[index]
        if not bool(current["contains_alarm"]):
            continue
        baseline = ordered_segments.iloc[index - 1]
        rows.append(
            {
                "concept_id": concept_id,
                "window_start": current["segment_start"],
                "window_end": current["segment_end"],
                "comparison_start": baseline["segment_start"],
                "comparison_end": baseline["segment_end"],
                "score": _segment_event_score(current, event_stat=event_stat),
                "left_count": int(baseline["right_count_max"]),
                "right_count": int(current["right_count_max"]),
                "method": "ruptures_score_segment",
            }
        )
    return rows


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
