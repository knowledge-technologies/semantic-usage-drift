"""Prototype sketching and drift scoring."""

from __future__ import annotations

import zlib
from bisect import bisect_right
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
import re
from typing import cast

import duckdb
import numpy as np
import pandas as pd

from tracecc.db import ensure_prototype_schema
from tracecc.progress import progress_iter

DEFAULT_VECTOR_DIM = 32
DEFAULT_SEGMENT_KEY = "default"
DEFAULT_PROTOTYPE_PRECISION = "float16"
DEFAULT_MIN_SUPPORT = 10
DEFAULT_MULTISCALE_WINDOWS = ("30D", "6M", "2Y")

_PrefixMap = dict[pd.Timestamp, tuple[int, np.ndarray]]
_IntervalFn = Callable[
    [_PrefixMap, list[pd.Timestamp], pd.Timestamp, pd.Timestamp],
    tuple[int, np.ndarray],
]
_SupportStartFn = Callable[
    [
        _PrefixMap,
        list[pd.Timestamp],
        np.ndarray,
        pd.Timestamp,
        pd.Timedelta,
        int,
        pd.Timedelta,
        pd.Timedelta | None,
    ],
    tuple[pd.Timestamp, bool],
]
_SupportEndFn = Callable[
    [
        _PrefixMap,
        list[pd.Timestamp],
        np.ndarray,
        pd.Timestamp,
        pd.Timedelta,
        int,
        pd.Timedelta,
        pd.Timedelta | None,
    ],
    tuple[pd.Timestamp, bool],
]
_ScoreFn = Callable[[np.ndarray, np.ndarray, int, int], float]
_MetricFn = Callable[[np.ndarray, np.ndarray, int, int], Mapping[str, float]]
_ContrastFn = Callable[[pd.Timestamp, pd.Timestamp], float]


@dataclass(frozen=True)
class _EventSketchOps:
    method_label: str
    interval: _IntervalFn
    support_start: _SupportStartFn
    support_end: _SupportEndFn
    score: _ScoreFn
    metrics: _MetricFn | None = None


@dataclass(frozen=True)
class _PrototypePrefixData:
    prefixes: _PrefixMap
    dates: list[pd.Timestamp]
    counts: np.ndarray

DRIFT_COLUMNS = [
    "concept_id",
    "window_start",
    "window_end",
    "comparison_start",
    "comparison_end",
    "score",
    "weighted_score",
    "left_impurity",
    "right_impurity",
    "left_count",
    "right_count",
    "min_support",
    "scale",
    "method",
]

EVENT_COLUMNS = [
    *DRIFT_COLUMNS,
    "event_date",
    "event_start",
    "event_end",
    "boundary_status",
    "start_boundary_score",
    "end_boundary_score",
    "boundary_floor",
    "boundary_min_support",
    "event_min_support",
    "start_left_count",
    "start_right_count",
    "end_left_count",
    "end_right_count",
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
    "apd_left_right",
    "apd_right_right",
]

SEMANTIC_MERGE_MAX_GAP_DAYS = 60.0
SEMANTIC_MERGE_CURRENT_SIMILARITY = 0.97
SEMANTIC_MERGE_STRONG_CURRENT_SIMILARITY = 0.985
SEMANTIC_MERGE_DELTA_SIMILARITY = 0.95

_WINDOW_SPEC_PATTERN = re.compile(r"^\s*(\d+)\s*([DMY])\s*$", re.IGNORECASE)
_DAYS_PER_MONTH = 365.2425 / 12.0
_DAYS_PER_YEAR = 365.2425


def prototype_config_id(*, vector_dim: int, precision: str) -> int:
    """Return a stable 16-bit identifier for one prototype sketch configuration."""
    raw = f"prototype:{vector_dim}:{precision}".encode()
    return zlib.crc32(raw) & 0xFFFF


def parse_window_spec(value: str) -> tuple[str, pd.Timedelta]:
    """Parse a window specification like 30D, 6M, or 2Y."""
    text = str(value).strip().upper()
    match = _WINDOW_SPEC_PATTERN.match(text)
    if match is None:
        raise ValueError(f"invalid window specification: {value!r}")
    amount = int(match.group(1))
    unit = match.group(2)
    if amount <= 0:
        raise ValueError("window specification must be positive")
    if unit == "D":
        return text, pd.Timedelta(days=amount)
    if unit == "M":
        return text, pd.Timedelta(days=amount * _DAYS_PER_MONTH)
    if unit == "Y":
        return text, pd.Timedelta(days=amount * _DAYS_PER_YEAR)
    raise ValueError(f"unsupported window specification: {value!r}")


def l2_normalize_prefix(
    vector: Iterable[float],
    *,
    vector_dim: int = DEFAULT_VECTOR_DIM,
) -> np.ndarray:
    """Take the configured embedding prefix and return an L2-normalized array."""
    array = np.asarray(list(vector), dtype=float)
    if vector_dim <= 0:
        raise ValueError("vector_dim must be positive")
    if array.shape[0] < vector_dim:
        raise ValueError(
            f"Vector dimension {array.shape[0]} is smaller than vector_dim {vector_dim}"
        )
    prefix = array[:vector_dim]
    norm = float(np.linalg.norm(prefix))
    if norm == 0.0:
        return prefix.astype(float)
    return (prefix / norm).astype(float)


def squared_l2_distance(left: np.ndarray, right: np.ndarray, *, left_n: int, right_n: int) -> float:
    """Return squared L2 distance between normalized dense count rows."""
    if left_n == 0 or right_n == 0:
        return 0.0
    delta = (left.astype(float) / float(left_n)) - (right.astype(float) / float(right_n))
    return float(np.dot(delta, delta))


def median_of_means(values: Iterable[float], *, groups: int = 8) -> float:
    """Aggregate row-level scores with median-of-means."""
    array = np.asarray(list(values), dtype=float)
    if array.size == 0:
        return 0.0
    if groups <= 0:
        raise ValueError("mom_groups must be positive")
    chunks = np.array_split(array, min(groups, int(array.size)))
    return float(np.median([float(chunk.mean()) for chunk in chunks if chunk.size > 0]))


def cosine_distance(left: Mapping[str, int], right: Mapping[str, int]) -> float:
    """Compute cosine distance between sparse count vectors."""
    if not left or not right:
        return 0.0
    keys = set(left).union(right)
    dot = sum(float(left.get(key, 0)) * float(right.get(key, 0)) for key in keys)
    left_norm = np.sqrt(sum(float(value) ** 2 for value in left.values()))
    right_norm = np.sqrt(sum(float(value) ** 2 for value in right.values()))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return float(1.0 - (dot / (left_norm * right_norm)))


def normalized_l1_distance(left: Mapping[str, int], right: Mapping[str, int]) -> float:
    """Compute total variation distance between sparse count distributions."""
    left_total = sum(left.values())
    right_total = sum(right.values())
    if left_total == 0 or right_total == 0:
        return 0.0
    keys = set(left).union(right)
    distance = sum(
        abs((left.get(key, 0) / left_total) - (right.get(key, 0) / right_total)) for key in keys
    )
    return float(0.5 * distance)


def normalized_l1_against_baseline(
    baseline: Mapping[str, int],
    current: Mapping[str, int],
) -> float:
    """Compute total variation distance by iterating only over current keys."""
    baseline_total = sum(baseline.values())
    current_total = sum(current.values())
    if baseline_total == 0 or current_total == 0:
        return 0.0

    baseline_mass_on_current = 0
    current_terms = 0.0
    for key, current_count in current.items():
        baseline_count = baseline.get(key, 0)
        baseline_mass_on_current += baseline_count
        current_terms += abs((baseline_count / baseline_total) - (current_count / current_total))

    baseline_only_mass = 1.0 - (baseline_mass_on_current / baseline_total)
    return float(0.5 * (current_terms + baseline_only_mass))


def build_prototype_sketches(
    connection: duckdb.DuckDBPyConnection,
    *,
    vector_dim: int = DEFAULT_VECTOR_DIM,
    precision: str = DEFAULT_PROTOTYPE_PRECISION,
    segment_key: str = DEFAULT_SEGMENT_KEY,
    show_progress: bool = False,
) -> int:
    """Build additive per-concept, per-day prototype sketches from stored vectors."""
    _validate_prototype_params(vector_dim=vector_dim, precision=precision)
    ensure_prototype_schema(connection, vector_dim=vector_dim)
    config_id = prototype_config_id(vector_dim=vector_dim, precision=precision)
    rows = connection.execute(
        """
        SELECT concept_id, CAST(timestamp AS DATE) AS temporal_unit, dimension, vector
        FROM vectors
        ORDER BY concept_id, temporal_unit
        """
    ).fetchall()
    if not rows:
        _delete_prototype_rows(
            connection,
            config_id=config_id,
            segment_key=segment_key,
            vector_dim=vector_dim,
        )
        return 0

    atom_sums: dict[tuple[str, pd.Timestamp], np.ndarray] = {}
    atom_n: dict[tuple[str, pd.Timestamp], int] = {}
    for concept_id, temporal_unit, row_dimension, vector in progress_iter(
        rows,
        enabled=show_progress,
        total=len(rows),
        desc="Summing prototype vectors",
        unit="vectors",
    ):
        if int(row_dimension) < vector_dim:
            raise ValueError(
                f"Vector dimension {row_dimension} is smaller than vector_dim {vector_dim}"
            )
        atom_date = cast(pd.Timestamp, pd.Timestamp(temporal_unit))
        key = (str(concept_id), atom_date)
        vector_sum = atom_sums.setdefault(key, np.zeros(vector_dim, dtype=np.float32))
        vector_sum += quantized_normalized_prefix(
            vector,
            vector_dim=vector_dim,
            precision=precision,
        )
        atom_n[key] = atom_n.get(key, 0) + 1

    atom_records = _prototype_atom_records(
        atom_sums,
        atom_n,
        config_id=config_id,
        segment_key=segment_key,
        vector_dim=vector_dim,
        precision=precision,
    )
    _replace_prototype_atom_rows(
        connection,
        atom_records,
        config_id=config_id,
        segment_key=segment_key,
        vector_dim=vector_dim,
    )
    prefix_records = _prototype_prefix_records(
        atom_sums,
        atom_n,
        config_id=config_id,
        segment_key=segment_key,
        vector_dim=vector_dim,
        precision=precision,
        show_progress=show_progress,
    )
    _replace_prototype_prefix_rows(
        connection,
        prefix_records,
        config_id=config_id,
        segment_key=segment_key,
        vector_dim=vector_dim,
    )
    return len(atom_records)


def quantized_normalized_prefix(
    vector: Iterable[float],
    *,
    vector_dim: int,
    precision: str,
) -> np.ndarray:
    """Return a normalized prefix quantized to the requested prototype precision."""
    prefix = l2_normalize_prefix(vector, vector_dim=vector_dim).astype(np.float32)
    if precision == "float32":
        return prefix
    if precision == "float16":
        return prefix.astype(np.float16).astype(np.float32)
    if precision == "bfloat16":
        return _bfloat16_round(prefix)
    raise ValueError("precision must be float16, bfloat16, or float32")


def _normalize_drift_baseline(baseline: str) -> str:
    normalized = baseline.lower()
    if normalized != "adjacent":
        raise ValueError("baseline must be 'adjacent'")
    return "adjacent"


def _resolve_detection_supports(
    *,
    min_supports: Sequence[int] | None,
    min_current_count: int | None,
    min_baseline_count: int | None,
) -> list[tuple[int, int, int]]:
    if min_current_count is not None and min_current_count < 0:
        raise ValueError("min_current_count must be non-negative")
    if min_baseline_count is not None and min_baseline_count < 0:
        raise ValueError("min_baseline_count must be non-negative")
    if min_current_count is not None or min_baseline_count is not None:
        current = 0 if min_current_count is None else min_current_count
        baseline = 0 if min_baseline_count is None else min_baseline_count
        label = current if current == baseline else 0
        return [(label, current, baseline)]

    supports = [DEFAULT_MIN_SUPPORT] if min_supports is None else list(min_supports)
    if not supports:
        raise ValueError("min_supports must not be empty")
    for support in supports:
        if support < 0:
            raise ValueError("min_supports must be non-negative")
    return [(support, support, support) for support in supports]


def detect_prototype_drift(
    connection: duckdb.DuckDBPyConnection,
    *,
    window: str = "7D",
    windows: Sequence[str] | None = None,
    vector_dim: int = DEFAULT_VECTOR_DIM,
    precision: str = DEFAULT_PROTOTYPE_PRECISION,
    out_dir: Path | None = None,
    baseline: str = "adjacent",
    show_progress: bool = False,
    segment_key: str = DEFAULT_SEGMENT_KEY,
    min_supports: Sequence[int] | None = None,
    min_current_count: int | None = None,
    min_baseline_count: int | None = None,
    window_step: str = "10D",
    max_window: str | None = None,
    concept_ids: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Score rolling windows from additive prototype prefix sketches."""
    baseline = _normalize_drift_baseline(baseline)
    _validate_prototype_params(vector_dim=vector_dim, precision=precision)
    support_runs = _resolve_detection_supports(
        min_supports=min_supports,
        min_current_count=min_current_count,
        min_baseline_count=min_baseline_count,
    )
    ensure_prototype_schema(connection, vector_dim=vector_dim)
    config_id = prototype_config_id(vector_dim=vector_dim, precision=precision)
    prefix = connection.execute(
        f"""
        SELECT concept_id, atom_end, cum_n, cum_vector_sum
        FROM {_prototype_prefix_table(vector_dim)}
        WHERE config_id = ? AND segment_key = ?
        ORDER BY concept_id, atom_end
        """,
        [config_id, segment_key],
    ).fetchdf()
    if prefix.empty:
        result = pd.DataFrame(columns=DRIFT_COLUMNS)
        _store_drift_scores(connection, result)
        return result

    prefix["atom_end"] = pd.to_datetime(prefix["atom_end"])
    windows = [window] if windows is None else list(windows)
    if not windows:
        raise ValueError("windows must not be empty")
    window_deltas = [parse_window_spec(scale) for scale in windows]
    window_step_delta = cast(pd.Timedelta, pd.Timedelta(window_step))
    if window_step_delta <= pd.Timedelta(0):
        raise ValueError("window_step must be positive")
    max_window_delta = cast(pd.Timedelta | None, pd.Timedelta(max_window) if max_window else None)
    for scale, window_delta in window_deltas:
        if max_window_delta is not None and max_window_delta < window_delta:
            raise ValueError(f"max_window must be greater than or equal to window {scale}")

    records: list[dict[str, object]] = []
    concept_frame = prefix
    if concept_ids is not None:
        concept_set = {str(value) for value in concept_ids}
        concept_frame = cast(
            pd.DataFrame,
            prefix[prefix["concept_id"].astype(str).isin(concept_set)],
        )
    concept_groups = list(concept_frame.groupby("concept_id"))
    for concept_id, concept_rows in progress_iter(
        concept_groups,
        enabled=show_progress,
        total=len(concept_groups),
        desc="Detecting concepts",
        unit="concepts",
    ):
        for scale, window_delta in window_deltas:
            records.extend(
                _detect_concept_prototype_drift(
                    str(concept_id),
                    concept_rows,
                    window_delta=window_delta,
                    scale=scale,
                    baseline=baseline,
                    vector_dim=vector_dim,
                    show_progress=show_progress,
                    support_runs=support_runs,
                    window_step_delta=window_step_delta,
                    max_window_delta=max_window_delta,
                )
            )

    result = pd.DataFrame.from_records(records, columns=DRIFT_COLUMNS)
    if not result.empty:
        result = result.sort_values("score", ascending=False).reset_index(drop=True)
    _store_drift_scores(connection, result)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        result.to_csv(out_dir / "drift_scores.csv", index=False)
        result.to_parquet(out_dir / "drift_scores.parquet", index=False)
    return result


def resolve_drift_events(
    connection: duckdb.DuckDBPyConnection,
    scores: pd.DataFrame,
    *,
    resolver: str = "prototype-segments",
    merge_days: str = "90D",
    min_overlap: float = 0.25,
    search_step: str = "1D",
    window: str = "7D",
    window_step: str = "7D",
    max_window: str | None = None,
    min_support: int = 10,
    boundary_min_support: int | None = None,
    event_min_support: int | None = None,
    boundary_mad_multiplier: float = 3.0,
    boundary_lookback: str | None = None,
    boundary_lookahead: str | None = None,
    open_ended: bool = True,
    ruptures_penalty: float | None = None,
    vector_dim: int = DEFAULT_VECTOR_DIM,
    precision: str = DEFAULT_PROTOTYPE_PRECISION,
    segment_key: str = DEFAULT_SEGMENT_KEY,
    out_dir: Path | None = None,
    show_progress: bool = False,
) -> pd.DataFrame:
    """Resolve overlapping high-drift windows into localized events."""
    if not 0.0 <= min_overlap <= 1.0:
        raise ValueError("min_overlap must be between 0 and 1")
    if min_support < 0:
        raise ValueError("min_support must be non-negative")
    effective_boundary_min_support = (
        min_support if boundary_min_support is None else boundary_min_support
    )
    effective_event_min_support = min_support if event_min_support is None else event_min_support
    if effective_boundary_min_support < 0:
        raise ValueError("boundary_min_support must be non-negative")
    if effective_event_min_support < 0:
        raise ValueError("event_min_support must be non-negative")
    if boundary_mad_multiplier < 0:
        raise ValueError("boundary_mad_multiplier must be non-negative")
    normalized_resolver = resolver.lower()
    if normalized_resolver not in {
        "prototype-segments",
        "alarm-boundary",
        "multiscale-ruptures",
    }:
        raise ValueError(
            "resolver must be 'prototype-segments', 'alarm-boundary', or 'multiscale-ruptures'"
        )
    _validate_prototype_params(vector_dim=vector_dim, precision=precision)
    event_ops = _prototype_event_ops(vector_dim=vector_dim)
    if scores.empty:
        result = pd.DataFrame(columns=EVENT_COLUMNS)
        _write_event_outputs(result, out_dir)
        return result

    frame = scores.copy()
    if "weighted_score" not in frame.columns:
        frame["weighted_score"] = frame["score"]
    if "left_impurity" not in frame.columns:
        frame["left_impurity"] = 0.0
    if "right_impurity" not in frame.columns:
        frame["right_impurity"] = 0.0
    if "min_support" not in frame.columns:
        frame["min_support"] = 0
    if "scale" not in frame.columns:
        frame["scale"] = ""
    frame["min_support"] = frame["min_support"].fillna(0).astype(int)
    for column in ["window_start", "window_end", "comparison_start", "comparison_end"]:
        frame[column] = pd.to_datetime(frame[column])
    if normalized_resolver == "multiscale-ruptures":
        from tracecc.segments import segment_drift_timeline, write_segment_outputs

        concept_ids = sorted(str(value) for value in frame["concept_id"].astype(str).unique())
        multiscale_scores = detect_prototype_drift(
            connection,
            windows=DEFAULT_MULTISCALE_WINDOWS,
            vector_dim=vector_dim,
            precision=precision,
            baseline="adjacent",
            show_progress=show_progress,
            segment_key=segment_key,
            min_supports=[min_support],
            window_step=window_step,
            max_window=max_window,
            concept_ids=concept_ids,
        )
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            multiscale_scores.to_csv(out_dir / "multiscale_drift_scores.csv", index=False)
            multiscale_scores.to_parquet(out_dir / "multiscale_drift_scores.parquet", index=False)
        prefix_rows = _load_event_prefix_rows(
            connection,
            concept_ids=concept_ids,
            segment_key=segment_key,
            vector_dim=vector_dim,
            precision=precision,
        )
        multiscale_scores = _attach_prototype_score_semantics(
            multiscale_scores,
            prefix_rows=prefix_rows,
            vector_dim=vector_dim,
        )

        segments, result, candidate_result = segment_drift_timeline(
            multiscale_scores,
            model="l2",
            algorithm="pelt",
            penalty=None,
            n_bkps=None,
            min_size=2,
            jump=1,
            smooth=3,
            event_stat="max",
            prominence_fraction=0.10,
            include_candidates=True,
        )
        if not prefix_rows.empty:
            _prefix_groups = _prototype_prefix_groups(
                prefix_rows, vector_dim=vector_dim,
            )
            _initial_delta = cast(pd.Timedelta, pd.Timedelta(window))
            _support_step_delta = cast(pd.Timedelta, pd.Timedelta(window_step))
            _max_delta = (
                cast(pd.Timedelta | None, pd.Timedelta(max_window))
                if max_window
                else None
            )
            if not result.empty:
                result = _refine_multiscale_event_borders(
                    result,
                    multiscale_scores=multiscale_scores,
                    prefix_groups=_prefix_groups,
                    vector_dim=vector_dim,
                    event_min_support=effective_event_min_support,
                    initial_delta=_initial_delta,
                    support_step_delta=_support_step_delta,
                    max_delta=_max_delta,
                )
            if not candidate_result.empty:
                candidate_result = _refine_multiscale_event_borders(
                    candidate_result,
                    multiscale_scores=multiscale_scores,
                    prefix_groups=_prefix_groups,
                    vector_dim=vector_dim,
                    event_min_support=effective_event_min_support,
                    initial_delta=_initial_delta,
                    support_step_delta=_support_step_delta,
                    max_delta=_max_delta,
                )
        if not result.empty:
            result = _merge_semantically_continuous_events(
                result,
                prefix_rows=prefix_rows,
                vector_dim=vector_dim,
            )
            result = _annotate_prototype_event_metrics(
                connection,
                result,
                vector_dim=vector_dim,
                precision=precision,
                segment_key=segment_key,
                prefix_rows=prefix_rows,
            )
        if out_dir is not None:
            write_segment_outputs(
                segments=segments,
                events=result,
                candidates=candidate_result,
                out_dir=out_dir,
            )
        return result
    if normalized_resolver == "prototype-segments":
        result = _resolve_prototype_segment_events(
            connection,
            frame,
            min_overlap=min_overlap,
            min_support=event_min_support if event_min_support is not None else min_support,
            vector_dim=vector_dim,
            precision=precision,
            segment_key=segment_key,
            show_progress=show_progress,
        )
        _write_event_outputs(result, out_dir)
        return result

    candidates = cast(
        pd.DataFrame,
        frame[
            cast(pd.Series, frame["left_count"]).ge(min_support)
            & cast(pd.Series, frame["right_count"]).ge(min_support)
        ],
    ).copy()
    if candidates.empty:
        result = pd.DataFrame(columns=EVENT_COLUMNS)
        _write_event_outputs(result, out_dir)
        return result

    concept_ids = sorted(str(value) for value in candidates["concept_id"].unique())
    prefix = _load_event_prefix_rows(
        connection,
        concept_ids=concept_ids,
        segment_key=segment_key,
        vector_dim=vector_dim,
        precision=precision,
    )
    if prefix.empty:
        result = pd.DataFrame(columns=EVENT_COLUMNS)
        _write_event_outputs(result, out_dir)
        return result
    prefix["atom_end"] = pd.to_datetime(prefix["atom_end"])

    merge_delta = cast(pd.Timedelta, pd.Timedelta(merge_days))
    search_step_delta = cast(pd.Timedelta, pd.Timedelta(search_step))
    if merge_delta < pd.Timedelta(0):
        raise ValueError("merge_days must be non-negative")
    if search_step_delta <= pd.Timedelta(0):
        raise ValueError("search_step must be positive")
    initial_delta = cast(pd.Timedelta, pd.Timedelta(window))
    support_step_delta = cast(pd.Timedelta, pd.Timedelta(window_step))
    max_delta = cast(pd.Timedelta | None, pd.Timedelta(max_window) if max_window else None)
    lookback_delta = cast(
        pd.Timedelta | None,
        pd.Timedelta(boundary_lookback) if boundary_lookback else None,
    )
    lookahead_delta = cast(
        pd.Timedelta | None,
        pd.Timedelta(boundary_lookahead) if boundary_lookahead else None,
    )
    if support_step_delta <= pd.Timedelta(0):
        raise ValueError("window_step must be positive")
    if max_delta is not None and max_delta < initial_delta:
        raise ValueError("max_window must be greater than or equal to window")
    if lookback_delta is not None and lookback_delta < pd.Timedelta(0):
        raise ValueError("boundary_lookback must be non-negative")
    if lookahead_delta is not None and lookahead_delta < pd.Timedelta(0):
        raise ValueError("boundary_lookahead must be non-negative")

    records: list[dict[str, object]] = []
    concept_groups = list(candidates.groupby("concept_id"))
    prefix_groups = {str(concept): rows for concept, rows in prefix.groupby("concept_id")}
    for concept_id, concept_candidates in progress_iter(
        concept_groups,
        enabled=show_progress,
        total=len(concept_groups),
        desc="Resolving events",
        unit="concepts",
    ):
        concept_key = str(concept_id)
        concept_prefix = prefix_groups.get(concept_key)
        if concept_prefix is None:
            continue
        prefix_data = _prototype_prefix_map(concept_prefix, vector_dim=vector_dim)
        records.extend(
            _resolve_concept_events(
                concept_key,
                concept_candidates,
                prefixes=prefix_data.prefixes,
                prefix_dates=prefix_data.dates,
                prefix_counts=prefix_data.counts,
                merge_delta=merge_delta,
                min_overlap=min_overlap,
                search_step_delta=search_step_delta,
                initial_delta=initial_delta,
                support_step_delta=support_step_delta,
                max_delta=max_delta,
                boundary_min_support=effective_boundary_min_support,
                event_min_support=effective_event_min_support,
                boundary_mad_multiplier=boundary_mad_multiplier,
                lookback_delta=lookback_delta,
                lookahead_delta=lookahead_delta,
                open_ended=open_ended,
                ops=event_ops,
            )
        )

    result = pd.DataFrame.from_records(records, columns=EVENT_COLUMNS)
    if not result.empty:
        result = _dedupe_resolved_events(result)
        result = result.sort_values(["concept_id", "event_date"]).reset_index(drop=True)
    _write_event_outputs(result, out_dir)
    return result


def _load_event_prefix_rows(
    connection: duckdb.DuckDBPyConnection,
    *,
    concept_ids: list[str],
    segment_key: str,
    vector_dim: int,
    precision: str,
) -> pd.DataFrame:
    ensure_prototype_schema(connection, vector_dim=vector_dim)
    config_id = prototype_config_id(vector_dim=vector_dim, precision=precision)
    return connection.execute(
        f"""
        SELECT concept_id, atom_end, cum_n, cum_vector_sum
        FROM {_prototype_prefix_table(vector_dim)}
        WHERE config_id = ? AND segment_key = ? AND concept_id IN (
            SELECT UNNEST(?)
        )
        ORDER BY concept_id, atom_end
        """,
        [config_id, segment_key, concept_ids],
    ).fetchdf()


def _resolve_prototype_segment_events(
    connection: duckdb.DuckDBPyConnection,
    scores: pd.DataFrame,
    *,
    min_overlap: float,
    min_support: int,
    vector_dim: int,
    precision: str,
    segment_key: str,
    show_progress: bool,
) -> pd.DataFrame:
    """Segment prototype atom mean vectors and emit adjacent-regime events."""
    if min_support < 0:
        raise ValueError("event_min_support must be non-negative")
    if "min_support" not in scores.columns:
        scores = scores.copy()
        scores["min_support"] = 0
    frame = scores.loc[:, DRIFT_COLUMNS].copy()
    frame["concept_id"] = frame["concept_id"].astype(str)
    frame["score"] = frame["score"].astype(float)
    for column in ["window_start", "window_end", "comparison_start", "comparison_end"]:
        frame[column] = pd.to_datetime(frame[column])
    concept_ids = sorted(frame["concept_id"].unique())
    atoms = _load_prototype_atom_rows(
        connection,
        concept_ids=concept_ids,
        segment_key=segment_key,
        vector_dim=vector_dim,
        precision=precision,
    )
    if atoms.empty:
        return pd.DataFrame(columns=EVENT_COLUMNS)
    atoms["atom_start"] = pd.to_datetime(atoms["atom_start"])
    atoms["atom_end"] = pd.to_datetime(atoms["atom_end"])

    records: list[dict[str, object]] = []
    atom_groups = list(atoms.groupby("concept_id"))
    score_groups = {
        str(concept): rows.sort_values(["window_start", "window_end"]).reset_index(drop=True)
        for concept, rows in frame.groupby("concept_id")
    }
    for concept_id, concept_atoms in progress_iter(
        atom_groups,
        enabled=show_progress,
        total=len(atom_groups),
        desc="Segmenting prototype events",
        unit="concepts",
    ):
        concept_key = str(concept_id)
        concept_scores = score_groups.get(concept_key)
        if concept_scores is None or concept_scores.empty:
            continue
        records.extend(
            _resolve_concept_prototype_segment_events(
                concept_key,
                concept_atoms,
                concept_scores,
                min_overlap=min_overlap,
                min_support=min_support,
                vector_dim=vector_dim,
            )
        )

    result = pd.DataFrame.from_records(records, columns=EVENT_COLUMNS)
    if not result.empty:
        result = result.sort_values(["concept_id", "event_date"]).reset_index(drop=True)
    return result


def _load_prototype_atom_rows(
    connection: duckdb.DuckDBPyConnection,
    *,
    concept_ids: list[str],
    segment_key: str,
    vector_dim: int,
    precision: str,
) -> pd.DataFrame:
    ensure_prototype_schema(connection, vector_dim=vector_dim)
    config_id = prototype_config_id(vector_dim=vector_dim, precision=precision)
    return connection.execute(
        f"""
        SELECT concept_id, atom_start, atom_end, n, vector_sum
        FROM {_prototype_atom_table(vector_dim)}
        WHERE config_id = ? AND segment_key = ? AND concept_id IN (
            SELECT UNNEST(?)
        )
        ORDER BY concept_id, atom_start
        """,
        [config_id, segment_key, concept_ids],
    ).fetchdf()


def _resolve_concept_prototype_segment_events(
    concept_id: str,
    atoms: pd.DataFrame,
    scores: pd.DataFrame,
    *,
    min_overlap: float,
    min_support: int,
    vector_dim: int,
) -> list[dict[str, object]]:
    ordered = atoms.sort_values(["atom_start", "atom_end"]).reset_index(drop=True)
    if len(ordered) < 2:
        return []
    signal = _prototype_atom_signal(ordered, vector_dim=vector_dim)
    breakpoints = _prototype_segment_breakpoints(signal)
    bounds = _breakpoint_bounds(len(ordered), breakpoints)
    if len(bounds) < 2:
        return []

    transition_rows: list[dict[str, object]] = []
    for previous, current in pairwise(bounds):
        previous_atoms = ordered.iloc[previous[0] : previous[1]]
        current_atoms = ordered.iloc[current[0] : current[1]]
        baseline_n, baseline_sum = _prototype_period_sum(previous_atoms, vector_dim=vector_dim)
        current_n, current_sum = _prototype_period_sum(current_atoms, vector_dim=vector_dim)
        if baseline_n < min_support or current_n < min_support:
            continue
        metrics = prototype_metrics(
            baseline_sum,
            current_sum,
            left_n=baseline_n,
            right_n=current_n,
        )
        transition_rows.append(
            {
                "previous": previous,
                "current": current,
                "baseline_n": baseline_n,
                "baseline_sum": baseline_sum,
                "current_n": current_n,
                "current_sum": current_sum,
                "score": metrics["score"],
                "apd_left_right": metrics["apd_left_right"],
                "apd_right_right": metrics["apd_right_right"],
            }
        )
    if not transition_rows:
        return []
    records: list[dict[str, object]] = []
    for transition in transition_rows:
        previous = cast(tuple[int, int], transition["previous"])
        current = cast(tuple[int, int], transition["current"])
        previous_atoms = ordered.iloc[previous[0] : previous[1]]
        current_atoms = ordered.iloc[current[0] : current[1]]
        current_start = _timestamp(cast(object, current_atoms.iloc[0]["atom_start"]))
        current_end = _timestamp(cast(object, current_atoms.iloc[-1]["atom_end"]))
        baseline_start = _timestamp(cast(object, previous_atoms.iloc[0]["atom_start"]))
        baseline_end = current_start
        score_rows = _scores_related_to_period(
            scores,
            current_start,
            current_end,
            min_overlap=min_overlap,
        )
        transition_score = float(cast(float, transition["score"]))
        score_series = cast(pd.Series, score_rows["score"])
        source_min_support = (
            int(cast(pd.Series, score_rows["min_support"]).iloc[0])
            if "min_support" in score_rows.columns and not score_rows.empty
            else 0
        )
        records.append(
            {
                "concept_id": concept_id,
                "window_start": current_start,
                "window_end": current_end,
                "comparison_start": baseline_start,
                "comparison_end": baseline_end,
                "score": transition_score,
                "left_count": int(cast(int, transition["baseline_n"])),
                "right_count": int(cast(int, transition["current_n"])),
                "min_support": source_min_support,
                "method": "prototype_vector_segment",
                "event_date": current_start,
                "event_start": current_start,
                "event_end": current_end,
                "boundary_status": "segmented_transition_alarm",
                "start_boundary_score": transition_score,
                "end_boundary_score": 0.0,
                "boundary_floor": 0.0,
                "boundary_min_support": min_support,
                "event_min_support": min_support,
                "start_left_count": int(cast(int, transition["baseline_n"])),
                "start_right_count": int(cast(int, transition["current_n"])),
                "end_left_count": int(cast(int, transition["current_n"])),
                "end_right_count": 0,
                "source_window_count": len(score_rows),
                "source_score_max": float(score_series.max()) if not score_rows.empty else 0.0,
                "source_score_median": (
                    float(score_series.median()) if not score_rows.empty else 0.0
                ),
                "apd_left_right": float(cast(float, transition["apd_left_right"])),
                "apd_right_right": float(cast(float, transition["apd_right_right"])),
            }
        )
    return records


def _prototype_atom_signal(atoms: pd.DataFrame, *, vector_dim: int) -> np.ndarray:
    values: list[np.ndarray] = []
    for n, vector_sum in atoms[["n", "vector_sum"]].itertuples(index=False, name=None):
        count = int(n)
        vector = np.asarray(vector_sum, dtype=np.float32)
        if count <= 0:
            values.append(np.zeros(vector_dim, dtype=np.float32))
        else:
            values.append((vector / float(count)).astype(np.float32))
    return np.vstack(values)


def _prototype_segment_breakpoints(signal: np.ndarray) -> list[int]:
    n_points = int(signal.shape[0])
    if n_points < 4:
        return [n_points]

    min_size = 2
    max_splits = max(1, min(8, n_points // max(min_size * 3, 1)))
    threshold = _prototype_split_gain_threshold(signal)
    intervals = [(0, n_points)]
    for _index in range(max_splits):
        best: tuple[float, int, int] | None = None
        for interval_index, (start, end) in enumerate(intervals):
            if end - start < min_size * 2:
                continue
            parent = _prototype_scatter(signal, start, end)
            for split in range(start + min_size, end - min_size + 1):
                gain = (
                    parent
                    - _prototype_scatter(signal, start, split)
                    - _prototype_scatter(signal, split, end)
                )
                normalized_gain = gain / max(1, end - start)
                if best is None or normalized_gain > best[0]:
                    best = (normalized_gain, interval_index, split)
        if best is None or best[0] <= threshold:
            break
        _gain, interval_index, split = best
        start, end = intervals.pop(interval_index)
        intervals.insert(interval_index, (split, end))
        intervals.insert(interval_index, (start, split))
    return [end for _start, end in intervals]


def _prototype_default_penalty(signal: np.ndarray) -> float:
    n_points = max(int(signal.shape[0]), 2)
    variance = float(np.mean(np.var(signal, axis=0)))
    return max(1e-8, np.log(n_points) * max(variance, 1e-8))


def _prototype_scatter(signal: np.ndarray, start: int, end: int) -> float:
    values = signal[start:end]
    if len(values) <= 1:
        return 0.0
    center = np.mean(values, axis=0)
    return float(np.sum((values - center) ** 2))


def _prototype_split_gain_threshold(signal: np.ndarray) -> float:
    deltas = (
        np.linalg.norm(np.diff(signal, axis=0), axis=1)
        if len(signal) > 1
        else np.array([])
    )
    if deltas.size == 0:
        return 0.0
    median = float(np.median(deltas))
    mad = float(np.median(np.abs(deltas - median)))
    return max(1e-8, median + (2.0 * mad))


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


def _prototype_period_sum(rows: pd.DataFrame, *, vector_dim: int) -> tuple[int, np.ndarray]:
    total_n = int(cast(pd.Series, rows["n"]).sum())
    total = np.zeros(vector_dim, dtype=np.float32)
    for vector_sum in rows["vector_sum"]:
        total += np.asarray(vector_sum, dtype=np.float32)
    return total_n, total


def _annotate_prototype_event_metrics(
    connection: duckdb.DuckDBPyConnection,
    events: pd.DataFrame,
    *,
    vector_dim: int,
    precision: str,
    segment_key: str,
    prefix_rows: pd.DataFrame | None = None,
) -> pd.DataFrame:
    if prefix_rows is None:
        concept_ids = sorted(str(value) for value in events["concept_id"].astype(str).unique())
        prefix_rows = _load_event_prefix_rows(
            connection,
            concept_ids=concept_ids,
            segment_key=segment_key,
            vector_dim=vector_dim,
            precision=precision,
        )
    if prefix_rows.empty:
        frame = events.copy()
        frame["apd_left_right"] = np.nan
        frame["apd_right_right"] = np.nan
        return frame

    prefix_groups = _prototype_prefix_groups(prefix_rows, vector_dim=vector_dim)
    annotated = events.copy()
    apd_left_right: list[float] = []
    apd_right_right: list[float] = []
    for _, row in annotated.iterrows():
        concept_id = str(row["concept_id"])
        prefix_data = prefix_groups.get(concept_id)
        if prefix_data is None:
            apd_left_right.append(np.nan)
            apd_right_right.append(np.nan)
            continue
        left_n, left_sum = _prototype_interval_sketch(
            prefix_data.prefixes,
            prefix_dates=prefix_data.dates,
            start=cast(pd.Timestamp, row["comparison_start"]),
            end=cast(pd.Timestamp, row["comparison_end"]),
            vector_dim=vector_dim,
        )
        right_n, right_sum = _prototype_interval_sketch(
            prefix_data.prefixes,
            prefix_dates=prefix_data.dates,
            start=cast(pd.Timestamp, row["window_start"]),
            end=cast(pd.Timestamp, row["window_end"]),
            vector_dim=vector_dim,
        )
        metrics = prototype_metrics(
            left_sum,
            right_sum,
            left_n=left_n,
            right_n=right_n,
        )
        apd_left_right.append(metrics["apd_left_right"])
        apd_right_right.append(metrics["apd_right_right"])
    annotated["apd_left_right"] = apd_left_right
    annotated["apd_right_right"] = apd_right_right
    return annotated


def _merge_semantically_continuous_events(
    events: pd.DataFrame,
    *,
    prefix_rows: pd.DataFrame,
    vector_dim: int,
) -> pd.DataFrame:
    if events.empty or prefix_rows.empty:
        return events
    prefix_groups = _prototype_prefix_groups(prefix_rows, vector_dim=vector_dim)
    merged_rows: list[pd.Series] = []
    group_columns = ["concept_id"]
    if "scale" in events.columns and cast(pd.Series, events["scale"]).notna().any():
        group_columns.append("scale")
    for group_key, concept_events in events.groupby(group_columns, sort=True):
        concept_id = group_key[0] if isinstance(group_key, tuple) else group_key
        prefix_data = prefix_groups.get(str(concept_id))
        if prefix_data is None:
            merged_rows.extend(row for _, row in concept_events.iterrows())
            continue
        ordered = concept_events.sort_values("window_start").reset_index(drop=True)
        current = ordered.iloc[0].copy()
        current_signature = _event_semantic_signature(
            current,
            prefixes=prefix_data.prefixes,
            prefix_dates=prefix_data.dates,
            vector_dim=vector_dim,
        )
        for _, next_row in ordered.iloc[1:].iterrows():
            candidate = next_row.copy()
            candidate_signature = _event_semantic_signature(
                candidate,
                prefixes=prefix_data.prefixes,
                prefix_dates=prefix_data.dates,
                vector_dim=vector_dim,
            )
            if _should_merge_semantic_event_pair(
                current,
                candidate,
                current_signature=current_signature,
                candidate_signature=candidate_signature,
            ):
                current = _merge_semantic_event_pair(current, candidate)
                current_signature = _event_semantic_signature(
                    current,
                    prefixes=prefix_data.prefixes,
                    prefix_dates=prefix_data.dates,
                    vector_dim=vector_dim,
                )
                continue
            merged_rows.append(current)
            current = candidate
            current_signature = candidate_signature
        merged_rows.append(current)
    if not merged_rows:
        return pd.DataFrame(columns=events.columns)
    merged = pd.DataFrame(merged_rows).reset_index(drop=True)
    return cast(pd.DataFrame, merged.loc[:, events.columns])


def _prototype_prefix_groups(
    prefix_rows: pd.DataFrame,
    *,
    vector_dim: int,
) -> dict[str, _PrototypePrefixData]:
    return {
        str(concept_id): _prototype_prefix_map(group, vector_dim=vector_dim)
        for concept_id, group in prefix_rows.groupby("concept_id")
    }


def _attach_prototype_score_semantics(
    scores: pd.DataFrame,
    *,
    prefix_rows: pd.DataFrame,
    vector_dim: int,
) -> pd.DataFrame:
    if scores.empty or prefix_rows.empty:
        return scores.copy()
    prefix_groups = _prototype_prefix_groups(prefix_rows, vector_dim=vector_dim)
    annotated = scores.copy()
    current_vectors: list[np.ndarray] = []
    delta_vectors: list[np.ndarray] = []
    zero = np.zeros(vector_dim, dtype=np.float32)
    for _, row in annotated.iterrows():
        prefix_data = prefix_groups.get(str(row["concept_id"]))
        if prefix_data is None:
            current_vectors.append(zero.copy())
            delta_vectors.append(zero.copy())
            continue
        left_n, left_sum = _prototype_interval_sketch(
            prefix_data.prefixes,
            prefix_dates=prefix_data.dates,
            start=cast(pd.Timestamp, row["comparison_start"]),
            end=cast(pd.Timestamp, row["comparison_end"]),
            vector_dim=vector_dim,
        )
        right_n, right_sum = _prototype_interval_sketch(
            prefix_data.prefixes,
            prefix_dates=prefix_data.dates,
            start=cast(pd.Timestamp, row["window_start"]),
            end=cast(pd.Timestamp, row["window_end"]),
            vector_dim=vector_dim,
        )
        left_mean, right_mean = _prototype_means(
            left_sum,
            right_sum,
            left_n=left_n,
            right_n=right_n,
        )
        if left_mean is None or right_mean is None:
            current_vectors.append(zero.copy())
            delta_vectors.append(zero.copy())
            continue
        current_vectors.append(np.asarray(right_mean, dtype=np.float32))
        delta_vectors.append(np.asarray(right_mean - left_mean, dtype=np.float32))
    annotated["_semantic_current_mean"] = current_vectors
    annotated["_semantic_delta_mean"] = delta_vectors
    return annotated


def _event_semantic_signature(
    event: pd.Series,
    *,
    prefixes: _PrefixMap,
    prefix_dates: list[pd.Timestamp],
    vector_dim: int,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    left_n, left_sum = _prototype_interval_sketch(
        prefixes,
        prefix_dates=prefix_dates,
        start=cast(pd.Timestamp, event["comparison_start"]),
        end=cast(pd.Timestamp, event["comparison_end"]),
        vector_dim=vector_dim,
    )
    right_n, right_sum = _prototype_interval_sketch(
        prefixes,
        prefix_dates=prefix_dates,
        start=cast(pd.Timestamp, event["window_start"]),
        end=cast(pd.Timestamp, event["window_end"]),
        vector_dim=vector_dim,
    )
    left_mean, right_mean = _prototype_means(
        left_sum,
        right_sum,
        left_n=left_n,
        right_n=right_n,
    )
    if left_mean is None or right_mean is None:
        return None, None
    return right_mean, right_mean - left_mean


def _should_merge_semantic_event_pair(
    left_event: pd.Series,
    right_event: pd.Series,
    *,
    current_signature: tuple[np.ndarray | None, np.ndarray | None],
    candidate_signature: tuple[np.ndarray | None, np.ndarray | None],
) -> bool:
    left_transition = _semantic_transition_start(left_event)
    right_transition = _semantic_transition_start(right_event)
    gap_days = max(
        0.0,
        float(
            (
                right_transition
                - left_transition
            ).total_seconds()
            / 86400.0
        ),
    )
    if gap_days > SEMANTIC_MERGE_MAX_GAP_DAYS:
        return False
    current_mean, current_delta = current_signature
    candidate_mean, candidate_delta = candidate_signature
    current_similarity = _cosine_similarity(current_mean, candidate_mean)
    delta_similarity = _cosine_similarity(current_delta, candidate_delta)
    return current_similarity >= SEMANTIC_MERGE_STRONG_CURRENT_SIMILARITY or (
        current_similarity >= SEMANTIC_MERGE_CURRENT_SIMILARITY
        and delta_similarity >= SEMANTIC_MERGE_DELTA_SIMILARITY
    )


def _semantic_transition_start(event: pd.Series) -> pd.Timestamp:
    if "comparison_end" in event.index:
        return cast(pd.Timestamp, event["comparison_end"])
    return cast(pd.Timestamp, event["window_start"])


def _merge_semantic_event_pair(left: pd.Series, right: pd.Series) -> pd.Series:
    merged = left.copy()
    left_windows = int(left.get("source_window_count", 0))
    right_windows = int(right.get("source_window_count", 0))
    total_windows = max(1, left_windows + right_windows)
    merged["window_end"] = right["window_end"]
    if "event_date" in merged.index and "event_date" in right.index:
        merged["event_date"] = left["event_date"]
    if "event_end" in merged.index:
        merged["event_end"] = right.get("event_end", right["window_end"])
    if "event_start" in merged.index:
        merged["event_start"] = left.get("event_start", left["window_start"])
    merged["score"] = max(float(left["score"]), float(right["score"]))
    merged["left_count"] = max(int(left["left_count"]), int(right["left_count"]))
    merged["right_count"] = max(int(left["right_count"]), int(right["right_count"]))
    merged["min_support"] = min(int(left["min_support"]), int(right["min_support"]))
    merged["source_window_count"] = total_windows
    merged["source_score_max"] = max(
        float(left.get("source_score_max", 0.0)),
        float(right.get("source_score_max", 0.0)),
    )
    if "source_score_median" in merged.index and "source_score_median" in right.index:
        merged["source_score_median"] = float(
            np.median([float(left["source_score_median"]), float(right["source_score_median"])])
        )
    if "source_score_mean" in merged.index and "source_score_mean" in right.index:
        merged["source_score_mean"] = (
            (float(left.get("source_score_mean", 0.0)) * left_windows)
            + (float(right.get("source_score_mean", 0.0)) * right_windows)
        ) / float(total_windows)
    if "source_score_prominence" in merged.index and "source_score_prominence" in right.index:
        merged["source_score_prominence"] = max(
            float(left.get("source_score_prominence", 0.0)),
            float(right.get("source_score_prominence", 0.0)),
        )
    if "source_prominence_area" in merged.index and "source_prominence_area" in right.index:
        merged["source_prominence_area"] = float(left.get("source_prominence_area", 0.0)) + float(
            right.get("source_prominence_area", 0.0)
        )
    for column in [
        "anchor_end",
        "evidence_end",
        "support_end",
        "comparison_anchor_end",
        "end_boundary_score",
        "end_left_count",
        "end_right_count",
    ]:
        if column in merged.index and column in right.index:
            merged[column] = right[column]
    return merged


def _cosine_similarity(left: np.ndarray | None, right: np.ndarray | None) -> float:
    if left is None or right is None:
        return -1.0
    left_norm = float(np.linalg.norm(left))
    right_norm = float(np.linalg.norm(right))
    if left_norm == 0.0 or right_norm == 0.0:
        return -1.0
    return float(np.dot(left, right) / (left_norm * right_norm))


def _scores_overlapping_period(
    scores: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    starts = cast(pd.Series, scores["window_start"])
    ends = cast(pd.Series, scores["window_end"])
    return cast(pd.DataFrame, scores[(starts < end) & (ends > start)])


def _scores_related_to_period(
    scores: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
    *,
    min_overlap: float,
) -> pd.DataFrame:
    """Return score windows whose midpoint or overlap materially touches a period."""
    starts = cast(pd.Series, scores["window_start"])
    ends = cast(pd.Series, scores["window_end"])
    midpoints = starts + ((ends - starts) / 2)
    midpoint_inside = (midpoints >= start) & (midpoints < end)

    overlaps = (ends.clip(upper=end) - starts.clip(lower=start)).clip(lower=pd.Timedelta(0))
    durations = (ends - starts).clip(lower=pd.Timedelta(1, unit="ns"))
    overlap_ratios = overlaps / durations
    enough_overlap = overlap_ratios >= min_overlap
    return cast(pd.DataFrame, scores[midpoint_inside | enough_overlap])


def _timestamp(value: object) -> pd.Timestamp:
    return cast(pd.Timestamp, pd.Timestamp(str(value)))


def _prototype_event_ops(*, vector_dim: int) -> _EventSketchOps:
    method_label = "prototype32_event" if vector_dim == 32 else f"prototype{vector_dim}_event"
    return _EventSketchOps(
        method_label=method_label,
        interval=lambda prefixes, dates, start, end: _prototype_interval_sketch(
            prefixes,
            prefix_dates=dates,
            start=start,
            end=end,
            vector_dim=vector_dim,
        ),
        support_start=lambda prefixes, dates, counts, end, initial, min_count, step, max_delta: (
            _prototype_support_aware_start(
                prefixes,
                prefix_dates=dates,
                prefix_counts=counts,
                end=end,
                initial_delta=initial,
                min_count=min_count,
                step_delta=step,
                max_delta=max_delta,
            )
        ),
        support_end=lambda prefixes, dates, counts, start, initial, min_count, step, max_delta: (
            _prototype_support_aware_end(
                prefixes,
                prefix_dates=dates,
                prefix_counts=counts,
                start=start,
                initial_delta=initial,
                min_count=min_count,
                step_delta=step,
                max_delta=max_delta,
            )
        ),
        score=lambda left, right, left_n, right_n: prototype_score(
            left,
            right,
            left_n=left_n,
            right_n=right_n,
        ),
        metrics=lambda left, right, left_n, right_n: prototype_metrics(
            left,
            right,
            left_n=left_n,
            right_n=right_n,
        ),
    )


def _validate_prototype_params(*, vector_dim: int, precision: str) -> None:
    if vector_dim <= 0:
        raise ValueError("vector_dim must be positive")
    if precision not in {"float16", "bfloat16", "float32"}:
        raise ValueError("precision must be float16, bfloat16, or float32")


def _bfloat16_round(array: np.ndarray) -> np.ndarray:
    """Round a float32 array to bfloat16 precision while keeping a float32 container."""
    rounded = array.astype(np.float32, copy=True)
    integers = rounded.view(np.uint32)
    integers[...] = (integers + np.uint32(0x8000)) & np.uint32(0xFFFF0000)
    return integers.view(np.float32)


def _prototype_atom_table(vector_dim: int) -> str:
    return f"prototype_atom_d{vector_dim}"


def _prototype_prefix_table(vector_dim: int) -> str:
    return f"prototype_prefix_d{vector_dim}"


def _delete_prototype_rows(
    connection: duckdb.DuckDBPyConnection,
    *,
    config_id: int,
    segment_key: str,
    vector_dim: int,
) -> None:
    for table in (_prototype_atom_table(vector_dim), _prototype_prefix_table(vector_dim)):
        connection.execute(
            f"DELETE FROM {table} WHERE config_id = ? AND segment_key = ?",
            [config_id, segment_key],
        )


def _prototype_atom_records(
    atom_sums: dict[tuple[str, pd.Timestamp], np.ndarray],
    atom_n: dict[tuple[str, pd.Timestamp], int],
    *,
    config_id: int,
    segment_key: str,
    vector_dim: int,
    precision: str,
) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for (concept_id, atom_start), vector_sum in sorted(
        atom_sums.items(),
        key=lambda item: item[0],
    ):
        atom_end = atom_start + pd.Timedelta(days=1)
        records.append(
            {
                "config_id": config_id,
                "concept_id": concept_id,
                "segment_key": segment_key,
                "atom_start": atom_start,
                "atom_end": atom_end,
                "n": atom_n[(concept_id, atom_start)],
                "vector_sum": vector_sum.astype(float).tolist(),
                "vector_dim": vector_dim,
                "precision": precision,
            }
        )
    return records


def _prototype_prefix_records(
    atom_sums: dict[tuple[str, pd.Timestamp], np.ndarray],
    atom_n: dict[tuple[str, pd.Timestamp], int],
    *,
    config_id: int,
    segment_key: str,
    vector_dim: int,
    precision: str,
    show_progress: bool,
) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    concept_ids = sorted({concept_id for concept_id, _date in atom_sums})
    for concept_id in progress_iter(
        concept_ids,
        enabled=show_progress,
        total=len(concept_ids),
        desc="Building prototype prefixes",
        unit="concepts",
    ):
        cumulative = np.zeros(vector_dim, dtype=np.float32)
        cumulative_n = 0
        dates = sorted(date for row_concept, date in atom_sums if row_concept == concept_id)
        for atom_start in dates:
            atom_end = atom_start + pd.Timedelta(days=1)
            cumulative += atom_sums[(concept_id, atom_start)]
            cumulative_n += atom_n[(concept_id, atom_start)]
            records.append(
                {
                    "config_id": config_id,
                    "concept_id": concept_id,
                    "segment_key": segment_key,
                    "atom_end": atom_end,
                    "cum_n": cumulative_n,
                    "cum_vector_sum": cumulative.astype(float).tolist(),
                    "vector_dim": vector_dim,
                    "precision": precision,
                }
            )
    return records


def _replace_prototype_atom_rows(
    connection: duckdb.DuckDBPyConnection,
    records: list[dict[str, object]],
    *,
    config_id: int,
    segment_key: str,
    vector_dim: int,
) -> None:
    table = _prototype_atom_table(vector_dim)
    connection.execute(
        f"DELETE FROM {table} WHERE config_id = ? AND segment_key = ?",
        [config_id, segment_key],
    )
    if not records:
        return
    frame = pd.DataFrame.from_records(records)
    for column in ["concept_id", "segment_key", "precision"]:
        frame[column] = frame[column].astype(str).astype(object)
    connection.register("_tracecc_prototype_atom", frame)
    try:
        connection.execute(
            f"""
            INSERT INTO {table} (
                config_id, concept_id, segment_key, atom_start, atom_end, n, vector_sum,
                vector_dim, precision
            )
            SELECT
                config_id, concept_id, segment_key, atom_start, atom_end, n,
                vector_sum::FLOAT[{vector_dim}], vector_dim, precision
            FROM _tracecc_prototype_atom
            ORDER BY config_id, segment_key, concept_id, atom_end
            """
        )
    finally:
        connection.unregister("_tracecc_prototype_atom")


def _replace_prototype_prefix_rows(
    connection: duckdb.DuckDBPyConnection,
    records: list[dict[str, object]],
    *,
    config_id: int,
    segment_key: str,
    vector_dim: int,
) -> None:
    table = _prototype_prefix_table(vector_dim)
    connection.execute(
        f"DELETE FROM {table} WHERE config_id = ? AND segment_key = ?",
        [config_id, segment_key],
    )
    if not records:
        return
    frame = pd.DataFrame.from_records(records)
    for column in ["concept_id", "segment_key", "precision"]:
        frame[column] = frame[column].astype(str).astype(object)
    connection.register("_tracecc_prototype_prefix", frame)
    try:
        connection.execute(
            f"""
            INSERT INTO {table} (
                config_id, concept_id, segment_key, atom_end, cum_n, cum_vector_sum,
                vector_dim, precision
            )
            SELECT
                config_id, concept_id, segment_key, atom_end, cum_n,
                cum_vector_sum::FLOAT[{vector_dim}], vector_dim, precision
            FROM _tracecc_prototype_prefix
            ORDER BY config_id, segment_key, concept_id, atom_end
            """
        )
    finally:
        connection.unregister("_tracecc_prototype_prefix")


def _detect_concept_prototype_drift(
    concept_id: str,
    concept_rows: pd.DataFrame,
    *,
    window_delta: pd.Timedelta,
    scale: str,
    baseline: str,
    vector_dim: int,
    show_progress: bool,
    support_runs: Sequence[tuple[int, int, int]],
    window_step_delta: pd.Timedelta,
    max_window_delta: pd.Timedelta | None,
) -> list[dict[str, object]]:
    dates = sorted(pd.to_datetime(concept_rows["atom_end"].unique()))
    if len(dates) < 2:
        return []
    prefix_data = _prototype_prefix_map(concept_rows, vector_dim=vector_dim)
    iterator = dates[1:]
    records: list[dict[str, object]] = []
    for min_support, min_current_count, min_baseline_count in support_runs:
        for endpoint in progress_iter(
            iterator,
            enabled=show_progress,
            total=len(iterator),
            desc=f"{concept_id} {baseline} {scale} support {min_support} windows",
            unit="windows",
        ):
            comparison_supported = True
            current_supported = True
            window_end = endpoint
            window_start, comparison_supported = _prototype_support_aware_start(
                prefix_data.prefixes,
                prefix_dates=prefix_data.dates,
                prefix_counts=prefix_data.counts,
                end=window_end,
                initial_delta=window_delta,
                min_count=min_baseline_count,
                step_delta=window_step_delta,
                max_delta=max_window_delta,
            )
            comparison_start = endpoint
            comparison_end, current_supported = _prototype_support_aware_end(
                prefix_data.prefixes,
                prefix_dates=prefix_data.dates,
                prefix_counts=prefix_data.counts,
                start=comparison_start,
                initial_delta=window_delta,
                min_count=min_current_count,
                step_delta=window_step_delta,
                max_delta=max_window_delta,
            )
            method = (
                "prototype32_adjacent"
                if vector_dim == 32
                else f"prototype{vector_dim}_adjacent"
            )

            if not comparison_supported or not current_supported:
                continue

            left_n, left_sum = _prototype_interval_sketch(
                prefix_data.prefixes,
                prefix_dates=prefix_data.dates,
                start=window_start,
                end=window_end,
                vector_dim=vector_dim,
            )
            right_n, right_sum = _prototype_interval_sketch(
                prefix_data.prefixes,
                prefix_dates=prefix_data.dates,
                start=comparison_start,
                end=comparison_end,
                vector_dim=vector_dim,
            )
            if left_n == 0 or right_n == 0:
                continue
            if left_n < min_baseline_count:
                continue
            if right_n < min_current_count:
                continue
            score = prototype_score(
                left_sum,
                right_sum,
                left_n=left_n,
                right_n=right_n,
            )
            records.append(
                {
                    "concept_id": concept_id,
                    "window_start": window_start,
                    "window_end": window_end,
                    "comparison_start": comparison_start,
                    "comparison_end": comparison_end,
                    "score": score,
                    "weighted_score": _effective_support_weight(left_n, right_n) * score,
                    "left_impurity": _prototype_impurity(left_sum, left_n),
                    "right_impurity": _prototype_impurity(right_sum, right_n),
                    "left_count": left_n,
                    "right_count": right_n,
                    "min_support": min_support,
                    "scale": scale,
                    "method": method,
                }
            )
    return records


def _effective_support_weight(left_n: int, right_n: int) -> float:
    total = left_n + right_n
    if total <= 0:
        return 0.0
    return float((left_n * right_n) / total)


def _prototype_impurity(vector_sum: np.ndarray, count: int) -> float:
    if count <= 0:
        return 0.0
    mean_vector = np.asarray(vector_sum, dtype=np.float32) / float(count)
    mean_norm_sq = float(np.dot(mean_vector, mean_vector))
    return float(count) * max(0.0, 1.0 - mean_norm_sq)


def _strongest_score_midpoint(
    scores: pd.DataFrame,
    concept_id: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.Timestamp | None:
    mask = (
        scores["concept_id"].astype(str).eq(concept_id)
        & (pd.to_datetime(scores["window_start"]) < end)
        & (pd.to_datetime(scores["window_end"]) > start)
    )
    overlapping = cast(pd.DataFrame, scores.loc[mask])
    if overlapping.empty:
        return None
    strongest_idx = cast(int, overlapping["weighted_score"].astype(float).idxmax())
    strongest = overlapping.loc[strongest_idx]
    ws = pd.Timestamp(strongest["window_start"])
    we = pd.Timestamp(strongest["window_end"])
    return ws + ((we - ws) / 2)


def _find_lowest_impurity_subinterval(
    prefix_data: _PrototypePrefixData,
    original_start: pd.Timestamp,
    original_end: pd.Timestamp,
    anchor_mid: pd.Timestamp,
    *,
    vector_dim: int,
    event_min_support: int,
    max_shrink: pd.Timedelta | None = None,
    contrast_fn: _ContrastFn | None = None,
) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    dates = prefix_data.dates
    shrink = max_shrink if max_shrink is not None else (original_end - original_start)
    start_limit = original_start + shrink
    end_limit = original_end - shrink
    start_dates = [d for d in dates if original_start <= d <= start_limit and d < original_end]
    end_dates = [d for d in dates if end_limit <= d <= original_end and d > original_start]
    if not start_dates or not end_dates:
        return None
    best: tuple[float, float, int, int, pd.Timestamp, pd.Timestamp] | None = None
    for s_date in start_dates:
        for e_date in end_dates:
            if e_date <= s_date:
                continue
            if not (s_date <= anchor_mid < e_date):
                continue
            n, vector_sum = _prototype_interval_sketch(
                prefix_data.prefixes,
                prefix_dates=dates,
                start=s_date,
                end=e_date,
                vector_dim=vector_dim,
            )
            if n < event_min_support:
                continue
            impurity = _prototype_impurity(vector_sum, n)
            normalized_impurity = impurity / n if n > 0 else float("inf")
            contrast = contrast_fn(s_date, e_date) if contrast_fn is not None else float("-inf")
            duration_ns = int((e_date - s_date).value)
            center = s_date + ((e_date - s_date) / 2)
            center_distance_ns = abs((center - anchor_mid).value)
            candidate = (
                normalized_impurity,
                -float(contrast),
                duration_ns,
                center_distance_ns,
                s_date,
                e_date,
            )
            if best is None or candidate[:4] < best[:4]:
                best = candidate
    if best is None:
        return None
    return best[4], best[5]


def _refine_multiscale_event_borders(
    events: pd.DataFrame,
    *,
    multiscale_scores: pd.DataFrame,
    prefix_groups: dict[str, _PrototypePrefixData],
    vector_dim: int,
    event_min_support: int,
    initial_delta: pd.Timedelta,
    support_step_delta: pd.Timedelta,
    max_delta: pd.Timedelta | None,
) -> pd.DataFrame:
    if events.empty or not prefix_groups:
        return events
    refined = events.copy()
    for iloc_idx in range(len(refined)):
        row = refined.iloc[iloc_idx]
        if pd.isna(row.get("comparison_start")) or pd.isna(row.get("comparison_end")):
            continue
        concept_id = str(row["concept_id"])
        prefix_data = prefix_groups.get(concept_id)
        if prefix_data is None:
            continue
        original_start = pd.Timestamp(row["window_start"])
        original_end = pd.Timestamp(row["window_end"])
        scale_value = row.get("scale")
        max_shrink: pd.Timedelta | None = None
        if pd.notna(scale_value) and str(scale_value).strip():
            try:
                _label, scale_delta = parse_window_spec(str(scale_value))
                max_shrink = scale_delta / 2
            except ValueError:
                max_shrink = None
        anchor_mid = _strongest_score_midpoint(
            multiscale_scores, concept_id, original_start, original_end,
        )
        if anchor_mid is None:
            continue
        original_comparison_start = pd.Timestamp(row["comparison_start"])

        def _candidate_contrast(start: pd.Timestamp, end: pd.Timestamp) -> float:
            comparison_end = start
            comparison_start, comparison_supported = _prototype_support_aware_start(
                prefix_data.prefixes,
                prefix_dates=prefix_data.dates,
                prefix_counts=prefix_data.counts,
                end=comparison_end,
                initial_delta=initial_delta,
                min_count=event_min_support,
                step_delta=support_step_delta,
                max_delta=max_delta,
            )
            if not comparison_supported:
                orig_left_n, _ = _prototype_interval_sketch(
                    prefix_data.prefixes,
                    prefix_dates=prefix_data.dates,
                    start=original_comparison_start,
                    end=comparison_end,
                    vector_dim=vector_dim,
                )
                if orig_left_n >= event_min_support:
                    comparison_start = original_comparison_start
                else:
                    return float("-inf")
            left_n, left_sum = _prototype_interval_sketch(
                prefix_data.prefixes,
                prefix_dates=prefix_data.dates,
                start=comparison_start,
                end=comparison_end,
                vector_dim=vector_dim,
            )
            right_n, right_sum = _prototype_interval_sketch(
                prefix_data.prefixes,
                prefix_dates=prefix_data.dates,
                start=start,
                end=end,
                vector_dim=vector_dim,
            )
            if left_n <= 0 or right_n <= 0:
                return float("-inf")
            return float(
                prototype_score(
                    left_sum,
                    right_sum,
                    left_n=left_n,
                    right_n=right_n,
                )
            )

        best = _find_lowest_impurity_subinterval(
            prefix_data, original_start, original_end, anchor_mid,
            vector_dim=vector_dim, event_min_support=event_min_support,
            max_shrink=max_shrink,
            contrast_fn=_candidate_contrast,
        )
        if best is None:
            continue
        refined_start, refined_end = best
        comparison_end = refined_start
        comparison_start, comparison_supported = _prototype_support_aware_start(
            prefix_data.prefixes,
            prefix_dates=prefix_data.dates,
            prefix_counts=prefix_data.counts,
            end=comparison_end,
            initial_delta=initial_delta,
            min_count=event_min_support,
            step_delta=support_step_delta,
            max_delta=max_delta,
        )
        if not comparison_supported:
            orig_left_n, _ = _prototype_interval_sketch(
                prefix_data.prefixes,
                prefix_dates=prefix_data.dates,
                start=original_comparison_start,
                end=comparison_end,
                vector_dim=vector_dim,
            )
            if orig_left_n >= event_min_support:
                comparison_start = original_comparison_start
            else:
                continue
        left_n, left_sum = _prototype_interval_sketch(
            prefix_data.prefixes,
            prefix_dates=prefix_data.dates,
            start=comparison_start,
            end=comparison_end,
            vector_dim=vector_dim,
        )
        right_n, right_sum = _prototype_interval_sketch(
            prefix_data.prefixes,
            prefix_dates=prefix_data.dates,
            start=refined_start,
            end=refined_end,
            vector_dim=vector_dim,
        )
        if left_n <= 0 or right_n <= 0:
            continue
        score = prototype_score(
            left_sum, right_sum, left_n=left_n, right_n=right_n,
        )
        left_impurity = _prototype_impurity(left_sum, left_n)
        right_impurity = _prototype_impurity(right_sum, right_n)
        weighted_score = _effective_support_weight(left_n, right_n) * score
        source_window_count = None
        source_score_max = None
        source_score_mean = None
        source_score_median = None
        concept_mask = multiscale_scores["concept_id"].astype(str).eq(concept_id)
        concept_scores = cast(pd.DataFrame, multiscale_scores.loc[concept_mask])
        overlapping = _scores_overlapping_period(
            concept_scores, refined_start, refined_end,
        )
        if not overlapping.empty:
            source_window_count = len(overlapping)
            score_col = (
                "weighted_score" if "weighted_score" in overlapping.columns else "score"
            )
            score_values = overlapping[score_col].astype(float)
            source_score_max = float(score_values.max())
            source_score_mean = float(score_values.mean())
            source_score_median = float(score_values.median())
        loc_idx = refined.index[iloc_idx]
        refined.at[loc_idx, "window_start"] = refined_start
        refined.at[loc_idx, "window_end"] = refined_end
        if "event_start" in refined.columns:
            refined.at[loc_idx, "event_start"] = refined_start
        if "event_end" in refined.columns:
            refined.at[loc_idx, "event_end"] = refined_end
        refined.at[loc_idx, "comparison_start"] = comparison_start
        refined.at[loc_idx, "comparison_end"] = comparison_end
        refined.at[loc_idx, "score"] = score
        refined.at[loc_idx, "weighted_score"] = weighted_score
        refined.at[loc_idx, "left_impurity"] = left_impurity
        refined.at[loc_idx, "right_impurity"] = right_impurity
        refined.at[loc_idx, "left_count"] = left_n
        refined.at[loc_idx, "right_count"] = right_n
        if source_window_count is not None and "source_window_count" in refined.columns:
            refined.at[loc_idx, "source_window_count"] = source_window_count
        if source_score_max is not None and "source_score_max" in refined.columns:
            refined.at[loc_idx, "source_score_max"] = source_score_max
        if source_score_mean is not None and "source_score_mean" in refined.columns:
            refined.at[loc_idx, "source_score_mean"] = source_score_mean
        if source_score_median is not None and "source_score_median" in refined.columns:
            refined.at[loc_idx, "source_score_median"] = source_score_median
    return refined


def _prototype_means(
    left_sum: np.ndarray,
    right_sum: np.ndarray,
    *,
    left_n: int,
    right_n: int,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    if left_n == 0 or right_n == 0:
        return None, None
    left_mean = left_sum.astype(float) / float(left_n)
    right_mean = right_sum.astype(float) / float(right_n)
    return left_mean, right_mean


def prototype_apd_left_right(
    left_sum: np.ndarray,
    right_sum: np.ndarray,
    *,
    left_n: int,
    right_n: int,
) -> float:
    left_mean, right_mean = _prototype_means(
        left_sum,
        right_sum,
        left_n=left_n,
        right_n=right_n,
    )
    if left_mean is None or right_mean is None:
        return 0.0
    return float(1.0 - np.dot(left_mean, right_mean))


def prototype_apd_right_right(
    right_sum: np.ndarray,
    *,
    right_n: int,
) -> float:
    if right_n == 0:
        return 0.0
    right_mean = right_sum.astype(float) / float(right_n)
    return float(1.0 - np.dot(right_mean, right_mean))


def prototype_metrics(
    left_sum: np.ndarray,
    right_sum: np.ndarray,
    *,
    left_n: int,
    right_n: int,
) -> dict[str, float]:
    """Return prototype drift and APD diagnostics from interval means."""
    left_mean, right_mean = _prototype_means(
        left_sum,
        right_sum,
        left_n=left_n,
        right_n=right_n,
    )
    if left_mean is None or right_mean is None:
        return {
            "score": 0.0,
            "apd_left_right": 0.0,
            "apd_right_right": 0.0,
        }
    delta = left_mean - right_mean
    apd_left_right = float(1.0 - np.dot(left_mean, right_mean))
    apd_right_right = float(1.0 - np.dot(right_mean, right_mean))
    return {
        "score": float(0.5 * np.dot(delta, delta)),
        "apd_left_right": apd_left_right,
        "apd_right_right": apd_right_right,
    }


def prototype_score(
    left_sum: np.ndarray,
    right_sum: np.ndarray,
    *,
    left_n: int,
    right_n: int,
) -> float:
    return prototype_metrics(
        left_sum,
        right_sum,
        left_n=left_n,
        right_n=right_n,
    )["score"]


def _resolve_concept_events(
    concept_id: str,
    candidates: pd.DataFrame,
    *,
    prefixes: _PrefixMap,
    prefix_dates: list[pd.Timestamp],
    prefix_counts: np.ndarray,
    merge_delta: pd.Timedelta,
    min_overlap: float,
    search_step_delta: pd.Timedelta,
    initial_delta: pd.Timedelta,
    support_step_delta: pd.Timedelta,
    max_delta: pd.Timedelta | None,
    boundary_min_support: int,
    event_min_support: int,
    boundary_mad_multiplier: float,
    lookback_delta: pd.Timedelta | None,
    lookahead_delta: pd.Timedelta | None,
    open_ended: bool,
    ops: _EventSketchOps,
) -> list[dict[str, object]]:
    clusters = _cluster_candidate_windows(
        candidates,
        merge_delta=merge_delta,
        min_overlap=min_overlap,
    )
    records: list[dict[str, object]] = []
    previous_event_end: pd.Timestamp | None = None
    for cluster in clusters:
        event = _resolve_event_boundaries(
            concept_id,
            cluster,
            prefixes=prefixes,
            prefix_dates=prefix_dates,
            prefix_counts=prefix_counts,
            search_step_delta=search_step_delta,
            initial_delta=initial_delta,
            support_step_delta=support_step_delta,
            max_delta=max_delta,
            boundary_min_support=boundary_min_support,
            event_min_support=event_min_support,
            boundary_mad_multiplier=boundary_mad_multiplier,
            lookback_delta=lookback_delta,
            lookahead_delta=lookahead_delta,
            search_after=previous_event_end,
            open_ended=open_ended,
            ops=ops,
        )
        if event is not None:
            records.append(event)
            previous_event_end = cast(pd.Timestamp, event["event_end"])
    return records


def _dedupe_resolved_events(events: pd.DataFrame) -> pd.DataFrame:
    """Merge clusters that resolve to the same final event interval."""
    frame = events.copy()
    defaults: dict[str, object] = {
        "apd_left_right": np.nan,
        "apd_right_right": np.nan,
        "source_score_mean": np.nan,
        "source_score_prominence": np.nan,
        "source_prominence_area": np.nan,
        "evidence_mode": np.nan,
        "episode_segment_start": np.nan,
        "episode_segment_end": np.nan,
        "episode_alarm_count": np.nan,
        "pelt_alarm_segment_count": np.nan,
        "pelt_support_score": np.nan,
        "pelt_boundary_aligned_start": np.nan,
        "pelt_boundary_aligned_end": np.nan,
        "topology_support_score": np.nan,
    }
    for column, default in defaults.items():
        if column not in frame.columns:
            frame[column] = default
    group_columns = [
        "concept_id",
        "window_start",
        "window_end",
        "comparison_start",
        "comparison_end",
        "event_date",
    ]
    deduped = (
        frame.groupby(group_columns, as_index=False)
        .agg(
            score=("score", "max"),
            left_count=("left_count", "max"),
            right_count=("right_count", "max"),
            min_support=("min_support", "first"),
            method=("method", "first"),
            event_start=("event_start", "first"),
            event_end=("event_end", "first"),
            boundary_status=("boundary_status", "first"),
            start_boundary_score=("start_boundary_score", "max"),
            end_boundary_score=("end_boundary_score", "max"),
            boundary_floor=("boundary_floor", "max"),
            boundary_min_support=("boundary_min_support", "first"),
            event_min_support=("event_min_support", "first"),
            start_left_count=("start_left_count", "max"),
            start_right_count=("start_right_count", "max"),
            end_left_count=("end_left_count", "max"),
            end_right_count=("end_right_count", "max"),
            source_window_count=("source_window_count", "sum"),
            source_score_max=("source_score_max", "max"),
            source_score_median=("source_score_median", "median"),
            source_score_mean=("source_score_mean", "median"),
            source_score_prominence=("source_score_prominence", "max"),
            source_prominence_area=("source_prominence_area", "sum"),
            evidence_mode=("evidence_mode", "first"),
            episode_segment_start=("episode_segment_start", "min"),
            episode_segment_end=("episode_segment_end", "max"),
            episode_alarm_count=("episode_alarm_count", "sum"),
            pelt_alarm_segment_count=("pelt_alarm_segment_count", "sum"),
            pelt_support_score=("pelt_support_score", "max"),
            pelt_boundary_aligned_start=("pelt_boundary_aligned_start", "first"),
            pelt_boundary_aligned_end=("pelt_boundary_aligned_end", "first"),
            topology_support_score=("topology_support_score", "max"),
            apd_left_right=("apd_left_right", "max"),
            apd_right_right=("apd_right_right", "max"),
        )
        .loc[:, EVENT_COLUMNS]
    )
    return cast(pd.DataFrame, deduped)


def _cluster_candidate_windows(
    candidates: pd.DataFrame,
    *,
    merge_delta: pd.Timedelta,
    min_overlap: float,
) -> list[pd.DataFrame]:
    ordered = candidates.sort_values(["window_start", "window_end", "score"]).reset_index(drop=True)
    clusters: list[pd.DataFrame] = []
    current_indices: list[int] = []
    current_start: pd.Timestamp | None = None
    current_end: pd.Timestamp | None = None
    current_midpoint: pd.Timestamp | None = None

    for index in range(len(ordered)):
        row = ordered.iloc[index]
        window_start = cast(pd.Timestamp, row["window_start"])
        window_end = cast(pd.Timestamp, row["window_end"])
        midpoint = window_start + ((window_end - window_start) / 2)
        if (
            current_start is None
            or current_end is None
            or current_midpoint is None
            or _windows_related(
                current_start,
                current_end,
                current_midpoint,
                window_start,
                window_end,
                midpoint,
                merge_delta=merge_delta,
                min_overlap=min_overlap,
            )
        ):
            current_indices.append(index)
            current_start = (
                window_start if current_start is None else min(current_start, window_start)
            )
            current_end = window_end if current_end is None else max(current_end, window_end)
            current_midpoint = current_start + ((current_end - current_start) / 2)
            continue

        clusters.append(cast(pd.DataFrame, ordered.loc[current_indices].copy()))
        current_indices = [index]
        current_start = window_start
        current_end = window_end
        current_midpoint = midpoint

    if current_indices:
        clusters.append(cast(pd.DataFrame, ordered.loc[current_indices].copy()))
    return clusters


def _windows_related(
    cluster_start: pd.Timestamp,
    cluster_end: pd.Timestamp,
    cluster_midpoint: pd.Timestamp,
    window_start: pd.Timestamp,
    window_end: pd.Timestamp,
    window_midpoint: pd.Timestamp,
    *,
    merge_delta: pd.Timedelta,
    min_overlap: float,
) -> bool:
    overlap = max(
        pd.Timedelta(0),
        min(cluster_end, window_end) - max(cluster_start, window_start),
    )
    window_duration = window_end - window_start
    if window_duration <= pd.Timedelta(0):
        window_duration = pd.Timedelta(1, unit="ns")
    overlap_ratio = float(overlap.value / max(window_duration.value, 1))
    midpoint_distance = abs(window_midpoint - cluster_midpoint)
    return overlap_ratio >= min_overlap or midpoint_distance <= merge_delta


def _resolve_event_boundaries(
    concept_id: str,
    cluster: pd.DataFrame,
    *,
    prefixes: _PrefixMap,
    prefix_dates: list[pd.Timestamp],
    prefix_counts: np.ndarray,
    search_step_delta: pd.Timedelta,
    initial_delta: pd.Timedelta,
    support_step_delta: pd.Timedelta,
    max_delta: pd.Timedelta | None,
    boundary_min_support: int,
    event_min_support: int,
    boundary_mad_multiplier: float,
    lookback_delta: pd.Timedelta | None,
    lookahead_delta: pd.Timedelta | None,
    search_after: pd.Timestamp | None,
    open_ended: bool,
    ops: _EventSketchOps,
) -> dict[str, object] | None:
    if not prefix_dates:
        return None

    peak = cast(pd.Series, cluster.sort_values("score", ascending=False).iloc[0])
    peak_start = cast(pd.Timestamp, peak["window_start"])
    peak_end = cast(pd.Timestamp, peak["window_end"])
    peak_comparison_start = cast(pd.Timestamp, peak["comparison_start"])
    peak_comparison_end = cast(pd.Timestamp, peak["comparison_end"])
    peak_min_support = int(peak["min_support"]) if "min_support" in peak.index else 0
    if peak_end <= peak_start:
        return None

    start_boundary, start_floor = _best_start_boundary(
        prefixes,
        prefix_dates=prefix_dates,
        prefix_counts=prefix_counts,
        peak_start=peak_start,
        peak_end=peak_end,
        lookback_delta=lookback_delta,
        search_after=search_after,
        search_step_delta=search_step_delta,
        initial_delta=initial_delta,
        support_step_delta=support_step_delta,
        max_delta=max_delta,
        min_support=boundary_min_support,
        boundary_mad_multiplier=boundary_mad_multiplier,
        ops=ops,
    )
    if start_boundary is None:
        return None

    event_start = cast(pd.Timestamp, start_boundary["split"])
    boundary_baseline_n = cast(int, start_boundary["baseline_n"])

    end_boundary, end_floor = _best_end_boundary(
        prefixes,
        prefix_dates=prefix_dates,
        prefix_counts=prefix_counts,
        event_start=event_start,
        peak_start=peak_start,
        peak_end=peak_end,
        lookahead_delta=lookahead_delta,
        search_step_delta=search_step_delta,
        initial_delta=initial_delta,
        support_step_delta=support_step_delta,
        max_delta=max_delta,
        min_support=boundary_min_support,
        boundary_mad_multiplier=boundary_mad_multiplier,
        ops=ops,
    )

    if end_boundary is None:
        if not open_ended:
            return None
        event_end = prefix_dates[-1]
        end_score = 0.0
        end_credible = False
    else:
        event_end = cast(pd.Timestamp, end_boundary["split"])
        end_score = cast(float, end_boundary["score"])
        end_credible = cast(bool, end_boundary["credible"])

    if event_end <= event_start:
        return None
    event_n, _event_counts = ops.interval(
        prefixes,
        prefix_dates,
        event_start,
        event_end,
    )
    evidence_baseline_start = (
        peak_comparison_start if peak_comparison_start < event_start else peak_comparison_end
    )
    evidence_baseline_end = event_start
    evidence_baseline_n, evidence_baseline_counts = ops.interval(
        prefixes,
        prefix_dates,
        evidence_baseline_start,
        evidence_baseline_end,
    )
    if evidence_baseline_n < event_min_support or event_n < event_min_support:
        return None

    final_score = ops.score(
        evidence_baseline_counts,
        _event_counts,
        evidence_baseline_n,
        event_n,
    )
    metrics = (
        ops.metrics(
            evidence_baseline_counts,
            _event_counts,
            evidence_baseline_n,
            event_n,
        )
        if ops.metrics is not None
        else {}
    )
    start_credible = cast(bool, start_boundary["credible"])
    boundary_status = _event_boundary_status(
        start_credible=start_credible,
        end_credible=end_credible,
        open_end=end_boundary is None,
    )
    score_series = cast(pd.Series, cluster["score"])
    boundary_floor = max(start_floor, end_floor)
    return {
        "concept_id": concept_id,
        "window_start": event_start,
        "window_end": event_end,
        "comparison_start": evidence_baseline_start,
        "comparison_end": evidence_baseline_end,
        "score": final_score,
        "left_count": evidence_baseline_n,
        "right_count": event_n,
        "min_support": peak_min_support,
        "method": ops.method_label,
        "event_date": peak_start,
        "event_start": event_start,
        "event_end": event_end,
        "boundary_status": boundary_status,
        "start_boundary_score": cast(float, start_boundary["score"]),
        "end_boundary_score": end_score,
        "boundary_floor": boundary_floor,
        "boundary_min_support": boundary_min_support,
        "event_min_support": event_min_support,
        "start_left_count": boundary_baseline_n,
        "start_right_count": cast(int, start_boundary["event_n"]),
        "end_left_count": event_n if end_boundary is None else cast(int, end_boundary["event_n"]),
        "end_right_count": 0 if end_boundary is None else cast(int, end_boundary["post_n"]),
        "source_window_count": len(cluster),
        "source_score_max": float(score_series.max()),
        "source_score_median": float(score_series.median()),
        "apd_left_right": metrics.get("apd_left_right"),
        "apd_right_right": metrics.get("apd_right_right"),
    }


def _best_start_boundary(
    prefixes: _PrefixMap,
    *,
    prefix_dates: list[pd.Timestamp],
    prefix_counts: np.ndarray,
    peak_start: pd.Timestamp,
    peak_end: pd.Timestamp,
    lookback_delta: pd.Timedelta | None,
    search_after: pd.Timestamp | None,
    search_step_delta: pd.Timedelta,
    initial_delta: pd.Timedelta,
    support_step_delta: pd.Timedelta,
    max_delta: pd.Timedelta | None,
    min_support: int,
    boundary_mad_multiplier: float,
    ops: _EventSketchOps,
) -> tuple[dict[str, object] | None, float]:
    search_start = prefix_dates[0]
    if lookback_delta is not None:
        search_start = max(search_start, peak_start - lookback_delta)
    if search_after is not None:
        search_start = max(search_start, search_after)
    search_end = peak_start
    candidates: list[dict[str, object]] = []
    for split in _candidate_splits(search_start, search_end, search_step_delta):
        if split >= peak_end:
            continue
        baseline_start, baseline_supported = ops.support_start(
            prefixes,
            prefix_dates,
            prefix_counts,
            split,
            initial_delta,
            min_support,
            support_step_delta,
            max_delta,
        )
        if not baseline_supported:
            continue
        baseline_n, baseline_counts = ops.interval(
            prefixes,
            prefix_dates,
            baseline_start,
            split,
        )
        event_n, event_counts = ops.interval(
            prefixes,
            prefix_dates,
            split,
            peak_end,
        )
        if baseline_n < min_support or event_n < min_support:
            continue
        score = ops.score(
            baseline_counts,
            event_counts,
            baseline_n,
            event_n,
        )
        candidates.append(
            {
                "split": split,
                "baseline_start": baseline_start,
                "baseline_n": baseline_n,
                "event_n": event_n,
                "baseline_counts": baseline_counts,
                "score": score,
            }
        )
    floor = _boundary_floor(
        [cast(float, candidate["score"]) for candidate in candidates],
        boundary_mad_multiplier,
    )
    if not candidates:
        return None, floor
    for candidate in candidates:
        score = cast(float, candidate["score"])
        candidate["credible"] = score > floor and score > 0.0
    credible = [candidate for candidate in candidates if cast(bool, candidate["credible"])]
    if credible:
        return max(credible, key=lambda candidate: cast(float, candidate["score"])), floor
    return max(candidates, key=lambda candidate: cast(float, candidate["score"])), floor


def _best_end_boundary(
    prefixes: _PrefixMap,
    *,
    prefix_dates: list[pd.Timestamp],
    prefix_counts: np.ndarray,
    event_start: pd.Timestamp,
    peak_start: pd.Timestamp,
    peak_end: pd.Timestamp,
    lookahead_delta: pd.Timedelta | None,
    search_step_delta: pd.Timedelta,
    initial_delta: pd.Timedelta,
    support_step_delta: pd.Timedelta,
    max_delta: pd.Timedelta | None,
    min_support: int,
    boundary_mad_multiplier: float,
    ops: _EventSketchOps,
) -> tuple[dict[str, object] | None, float]:
    search_start = max(peak_start, event_start + search_step_delta)
    search_end = prefix_dates[-1]
    if lookahead_delta is not None:
        search_end = min(search_end, peak_end + lookahead_delta)
    candidates: list[dict[str, object]] = []
    for split in _candidate_splits(search_start, search_end, search_step_delta):
        if split <= event_start or split >= prefix_dates[-1]:
            continue
        post_end, post_supported = ops.support_end(
            prefixes,
            prefix_dates,
            prefix_counts,
            split,
            initial_delta,
            min_support,
            support_step_delta,
            max_delta,
        )
        if not post_supported:
            continue
        event_n, event_counts = ops.interval(
            prefixes,
            prefix_dates,
            event_start,
            split,
        )
        post_n, post_counts = ops.interval(
            prefixes,
            prefix_dates,
            split,
            post_end,
        )
        if event_n < min_support or post_n < min_support:
            continue
        score = ops.score(
            event_counts,
            post_counts,
            event_n,
            post_n,
        )
        candidates.append({"split": split, "event_n": event_n, "post_n": post_n, "score": score})
    floor = _boundary_floor(
        [cast(float, candidate["score"]) for candidate in candidates],
        boundary_mad_multiplier,
    )
    if not candidates:
        return None, floor
    for candidate in candidates:
        score = cast(float, candidate["score"])
        candidate["credible"] = score > floor and score > 0.0
    credible = [candidate for candidate in candidates if cast(bool, candidate["credible"])]
    if credible:
        return min(credible, key=lambda candidate: cast(pd.Timestamp, candidate["split"])), floor
    return None, floor


def _candidate_splits(
    start: pd.Timestamp,
    end: pd.Timestamp,
    step_delta: pd.Timedelta,
) -> Iterable[pd.Timestamp]:
    split = start
    while split <= end:
        yield split
        split += step_delta


def _boundary_floor(scores: list[float], multiplier: float) -> float:
    if not scores:
        return 0.0
    values = np.asarray(scores, dtype=float)
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    if mad > 0.0:
        return median + (multiplier * mad)
    return median


def _event_boundary_status(
    *,
    start_credible: bool,
    end_credible: bool,
    open_end: bool,
) -> str:
    if open_end:
        return "open_end"
    if not start_credible:
        return "weak_start"
    if end_credible:
        return "closed"
    return "weak_end"


def _event_search_bounds(cluster: pd.DataFrame) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Return the candidate split interval implied by clustered high-drift windows."""
    methods = cluster["method"].astype(str)
    if bool(methods.str.endswith("_adjacent").any()):
        starts = [
            cast(pd.Timestamp, cluster["window_start"].min()),
            cast(pd.Timestamp, cluster["comparison_start"].min()),
        ]
        ends = [
            cast(pd.Timestamp, cluster["window_end"].max()),
            cast(pd.Timestamp, cluster["comparison_end"].max()),
        ]
        return min(starts), max(ends)
    return (
        cast(pd.Timestamp, cluster["window_start"].min()),
        cast(pd.Timestamp, cluster["window_end"].max()),
    )

def _prefix_map(
    rows: pd.DataFrame,
    *,
    num_rows: int,
    bucket_count: int,
) -> dict[pd.Timestamp, tuple[int, np.ndarray]]:
    prefixes: dict[pd.Timestamp, tuple[int, np.ndarray]] = {}
    for atom_end, date_rows in rows.groupby("atom_end"):
        counts = np.zeros((num_rows, bucket_count), dtype=np.uint64)
        cum_n = 0
        for row_id, row_n, row_counts in date_rows[["row_id", "cum_n", "cum_counts"]].itertuples(
            index=False,
            name=None,
        ):
            counts[int(row_id)] = np.asarray(row_counts, dtype=np.uint64)
            cum_n = int(row_n)
        atom_timestamp = cast(pd.Timestamp, pd.Timestamp(str(atom_end)))
        prefixes[atom_timestamp] = (cum_n, counts)
    return prefixes


def _prototype_prefix_map(
    rows: pd.DataFrame,
    *,
    vector_dim: int,
) -> _PrototypePrefixData:
    prefixes: dict[pd.Timestamp, tuple[int, np.ndarray]] = {}
    for atom_end, date_rows in rows.groupby("atom_end"):
        row = date_rows.iloc[-1]
        atom_timestamp = cast(pd.Timestamp, pd.Timestamp(str(atom_end)))
        prefixes[atom_timestamp] = (
            int(row["cum_n"]),
            np.asarray(row["cum_vector_sum"], dtype=np.float32),
        )
    dates = sorted(prefixes)
    counts = np.fromiter((prefixes[timestamp][0] for timestamp in dates), dtype=np.int64)
    return _PrototypePrefixData(prefixes=prefixes, dates=dates, counts=counts)


def _interval_sketch(
    prefixes: dict[pd.Timestamp, tuple[int, np.ndarray]],
    *,
    prefix_dates: list[pd.Timestamp],
    start: pd.Timestamp,
    end: pd.Timestamp,
    num_rows: int,
    bucket_count: int,
) -> tuple[int, np.ndarray]:
    end_n, end_counts = _prefix_at_or_before(
        prefixes,
        prefix_dates=prefix_dates,
        timestamp=end,
        num_rows=num_rows,
        bucket_count=bucket_count,
    )
    start_n, start_counts = _prefix_at_or_before(
        prefixes,
        prefix_dates=prefix_dates,
        timestamp=start,
        num_rows=num_rows,
        bucket_count=bucket_count,
    )
    return end_n - start_n, end_counts - start_counts


def _interval_count(
    prefixes: dict[pd.Timestamp, tuple[int, np.ndarray]],
    *,
    prefix_dates: list[pd.Timestamp],
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> int:
    end_n = _prefix_count_at_or_before(prefixes, prefix_dates=prefix_dates, timestamp=end)
    start_n = _prefix_count_at_or_before(prefixes, prefix_dates=prefix_dates, timestamp=start)
    return end_n - start_n


def _prototype_interval_sketch(
    prefixes: dict[pd.Timestamp, tuple[int, np.ndarray]],
    *,
    prefix_dates: list[pd.Timestamp],
    start: pd.Timestamp,
    end: pd.Timestamp,
    vector_dim: int,
) -> tuple[int, np.ndarray]:
    end_n, end_sum = _prototype_prefix_at_or_before(
        prefixes,
        prefix_dates=prefix_dates,
        timestamp=end,
        vector_dim=vector_dim,
    )
    start_n, start_sum = _prototype_prefix_at_or_before(
        prefixes,
        prefix_dates=prefix_dates,
        timestamp=start,
        vector_dim=vector_dim,
    )
    return end_n - start_n, end_sum - start_sum


def _prefix_count_at_or_before(
    prefixes: dict[pd.Timestamp, tuple[int, np.ndarray]],
    *,
    prefix_dates: list[pd.Timestamp],
    timestamp: pd.Timestamp,
) -> int:
    index = bisect_right(prefix_dates, timestamp) - 1
    if index < 0:
        return 0
    return prefixes[prefix_dates[index]][0]


def _prefix_at_or_before(
    prefixes: dict[pd.Timestamp, tuple[int, np.ndarray]],
    *,
    prefix_dates: list[pd.Timestamp],
    timestamp: pd.Timestamp,
    num_rows: int,
    bucket_count: int,
) -> tuple[int, np.ndarray]:
    index = bisect_right(prefix_dates, timestamp) - 1
    if index < 0:
        return 0, np.zeros((num_rows, bucket_count), dtype=np.uint64)
    return prefixes[prefix_dates[index]]


def _prototype_prefix_at_or_before(
    prefixes: dict[pd.Timestamp, tuple[int, np.ndarray]],
    *,
    prefix_dates: list[pd.Timestamp],
    timestamp: pd.Timestamp,
    vector_dim: int,
) -> tuple[int, np.ndarray]:
    index = bisect_right(prefix_dates, timestamp) - 1
    if index < 0:
        return 0, np.zeros(vector_dim, dtype=np.float32)
    return prefixes[prefix_dates[index]]


def _prototype_support_aware_start(
    prefixes: dict[pd.Timestamp, tuple[int, np.ndarray]],
    *,
    prefix_dates: list[pd.Timestamp],
    prefix_counts: np.ndarray,
    end: pd.Timestamp,
    initial_delta: pd.Timedelta,
    min_count: int,
    step_delta: pd.Timedelta,
    max_delta: pd.Timedelta | None,
) -> tuple[pd.Timestamp, bool]:
    if min_count <= 0:
        return end - initial_delta, True

    limit_delta = max_delta or (end - prefix_dates[0])
    if limit_delta < initial_delta:
        limit_delta = initial_delta
    initial_start = end - initial_delta
    limit_start = end - limit_delta
    end_index = bisect_right(prefix_dates, end) - 1
    end_count = 0 if end_index < 0 else int(prefix_counts[end_index])
    limit_index = bisect_right(prefix_dates, limit_start) - 1
    limit_count = 0 if limit_index < 0 else int(prefix_counts[limit_index])
    if end_count - limit_count < min_count:
        return limit_start, False

    threshold = end_count - min_count
    next_disallowed_index = int(np.searchsorted(prefix_counts, threshold, side="right"))
    if next_disallowed_index >= len(prefix_dates):
        return initial_start, True
    latest_valid_start = prefix_dates[next_disallowed_index] - pd.Timedelta(1, unit="ns")
    return (
        _step_aligned_start_at_or_before(
            latest_valid_start,
            initial_start=initial_start,
            step_delta=step_delta,
            limit_start=limit_start,
        ),
        True,
    )


def _prototype_support_aware_end(
    prefixes: dict[pd.Timestamp, tuple[int, np.ndarray]],
    *,
    prefix_dates: list[pd.Timestamp],
    prefix_counts: np.ndarray,
    start: pd.Timestamp,
    initial_delta: pd.Timedelta,
    min_count: int,
    step_delta: pd.Timedelta,
    max_delta: pd.Timedelta | None,
) -> tuple[pd.Timestamp, bool]:
    if min_count <= 0:
        return start + initial_delta, True

    limit_delta = max_delta or (prefix_dates[-1] - start)
    if limit_delta < initial_delta:
        limit_delta = initial_delta
    initial_end = start + initial_delta
    limit_end = start + limit_delta
    start_index = bisect_right(prefix_dates, start) - 1
    start_count = 0 if start_index < 0 else int(prefix_counts[start_index])
    limit_index = bisect_right(prefix_dates, limit_end) - 1
    if limit_index < 0 or int(prefix_counts[limit_index]) - start_count < min_count:
        return limit_end, False

    target = start_count + min_count
    required_index = int(np.searchsorted(prefix_counts, target, side="left"))
    required_end = prefix_dates[required_index]
    return (
        _step_aligned_end_at_or_after(
            required_end,
            initial_end=initial_end,
            step_delta=step_delta,
            limit_end=limit_end,
        ),
        True,
    )


def _step_aligned_start_at_or_before(
    latest_valid_start: pd.Timestamp,
    *,
    initial_start: pd.Timestamp,
    step_delta: pd.Timedelta,
    limit_start: pd.Timestamp,
) -> pd.Timestamp:
    if initial_start <= latest_valid_start:
        return initial_start
    step_ns = step_delta.value
    offset_ns = initial_start.value - latest_valid_start.value
    steps = (offset_ns + step_ns - 1) // step_ns
    candidate = initial_start - (steps * step_delta)
    return max(candidate, limit_start)


def _step_aligned_end_at_or_after(
    earliest_valid_end: pd.Timestamp,
    *,
    initial_end: pd.Timestamp,
    step_delta: pd.Timedelta,
    limit_end: pd.Timestamp,
) -> pd.Timestamp:
    if earliest_valid_end <= initial_end:
        return initial_end
    step_ns = step_delta.value
    offset_ns = earliest_valid_end.value - initial_end.value
    steps = (offset_ns + step_ns - 1) // step_ns
    candidate = initial_end + (steps * step_delta)
    return min(candidate, limit_end)


def _store_drift_scores(connection: duckdb.DuckDBPyConnection, scores: pd.DataFrame) -> None:
    connection.execute("DELETE FROM drift_scores")
    if scores.empty:
        return
    frame = scores.copy()
    frame["concept_id"] = frame["concept_id"].astype(str).astype(object)
    frame["method"] = frame["method"].astype(str).astype(object)
    if "min_support" not in frame.columns:
        frame["min_support"] = 0
    if "scale" not in frame.columns:
        frame["scale"] = ""
    frame["scale"] = frame["scale"].astype(str).astype(object)
    if "weighted_score" not in frame.columns:
        frame["weighted_score"] = frame["score"].astype(float)
    if "left_impurity" not in frame.columns:
        frame["left_impurity"] = 0.0
    if "right_impurity" not in frame.columns:
        frame["right_impurity"] = 0.0
    connection.register("_tracecc_drift_scores", frame)
    try:
        connection.execute(
            """
            INSERT INTO drift_scores (
                concept_id,
                window_start,
                window_end,
                comparison_start,
                comparison_end,
                score,
                weighted_score,
                left_impurity,
                right_impurity,
                left_count,
                right_count,
                min_support,
                scale,
                method
            )
            SELECT
                concept_id,
                window_start,
                window_end,
                comparison_start,
                comparison_end,
                score,
                weighted_score,
                left_impurity,
                right_impurity,
                left_count,
                right_count,
                min_support,
                scale,
                method
            FROM _tracecc_drift_scores
            """
        )
    finally:
        connection.unregister("_tracecc_drift_scores")


def _write_event_outputs(result: pd.DataFrame, out_dir: Path | None) -> None:
    if out_dir is None:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_dir / "events.csv", index=False)
    result.to_parquet(out_dir / "events.parquet", index=False)
    result.to_csv(out_dir / "event_scores.csv", index=False)
    result.to_parquet(out_dir / "event_scores.parquet", index=False)
