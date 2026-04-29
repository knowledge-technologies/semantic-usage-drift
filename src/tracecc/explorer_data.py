"""Interactive explorer queries and manual period analysis helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import duckdb
import numpy as np
import pandas as pd

from tracecc.inventory import (
    CommunitySummary,
    _cluster_occurrences,
    _occurrence_vectors,
    _sample_occurrences,
    _summarize_joint_communities,
    _target_sample_size,
)
from tracecc.sketch import (
    DEFAULT_PROTOTYPE_PRECISION,
    DEFAULT_VECTOR_DIM,
    quantized_normalized_prefix,
)
from tracecc.snippets import _period_occurrences, _score_prototype_occurrences


@dataclass(frozen=True)
class SelectedInterval:
    start: pd.Timestamp
    end: pd.Timestamp

    @property
    def display_start(self) -> str:
        return self.start.strftime("%Y-%m-%d")

    @property
    def display_end(self) -> str:
        return (self.end - pd.Timedelta(days=1)).strftime("%Y-%m-%d")


@dataclass(frozen=True)
class SideSelectionSummary:
    intervals: list[SelectedInterval]
    occurrence_count: int
    sampled_count: int


@dataclass(frozen=True)
class ManualSenseAnalysis:
    concept_id: str
    baseline: SideSelectionSummary
    current: SideSelectionSummary
    communities: list[CommunitySummary]
    realized_mutual_k: int
    graph_density: float
    snippets: pd.DataFrame


def search_terms(
    connection: duckdb.DuckDBPyConnection,
    *,
    query: str = "",
    limit: int = 50,
) -> list[dict[str, str]]:
    """Return concept options for the explorer term selector."""
    if limit <= 0:
        raise ValueError("limit must be positive")

    like = f"%{query.strip().lower()}%"
    frame = connection.execute(
        """
        WITH concept_totals AS (
            SELECT concept_id, COUNT(*) AS occurrence_count
            FROM occurrences
            GROUP BY concept_id
        ),
        target_counts AS (
            SELECT
                concept_id,
                lower(term) AS normalized_term,
                MIN(term) AS display_term,
                COUNT(*) AS term_occurrence_count
            FROM occurrences
            GROUP BY concept_id, lower(term)
        ),
        target_terms AS (
            SELECT
                t.concept_id AS concept_id,
                t.term AS term,
                COALESCE(tc.term_occurrence_count, 0) AS term_occurrence_count
            FROM targets t
            LEFT JOIN target_counts tc
              ON tc.concept_id = t.concept_id
             AND tc.normalized_term = lower(t.term)
        ),
        target_options AS (
            SELECT
                tt.concept_id AS concept_id,
                MIN(tt.term) AS display_term,
                COALESCE(MAX(ct.occurrence_count), 0) AS occurrence_count
            FROM target_terms tt
            LEFT JOIN concept_totals ct
              ON ct.concept_id = tt.concept_id
            WHERE ? = '%%'
               OR lower(tt.term) LIKE ?
               OR lower(tt.concept_id) LIKE ?
            GROUP BY tt.concept_id
        ),
        occurrence_only_options AS (
            SELECT
                tc.concept_id AS concept_id,
                MIN(tc.display_term) AS display_term,
                MAX(ctt.occurrence_count) AS occurrence_count
            FROM target_counts tc
            LEFT JOIN concept_totals ctt
              ON ctt.concept_id = tc.concept_id
            WHERE NOT EXISTS (
                SELECT 1
                FROM targets t
                WHERE t.concept_id = tc.concept_id
                  AND lower(t.term) = tc.normalized_term
            )
              AND (
                ? = '%%'
                OR tc.normalized_term LIKE ?
                OR lower(tc.concept_id) LIKE ?
              )
            GROUP BY tc.concept_id
        ),
        combined AS (
            SELECT * FROM target_options
            UNION ALL
            SELECT * FROM occurrence_only_options
        )
        SELECT
            concept_id,
            display_term,
            occurrence_count
        FROM combined
        ORDER BY occurrence_count DESC, display_term, concept_id
        LIMIT ?
        """,
        [like, like, like, like, like, like, limit],
    ).fetchdf()
    return [
        {
            "label": (
                f"{row['display_term']!s} [{row['concept_id']!s}] "
                f"({int(row['occurrence_count'])} occurrences)"
            ),
            "value": str(row["concept_id"]),
        }
        for _index, row in frame.iterrows()
    ]


def concept_timeline(
    connection: duckdb.DuckDBPyConnection,
    *,
    concept_id: str,
) -> pd.DataFrame:
    """Return daily occurrence counts for one concept."""
    frame = connection.execute(
        """
        SELECT CAST(timestamp AS DATE) AS day, COUNT(*) AS occurrence_count
        FROM occurrences
        WHERE concept_id = ?
        GROUP BY day
        ORDER BY day
        """,
        [concept_id],
    ).fetchdf()
    if frame.empty:
        return pd.DataFrame(columns=["day", "occurrence_count"])
    frame["day"] = pd.to_datetime(frame["day"]).dt.normalize()
    frame["occurrence_count"] = frame["occurrence_count"].astype(int)
    return frame


def concept_multiscale_scores(
    connection: duckdb.DuckDBPyConnection,
    *,
    concept_id: str,
) -> pd.DataFrame:
    """Return timeline-ready drift scores for one concept across support scales."""
    frame = connection.execute(
        """
        SELECT
            concept_id,
            window_start,
            window_end,
            comparison_start,
            comparison_end,
            score,
            weighted_score,
            min_support,
            scale,
            method
        FROM drift_scores
        WHERE concept_id = ?
        ORDER BY window_start, scale, min_support
        """,
        [concept_id],
    ).fetchdf()
    if frame.empty:
        return pd.DataFrame(
            columns=[
                "concept_id",
                "window_start",
                "window_end",
                "comparison_start",
                "comparison_end",
                "score",
                "weighted_score",
                "min_support",
                "scale",
                "method",
            ]
        )
    frame["window_start"] = pd.to_datetime(frame["window_start"])
    frame["window_end"] = pd.to_datetime(frame["window_end"])
    frame["comparison_start"] = pd.to_datetime(frame["comparison_start"])
    frame["comparison_end"] = pd.to_datetime(frame["comparison_end"])
    frame["min_support"] = frame["min_support"].fillna(0).astype(int)
    if "weighted_score" in frame.columns:
        frame["weighted_score"] = frame["weighted_score"].astype(float)
    if "scale" in frame.columns:
        frame["scale"] = frame["scale"].fillna("").astype(str)
    methods = cast(pd.Series, frame["method"]).astype(str)
    frame["timeline_x"] = frame["window_start"].where(
        ~methods.str.endswith("_adjacent"),
        frame["comparison_start"],
    )
    return frame.sort_values(["timeline_x", "scale", "min_support"]).reset_index(drop=True)


def merge_intervals(raw_intervals: list[dict[str, object]] | None) -> list[SelectedInterval]:
    """Normalize inclusive date rows into merged half-open intervals."""
    normalized: list[SelectedInterval] = []
    for row in raw_intervals or []:
        start_text = str(row.get("start_date", "")).strip()
        end_text = str(row.get("end_date", "")).strip()
        if not start_text or not end_text:
            continue
        start = cast(pd.Timestamp, pd.Timestamp(start_text)).normalize()
        inclusive_end = cast(pd.Timestamp, pd.Timestamp(end_text)).normalize()
        if inclusive_end < start:
            raise ValueError("end_date must be on or after start_date")
        normalized.append(
            SelectedInterval(
                start=start,
                end=inclusive_end + pd.Timedelta(days=1),
            )
        )
    if not normalized:
        return []

    ordered = sorted(normalized, key=lambda interval: (interval.start, interval.end))
    merged = [ordered[0]]
    for interval in ordered[1:]:
        current = merged[-1]
        if interval.start <= current.end:
            merged[-1] = SelectedInterval(
                start=current.start,
                end=max(current.end, interval.end),
            )
            continue
        merged.append(interval)
    return merged


def analyze_manual_selection(
    connection: duckdb.DuckDBPyConnection,
    *,
    concept_id: str,
    baseline_periods: list[dict[str, object]] | None,
    current_periods: list[dict[str, object]] | None,
    sample_fraction: float = 0.30,
    min_sample: int = 500,
    max_sample: int = 2000,
    mutual_k: int = 20,
    tiny_fraction: float = 0.02,
    snippet_top: int = 5,
    snippet_context_words: int = 12,
    vector_dim: int = DEFAULT_VECTOR_DIM,
    precision: str = DEFAULT_PROTOTYPE_PRECISION,
    seed: int = 13,
) -> ManualSenseAnalysis:
    """Analyze manually selected baseline/current interval sets."""
    baseline = merge_intervals(baseline_periods)
    current = merge_intervals(current_periods)
    if not baseline:
        raise ValueError("baseline selection is empty")
    if not current:
        raise ValueError("current selection is empty")
    _validate_no_cross_overlap(baseline, current)

    baseline_vectors = _load_side_vectors(connection, concept_id=concept_id, intervals=baseline)
    current_vectors = _load_side_vectors(connection, concept_id=concept_id, intervals=current)
    if baseline_vectors.empty:
        raise ValueError("baseline selection contains no occurrences")
    if current_vectors.empty:
        raise ValueError("current selection contains no occurrences")

    baseline_target = _target_sample_size(
        len(baseline_vectors),
        sample_fraction=sample_fraction,
        min_sample=min_sample,
        max_sample=max_sample,
    )
    current_target = _target_sample_size(
        len(current_vectors),
        sample_fraction=sample_fraction,
        min_sample=min_sample,
        max_sample=max_sample,
    )
    balanced_nodes = min(
        len(baseline_vectors),
        len(current_vectors),
        baseline_target,
        current_target,
    )
    if balanced_nodes <= 0:
        raise ValueError("no occurrences remain after balancing the selected sides")

    baseline_sampled = _sample_occurrences(
        baseline_vectors,
        sample_size=balanced_nodes,
        seed=seed,
    ).copy()
    current_sampled = _sample_occurrences(
        current_vectors,
        sample_size=balanced_nodes,
        seed=seed + 1,
    ).copy()
    baseline_sampled["side"] = "baseline"
    current_sampled["side"] = "current"
    joint = pd.concat([baseline_sampled, current_sampled], ignore_index=True)

    cluster_result = _cluster_occurrences(
        joint,
        mutual_k=mutual_k,
        tiny_fraction=tiny_fraction,
        seed=seed,
    )
    communities = _summarize_joint_communities(
        joint,
        cluster_result.labels,
        baseline_total=balanced_nodes,
        current_total=balanced_nodes,
    )

    snippets = _manual_snippets(
        connection,
        concept_id=concept_id,
        baseline=baseline,
        current=current,
        top=snippet_top,
        context_words=snippet_context_words,
        vector_dim=vector_dim,
        precision=precision,
    )

    return ManualSenseAnalysis(
        concept_id=concept_id,
        baseline=SideSelectionSummary(
            intervals=baseline,
            occurrence_count=len(baseline_vectors),
            sampled_count=balanced_nodes,
        ),
        current=SideSelectionSummary(
            intervals=current,
            occurrence_count=len(current_vectors),
            sampled_count=balanced_nodes,
        ),
        communities=communities,
        realized_mutual_k=cluster_result.realized_mutual_k,
        graph_density=cluster_result.graph_density,
        snippets=snippets,
    )


def _validate_no_cross_overlap(
    baseline: list[SelectedInterval],
    current: list[SelectedInterval],
) -> None:
    for left in baseline:
        for right in current:
            if max(left.start, right.start) < min(left.end, right.end):
                raise ValueError("baseline and current selections must not overlap")


def _load_side_vectors(
    connection: duckdb.DuckDBPyConnection,
    *,
    concept_id: str,
    intervals: list[SelectedInterval],
) -> pd.DataFrame:
    frames = [
        _occurrence_vectors(
            connection,
            concept_id=concept_id,
            start=interval.start,
            end=interval.end,
        )
        for interval in intervals
    ]
    return _concat_unique_occurrences(frames)


def _manual_snippets(
    connection: duckdb.DuckDBPyConnection,
    *,
    concept_id: str,
    baseline: list[SelectedInterval],
    current: list[SelectedInterval],
    top: int,
    context_words: int,
    vector_dim: int,
    precision: str,
) -> pd.DataFrame:
    baseline_occurrences = _load_occurrence_details(
        connection,
        concept_id=concept_id,
        intervals=baseline,
    )
    current_occurrences = _load_occurrence_details(
        connection,
        concept_id=concept_id,
        intervals=current,
    )
    if baseline_occurrences.empty or current_occurrences.empty:
        return pd.DataFrame(
            columns=[
                "side",
                "rank",
                "timestamp",
                "term",
                "snippet",
                "contribution_score",
                "occurrence_id",
                "document_id",
            ]
        )

    baseline_sum, baseline_n = _reference_sum_and_count(
        baseline_occurrences,
        vector_dim=vector_dim,
        precision=precision,
    )
    current_sum, current_n = _reference_sum_and_count(
        current_occurrences,
        vector_dim=vector_dim,
        precision=precision,
    )
    current_rows = _score_prototype_occurrences(
        current_occurrences,
        reference_sum=baseline_sum,
        reference_n=baseline_n,
        vector_dim=vector_dim,
        precision=precision,
        context_words=context_words,
        top=top,
    )
    baseline_rows = _score_prototype_occurrences(
        baseline_occurrences,
        reference_sum=current_sum,
        reference_n=current_n,
        vector_dim=vector_dim,
        precision=precision,
        context_words=context_words,
        top=top,
    )

    rows: list[dict[str, object]] = []
    for side, side_rows in [("baseline", baseline_rows), ("current", current_rows)]:
        for rank, row in enumerate(side_rows, start=1):
            rows.append({"side": side, "rank": rank, **row})
    return pd.DataFrame(rows)


def _reference_sum_and_count(
    occurrences: pd.DataFrame,
    *,
    vector_dim: int,
    precision: str,
) -> tuple[np.ndarray, int]:
    if occurrences.empty:
        return np.zeros(vector_dim, dtype=float), 0
    vectors = [
        quantized_normalized_prefix(
            cast(list[float], row["vector"]),
            vector_dim=vector_dim,
            precision=precision,
        )
        for _index, row in occurrences.iterrows()
    ]
    return np.sum(vectors, axis=0), len(vectors)


def _load_occurrence_details(
    connection: duckdb.DuckDBPyConnection,
    *,
    concept_id: str,
    intervals: list[SelectedInterval],
) -> pd.DataFrame:
    frames = [
        _period_occurrences(
            connection,
            concept_id=concept_id,
            start=interval.start,
            end=interval.end,
        )
        for interval in intervals
    ]
    return _concat_unique_occurrences(frames)


def _concat_unique_occurrences(frames: list[pd.DataFrame]) -> pd.DataFrame:
    present = [frame for frame in frames if not frame.empty]
    if not present:
        return pd.DataFrame()
    combined = pd.concat(present, ignore_index=True)
    if "timestamp" in combined.columns:
        combined["timestamp"] = pd.to_datetime(combined["timestamp"])
    if "occurrence_id" in combined.columns:
        combined = combined.drop_duplicates(subset=["occurrence_id"]).sort_values(
            ["timestamp", "occurrence_id"]
        )
    return combined.reset_index(drop=True)


def smooth_series(series: pd.Series) -> pd.Series:
    """Match the report timeline smoothing for compact explorer overlays."""
    if series.empty:
        return series
    window = 5 if len(series) >= 8 else 3
    return cast(
        pd.Series,
        series.astype(float).rolling(window=window, center=True, min_periods=1).mean(),
    )
