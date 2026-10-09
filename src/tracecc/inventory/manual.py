"""Manual comparison of a concept's senses between baseline and current periods.

Periods are on the report axis: inclusive date ranges (``start_date``,
``end_date``) for date axes, which select whole bins, or inclusive position
ranges (``start_position``, ``end_position``) for position axes, which
never pass through dates.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import duckdb
import numpy as np
import pandas as pd

from tracecc.inventory.clustering import cluster_occurrences, sample_occurrences, target_sample_size
from tracecc.inventory.communities import summarize_joint_communities
from tracecc.inventory.model import DEFAULT_MUTUAL_K, CommunitySummary
from tracecc.report_data import ReportInputs, occurrence_vectors


@dataclass(frozen=True)
class SelectedInterval:
    """A half-open period: dates, or positions for position axes."""

    start: pd.Timestamp | int
    end: pd.Timestamp | int

    @property
    def display_start(self) -> str:
        if isinstance(self.start, int):
            return f"{self.start:,}"
        return self.start.strftime("%Y-%m-%d")

    @property
    def display_end(self) -> str:
        if isinstance(self.end, int):
            return f"{self.end - 1:,}"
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


def merge_intervals(
    raw_intervals: list[dict[str, object]] | None, *, positions: bool = False
) -> list[SelectedInterval]:
    """Normalize inclusive date (or position) rows into merged half-open intervals."""
    normalized: list[SelectedInterval] = []
    keys = ("start_position", "end_position") if positions else ("start_date", "end_date")
    for row in raw_intervals or []:
        start_text = str(row.get(keys[0], "")).strip()
        end_text = str(row.get(keys[1], "")).strip()
        if not start_text or not end_text:
            continue
        if positions:
            start: pd.Timestamp | int = int(start_text)
            end: pd.Timestamp | int = int(end_text) + 1
        else:
            start = cast(pd.Timestamp, pd.Timestamp(start_text)).normalize()
            end = cast(pd.Timestamp, pd.Timestamp(end_text)).normalize() + pd.Timedelta(days=1)
        if _key(end) <= _key(start):
            raise ValueError(f"{keys[1]} must be on or after {keys[0]}")
        normalized.append(SelectedInterval(start=start, end=end))
    if not normalized:
        return []

    ordered = sorted(normalized, key=lambda interval: (_key(interval.start), _key(interval.end)))
    merged = [ordered[0]]
    for interval in ordered[1:]:
        current = merged[-1]
        if _key(interval.start) <= _key(current.end):
            merged[-1] = SelectedInterval(
                start=current.start,
                end=max(current.end, interval.end, key=_key),
            )
            continue
        merged.append(interval)
    return merged


def _key(bound: pd.Timestamp | int) -> int:
    """Compare positions or wall-clock timestamps at microsecond precision.

    Python integers keep historical dates outside the nanosecond timestamp
    range usable. Supplied timezone offsets are ignored, as on the date axis.
    """
    if isinstance(bound, int):
        return bound
    seconds = ((bound.toordinal() * 24 + bound.hour) * 60 + bound.minute) * 60 + bound.second
    return seconds * 1_000_000 + bound.microsecond


def analyze_manual_selection(
    connection: duckdb.DuckDBPyConnection,
    inputs: ReportInputs,
    *,
    concept_id: str,
    baseline_periods: list[dict[str, object]] | None,
    current_periods: list[dict[str, object]] | None,
    sample_fraction: float = 0.30,
    min_sample: int = 500,
    max_sample: int = 2000,
    mutual_k: int = DEFAULT_MUTUAL_K,
    tiny_fraction: float = 0.02,
    snippet_top: int = 5,
    snippet_context_words: int = 12,
    seed: int = 13,
) -> ManualSenseAnalysis:
    """Analyze manually selected baseline/current periods on the report axis."""
    if inputs.kind == "category":
        raise ValueError("Manual period comparison requires a date or position axis")
    baseline = merge_intervals(baseline_periods, positions=inputs.is_position)
    current = merge_intervals(current_periods, positions=inputs.is_position)
    if not baseline:
        raise ValueError("baseline selection is empty")
    if not current:
        raise ValueError("current selection is empty")
    _validate_no_cross_overlap(baseline, current)

    baseline_vectors = _load_side_vectors(
        connection, inputs, concept_id=concept_id, intervals=baseline
    )
    current_vectors = _load_side_vectors(
        connection, inputs, concept_id=concept_id, intervals=current
    )
    if baseline_vectors.empty:
        raise ValueError("baseline selection contains no occurrences")
    if current_vectors.empty:
        raise ValueError("current selection contains no occurrences")

    baseline_target = target_sample_size(
        len(baseline_vectors),
        sample_fraction=sample_fraction,
        min_sample=min_sample,
        max_sample=max_sample,
    )
    current_target = target_sample_size(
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

    baseline_sampled = sample_occurrences(
        baseline_vectors,
        sample_size=balanced_nodes,
        seed=seed,
    ).copy()
    current_sampled = sample_occurrences(
        current_vectors,
        sample_size=balanced_nodes,
        seed=seed + 1,
    ).copy()
    baseline_sampled["side"] = "baseline"
    current_sampled["side"] = "current"
    joint = pd.concat([baseline_sampled, current_sampled], ignore_index=True)

    cluster_result = cluster_occurrences(
        joint,
        mutual_k=mutual_k,
        tiny_fraction=tiny_fraction,
        seed=seed,
    )
    joint["vector"] = list(cluster_result.vectors)
    communities = summarize_joint_communities(
        joint,
        cluster_result.labels,
        baseline_total=balanced_nodes,
        current_total=balanced_nodes,
    )

    snippets = _manual_snippets(
        connection,
        inputs,
        concept_id=concept_id,
        baseline=baseline,
        current=current,
        top=snippet_top,
        context_words=snippet_context_words,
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
            if max(_key(left.start), _key(right.start)) < min(_key(left.end), _key(right.end)):
                raise ValueError("baseline and current selections must not overlap")


def _load_side_vectors(
    connection: duckdb.DuckDBPyConnection,
    inputs: ReportInputs,
    *,
    concept_id: str,
    intervals: list[SelectedInterval],
) -> pd.DataFrame:
    frames = [
        occurrence_vectors(
            connection,
            inputs,
            concept_id=concept_id,
            start=interval.start,
            end=interval.end,
        )
        for interval in intervals
    ]
    return _concat_unique_occurrences(frames)


def _manual_snippets(
    connection: duckdb.DuckDBPyConnection,
    inputs: ReportInputs,
    *,
    concept_id: str,
    baseline: list[SelectedInterval],
    current: list[SelectedInterval],
    top: int,
    context_words: int,
) -> pd.DataFrame:
    baseline_rows = _load_side_vectors(
        connection, inputs, concept_id=concept_id, intervals=baseline
    )
    current_rows = _load_side_vectors(
        connection, inputs, concept_id=concept_id, intervals=current
    )
    if baseline_rows.empty or current_rows.empty:
        return pd.DataFrame()

    baseline_centroid = _normalized_centroid(baseline_rows)
    current_centroid = _normalized_centroid(current_rows)
    records: list[dict[str, object]] = []
    for side, rows, reference in (
        ("baseline", baseline_rows, current_centroid),
        ("current", current_rows, baseline_centroid),
    ):
        vectors = np.vstack([np.asarray(vector, dtype=float) for vector in rows["vector"]])
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        normalized = vectors / np.maximum(norms, 1e-12)
        ranked = np.argsort(-(1.0 - (normalized @ reference)))[:top]
        for rank, index in enumerate(ranked, start=1):
            row = rows.iloc[int(index)]
            position = inputs.is_position
            records.append(
                {
                    "side": side,
                    "rank": rank,
                    "bin_label": row["bin_label"],
                    # The passage's own value and the group's coordinate source;
                    # they differ when another member supplies the coordinate.
                    "passage_value": row["embedding_position" if position else "embedding_raw"],
                    "coordinate_value": row[
                        "coordinate_position" if position else "coordinate_raw"
                    ],
                    "coordinate_document_id": row["coordinate_document_id"],
                    "term": row["term"],
                    "snippet": _centered_words(
                        str(row["context_text"]),
                        str(row["term"]),
                        radius=context_words,
                    ),
                    "contribution_score": float(1.0 - normalized[int(index)] @ reference),
                    "occurrence_id": row["occurrence_id"],
                    "document_id": row["document_id"],
                }
            )
    return pd.DataFrame.from_records(records)


def _normalized_centroid(rows: pd.DataFrame) -> np.ndarray:
    vectors = np.vstack([np.asarray(vector, dtype=float) for vector in rows["vector"]])
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    centroid = np.mean(vectors / np.maximum(norms, 1e-12), axis=0)
    return centroid / max(float(np.linalg.norm(centroid)), 1e-12)


def _centered_words(text: str, term: str, *, radius: int) -> str:
    words = text.split()
    if not words:
        return term
    target = next(
        (index for index, word in enumerate(words) if term.casefold() in word.casefold()),
        0,
    )
    start = max(0, target - radius)
    end = min(len(words), target + radius + 1)
    return ("… " if start else "") + " ".join(words[start:end]) + (" …" if end < len(words) else "")


def _concat_unique_occurrences(frames: list[pd.DataFrame]) -> pd.DataFrame:
    present = [frame for frame in frames if not frame.empty]
    if not present:
        return pd.DataFrame()
    combined = pd.concat(present, ignore_index=True)
    combined = combined.drop_duplicates(subset=["occurrence_id"]).sort_values(
        ["bin", "coordinate_position", "occurrence_id"]
    )
    return combined.reset_index(drop=True)
