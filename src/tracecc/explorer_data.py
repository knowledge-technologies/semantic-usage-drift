"""Interactive explorer queries and manual period analysis helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import duckdb
import numpy as np
import pandas as pd

from tracecc.inventory.clustering import cluster_occurrences, sample_occurrences, target_sample_size
from tracecc.inventory.communities import summarize_joint_communities
from tracecc.inventory.loading import occurrence_vectors
from tracecc.inventory.model import DEFAULT_MUTUAL_K, CommunitySummary
from tracecc.resolution import CONCEPT_OCCURRENCES, ensure_concept_occurrences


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
    ensure_concept_occurrences(connection)
    frame = connection.execute(
        f"""
        SELECT c.concept_id, c.concept_id AS display_term,
            count(*) AS occurrence_count
        FROM {CONCEPT_OCCURRENCES} c
        JOIN occurrence_embeddings e USING (occurrence_id)
        WHERE c.representative AND (? = '%%' OR lower(c.concept_id) LIKE ?)
        GROUP BY c.concept_id
        ORDER BY occurrence_count DESC, c.concept_id
        LIMIT ?
        """,
        [like, like, limit],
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
    ensure_concept_occurrences(connection)
    frame = connection.execute(
        f"""
        SELECT CAST(c.timestamp AS DATE) AS day, COUNT(*) AS occurrence_count
        FROM {CONCEPT_OCCURRENCES} c
        JOIN occurrence_embeddings e USING (occurrence_id)
        WHERE c.concept_id = ? AND c.representative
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
    mutual_k: int = DEFAULT_MUTUAL_K,
    tiny_fraction: float = 0.02,
    snippet_top: int = 5,
    snippet_context_words: int = 12,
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
            if max(left.start, right.start) < min(left.end, right.end):
                raise ValueError("baseline and current selections must not overlap")


def _load_side_vectors(
    connection: duckdb.DuckDBPyConnection,
    *,
    concept_id: str,
    intervals: list[SelectedInterval],
) -> pd.DataFrame:
    frames = [
        occurrence_vectors(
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
) -> pd.DataFrame:
    baseline_rows = _load_side_vectors(connection, concept_id=concept_id, intervals=baseline)
    current_rows = _load_side_vectors(connection, concept_id=concept_id, intervals=current)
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
            records.append(
                {
                    "side": side,
                    "rank": rank,
                    "timestamp": row["timestamp"],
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
    if "timestamp" in combined.columns:
        combined["timestamp"] = pd.to_datetime(combined["timestamp"])
    if "occurrence_id" in combined.columns:
        combined = combined.drop_duplicates(subset=["occurrence_id"]).sort_values(
            ["timestamp", "occurrence_id"]
        )
    return combined.reset_index(drop=True)
