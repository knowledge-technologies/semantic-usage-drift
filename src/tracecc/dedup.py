"""Occurrence-level duplicate suppression helpers."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import cast

import duckdb
import numpy as np
import pandas as pd

from tracecc.inventory import (
    DEFAULT_CPM_RESOLUTION,
    _cluster_occurrences,
    _normalize_rows,
    _occurrence_context_examples,
    _timeline_sample_indices,
)


@dataclass(frozen=True)
class ConceptDedupResult:
    concept_id: str
    available_nodes: int
    sampled_nodes: int
    suppressed: int
    passes_run: int
    dry_run: bool = False


@dataclass(frozen=True)
class DedupResult:
    concepts: tuple[ConceptDedupResult, ...]

    @property
    def suppressed(self) -> int:
        return sum(concept.suppressed for concept in self.concepts)


def suppress_duplicate_occurrences(
    connection: duckdb.DuckDBPyConnection,
    *,
    concept_id: str | None = None,
    max_sample: int = 30000,
    passes: int = 3,
    context_words: int = 10,
    top_per_cluster: int = 100,
    min_cluster_size: int = 20,
    dry_run: bool = False,
    seed: int = 13,
) -> DedupResult:
    if max_sample <= 0:
        raise ValueError("max_sample must be positive")
    if passes <= 0:
        raise ValueError("passes must be positive")
    if context_words < 0:
        raise ValueError("context_words must be non-negative")
    if top_per_cluster <= 0:
        raise ValueError("top_per_cluster must be positive")
    if min_cluster_size <= 1:
        raise ValueError("min_cluster_size must be greater than 1")

    concepts = _dedup_concepts(connection, concept_id=concept_id)
    results = [
        _suppress_duplicate_occurrences_for_concept(
            connection,
            lemma_id=lemma_id,
            concept_id=lemma,
            max_sample=max_sample,
            passes=passes,
            context_words=context_words,
            top_per_cluster=top_per_cluster,
            min_cluster_size=min_cluster_size,
            dry_run=dry_run,
            seed=seed,
        )
        for lemma_id, lemma in concepts
    ]
    return DedupResult(tuple(results))


def _dedup_concepts(
    connection: duckdb.DuckDBPyConnection,
    *,
    concept_id: str | None,
) -> list[tuple[int, str]]:
    parameters: list[object] = []
    concept_filter = ""
    if concept_id is not None:
        concept_filter = "AND l.lemma = ?"
        parameters.append(concept_id)
    rows = connection.execute(
        f"""
        SELECT e.lemma_id, l.lemma
        FROM lemma_occurrence_embeddings e
        JOIN lemmas l USING (lemma_id)
        WHERE e.suppressed = false
        {concept_filter}
        GROUP BY e.lemma_id, l.lemma
        ORDER BY COUNT(*) DESC, l.lemma
        """,
        parameters,
    ).fetchall()
    return [(int(row[0]), str(row[1])) for row in rows]


def _suppress_duplicate_occurrences_for_concept(
    connection: duckdb.DuckDBPyConnection,
    *,
    lemma_id: int,
    concept_id: str,
    max_sample: int,
    passes: int,
    context_words: int,
    top_per_cluster: int,
    min_cluster_size: int,
    dry_run: bool,
    seed: int,
) -> ConceptDedupResult:
    total_suppressed = 0
    max_sampled_nodes = 0
    initial_available = _available_occurrence_count(connection, lemma_id=lemma_id)
    passes_run = 0
    for pass_index in range(passes):
        frame = _sample_unsuppressed_occurrences(
            connection,
            lemma_id=lemma_id,
            max_sample=max_sample,
            seed=seed + pass_index,
        )
        max_sampled_nodes = max(max_sampled_nodes, len(frame))
        if len(frame) < min_cluster_size:
            break

        cluster_result = _cluster_occurrences(
            frame,
            mutual_k=20,
            tiny_fraction=0.0,
            seed=seed + pass_index,
            resolution=DEFAULT_CPM_RESOLUTION,
        )
        planned = _planned_suppressions(
            connection,
            lemma_id=lemma_id,
            frame=frame,
            labels=cluster_result.labels,
            context_words=context_words,
            top_per_cluster=top_per_cluster,
            min_cluster_size=min_cluster_size,
        )
        passes_run += 1
        if not planned:
            break

        total_suppressed += len(planned)
        if dry_run:
            break
        _mark_suppressed(connection, planned)

    return ConceptDedupResult(
        concept_id=concept_id,
        available_nodes=initial_available,
        sampled_nodes=max_sampled_nodes,
        suppressed=total_suppressed,
        passes_run=passes_run,
        dry_run=dry_run,
    )


def _available_occurrence_count(
    connection: duckdb.DuckDBPyConnection,
    *,
    lemma_id: int,
) -> int:
    return int(
        connection.execute(
            """
            SELECT COUNT(*)
            FROM lemma_occurrence_embeddings
            WHERE lemma_id = ? AND suppressed = false
            """,
            [lemma_id],
        ).fetchone()[0]
    )


def _sample_unsuppressed_occurrences(
    connection: duckdb.DuckDBPyConnection,
    *,
    lemma_id: int,
    max_sample: int,
    seed: int,
) -> pd.DataFrame:
    available_nodes = _available_occurrence_count(connection, lemma_id=lemma_id)
    if available_nodes == 0:
        return pd.DataFrame(columns=["occurrence_id", "document_id", "timestamp", "vector"])
    sample_indices = _timeline_sample_indices(
        available_nodes,
        max_sample=max_sample,
        seed=seed,
    )
    sample_frame = pd.DataFrame({"idx": sample_indices})
    connection.register("_tracecc_dedup_sample_indices", sample_frame)
    try:
        return cast(
            pd.DataFrame,
            connection.execute(
                """
                WITH ordered AS (
                    SELECT
                        row_number() OVER (
                            ORDER BY e.timestamp, e.document_id, e.occurrence_id
                        ) - 1 AS idx,
                        e.occurrence_id,
                        e.document_id,
                        e.timestamp,
                        e.vector
                    FROM lemma_occurrence_embeddings e
                    WHERE e.lemma_id = ? AND e.suppressed = false
                )
                SELECT o.occurrence_id, o.document_id, o.timestamp, o.vector
                FROM ordered o
                JOIN _tracecc_dedup_sample_indices s USING (idx)
                ORDER BY o.timestamp, o.document_id, o.occurrence_id
                """,
                [lemma_id],
            ).fetchdf(),
        )
    finally:
        connection.unregister("_tracecc_dedup_sample_indices")


def _planned_suppressions(
    connection: duckdb.DuckDBPyConnection,
    *,
    lemma_id: int,
    frame: pd.DataFrame,
    labels: np.ndarray,
    context_words: int,
    top_per_cluster: int,
    min_cluster_size: int,
) -> list[str]:
    planned: set[str] = set()
    for label in sorted(np.unique(labels)):
        member_mask = labels == label
        if int(member_mask.sum()) < min_cluster_size:
            continue
        members = cast(pd.DataFrame, frame[member_mask]).reset_index(drop=True)
        top_ids = _centroid_nearest_occurrence_ids(members, limit=top_per_cluster)
        top_contexts = _occurrence_context_examples(
            connection,
            lemma_id=lemma_id,
            occurrence_ids=top_ids,
            context_words=context_words,
        )
        repeated_keys = _repeated_context_keys(top_contexts)
        if not repeated_keys:
            continue

        all_ids = [str(value) for value in members["occurrence_id"].tolist()]
        contexts = _occurrence_context_examples(
            connection,
            lemma_id=lemma_id,
            occurrence_ids=all_ids,
            context_words=context_words,
        )
        planned.update(
            _duplicates_from_contexts(members, contexts, allowed_keys=repeated_keys)
        )
    return sorted(planned)


def _centroid_nearest_occurrence_ids(members: pd.DataFrame, *, limit: int) -> list[str]:
    vectors = np.vstack([np.asarray(vector, dtype=float) for vector in members["vector"]])
    vectors = _normalize_rows(vectors)
    centroid = _normalize_rows(vectors.mean(axis=0, keepdims=True))[0]
    scores = vectors @ centroid
    ranked = np.argsort(-scores)[:limit]
    return [str(members.iloc[int(index)]["occurrence_id"]) for index in ranked]


def _repeated_context_keys(contexts: dict[str, dict[str, object]]) -> set[str]:
    counts: dict[str, int] = {}
    for context in contexts.values():
        key = _normalize_context_text(str(context.get("context_text", "")))
        if not key:
            continue
        counts[key] = counts.get(key, 0) + 1
    return {key for key, count in counts.items() if count > 1}


def _duplicates_from_contexts(
    members: pd.DataFrame,
    contexts: dict[str, dict[str, object]],
    *,
    allowed_keys: set[str],
) -> list[str]:
    rows_by_occurrence_id = {
        str(row["occurrence_id"]): row for row in members.to_dict("records")
    }
    groups: dict[str, list[dict[str, object]]] = {}
    for occurrence_id, context in contexts.items():
        key = _normalize_context_text(str(context.get("context_text", "")))
        if key not in allowed_keys:
            continue
        row = rows_by_occurrence_id.get(occurrence_id)
        if row is None:
            continue
        groups.setdefault(key, []).append(row)

    suppressed: list[str] = []
    for rows in groups.values():
        if len(rows) <= 1:
            continue
        rows.sort(
            key=lambda row: (
                pd.Timestamp(row["timestamp"]),
                str(row["document_id"]),
                str(row["occurrence_id"]),
            )
        )
        suppressed.extend(str(row["occurrence_id"]) for row in rows[1:])
    return suppressed


def _normalize_context_text(text: str) -> str:
    normalized = re.sub(r"[^\w\s]", "", text.lower())
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def _mark_suppressed(
    connection: duckdb.DuckDBPyConnection,
    occurrence_ids: list[str],
) -> None:
    frame = pd.DataFrame({"occurrence_id": sorted(set(occurrence_ids))})
    connection.register("_tracecc_suppressed_occurrences", frame)
    try:
        connection.execute(
            """
            UPDATE lemma_occurrence_embeddings
            SET suppressed = true
            WHERE occurrence_id IN (
                SELECT occurrence_id FROM _tracecc_suppressed_occurrences
            )
            """
        )
    finally:
        connection.unregister("_tracecc_suppressed_occurrences")
