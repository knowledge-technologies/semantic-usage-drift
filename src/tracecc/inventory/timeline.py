"""Whole-timeline sense inventories assembled from the other modules."""

from __future__ import annotations

from dataclasses import replace

import duckdb
import numpy as np
import pandas as pd

from tracecc.inventory.clustering import cluster_occurrences
from tracecc.inventory.communities import _community_examples, _summarize_timeline_communities
from tracecc.inventory.geometry import (
    _cluster_timeline_plot_uri,
    _geometry_endpoint_selections,
    _geometry_pca_plot_uri,
    _timeline_sense_plot_uri,
)
from tracecc.inventory.loading import occurrence_context_examples, timeline_sample_indices
from tracecc.inventory.model import (
    DEFAULT_MUTUAL_K,
    GeometryEndpointExample,
    GeometryEndpointSelection,
    TimelineSenseInventory,
    _ClusterResult,
)
from tracecc.inventory.scoring import _timeline_change_score
from tracecc.resolution import CONCEPT_OCCURRENCES, ensure_concept_occurrences


def build_timeline_sense_inventory(
    frame: pd.DataFrame,
    *,
    concept_id: str,
    available_nodes: int,
    max_sample: int = 50000,
    mutual_k: int = DEFAULT_MUTUAL_K,
    tiny_fraction: float = 0.02,
    ranking_bin: str = "quarter",
    null_permutations: int = 100,
    seed: int = 13,
) -> TimelineSenseInventory | None:
    if frame.empty:
        return None
    working = frame.copy()
    working["timestamp"] = pd.to_datetime(working["timestamp"])
    cluster_result = cluster_occurrences(
        working,
        mutual_k=mutual_k,
        tiny_fraction=tiny_fraction,
        seed=seed,
    )
    working["vector"] = list(cluster_result.vectors)
    return _build_clustered_timeline_sense_inventory(
        working,
        cluster_result=cluster_result,
        concept_id=concept_id,
        available_nodes=available_nodes,
        max_sample=max_sample,
        ranking_bin=ranking_bin,
        null_permutations=null_permutations,
        seed=seed,
        fallback_term=concept_id,
    )


def _build_clustered_timeline_sense_inventory(
    working: pd.DataFrame,
    *,
    cluster_result: _ClusterResult,
    concept_id: str,
    available_nodes: int,
    max_sample: int,
    ranking_bin: str,
    null_permutations: int,
    seed: int,
    fallback_term: str = "",
    context_examples: dict[str, dict[str, object]] | None = None,
    geometry_selections: list[GeometryEndpointSelection] | None = None,
) -> TimelineSenseInventory:
    communities = _summarize_timeline_communities(
        working,
        cluster_result.labels,
        context_examples=context_examples,
        fallback_term=fallback_term,
    )
    change_score = _timeline_change_score(
        working,
        cluster_result.labels,
        ranking_bin=ranking_bin,
        null_permutations=null_permutations,
        seed=seed,
    )
    plot_uri, smoothing_label = _timeline_sense_plot_uri(
        working,
        cluster_result.labels,
        communities,
    )
    geometry_plot_uri, geometry_plot_caption = _geometry_pca_plot_uri(
        working,
        cluster_result.labels,
        communities,
        seed=seed,
    )
    if geometry_selections is None:
        geometry_selections = _geometry_endpoint_selections(
            working, cluster_result.labels, communities
        )
    geometry_examples = [
        GeometryEndpointExample(
            frame_label=selection.frame_label,
            color=selection.color,
            position=selection.position,
            year=selection.year,
            example=_community_examples(
                working.iloc[[selection.row_index]],
                np.asarray(working.iloc[selection.row_index]["vector"], dtype=float),
                context_examples=context_examples,
                fallback_term=fallback_term,
            )[0],
        )
        for selection in geometry_selections
    ]
    communities = [
        replace(
            community,
            plot_uri=_cluster_timeline_plot_uri(
                working,
                cluster_result.labels,
                raw_label=community.raw_label,
                label=community.label,
                color=community.color,
            ),
        )
        for community in communities
    ]
    return TimelineSenseInventory(
        concept_id=concept_id,
        sampled_nodes=len(working),
        available_nodes=available_nodes,
        max_sample=max_sample,
        bucket_label=smoothing_label,
        plot_uri=plot_uri,
        geometry_plot_uri=geometry_plot_uri,
        geometry_plot_caption=geometry_plot_caption,
        geometry_examples=geometry_examples,
        communities=communities,
        realized_mutual_k=cluster_result.realized_mutual_k,
        graph_density=cluster_result.graph_density,
        resolution=cluster_result.resolution,
        change_score=change_score,
    )


def timeline_sense_inventory_for_concept(
    connection: duckdb.DuckDBPyConnection,
    *,
    concept_id: str,
    max_sample: int = 50000,
    context_words: int = 10,
    ranking_bin: str = "quarter",
    null_permutations: int = 100,
    seed: int = 13,
) -> TimelineSenseInventory | None:
    """Load sampled occurrence embeddings for one concept and build its timeline inventory.

    Concepts are resolved with the stored rules unless the caller already
    resolved them on this connection.
    """
    ensure_concept_occurrences(connection)
    available_nodes = int(
        connection.execute(
            f"""
            SELECT COUNT(*)
            FROM {CONCEPT_OCCURRENCES} c
            JOIN occurrence_embeddings e USING (occurrence_id)
            WHERE c.concept_id = ? AND c.representative
            """,
            [concept_id],
        ).fetchone()[0]
    )
    if available_nodes == 0:
        return None
    sample_indices = timeline_sample_indices(
        available_nodes,
        max_sample=max_sample,
        seed=seed,
    )
    sample_frame = pd.DataFrame({"idx": sample_indices})
    connection.register("_tracecc_timeline_sample_indices", sample_frame)
    try:
        frame = connection.execute(
            f"""
            WITH ordered AS (
                SELECT
                    row_number() OVER (
                        ORDER BY c.timestamp, c.document_id, c.occurrence_id
                    ) - 1
                        AS idx,
                    c.occurrence_id
                FROM {CONCEPT_OCCURRENCES} c
                JOIN occurrence_embeddings e USING (occurrence_id)
                WHERE c.concept_id = ? AND c.representative
            )
            SELECT
                c.occurrence_id,
                c.document_id,
                c.timestamp,
                e.vector,
                o.matched_text AS term
            FROM ordered
            JOIN _tracecc_timeline_sample_indices s USING (idx)
            JOIN {CONCEPT_OCCURRENCES} c
              ON c.occurrence_id = ordered.occurrence_id AND c.concept_id = ?
            JOIN occurrence_embeddings e ON e.occurrence_id = c.occurrence_id
            JOIN occurrence_spans o ON o.occurrence_id = c.occurrence_id
            ORDER BY c.timestamp, c.document_id, c.occurrence_id
            """,
            [concept_id, concept_id],
        ).fetchdf()
    finally:
        connection.unregister("_tracecc_timeline_sample_indices")
    if frame.empty:
        return None
    working = frame.copy()
    working["timestamp"] = pd.to_datetime(working["timestamp"])
    cluster_result = cluster_occurrences(
        working,
        mutual_k=DEFAULT_MUTUAL_K,
        tiny_fraction=0.02,
        seed=seed,
    )
    working["vector"] = list(cluster_result.vectors)
    preliminary_communities = _summarize_timeline_communities(
        working,
        cluster_result.labels,
        fallback_term=concept_id,
    )
    geometry_selections = _geometry_endpoint_selections(
        working, cluster_result.labels, preliminary_communities
    )
    representative_occurrence_ids = sorted(
        {
            example.occurrence_id
            for community in preliminary_communities
            for example in community.examples
            if example.occurrence_id
        }
        | {
            str(working.iloc[selection.row_index]["occurrence_id"])
            for selection in geometry_selections
        }
    )
    examples = occurrence_context_examples(
        connection,
        concept_id=concept_id,
        occurrence_ids=representative_occurrence_ids,
        context_words=context_words,
    )
    return _build_clustered_timeline_sense_inventory(
        working,
        cluster_result=cluster_result,
        concept_id=concept_id,
        available_nodes=available_nodes,
        max_sample=max_sample,
        ranking_bin=ranking_bin,
        null_permutations=null_permutations,
        seed=seed,
        fallback_term=concept_id,
        context_examples=examples,
        geometry_selections=geometry_selections,
    )
