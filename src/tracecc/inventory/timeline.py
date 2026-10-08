"""Sense inventories over a report's ordering, assembled from the other modules.

An inventory clusters a concept's sampled observations once and describes how
the senses spread over the report's bins (``AnalysisAxis``), for date and
position orderings alike.
"""

from __future__ import annotations

from collections.abc import Sequence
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
from tracecc.inventory.model import (
    DEFAULT_MUTUAL_K,
    GeometryEndpointExample,
    GeometryEndpointSelection,
    TimelineSenseInventory,
    _ClusterResult,
)
from tracecc.inventory.scoring import _timeline_change_score
from tracecc.ordering import AnalysisAxis
from tracecc.report_data import (
    ReportInputs,
    observation_count,
    occurrence_context_examples,
    sampled_observations,
    timeline_sample_indices,
)


def build_timeline_sense_inventory(
    frame: pd.DataFrame,
    *,
    concept_id: str,
    available_nodes: int,
    max_sample: int = 50000,
    mutual_k: int = DEFAULT_MUTUAL_K,
    tiny_fraction: float = 0.02,
    axis: AnalysisAxis | None = None,
    null_permutations: int = 100,
    seed: int = 13,
) -> TimelineSenseInventory | None:
    """Cluster a frame of observations (with ``bin`` and ``vector``) into an inventory.

    ``axis`` defaults to numbered bins spanning the frame's bins.
    """
    if frame.empty:
        return None
    working = frame.copy()
    if axis is None:
        axis = AnalysisAxis.numbered(sorted(set(int(key) for key in working["bin"])))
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
        axis=axis,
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
    axis: AnalysisAxis,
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
        bins=axis.description,
        null_permutations=null_permutations,
        seed=seed,
    )
    plot_uri, smoothing_label = _timeline_sense_plot_uri(
        working,
        cluster_result.labels,
        communities,
        axis,
    )
    geometry_plot_uri, geometry_plot_caption = _geometry_pca_plot_uri(
        working,
        cluster_result.labels,
        communities,
        axis,
        seed=seed,
    )
    if geometry_selections is None:
        geometry_selections = _geometry_endpoint_selections(
            working, cluster_result.labels, communities, axis
        )
    geometry_examples = [
        GeometryEndpointExample(
            frame_label=selection.frame_label,
            color=selection.color,
            position=selection.position,
            bin_label=selection.bin_label,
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
                axis,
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
    inputs: ReportInputs,
    *,
    concept_id: str,
    max_sample: int = 50000,
    context_words: int = 10,
    null_permutations: int = 100,
    seed: int = 13,
    show_fields: Sequence[str] = (),
) -> TimelineSenseInventory | None:
    """Load sampled observations for one concept and build its inventory over the bins.

    The bins are the report's (``inputs.axis``), shared by every concept.
    ``show_fields`` are metadata JSON paths whose values label each example.
    """
    available_nodes = observation_count(connection, inputs, concept_id=concept_id)
    if available_nodes == 0:
        return None
    sample_indices = timeline_sample_indices(
        available_nodes,
        max_sample=max_sample,
        seed=seed,
    )
    frame = sampled_observations(
        connection, inputs, concept_id=concept_id, sample_indices=sample_indices
    )
    if frame.empty:
        return None
    working = frame.copy()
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
        working, cluster_result.labels, preliminary_communities, inputs.axis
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
        show_fields=show_fields,
    )
    return _build_clustered_timeline_sense_inventory(
        working,
        cluster_result=cluster_result,
        concept_id=concept_id,
        available_nodes=available_nodes,
        max_sample=max_sample,
        axis=inputs.axis,
        null_permutations=null_permutations,
        seed=seed,
        fallback_term=concept_id,
        context_examples=examples,
        geometry_selections=geometry_selections,
    )
