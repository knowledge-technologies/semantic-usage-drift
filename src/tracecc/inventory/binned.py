"""Sense inventories over a report's axis, assembled from the other modules.

An inventory clusters a concept's sampled observations once and describes how
the senses spread over the report's bins (``AnalysisAxis``), for date and
category axes and corpus order alike.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace

import duckdb
import numpy as np
import pandas as pd

from tracecc.axis import AnalysisAxis, ReportFilter
from tracecc.inventory.agreement import (
    AGREEMENT_PARTS,
    annotate,
    match_axis,
    match_usages,
    rename_senses,
)
from tracecc.inventory.changepoints import _change_points
from tracecc.inventory.clustering import _framing_vectors, cluster_occurrences
from tracecc.inventory.communities import _summarize_binned_communities
from tracecc.inventory.drift import (
    MINUS_END,
    PLUS_END,
    _context_drift,
    _usage_words,
    drift_axis_changes,
)
from tracecc.inventory.frequency import (
    _admitting_rules,
    _frequency,
    _rule_counts,
    _word_labels,
    _word_mix,
)
from tracecc.inventory.mix import _sense_mix
from tracecc.inventory.model import (
    BOOTSTRAP_RESAMPLES,
    CHANGE_PERMUTATIONS,
    COMPARISON_OTHER,
    DEFAULT_MUTUAL_K,
    MAX_DISPLAY_SENSES,
    OTHER_USAGE,
    RELATIVE_CPM_RESOLUTION,
    BinnedCommunitySummary,
    BinnedSenseInventory,
    ChangePoints,
    DriftAxis,
    SenseMix,
    _ClusterResult,
)
from tracecc.inventory.scoring import _bin_change_score
from tracecc.inventory.uncertainty import bootstrap_weights, observation_units
from tracecc.report_data import (
    ReportInputs,
    observation_count,
    observation_sample_indices,
    occurrence_context_examples,
    sampled_observations,
)
from tracecc.resolution import FormEvaluator


def build_binned_sense_inventory(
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
    resolution: float = RELATIVE_CPM_RESOLUTION,
    change_permutations: int = CHANGE_PERMUTATIONS,
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES,
) -> BinnedSenseInventory | None:
    """Cluster a frame of observations (with ``bin`` and ``vector``) into an inventory.

    ``axis`` defaults to numbered bins spanning the frame's bins.
    """
    if frame.empty:
        return None
    working = frame.copy()
    if axis is None:
        axis = AnalysisAxis.numbered(sorted(set(int(key) for key in working["bin"])))
    cluster_result = _cluster_report_observations(
        working, axis,
        mutual_k=mutual_k,
        tiny_fraction=tiny_fraction,
        seed=seed,
        resolution=resolution,
    )
    working["vector"] = list(cluster_result.vectors)
    return _build_clustered_binned_sense_inventory(
        working,
        cluster_result=cluster_result,
        concept_id=concept_id,
        available_nodes=available_nodes,
        max_sample=max_sample,
        axis=axis,
        null_permutations=null_permutations,
        seed=seed,
        fallback_term=concept_id,
        change_permutations=change_permutations,
        bootstrap_resamples=bootstrap_resamples,
    )


def _build_clustered_binned_sense_inventory(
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
    display_labels: Sequence[int] | None = None,
    comparison_groups: Sequence[str] = (),
    sense_changes: tuple[SenseMix, str, ChangePoints | None] | None = None,
    change_permutations: int = CHANGE_PERMUTATIONS,
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES,
) -> BinnedSenseInventory:
    communities = _summarize_binned_communities(
        working,
        cluster_result.labels,
        context_examples=context_examples,
        fallback_term=fallback_term,
        categorical=axis.is_category,
        display_labels=display_labels,
    )
    change_score = _bin_change_score(
        working,
        cluster_result.labels,
        bins=axis.description,
        null_permutations=null_permutations,
        seed=seed,
        categorical=axis.is_category,
        display_labels=[community.raw_label for community in communities],
    )
    if sense_changes is None:
        sense_changes = _sense_changes(
            working, cluster_result.labels, communities, axis, comparison_groups, seed=seed,
            permutations=change_permutations, resamples=bootstrap_resamples,
        )
    sense_mix, smoothing_label, change_points = sense_changes
    return BinnedSenseInventory(
        concept_id=concept_id,
        sampled_nodes=working["occurrence_id"].nunique() if axis.is_category else len(working),
        available_nodes=available_nodes,
        max_sample=max_sample,
        bucket_label=smoothing_label,
        sense_mix=sense_mix,
        communities=communities,
        realized_mutual_k=cluster_result.realized_mutual_k,
        graph_density=cluster_result.graph_density,
        resolution=cluster_result.resolution,
        relative_resolution=cluster_result.relative_resolution,
        change_score=change_score,
        change_points=change_points,
        metadata_dtype=axis.metadata_dtype,
    )


def _sense_changes(
    working: pd.DataFrame,
    labels: np.ndarray,
    communities: list[BinnedCommunitySummary],
    axis: AnalysisAxis,
    comparison_groups: Sequence[str],
    *,
    seed: int,
    permutations: int,
    resamples: int,
) -> tuple[SenseMix, str, ChangePoints | None]:
    """The sense mix with its intervals and caption, and the change points."""
    units = observation_units(working)
    weights = bootstrap_weights(units, seed=seed, resamples=resamples)
    sense_mix, smoothing_label = _sense_mix(
        working, labels, communities, axis, comparison_groups, weights=weights
    )
    change_points = _change_points(
        working,
        labels,
        sense_mix,
        {community.raw_label: community.label for community in communities[:MAX_DISPLAY_SENSES]},
        axis,
        units=units,
        weights=weights,
        seed=seed,
        permutations=permutations,
    )
    return sense_mix, smoothing_label, change_points


def binned_sense_inventory_for_concept(
    connection: duckdb.DuckDBPyConnection,
    inputs: ReportInputs,
    *,
    concept_id: str,
    max_sample: int = 50000,
    context_words: int = 10,
    null_permutations: int = 100,
    seed: int = 13,
    resolution: float = RELATIVE_CPM_RESOLUTION,
    change_permutations: int = CHANGE_PERMUTATIONS,
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES,
    seeds: int = 1,
    agreement: Collection[str] = AGREEMENT_PARTS,
    show_fields: Sequence[str] = (),
    comparison: ReportFilter | None = None,
    resample_by: str | None = None,
    evaluator: FormEvaluator | None = None,
    words: Mapping[int, int] | None = None,
) -> BinnedSenseInventory | None:
    """Load sampled observations for one concept and build its inventory over the bins.

    The bins are the report's (``inputs.analysis_axis``), shared by every concept.
    ``show_fields`` are metadata JSON paths whose values label each example.
    ``comparison`` names metadata values whose sense shares the report sets against
    each other and against everything else ("Other"), on the same clusters.
    ``resample_by`` is the metadata path of the unit that tests and intervals
    resample (default: the document). ``evaluator`` (the report's rules) labels
    each occurrence with the rule that admits it, for the word mix, and
    ``words`` (words per bin) gives the frequency; either is skipped without.
    ``resolution`` is the CPM resolution as a multiple of the graph's edge density;
    ``change_permutations`` and ``bootstrap_resamples`` size the change tests and
    intervals. With ``seeds`` > 1, the sample, clustering and change points are
    repeated with ``seed + 100``, ``seed + 200``, ..., and each usage, change and
    drift axis of this run says how many runs find it (``tracecc.inventory.agreement``);
    ``agreement`` names the parts compared, and the other runs compute only those.
    """
    available_nodes = observation_count(connection, inputs, concept_id=concept_id)
    if available_nodes == 0:
        return None
    sample_indices = observation_sample_indices(
        available_nodes,
        max_sample=max_sample,
        seed=seed,
    )
    frame = sampled_observations(
        connection, inputs, concept_id=concept_id, sample_indices=sample_indices,
        comparison_path=None if comparison is None else comparison.path,
        unit_path=resample_by,
    )
    if frame.empty:
        return None
    working = frame.copy()
    comparison_groups: list[str] = []
    if comparison is not None:
        working["comparison_group"] = [
            value if value in comparison.values else COMPARISON_OTHER
            for value in working["comparison_raw"]
        ]
        comparison_groups = [*comparison.values]
        if (working["comparison_group"] == COMPARISON_OTHER).any():
            comparison_groups.append(COMPARISON_OTHER)
    admitting = None if evaluator is None else _admitting_rules(working, evaluator, concept_id)
    word_labels = None if admitting is None else _word_labels(working, admitting)
    if admitting is not None and word_labels is not None:
        working["word"] = word_labels
        working["rule"] = [
            "" if rule is None else f"{rule.source}:{rule.line_number}" for rule in admitting
        ]
    cluster_result = _cluster_report_observations(
        working, inputs.analysis_axis,
        mutual_k=DEFAULT_MUTUAL_K,
        tiny_fraction=0.02,
        seed=seed,
        resolution=resolution,
    )
    working["vector"] = list(cluster_result.vectors)
    preliminary_communities = _summarize_binned_communities(
        working,
        cluster_result.labels,
        fallback_term=concept_id,
        categorical=inputs.analysis_axis.is_category,
    )
    # The displayed senses are fixed here, so the sense mix and change points
    # need no examples.
    sense_changes = _sense_changes(
        working, cluster_result.labels, preliminary_communities, inputs.analysis_axis,
        comparison_groups, seed=seed,
        permutations=change_permutations, resamples=bootstrap_resamples,
    )
    representative_occurrence_ids = sorted(
        example.occurrence_id
        for community in preliminary_communities
        for example in community.examples
        if example.occurrence_id
    )
    examples = occurrence_context_examples(
        connection,
        concept_id=concept_id,
        occurrence_ids=representative_occurrence_ids,
        context_words=context_words,
        show_fields=show_fields,
    )
    units = observation_units(working)
    weights = bootstrap_weights(units, seed=seed, resamples=bootstrap_resamples)
    word_mix = None if admitting is None else _word_mix(
        working, admitting, inputs.analysis_axis, comparison_groups,
        units=units, weights=weights, seed=seed, permutations=change_permutations,
    )
    frequency = None if words is None else _frequency(
        working, inputs.analysis_axis, words, available_nodes,
        units=units, weights=weights, seed=seed, permutations=change_permutations,
    )
    drift = _context_drift(
        connection, working, inputs.analysis_axis, units=units, weights=weights,
        concept_id=concept_id, context_words=context_words,
        labels=cluster_result.labels, communities=preliminary_communities[:MAX_DISPLAY_SENSES],
        word_labels=word_labels, show_fields=show_fields, seed=seed,
        permutations=change_permutations,
    )
    usage_words = _usage_words(
        connection, working, cluster_result.labels, preliminary_communities,
        concept_id=concept_id, context_words=context_words, word_labels=word_labels,
        seed=seed,
    )
    inventory = _build_clustered_binned_sense_inventory(
        working,
        cluster_result=cluster_result,
        concept_id=concept_id,
        available_nodes=available_nodes,
        max_sample=max_sample,
        axis=inputs.analysis_axis,
        null_permutations=null_permutations,
        seed=seed,
        fallback_term=concept_id,
        context_examples=examples,
        display_labels=[community.raw_label for community in preliminary_communities],
        comparison_groups=comparison_groups,
        sense_changes=sense_changes,
    )
    communities = [
        replace(community, words=usage_words[community.raw_label][0],
                concept_words=usage_words[community.raw_label][1])
        for community in inventory.communities
    ]
    change_points = inventory.change_points
    if seeds > 1 and not inputs.analysis_axis.is_category:
        replicas = [
            _replicate(
                connection, inputs, concept_id=concept_id, available_nodes=available_nodes,
                max_sample=max_sample, seed=seed + 100 * run, resolution=resolution,
                permutations=change_permutations, resamples=bootstrap_resamples,
                resample_by=resample_by, evaluator=evaluator, words=words, agreement=agreement,
            )
            for run in range(1, seeds)
        ]
        if "usages" in agreement:
            shown = {community.raw_label: community.label
                     for community in preliminary_communities[:MAX_DISPLAY_SENSES]}
            ids = working["occurrence_id"].to_numpy()
            names = [
                match_usages(ids, cluster_result.labels, shown, replica.occurrence_ids,
                             replica.labels, replica.shown)
                for replica in replicas
            ]
            change_points = annotate(change_points, [
                rename_senses(replica.usage_changes, matched)
                for replica, matched in zip(replicas, names, strict=True)
            ])
            communities = [
                replace(community, recurs=1 + sum(
                    matched.get(community.label) is not None for matched in names
                ))
                for community in communities
            ]
        if "words" in agreement and word_mix is not None:
            word_mix = replace(word_mix, change_points=annotate(
                word_mix.change_points, [replica.word_changes for replica in replicas]
            ))
        if "frequency" in agreement and frequency is not None:
            frequency = replace(frequency, change_points=annotate(
                frequency.change_points, [replica.frequency_changes for replica in replicas]
            ))
        if "drift" in agreement and drift is not None:
            drift = replace(drift, axes=tuple(
                _drift_agreement(item, [replica.drift for replica in replicas])
                for item in drift.axes
            ))
    return replace(
        inventory, communities=communities, words=word_mix, frequency=frequency, drift=drift,
        change_points=change_points, runs=max(1, seeds) if not inputs.analysis_axis.is_category
        else 1, rule_counts=() if admitting is None else _rule_counts(admitting),
        assigned=_assigned(working, cluster_result.labels, preliminary_communities, word_labels,
                           () if drift is None else drift.axes),
    )


def _assigned(
    working: pd.DataFrame,
    labels: np.ndarray,
    communities: Sequence[BinnedCommunitySummary],
    word_labels: Sequence[str] | None,
    axes: Sequence[DriftAxis] = (),
) -> tuple[tuple[int, str, str, tuple[float, ...]], ...]:
    """Each sampled occurrence's usage, concept word and drift positions, once per occurrence."""
    shown = {community.raw_label: community.label
             for community in communities[:MAX_DISPLAY_SENSES]}
    found: dict[int, tuple[str, str, tuple[float, ...]]] = {}
    for row, occurrence_id in enumerate(working["occurrence_id"].tolist()):
        found.setdefault(int(occurrence_id), (
            shown.get(int(labels[row]), OTHER_USAGE),
            "" if word_labels is None else str(word_labels[row]),
            tuple(round(float(axis.positions[row]), 4) for axis in axes),
        ))
    return tuple((key, *found[key]) for key in sorted(found))


@dataclass(frozen=True)
class _Replica:
    """What agreement needs from another run of one concept, nothing more.

    The occurrences' IDs, their usage labels and the displayed usages' names
    by label; the change points of the usages, the words and the frequency;
    and each drift axis's direction and change points. Parts the agreement
    does not compare are empty.
    """

    occurrence_ids: np.ndarray
    labels: np.ndarray | None = None
    shown: dict[int, str] = field(default_factory=dict)
    usage_changes: ChangePoints | None = None
    word_changes: ChangePoints | None = None
    frequency_changes: ChangePoints | None = None
    drift: tuple[tuple[np.ndarray, ChangePoints | None], ...] = ()


def _replicate(
    connection: duckdb.DuckDBPyConnection,
    inputs: ReportInputs,
    *,
    concept_id: str,
    available_nodes: int,
    max_sample: int,
    seed: int,
    resolution: float,
    permutations: int,
    resamples: int,
    resample_by: str | None,
    evaluator: FormEvaluator | None,
    words: Mapping[int, int] | None,
    agreement: Collection[str],
) -> _Replica:
    """Another run of one concept with ``seed``, of the parts in ``agreement`` only.

    Without usages, the run skips the clustering and takes the framing vectors
    alone, which drift needs.
    """
    axis = inputs.analysis_axis
    working = sampled_observations(
        connection, inputs, concept_id=concept_id,
        sample_indices=observation_sample_indices(
            available_nodes, max_sample=max_sample, seed=seed
        ),
        unit_path=resample_by,
    ).copy()
    admitting = None if evaluator is None else _admitting_rules(working, evaluator, concept_id)
    if admitting is not None:
        working["word"] = _word_labels(working, admitting)
        working["rule"] = [
            "" if rule is None else f"{rule.source}:{rule.line_number}" for rule in admitting
        ]
    found = _Replica(working["occurrence_id"].to_numpy())
    if "usages" in agreement:
        clustered = _cluster_report_observations(
            working, axis, mutual_k=DEFAULT_MUTUAL_K, tiny_fraction=0.02, seed=seed,
            resolution=resolution,
        )
        working["vector"] = list(clustered.vectors)
        communities = _summarize_binned_communities(
            working, clustered.labels, fallback_term=concept_id, categorical=axis.is_category,
        )
        _mix, _label, usage_changes = _sense_changes(
            working, clustered.labels, communities, axis, (), seed=seed,
            permutations=permutations, resamples=resamples,
        )
        found = replace(
            found, labels=clustered.labels, usage_changes=usage_changes,
            shown={community.raw_label: community.label
                   for community in communities[:MAX_DISPLAY_SENSES]},
        )
    elif "drift" in agreement:
        working["vector"] = list(_framing_vectors(working))
    units = observation_units(working)
    weights = bootstrap_weights(units, seed=seed, resamples=resamples)
    if "words" in agreement and admitting is not None:
        word_mix = _word_mix(
            working, admitting, axis, (), units=units, weights=weights, seed=seed,
            permutations=permutations,
        )
        found = replace(found, word_changes=None if word_mix is None else word_mix.change_points)
    if "frequency" in agreement and words is not None:
        frequency = _frequency(
            working, axis, words, available_nodes, units=units, weights=weights, seed=seed,
            permutations=permutations,
        )
        found = replace(
            found, frequency_changes=None if frequency is None else frequency.change_points,
        )
    if "drift" in agreement:
        found = replace(found, drift=drift_axis_changes(
            working, axis, units=units, weights=weights, seed=seed, permutations=permutations,
        ))
    return found


def _drift_agreement(
    axis: DriftAxis, others: Sequence[tuple[tuple[np.ndarray, ChangePoints | None], ...]],
) -> DriftAxis:
    """A drift axis with the runs that find it and each of its changes."""
    matched = [match_axis(axis.direction, other, (PLUS_END, MINUS_END)) for other in others]
    return replace(
        axis, recurs=1 + sum(found for found, _changes in matched),
        change_points=annotate(axis.change_points, [changes for _found, changes in matched]),
    )


def _cluster_report_observations(
    frame: pd.DataFrame, axis: AnalysisAxis, *, mutual_k: int, tiny_fraction: float, seed: int,
    resolution: float,
) -> _ClusterResult:
    """Cluster each fixed vector once, then expand its label across categories."""
    if not axis.is_category:
        return cluster_occurrences(
            frame, mutual_k=mutual_k, tiny_fraction=tiny_fraction, seed=seed,
            relative_resolution=resolution,
        )
    if "occurrence_id" not in frame:
        raise ValueError("Category observations require occurrence_id for fixed-vector reuse")
    unique = frame.drop_duplicates("occurrence_id").sort_values("occurrence_id")
    result = cluster_occurrences(
        unique, mutual_k=mutual_k, tiny_fraction=tiny_fraction, seed=seed,
        relative_resolution=resolution,
    )
    lookup = {value: index for index, value in enumerate(unique["occurrence_id"])}
    indices = np.asarray([lookup[value] for value in frame["occurrence_id"]])
    return replace(result, labels=result.labels[indices], raw_labels=result.raw_labels[indices],
                   vectors=result.vectors[indices])
