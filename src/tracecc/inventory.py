"""Leiden sense inventory helpers for event reports."""

from __future__ import annotations

import base64
import re
from dataclasses import dataclass, replace
from io import BytesIO
from math import ceil, sqrt
from typing import Any, cast

import duckdb
import numpy as np
import pandas as pd

from tracecc.text import TextSpan, context_slice


@dataclass(frozen=True)
class CommunityExample:
    timestamp: str
    context_text: str
    highlight_start: int | None = None
    highlight_end: int | None = None
    term: str = ""
    document_id: str = ""


@dataclass(frozen=True)
class CommunitySummary:
    label: str
    baseline_size: int
    current_size: int
    baseline_share: float
    current_share: float
    centroid: np.ndarray
    baseline_examples: list[CommunityExample]
    current_examples: list[CommunityExample]


@dataclass(frozen=True)
class SideMetadata:
    side: str
    original_start: pd.Timestamp
    original_end: pd.Timestamp
    expanded_start: pd.Timestamp
    expanded_end: pd.Timestamp
    original_nodes: int
    expanded_nodes: int
    target_nodes: int
    sampled_nodes: int
    min_display_nodes: int = 0
    is_sparse: bool = False


@dataclass(frozen=True)
class SenseInventory:
    concept_id: str
    baseline: SideMetadata | None
    current: SideMetadata | None
    communities: list[CommunitySummary]
    sample_fraction: float
    min_sample: int
    max_sample: int
    mutual_k: int
    realized_mutual_k: int
    graph_density: float
    tiny_fraction: float
    has_sparse_current_support: bool = False


@dataclass(frozen=True)
class TimelineCommunitySummary:
    label: str
    raw_label: int
    size: int
    share: float
    color: str
    plot_uri: str
    examples: list[CommunityExample]


@dataclass(frozen=True)
class TimelineChangeScore:
    score: float
    nmi_time_sense: float
    null_mean: float
    null_z: float
    ranking_bin: str
    eligible: bool
    ineligibility_reasons: tuple[str, ...]
    reliability: float
    effective_docs: float
    active_time_bins: int
    sense_entropy: float
    non_dominant_sense_mass: float
    supported_clusters: int
    early_late_jsd: float
    max_emergence: float
    max_cluster_concentration: float
    dominant_change_type: str


@dataclass(frozen=True)
class TimelineSenseInventory:
    concept_id: str
    sampled_nodes: int
    available_nodes: int
    max_sample: int
    bucket_label: str
    plot_uri: str
    communities: list[TimelineCommunitySummary]
    realized_mutual_k: int
    graph_density: float
    change_score: TimelineChangeScore


@dataclass(frozen=True)
class _GraphStats:
    edge_count: int
    density: float
    average_degree: float
    largest_component_ratio: float


@dataclass(frozen=True)
class _ClusterResult:
    labels: np.ndarray
    raw_labels: np.ndarray
    realized_mutual_k: int
    graph_density: float
    resolution: float


CURRENT_MIN_SUPPORTING_ITEMS = 50
MAX_DISPLAY_COMMUNITY_THRESHOLD = 5
MAX_DISPLAY_SENSES = 10
MAX_COMMUNITY_EXAMPLES = 10
COMMUNITY_CONTEXT_CANDIDATE_MULTIPLIER = 10
TIMELINE_CLUSTER_PALETTE = [
    "#2563eb",
    "#f97316",
    "#10b981",
    "#8b5cf6",
    "#ec4899",
    "#06b6d4",
    "#eab308",
    "#ef4444",
    "#14b8a6",
    "#64748b",
]
LOCAL_GAP_WEIGHT_ALPHA = 0.25
LOCAL_RANK_WEIGHT_BETA = 1.0
LOCAL_QUALITY_WEIGHT_GAMMA = 0.5
SYMMETRIC_ONE_WAY_EDGE_PENALTY = 0.5
MIN_RANKING_EFFECTIVE_DOCS = 500.0
MIN_RANKING_ACTIVE_BINS = 6
MIN_RANKING_SENSE_ENTROPY = 0.35
MIN_RANKING_NON_DOMINANT_MASS = 0.10
MIN_RANKING_SUPPORTED_CLUSTERS = 2
MIN_RANKING_CLUSTER_MASS = 0.05


def build_sense_inventory(
    connection: duckdb.DuckDBPyConnection,
    period: pd.Series,
    *,
    sample_fraction: float = 0.30,
    min_sample: int = 500,
    max_sample: int = 2000,
    mutual_k: int = 20,
    tiny_fraction: float = 0.02,
    seed: int = 13,
) -> SenseInventory | None:
    """Build a joint Leiden inventory for one resolved event."""
    if not 0.0 < sample_fraction <= 1.0:
        raise ValueError("sample_fraction must be between 0 and 1")
    if min_sample <= 0:
        raise ValueError("min_sample must be positive")
    if max_sample < min_sample:
        raise ValueError("max_sample must be greater than or equal to min_sample")
    if mutual_k <= 0:
        raise ValueError("mutual_k must be positive")
    if not 0.0 <= tiny_fraction < 1.0:
        raise ValueError("tiny_fraction must be between 0 and 1")

    concept_id = str(period["concept_id"])
    baseline_start = _timestamp(period["comparison_start"])
    baseline_end = _timestamp(period["comparison_end"])
    current_start = _timestamp(period["window_start"])
    current_end = _timestamp(period["window_end"])

    current_result = _sample_side(
        connection,
        concept_id=concept_id,
        start=current_start,
        end=current_end,
        side="current",
        sample_fraction=sample_fraction,
        min_sample=min_sample,
        max_sample=max_sample,
        seed=seed + 1,
        min_start=baseline_end,
        allow_expand=False,
        min_display_nodes=CURRENT_MIN_SUPPORTING_ITEMS,
    )
    current_sampled, current_meta = (
        current_result if current_result is not None else (pd.DataFrame(), None)
    )

    baseline_target_nodes = len(current_sampled)
    baseline_result = _sample_side(
        connection,
        concept_id=concept_id,
        start=baseline_start,
        end=baseline_end,
        side="baseline",
        sample_fraction=sample_fraction,
        min_sample=min_sample,
        max_sample=max_sample,
        seed=seed,
        max_end=current_start,
        target_nodes_override=baseline_target_nodes,
        allow_expand=baseline_target_nodes > 0,
    )

    if baseline_result is None and current_result is None:
        return None

    baseline_sampled, baseline_meta = (
        baseline_result if baseline_result is not None else (pd.DataFrame(), None)
    )

    baseline_sampled, baseline_meta, current_sampled, current_meta = _rebalance_sampled_sides(
        baseline_sampled=baseline_sampled,
        baseline_meta=baseline_meta,
        current_sampled=current_sampled,
        current_meta=current_meta,
        seed=seed,
    )

    if baseline_sampled.empty and current_sampled.empty:
        return SenseInventory(
            concept_id=concept_id,
            baseline=baseline_meta,
            current=current_meta,
            communities=[],
            sample_fraction=sample_fraction,
            min_sample=min_sample,
            max_sample=max_sample,
            mutual_k=mutual_k,
            realized_mutual_k=0,
            graph_density=0.0,
            tiny_fraction=tiny_fraction,
            has_sparse_current_support=bool(current_meta and current_meta.is_sparse),
        )

    if not baseline_sampled.empty:
        baseline_sampled["side"] = "baseline"
    if not current_sampled.empty:
        current_sampled["side"] = "current"

    parts = []
    if not baseline_sampled.empty:
        parts.append(baseline_sampled)
    if not current_sampled.empty:
        parts.append(current_sampled)
    joint = pd.concat(parts, ignore_index=True)

    baseline_total = int((joint["side"] == "baseline").sum())
    current_total = int((joint["side"] == "current").sum())

    cluster_result = _cluster_occurrences(
        joint,
        mutual_k=mutual_k,
        tiny_fraction=tiny_fraction,
        seed=seed,
    )
    communities = _summarize_joint_communities(
        joint,
        cluster_result.labels,
        baseline_total=baseline_total,
        current_total=current_total,
    )

    return SenseInventory(
        concept_id=concept_id,
        baseline=baseline_meta,
        current=current_meta,
        communities=communities,
        sample_fraction=sample_fraction,
        min_sample=min_sample,
        max_sample=max_sample,
        mutual_k=mutual_k,
        realized_mutual_k=cluster_result.realized_mutual_k,
        graph_density=cluster_result.graph_density,
        tiny_fraction=tiny_fraction,
        has_sparse_current_support=bool(current_meta and current_meta.is_sparse),
    )


def render_sense_inventory_html(inventory: SenseInventory | None) -> str:
    if inventory is None:
        return ""

    notes: list[str] = [
        (
            f"Leiden inventory on a mutual k={inventory.realized_mutual_k} cosine graph "
            f"(cap {inventory.mutual_k}, density {inventory.graph_density:.3f}) "
            f"with {round(inventory.sample_fraction * 100)}% sampling."
        ),
        (
            f"Tiny communities smaller than {round(inventory.tiny_fraction * 100)}% "
            "of the sampled side are merged into the nearest larger centroid."
        ),
    ]
    if inventory.has_sparse_current_support and inventory.current is not None:
        notes.insert(
            0,
            (
                "Sparse supporting data: the current side has "
                f"{inventory.current.sampled_nodes} items available in the event window, "
                f"below the target of {inventory.current.min_display_nodes}."
            ),
        )
    if inventory.baseline is not None:
        notes.append(_side_note(inventory.baseline))
    if inventory.current is not None:
        notes.append(_side_note(inventory.current))

    community_rows = "\n".join(_render_community_row(c) for c in inventory.communities)
    if not community_rows:
        community_rows = '<p class="inventoryEmpty">No communities were detected.</p>'

    return "\n".join(
        [
            '<section class="senseInventory">',
            "<h4>Sense inventory</h4>",
            '<div class="senseInventoryIntro">',
            *[f"<p>{html_escape(note)}</p>" for note in notes],
            "</div>",
            '<div class="inventoryPairs">',
            community_rows,
            "</div>",
            "</section>",
        ]
    )


def build_timeline_sense_inventory(
    frame: pd.DataFrame,
    *,
    concept_id: str,
    available_nodes: int,
    max_sample: int = 30000,
    mutual_k: int = 20,
    tiny_fraction: float = 0.02,
    ranking_bin: str = "quarter",
    null_permutations: int = 100,
    seed: int = 13,
) -> TimelineSenseInventory | None:
    if frame.empty:
        return None
    working = frame.copy()
    working["timestamp"] = pd.to_datetime(working["timestamp"])
    cluster_result = _cluster_occurrences(
        working,
        mutual_k=mutual_k,
        tiny_fraction=tiny_fraction,
        seed=seed,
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
        communities=communities,
        realized_mutual_k=cluster_result.realized_mutual_k,
        graph_density=cluster_result.graph_density,
        change_score=change_score,
    )


def render_timeline_sense_inventory_html(inventory: TimelineSenseInventory | None) -> str:
    if inventory is None:
        return ""
    score_note = (
        f"Ranking score: {inventory.change_score.score:.4f} "
        f"(NMI(T;S) {inventory.change_score.nmi_time_sense:.4f}, "
        f"{inventory.change_score.ranking_bin} bins, "
        f"null mean {inventory.change_score.null_mean:.4f}, "
        f"z {inventory.change_score.null_z:.2f}, "
        f"reliability {inventory.change_score.reliability:.2f}, "
        f"H(C) {inventory.change_score.sense_entropy:.2f}, "
        f"non-dominant mass {inventory.change_score.non_dominant_sense_mass:.2f}; "
        f"{inventory.change_score.dominant_change_type})."
    )
    if not inventory.change_score.eligible:
        score_note += " Ineligible for ranking gates: " + ", ".join(
            inventory.change_score.ineligibility_reasons
        )
    community_rows = "\n".join(
        _render_timeline_community_row(community)
        for community in inventory.communities[:MAX_DISPLAY_SENSES]
    )
    return "\n".join(
        [
            '<section class="senseInventory timelineSenseInventory">',
            "<h4>Whole-timeline sense mix</h4>",
            '<div class="senseInventoryIntro">',
            (
                "<p>"
                f"Leiden inventory over {inventory.sampled_nodes} sampled document aggregates "
                f"from {inventory.available_nodes} available "
                f"(cap {inventory.max_sample}, mutual k={inventory.realized_mutual_k}, "
                f"density {inventory.graph_density:.3f})."
                "</p>"
            ),
            f"<p>{html_escape(score_note)}</p>",
            f"<p>Plot smoothing: {html_escape(inventory.bucket_label)}.</p>",
            "</div>",
            '<div class="timelineSensePlot">',
            (
                f'<img src="{inventory.plot_uri}" '
                f'alt="Whole-timeline sense mix for {html_escape(inventory.concept_id)}">'
            ),
            "</div>",
            '<div class="timelineSenseClusters">',
            community_rows or '<p class="inventoryEmpty">No communities were detected.</p>',
            "</div>",
            "</section>",
        ]
    )


def timeline_sense_inventory_for_concept(
    connection: duckdb.DuckDBPyConnection,
    *,
    concept_id: str,
    embedding_run_id: str,
    max_sample: int = 30000,
    context_words: int = 10,
    ranking_bin: str = "quarter",
    null_permutations: int = 100,
    seed: int = 13,
) -> TimelineSenseInventory | None:
    """Load sampled document embeddings for one concept and build its timeline inventory."""
    lemma_row = connection.execute(
        "SELECT lemma_id FROM lemmas WHERE lemma = ?",
        [concept_id],
    ).fetchone()
    if lemma_row is None:
        return None
    lemma_id = int(lemma_row[0])
    available_nodes = int(
        connection.execute(
            """
            SELECT COUNT(*)
            FROM lemma_document_embeddings
            WHERE embedding_run_id = ? AND lemma_id = ?
            """,
            [embedding_run_id, lemma_id],
        ).fetchone()[0]
    )
    if available_nodes == 0:
        return None
    sample_indices = _timeline_sample_indices(
        available_nodes,
        max_sample=max_sample,
        seed=seed,
    )
    sample_frame = pd.DataFrame({"idx": sample_indices})
    connection.register("_tracecc_timeline_sample_indices", sample_frame)
    try:
        frame = connection.execute(
            """
            WITH ordered AS (
                SELECT
                    row_number() OVER (ORDER BY e.timestamp, e.document_id) - 1 AS idx,
                    e.document_id,
                    e.timestamp,
                    e.occurrence_count,
                    e.vector
                FROM lemma_document_embeddings e
                WHERE e.embedding_run_id = ?
                  AND e.lemma_id = ?
            )
            SELECT
                o.document_id,
                o.timestamp,
                o.occurrence_count,
                o.vector
            FROM ordered o
            JOIN _tracecc_timeline_sample_indices s USING (idx)
            ORDER BY o.timestamp, o.document_id
            """,
            [embedding_run_id, lemma_id],
        ).fetchdf()
    finally:
        connection.unregister("_tracecc_timeline_sample_indices")
    if frame.empty:
        return None
    working = frame.copy()
    working["timestamp"] = pd.to_datetime(working["timestamp"])
    cluster_result = _cluster_occurrences(
        working,
        mutual_k=20,
        tiny_fraction=0.02,
        seed=seed,
    )
    preliminary_communities = _summarize_timeline_communities(
        working,
        cluster_result.labels,
        fallback_term=concept_id,
        max_examples=MAX_COMMUNITY_EXAMPLES * COMMUNITY_CONTEXT_CANDIDATE_MULTIPLIER,
    )
    representative_document_ids = sorted(
        {
            example.document_id
            for community in preliminary_communities
            for example in community.examples
            if example.document_id
        }
    )
    examples = _document_context_examples(
        connection,
        lemma_id=lemma_id,
        document_ids=representative_document_ids,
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
    )


def _timeline_sample_indices(total_count: int, *, max_sample: int, seed: int) -> list[int]:
    if max_sample <= 0:
        raise ValueError("max_sample must be positive")
    if total_count <= max_sample:
        return list(range(total_count))
    rng = np.random.default_rng(seed)
    return sorted(int(value) for value in rng.choice(total_count, size=max_sample, replace=False))


def _document_context_examples(
    connection: duckdb.DuckDBPyConnection,
    *,
    lemma_id: int,
    document_ids: list[str],
    context_words: int,
) -> dict[str, dict[str, object]]:
    if not document_ids:
        return {}
    documents = pd.DataFrame({"document_id": sorted(set(document_ids))})
    documents["document_id"] = documents["document_id"].astype(str).astype(object)
    connection.register("_tracecc_context_documents", documents)
    try:
        rows = connection.execute(
            """
            WITH ranked AS (
                SELECT
                    o.document_id,
                    l.lemma,
                    substring(d.text, o.char_start + 1, o.char_end - o.char_start) AS matched_text,
                    d.text,
                    o.char_start,
                    o.char_end,
                    row_number() OVER (
                        PARTITION BY o.document_id
                        ORDER BY o.timestamp, o.occurrence_id
                    ) AS rn
                FROM word_occurrences o
                JOIN lemmas l USING (lemma_id)
                JOIN documents d USING (document_id)
                JOIN _tracecc_context_documents w USING (document_id)
                WHERE o.lemma_id = ?
            )
            SELECT document_id, lemma, matched_text, text, char_start, char_end
            FROM ranked
            WHERE rn = 1
            ORDER BY document_id
            """,
            [lemma_id],
        ).fetchall()
    finally:
        connection.unregister("_tracecc_context_documents")

    examples: dict[str, dict[str, object]] = {}
    for document_id, lemma, matched_text, text, char_start, char_end in rows:
        sliced = context_slice(
            str(text),
            TextSpan(int(char_start), int(char_end)),
            token_radius=context_words,
        )
        term = str(matched_text) if matched_text is not None and str(matched_text) else str(lemma)
        examples[str(document_id)] = {
            "term": term,
            "context_text": sliced.text,
            "highlight_start": sliced.target_span.start,
            "highlight_end": sliced.target_span.end,
        }
    return examples


def _sample_side(
    connection: duckdb.DuckDBPyConnection,
    *,
    concept_id: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    side: str,
    sample_fraction: float,
    min_sample: int,
    max_sample: int,
    seed: int,
    max_end: pd.Timestamp | None = None,
    min_start: pd.Timestamp | None = None,
    target_nodes_override: int | None = None,
    allow_expand: bool = True,
    max_duration: pd.Timedelta | None = None,
    min_display_nodes: int = 0,
) -> tuple[pd.DataFrame, SideMetadata] | None:
    calendar = _concept_calendar(connection, concept_id=concept_id)
    if calendar.empty:
        return None

    original_nodes = _interval_count(calendar, start, end)
    target_nodes = (
        max(0, target_nodes_override)
        if target_nodes_override is not None
        else _target_sample_size(
            original_nodes,
            sample_fraction=sample_fraction,
            min_sample=min_sample,
            max_sample=max_sample,
        )
    )
    expanded_start = _timestamp(start)
    expanded_end = _timestamp(end)
    expanded_nodes = original_nodes
    if allow_expand and original_nodes < target_nodes:
        expanded_start, expanded_end, expanded_nodes = _expand_interval(
            calendar,
            start=expanded_start,
            end=expanded_end,
            target_nodes=target_nodes,
            max_end=max_end,
            min_start=min_start,
            max_duration=max_duration,
        )

    occurrences = _occurrence_vectors(
        connection,
        concept_id=concept_id,
        start=expanded_start,
        end=expanded_end,
    )
    sample_size = min(target_nodes, len(occurrences))
    sampled = (
        _sample_occurrences(occurrences, sample_size=sample_size, seed=seed)
        if sample_size > 0 and not occurrences.empty
        else occurrences.iloc[0:0].copy()
    )
    sampled_nodes = len(sampled)

    metadata = SideMetadata(
        side=side,
        original_start=_timestamp(start),
        original_end=_timestamp(end),
        expanded_start=expanded_start,
        expanded_end=expanded_end,
        original_nodes=original_nodes,
        expanded_nodes=expanded_nodes,
        target_nodes=target_nodes,
        sampled_nodes=sampled_nodes,
        min_display_nodes=min_display_nodes,
        is_sparse=sampled_nodes < min_display_nodes,
    )
    return sampled, metadata


def _rebalance_sampled_sides(
    *,
    baseline_sampled: pd.DataFrame,
    baseline_meta: SideMetadata | None,
    current_sampled: pd.DataFrame,
    current_meta: SideMetadata | None,
    seed: int,
) -> tuple[pd.DataFrame, SideMetadata | None, pd.DataFrame, SideMetadata | None]:
    if baseline_sampled.empty or current_sampled.empty:
        return baseline_sampled, baseline_meta, current_sampled, current_meta

    balanced_nodes = min(len(baseline_sampled), len(current_sampled))
    if len(baseline_sampled) > balanced_nodes:
        baseline_sampled = _sample_occurrences(
            baseline_sampled,
            sample_size=balanced_nodes,
            seed=seed,
        )
    if len(current_sampled) > balanced_nodes:
        current_sampled = _sample_occurrences(
            current_sampled,
            sample_size=balanced_nodes,
            seed=seed + 1,
        )

    if baseline_meta is not None:
        baseline_meta = replace(
            baseline_meta,
            target_nodes=balanced_nodes,
            sampled_nodes=balanced_nodes,
            is_sparse=balanced_nodes < baseline_meta.min_display_nodes,
        )
    if current_meta is not None:
        current_meta = replace(
            current_meta,
            target_nodes=balanced_nodes,
            sampled_nodes=balanced_nodes,
            is_sparse=balanced_nodes < current_meta.min_display_nodes,
        )

    return baseline_sampled, baseline_meta, current_sampled, current_meta


def _concept_calendar(connection: duckdb.DuckDBPyConnection, *, concept_id: str) -> pd.DataFrame:
    frame = connection.execute(
        """
        SELECT CAST(timestamp AS DATE) AS day, COUNT(*) AS count
        FROM occurrences
        WHERE concept_id = ?
        GROUP BY day
        ORDER BY day
        """,
        [concept_id],
    ).fetchdf()
    if frame.empty:
        return frame
    frame["day"] = pd.to_datetime(frame["day"]).dt.normalize()
    frame["count"] = frame["count"].astype(int)
    frame["cumulative"] = frame["count"].cumsum()
    return frame


def _interval_count(calendar: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> int:
    if calendar.empty:
        return 0
    days = cast(pd.Series, calendar["day"])
    left = int(days.searchsorted(_timestamp(start), side="left"))
    right = int(days.searchsorted(_timestamp(end), side="left"))
    if right <= left:
        return 0
    cumulative = cast(pd.Series, calendar["cumulative"])
    right_total = int(cumulative.iloc[right - 1])
    left_total = int(cumulative.iloc[left - 1]) if left > 0 else 0
    return right_total - left_total


def _expand_interval(
    calendar: pd.DataFrame,
    *,
    start: pd.Timestamp,
    end: pd.Timestamp,
    target_nodes: int,
    max_end: pd.Timestamp | None = None,
    min_start: pd.Timestamp | None = None,
    max_duration: pd.Timedelta | None = None,
) -> tuple[pd.Timestamp, pd.Timestamp, int]:
    if calendar.empty:
        return _timestamp(start), _timestamp(end), 0

    min_day = cast(pd.Timestamp, cast(pd.Series, calendar["day"]).iloc[0])
    max_day = cast(pd.Timestamp, cast(pd.Series, calendar["day"]).iloc[-1])
    expanded_start = _timestamp(start).normalize()
    expanded_end = _timestamp(end).normalize()
    if expanded_end <= expanded_start:
        expanded_end = expanded_start + pd.Timedelta(days=1)

    if max_end is not None and expanded_end > max_end:
        expanded_end = _timestamp(max_end).normalize()
    if min_start is not None and expanded_start < min_start:
        expanded_start = _timestamp(min_start).normalize()

    expanded_nodes = _interval_count(calendar, expanded_start, expanded_end)
    while expanded_nodes < target_nodes:
        if max_duration is not None and (expanded_end - expanded_start) >= max_duration:
            break
        changed = False
        if expanded_start > min_day and (min_start is None or expanded_start > min_start):
            expanded_start -= pd.Timedelta(days=1)
            changed = True
        if expanded_nodes >= target_nodes:
            break
        if expanded_end <= max_day and (max_end is None or expanded_end < max_end):
            expanded_end += pd.Timedelta(days=1)
            changed = True
        if not changed:
            break
        expanded_nodes = _interval_count(calendar, expanded_start, expanded_end)

    return expanded_start, expanded_end, expanded_nodes


def _occurrence_vectors(
    connection: duckdb.DuckDBPyConnection,
    *,
    concept_id: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    frame = connection.execute(
        """
        SELECT
            o.occurrence_id,
            o.document_id,
            o.timestamp,
            o.term,
            o.context_text,
            v.vector
        FROM occurrences o
        JOIN vectors v USING (occurrence_id)
        WHERE o.concept_id = ?
          AND o.timestamp >= ?
          AND o.timestamp < ?
        ORDER BY o.timestamp, o.occurrence_id
        """,
        [concept_id, start, end],
    ).fetchdf()
    if frame.empty:
        return frame
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    return frame


def _target_sample_size(
    original_nodes: int,
    *,
    sample_fraction: float,
    min_sample: int,
    max_sample: int,
) -> int:
    base = max(1, original_nodes)
    target = ceil(base * sample_fraction)
    return min(max(target, min_sample), max_sample)


def _sample_occurrences(
    frame: pd.DataFrame,
    *,
    sample_size: int,
    seed: int,
) -> pd.DataFrame:
    if sample_size >= len(frame):
        return frame.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(len(frame), size=sample_size, replace=False))
    return cast(pd.DataFrame, frame.iloc[indices]).reset_index(drop=True)


def _cluster_occurrences(
    frame: pd.DataFrame,
    *,
    mutual_k: int,
    tiny_fraction: float,
    seed: int,
) -> _ClusterResult:
    if len(frame) <= 1:
        labels = np.zeros(len(frame), dtype=int)
        return _ClusterResult(
            labels=labels,
            raw_labels=labels,
            realized_mutual_k=0,
            graph_density=0.0,
            resolution=0.05,
        )

    vectors = np.vstack([np.asarray(vector, dtype=float) for vector in frame["vector"]])
    vectors = _normalize_rows(vectors)

    max_k = min(_candidate_mutual_k_limit(mutual_k=mutual_k, node_count=len(frame)), len(frame) - 1)
    if max_k <= 0:
        labels = np.arange(len(frame), dtype=int)
        return _ClusterResult(
            labels=labels,
            raw_labels=labels,
            realized_mutual_k=0,
            graph_density=0.0,
            resolution=0.05,
        )

    topk_values, topk_indices = _topk_similar_vectors(vectors, k=max_k)
    directed_weights = _local_gap_directed_weights(
        topk_values,
        alpha=LOCAL_GAP_WEIGHT_ALPHA,
        beta=LOCAL_RANK_WEIGHT_BETA,
        quality_gamma=LOCAL_QUALITY_WEIGHT_GAMMA,
    )
    realized_k = _choose_adaptive_mutual_k(topk_indices, node_count=len(frame))
    edge_indices, edge_weights, graph_density = _build_mutual_graph(
        topk_indices,
        directed_weights,
        k=realized_k,
    )
    graph_stats = _graph_stats(node_count=len(frame), edge_indices=edge_indices)
    if len(frame) >= 200 and realized_k > 0 and graph_stats.largest_component_ratio < 0.5:
        symmetric_edges, symmetric_weights, symmetric_density = _build_symmetric_graph(
            topk_indices,
            directed_weights,
            k=realized_k,
        )
        symmetric_stats = _graph_stats(node_count=len(frame), edge_indices=symmetric_edges)
        if symmetric_stats.largest_component_ratio > graph_stats.largest_component_ratio:
            edge_indices = symmetric_edges
            edge_weights = symmetric_weights
            graph_density = symmetric_density

    if len(edge_indices) == 0:
        labels = np.arange(len(frame), dtype=int)
        merged = _merge_tiny_communities(frame, vectors, labels, tiny_fraction=tiny_fraction)
        return _ClusterResult(
            labels=merged,
            raw_labels=labels,
            realized_mutual_k=realized_k,
            graph_density=graph_density,
            resolution=_adaptive_resolution(node_count=len(frame), density=graph_density),
        )

    import igraph as ig
    import leidenalg

    graph = ig.Graph(n=len(frame), edges=edge_indices, directed=False)
    graph.es["weight"] = edge_weights
    resolution = _adaptive_resolution(node_count=len(frame), density=graph_density)
    partition = leidenalg.find_partition(
        graph,
        leidenalg.CPMVertexPartition,
        weights=graph.es["weight"],
        resolution_parameter=resolution,
        seed=seed,
    )
    labels = np.asarray(partition.membership, dtype=int)
    merged = _merge_tiny_communities(frame, vectors, labels, tiny_fraction=tiny_fraction)
    return _ClusterResult(
        labels=merged,
        raw_labels=labels,
        realized_mutual_k=realized_k,
        graph_density=graph_density,
        resolution=resolution,
    )


def _build_mutual_graph(
    topk_indices: Any,
    directed_weights: Any,
    *,
    k: int,
) -> tuple[list[tuple[int, int]], list[float], float]:
    node_count = int(topk_indices.shape[0])
    edge_left, edge_right, edge_weights_array = _mutual_weighted_edges(
        topk_indices,
        directed_weights,
        k=k,
        node_count=node_count,
    )
    if len(edge_left) == 0:
        return [], [], 0.0
    edge_pairs = list(zip(edge_left.tolist(), edge_right.tolist(), strict=True))
    edge_weights = edge_weights_array.astype(float, copy=False).tolist()
    density = (2.0 * len(edge_pairs)) / float(node_count * max(node_count - 1, 1))
    return edge_pairs, edge_weights, density


def _topk_similar_vectors(vectors: np.ndarray, *, k: int) -> tuple[Any, Any]:
    import torch

    node_count = int(vectors.shape[0])
    if node_count <= 4000:
        t_vecs = torch.from_numpy(vectors)
        similarity = t_vecs @ t_vecs.T
        similarity.fill_diagonal_(float("-inf"))
        return similarity.topk(k, dim=1)

    from usearch.index import Index

    query_count = min(node_count, (2 * k) + 1)
    index = Index(
        ndim=int(vectors.shape[1]),
        metric="cos",
        dtype="f32",
        connectivity=32,
        expansion_add=64,
        expansion_search=max(64, 2 * k),
    )
    keys = np.arange(node_count, dtype=np.uint64)
    index.add(keys, vectors.astype(np.float32, copy=False))
    matches = index.search(
        vectors.astype(np.float32, copy=False),
        count=query_count,
        exact=False,
    )
    match_keys = matches.keys.astype(np.int64, copy=False)
    match_distances = matches.distances.astype(np.float32, copy=False)
    keep = match_keys != np.arange(node_count, dtype=np.int64)[:, None]
    keep_rank = np.cumsum(keep, axis=1)
    selected = keep & (keep_rank <= k)
    selected_counts = selected.sum(axis=1)
    if np.any(selected_counts < k):
        min_count = int(selected_counts.min(initial=0))
        raise RuntimeError(f"USEARCH returned {min_count} non-self neighbors for k={k}")
    top_indices = match_keys[selected].reshape(node_count, k)
    top_values = 1.0 - match_distances[selected].reshape(node_count, k)
    return torch.from_numpy(top_values), torch.from_numpy(top_indices)


def _build_symmetric_graph(
    topk_indices: Any,
    directed_weights: Any,
    *,
    k: int,
    one_way_penalty: float = SYMMETRIC_ONE_WAY_EDGE_PENALTY,
) -> tuple[list[tuple[int, int]], list[float], float]:
    node_count = int(topk_indices.shape[0])
    edge_lookup = _directed_topk_lookup(topk_indices, directed_weights, k=k)
    if not edge_lookup:
        return [], [], 0.0

    seen: set[tuple[int, int]] = set()
    edge_pairs: list[tuple[int, int]] = []
    edge_weights: list[float] = []
    for encoded, left_weight in edge_lookup.items():
        left = encoded // node_count
        right = encoded % node_count
        if left == right:
            continue
        pair = (left, right) if left < right else (right, left)
        if pair in seen:
            continue
        seen.add(pair)
        reverse_weight = edge_lookup.get((right * node_count) + left)
        if reverse_weight is None:
            weight = left_weight * one_way_penalty
        else:
            weight = float(np.sqrt(left_weight * reverse_weight))
        edge_pairs.append(pair)
        edge_weights.append(float(weight))
    density = (2.0 * len(edge_pairs)) / float(node_count * max(node_count - 1, 1))
    return edge_pairs, edge_weights, density


def _directed_topk_lookup(topk_indices: Any, directed_weights: Any, *, k: int) -> dict[int, float]:
    node_count = int(topk_indices.shape[0])
    indices = _as_numpy_array(topk_indices)[:, :k].astype(np.int64, copy=False)
    weights = _as_numpy_array(directed_weights)[:, :k].astype(float, copy=False)
    lookup: dict[int, float] = {}
    for left in range(node_count):
        for right, weight in zip(indices[left], weights[left], strict=True):
            lookup[(left * node_count) + int(right)] = float(weight)
    return lookup


def _mutual_weighted_edges(
    topk_indices: Any,
    directed_weights: Any,
    *,
    k: int,
    node_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from scipy import sparse

    indices = _as_numpy_array(topk_indices)[:, :k].astype(np.int64, copy=False)
    weights = _as_numpy_array(directed_weights)[:, :k].astype(np.float32, copy=False)
    rows = np.repeat(np.arange(node_count, dtype=np.int64), k)
    directed = sparse.csr_matrix(
        (weights.reshape(-1), (rows, indices.reshape(-1))),
        shape=(node_count, node_count),
    )
    mutual_product = directed.multiply(directed.T)
    weighted = sparse.triu(mutual_product, k=1).tocoo()
    return (
        weighted.row.astype(np.int64, copy=False),
        weighted.col.astype(np.int64, copy=False),
        np.sqrt(weighted.data.astype(np.float32, copy=False)),
    )


def _ones_like_topk_indices(topk_indices: Any) -> Any:
    import torch

    return torch.ones_like(topk_indices, dtype=torch.float32)


def _directed_weight_matrix(
    topk_indices: Any,
    directed_weights: Any,
    *,
    k: int,
    node_count: int,
) -> Any:
    import torch

    weight_matrix = torch.zeros(
        node_count,
        node_count,
        dtype=directed_weights.dtype,
        device=directed_weights.device,
    )
    weight_matrix.scatter_(
        1,
        topk_indices[:, :k],
        directed_weights[:, :k],
    )
    return weight_matrix


def _as_numpy_array(values: Any) -> np.ndarray:
    if hasattr(values, "detach"):
        values = values.detach()
    if hasattr(values, "cpu"):
        values = values.cpu()
    if hasattr(values, "numpy"):
        return cast(np.ndarray, values.numpy())
    return np.asarray(values)


def _local_gap_directed_weights(
    topk_values: Any,
    *,
    alpha: float,
    beta: float,
    quality_gamma: float,
) -> Any:
    import torch

    if topk_values.numel() == 0:
        return torch.zeros_like(topk_values)
    finite_values = torch.where(
        torch.isfinite(topk_values),
        topk_values,
        torch.full_like(topk_values, -1.0),
    )
    neighbor_count = int(finite_values.shape[1])
    if neighbor_count <= 0:
        return torch.zeros_like(finite_values)
    rank_weight = torch.linspace(
        1.0,
        1.0 / float(neighbor_count),
        steps=neighbor_count,
        dtype=finite_values.dtype,
        device=finite_values.device,
    ).unsqueeze(0).expand_as(finite_values)
    distances = torch.sqrt(torch.clamp(2.0 * (1.0 - finite_values), min=0.0))
    d_near = torch.quantile(distances, 0.10, dim=1, keepdim=True)
    d_far = torch.quantile(distances, 0.90, dim=1, keepdim=True)
    z = (distances - d_near) / (d_far - d_near).clamp_min(1e-6)
    gap_weight = torch.exp(-torch.square(torch.clamp(z, min=0.0, max=3.0)))
    quality = _local_neighbor_quality(finite_values).pow(quality_gamma)
    weights = torch.pow(rank_weight, beta) * torch.pow(gap_weight, alpha) * quality
    return torch.where(torch.isfinite(topk_values), weights, torch.zeros_like(weights))


def _local_neighbor_quality(topk_values: Any) -> Any:
    import torch

    row_p90 = torch.quantile(topk_values, 0.90, dim=1, keepdim=True)
    background = torch.quantile(topk_values.reshape(-1), 0.50)
    row_spread = (
        torch.quantile(topk_values, 0.90, dim=1, keepdim=True)
        - torch.quantile(topk_values, 0.50, dim=1, keepdim=True)
    ).clamp_min(1e-3)
    return torch.sigmoid((row_p90 - background) / row_spread)


def _choose_adaptive_mutual_k(topk_indices: Any, *, node_count: int) -> int:
    max_k = int(topk_indices.shape[1])
    if max_k <= 0:
        return 0

    stats_by_k = _mutual_graph_stats_by_k(topk_indices, node_count=node_count)
    best_candidate = 1
    best_stats = _graph_stats(node_count=node_count, edge_indices=[])
    candidates_with_density_cap: list[tuple[int, _GraphStats]] = []
    candidates_with_large_component: list[tuple[int, _GraphStats]] = []
    for candidate_k in range(1, max_k + 1):
        stats = stats_by_k[candidate_k - 1]
        min_average_degree = max(2.0, float(np.log2(node_count)))
        if stats.density <= 0.25:
            candidates_with_density_cap.append((candidate_k, stats))
        if (
            stats.largest_component_ratio >= 0.9
            and stats.average_degree >= min_average_degree
            and stats.density <= 0.25
        ):
            return candidate_k
        if stats.largest_component_ratio >= 0.9:
            candidates_with_large_component.append((candidate_k, stats))
        if (
            stats.largest_component_ratio > best_stats.largest_component_ratio
            or (
                stats.largest_component_ratio == best_stats.largest_component_ratio
                and stats.density < best_stats.density
            )
        ):
            best_candidate = candidate_k
            best_stats = stats
    if candidates_with_density_cap:
        candidates_with_density_cap.sort(
            key=lambda item: (
                -item[1].largest_component_ratio,
                -item[1].average_degree,
                item[1].density,
                item[0],
            )
        )
        return candidates_with_density_cap[0][0]
    if candidates_with_large_component:
        candidates_with_large_component.sort(key=lambda item: (item[1].density, item[0]))
        return candidates_with_large_component[0][0]
    return best_candidate


def _mutual_graph_stats_by_k(topk_indices: Any, *, node_count: int) -> list[_GraphStats]:
    max_k = int(topk_indices.shape[1])
    if node_count <= 1:
        return [
            _GraphStats(
                edge_count=0,
                density=0.0,
                average_degree=0.0,
                largest_component_ratio=1.0 if node_count == 1 else 0.0,
            )
            for _ in range(max_k)
        ]

    edge_left, edge_right, edge_threshold = _mutual_edge_thresholds(
        topk_indices,
        node_count=node_count,
    )
    order = np.argsort(edge_threshold, kind="stable")
    edge_left = edge_left[order]
    edge_right = edge_right[order]
    edge_threshold = edge_threshold[order]

    parent = list(range(node_count))
    sizes = [1] * node_count
    largest_component = 1

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(left: int, right: int) -> None:
        nonlocal largest_component
        left_root = find(left)
        right_root = find(right)
        if left_root == right_root:
            return
        if sizes[left_root] < sizes[right_root]:
            left_root, right_root = right_root, left_root
        parent[right_root] = left_root
        sizes[left_root] += sizes[right_root]
        largest_component = max(largest_component, sizes[left_root])

    stats_by_k: list[_GraphStats] = []
    edge_count = 0
    denominator = float(node_count * (node_count - 1))
    edge_offset = 0
    total_edges = len(edge_threshold)
    for candidate_k in range(1, max_k + 1):
        next_offset = int(np.searchsorted(edge_threshold, candidate_k, side="right"))
        for left, right in zip(
            edge_left[edge_offset:next_offset],
            edge_right[edge_offset:next_offset],
            strict=True,
        ):
            union(int(left), int(right))
        edge_count += next_offset - edge_offset
        edge_offset = next_offset
        density = (2.0 * edge_count) / denominator
        stats_by_k.append(
            _GraphStats(
                edge_count=edge_count,
                density=density,
                average_degree=(2.0 * edge_count) / float(node_count),
                largest_component_ratio=largest_component / float(node_count),
            )
        )
        if edge_offset >= total_edges and candidate_k == max_k:
            break
    return stats_by_k


def _mutual_edge_thresholds(
    topk_indices: Any,
    *,
    node_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from scipy import sparse

    indices = _as_numpy_array(topk_indices).astype(np.int64, copy=False)
    max_k = int(indices.shape[1])
    rows = np.repeat(np.arange(node_count, dtype=np.int64), max_k)
    cols = indices.reshape(-1)
    ranks = np.tile(np.arange(1, max_k + 1, dtype=np.int16), node_count)
    rank_matrix = sparse.csr_matrix(
        (ranks, (rows, cols)),
        shape=(node_count, node_count),
    )
    mutual_forward = rank_matrix.multiply(rank_matrix.T.astype(bool))
    mutual_reverse = rank_matrix.T.multiply(rank_matrix.astype(bool))
    thresholds = sparse.triu(mutual_forward.maximum(mutual_reverse), k=1).tocoo()
    return (
        thresholds.row.astype(np.int64, copy=False),
        thresholds.col.astype(np.int64, copy=False),
        thresholds.data.astype(np.int16, copy=False),
    )


def _candidate_mutual_k_limit(*, mutual_k: int, node_count: int) -> int:
    return max(mutual_k, ceil(sqrt(float(max(node_count, 1)))))


def _graph_stats(node_count: int, edge_indices: list[tuple[int, int]]) -> _GraphStats:
    edge_count = len(edge_indices)
    if node_count <= 1:
        return _GraphStats(
            edge_count=edge_count,
            density=0.0,
            average_degree=0.0,
            largest_component_ratio=1.0 if node_count == 1 else 0.0,
        )
    density = (2.0 * edge_count) / float(node_count * (node_count - 1))
    average_degree = (2.0 * edge_count) / float(node_count)
    adjacency = [[] for _ in range(node_count)]
    for left, right in edge_indices:
        adjacency[left].append(right)
        adjacency[right].append(left)
    visited = [False] * node_count
    largest_component = 0
    for start in range(node_count):
        if visited[start]:
            continue
        stack = [start]
        visited[start] = True
        size = 0
        while stack:
            node = stack.pop()
            size += 1
            for neighbor in adjacency[node]:
                if not visited[neighbor]:
                    visited[neighbor] = True
                    stack.append(neighbor)
        largest_component = max(largest_component, size)
    return _GraphStats(
        edge_count=edge_count,
        density=density,
        average_degree=average_degree,
        largest_component_ratio=largest_component / float(node_count),
    )


def _adaptive_resolution(*, node_count: int, density: float) -> float:
    density_factor = float(np.clip(density / 0.15 if density > 0 else 0.0, 0.5, 3.0))
    # Keep smaller samples slightly more separable without making 20-item and
    # 500-item inventories behave like different clustering regimes.
    size_factor = float(np.clip(np.sqrt(100.0 / float(max(node_count, 1))), 0.8, 1.25))
    return float(np.clip(0.1 * density_factor * size_factor, 0.05, 0.5))


def _merge_tiny_communities(
    frame: pd.DataFrame,
    vectors: np.ndarray,
    labels: np.ndarray,
    *,
    tiny_fraction: float,
) -> np.ndarray:
    if len(labels) == 0:
        return labels
    threshold = max(3, ceil(len(labels) * tiny_fraction))
    unique_labels, counts = np.unique(labels, return_counts=True)
    if len(unique_labels) <= 1:
        return labels

    merged = labels.copy()
    sizes = {int(label): int(count) for label, count in zip(unique_labels, counts, strict=True)}
    centroids = {
        int(label): _community_centroid(vectors[labels == label])
        for label in unique_labels
    }
    active_labels = set(sizes)

    while len(active_labels) > 1:
        tiny_labels = sorted(label for label in active_labels if sizes[label] < threshold)
        if not tiny_labels:
            break
        tiny_label = tiny_labels[0]
        tiny_centroid = centroids[tiny_label]
        candidate_labels = [label for label in active_labels if label != tiny_label]
        best_label = max(
            candidate_labels,
            key=lambda label: (_cosine_similarity(tiny_centroid, centroids[label]), sizes[label]),
        )
        merged[merged == tiny_label] = best_label
        sizes[best_label] += sizes[tiny_label]
        del sizes[tiny_label]
        active_labels.remove(tiny_label)
        centroids[best_label] = _community_centroid(vectors[merged == best_label])
        del centroids[tiny_label]
    return merged


def _summarize_joint_communities(
    frame: pd.DataFrame,
    labels: np.ndarray,
    *,
    baseline_total: int,
    current_total: int,
) -> list[CommunitySummary]:
    vector_matrix = np.vstack([np.asarray(vector, dtype=float) for vector in frame["vector"]])
    sides = frame["side"].values
    baseline_mask_global = sides == "baseline"
    current_mask_global = sides == "current"

    communities: list[dict[str, Any]] = []
    ordered_labels = sorted(
        np.unique(labels),
        key=lambda value: (-int((labels == value).sum()), int(value)),
    )
    for label in ordered_labels:
        member_mask = labels == label
        baseline_member_mask = member_mask & baseline_mask_global
        current_member_mask = member_mask & current_mask_global

        baseline_members = cast(pd.DataFrame, frame[baseline_member_mask]).reset_index(drop=True)
        current_members = cast(pd.DataFrame, frame[current_member_mask]).reset_index(drop=True)

        centroid = _community_centroid(vector_matrix[member_mask])

        baseline_size = int(baseline_member_mask.sum())
        current_size = int(current_member_mask.sum())
        baseline_share = baseline_size / baseline_total if baseline_total > 0 else 0.0
        current_share = current_size / current_total if current_total > 0 else 0.0

        communities.append(
            {
                "baseline_size": baseline_size,
                "current_size": current_size,
                "baseline_share": baseline_share,
                "current_share": current_share,
                "centroid": centroid,
                "baseline_examples": _community_examples(baseline_members, centroid),
                "current_examples": _community_examples(current_members, centroid),
            }
        )

    displayed = _filter_display_communities(communities)
    return [
        CommunitySummary(
            label=f"S{index}",
            baseline_size=int(item["baseline_size"]),
            current_size=int(item["current_size"]),
            baseline_share=float(item["baseline_share"]),
            current_share=float(item["current_share"]),
            centroid=cast(np.ndarray, item["centroid"]),
            baseline_examples=cast(list[CommunityExample], item["baseline_examples"]),
            current_examples=cast(list[CommunityExample], item["current_examples"]),
        )
        for index, item in enumerate(displayed, start=1)
    ]


def _filter_display_communities(communities: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not communities:
        return []
    left_sizes = [int(item["baseline_size"]) for item in communities]
    right_sizes = [int(item["current_size"]) for item in communities]
    threshold = min(
        MAX_DISPLAY_COMMUNITY_THRESHOLD,
        max(left_sizes, default=0),
        max(right_sizes, default=0),
    )
    qualifying = [
        item
        for item in communities
        if int(item["baseline_size"]) >= threshold or int(item["current_size"]) >= threshold
    ]
    displayed = qualifying if qualifying else communities
    ordered = sorted(
        displayed,
        key=lambda item: (
            -int(item["current_size"]),
            -int(item["baseline_size"]),
        ),
    )
    return ordered[:MAX_DISPLAY_SENSES]


def _summarize_timeline_communities(
    frame: pd.DataFrame,
    labels: np.ndarray,
    *,
    context_examples: dict[str, dict[str, object]] | None = None,
    fallback_term: str = "",
    max_examples: int = MAX_COMMUNITY_EXAMPLES,
) -> list[TimelineCommunitySummary]:
    if frame.empty:
        return []
    vectors = np.vstack([np.asarray(vector, dtype=float) for vector in frame["vector"]])
    total = len(frame)
    summaries: list[TimelineCommunitySummary] = []
    for index, label in enumerate(
        sorted(np.unique(labels), key=lambda value: (-int((labels == value).sum()), int(value))),
        start=1,
    ):
        if index > MAX_DISPLAY_SENSES:
            break
        member_mask = labels == label
        members = cast(pd.DataFrame, frame[member_mask]).reset_index(drop=True)
        centroid = _community_centroid(vectors[member_mask])
        size = int(member_mask.sum())
        summaries.append(
            TimelineCommunitySummary(
                label=f"S{index}",
                raw_label=int(label),
                size=size,
                share=size / float(total) if total else 0.0,
                color=TIMELINE_CLUSTER_PALETTE[(index - 1) % len(TIMELINE_CLUSTER_PALETTE)],
                plot_uri="",
                examples=_community_examples(
                    members,
                    centroid,
                    context_examples=context_examples,
                    fallback_term=fallback_term,
                    max_examples=max_examples,
                    deduplicate_contexts=context_examples is not None,
                    require_context=context_examples is not None,
                ),
            )
        )
    return summaries


def _timeline_change_score(
    frame: pd.DataFrame,
    labels: np.ndarray,
    *,
    ranking_bin: str,
    null_permutations: int,
    seed: int,
) -> TimelineChangeScore:
    ranking_bin = _normalize_ranking_bin(ranking_bin)
    if frame.empty or len(labels) == 0:
        return TimelineChangeScore(
            score=0.0,
            nmi_time_sense=0.0,
            null_mean=0.0,
            null_z=0.0,
            ranking_bin=ranking_bin,
            eligible=False,
            ineligibility_reasons=("insufficient data",),
            reliability=0.0,
            effective_docs=0.0,
            active_time_bins=0,
            sense_entropy=0.0,
            non_dominant_sense_mass=0.0,
            supported_clusters=0,
            early_late_jsd=0.0,
            max_emergence=0.0,
            max_cluster_concentration=0.0,
            dominant_change_type="insufficient data",
        )

    working = frame.copy()
    working["timestamp"] = pd.to_datetime(working["timestamp"])
    weights = _document_sense_weights(working)
    binned = _timeline_score_bins(working["timestamp"], ranking_bin=ranking_bin)
    score_labels = _score_cluster_labels(labels)
    counts = _weighted_time_cluster_counts(
        time_bins=binned,
        cluster_labels=score_labels,
        weights=weights,
    )
    nmi = _normalized_time_sense_mi(counts)
    null_mean, null_z = _timeline_null_stats(
        time_bins=binned,
        cluster_labels=score_labels,
        weights=weights,
        observed=nmi,
        null_permutations=null_permutations,
        seed=seed,
    )
    active_bins = int((counts.sum(axis=1) > 0).sum())
    effective_docs = _effective_sample_size(weights)
    sense_entropy, non_dominant_mass, supported_clusters = _cluster_support_metrics(
        cluster_labels=score_labels,
        weights=weights,
    )
    ineligibility_reasons = _ranking_ineligibility_reasons(
        effective_docs=effective_docs,
        active_bins=active_bins,
        sense_entropy=sense_entropy,
        non_dominant_mass=non_dominant_mass,
        supported_clusters=supported_clusters,
    )
    eligible = not ineligibility_reasons
    reliability = _timeline_reliability(
        effective_docs=effective_docs,
        active_bins=active_bins,
        sense_entropy=sense_entropy,
        non_dominant_mass=non_dominant_mass,
    )
    adjusted = max(0.0, nmi - null_mean)
    early_late_jsd = _early_late_jsd(counts)
    max_emergence = _max_emergence(counts)
    max_concentration = _max_cluster_concentration(counts)
    return TimelineChangeScore(
        score=float(reliability * adjusted) if eligible else 0.0,
        nmi_time_sense=float(nmi),
        null_mean=float(null_mean),
        null_z=float(null_z),
        ranking_bin=ranking_bin,
        eligible=eligible,
        ineligibility_reasons=ineligibility_reasons,
        reliability=float(reliability),
        effective_docs=float(effective_docs),
        active_time_bins=active_bins,
        sense_entropy=float(sense_entropy),
        non_dominant_sense_mass=float(non_dominant_mass),
        supported_clusters=supported_clusters,
        early_late_jsd=float(early_late_jsd),
        max_emergence=float(max_emergence),
        max_cluster_concentration=float(max_concentration),
        dominant_change_type=_dominant_change_type(
            early_late_jsd=early_late_jsd,
            max_emergence=max_emergence,
            max_cluster_concentration=max_concentration,
        ),
    )


def _document_sense_weights(frame: pd.DataFrame) -> np.ndarray:
    if "occurrence_count" not in frame.columns:
        return np.ones(len(frame), dtype=float)
    counts = pd.to_numeric(frame["occurrence_count"], errors="coerce").fillna(1.0)
    counts = counts.clip(lower=1.0)
    return np.sqrt(counts.to_numpy(dtype=float))


def _normalize_ranking_bin(ranking_bin: str) -> str:
    normalized = ranking_bin.strip().lower()
    aliases = {
        "m": "month",
        "monthly": "month",
        "q": "quarter",
        "quarterly": "quarter",
        "y": "year",
        "annual": "year",
        "yearly": "year",
    }
    normalized = aliases.get(normalized, normalized)
    if normalized not in {"month", "quarter", "year"}:
        raise ValueError("ranking_bin must be one of: month, quarter, year")
    return normalized


def _timeline_score_bins(timestamps: pd.Series, *, ranking_bin: str) -> np.ndarray:
    values = pd.to_datetime(timestamps)
    if values.empty:
        return np.asarray([], dtype=object)
    ranking_bin = _normalize_ranking_bin(ranking_bin)
    if ranking_bin == "month":
        periods = values.dt.to_period("M")
    elif ranking_bin == "quarter":
        periods = values.dt.to_period("Q")
    else:
        periods = values.dt.to_period("Y")
    return periods.astype(str).to_numpy(dtype=object)


def _score_cluster_labels(labels: np.ndarray) -> np.ndarray:
    if len(labels) == 0:
        return labels
    ordered = sorted(
        np.unique(labels),
        key=lambda value: (-int((labels == value).sum()), int(value)),
    )
    keep = {int(label) for label in ordered[:MAX_DISPLAY_SENSES]}
    return np.asarray([int(label) if int(label) in keep else -1 for label in labels], dtype=int)


def _weighted_time_cluster_counts(
    *,
    time_bins: np.ndarray,
    cluster_labels: np.ndarray,
    weights: np.ndarray,
    alpha: float = 0.5,
) -> np.ndarray:
    if len(time_bins) == 0 or len(cluster_labels) == 0:
        return np.zeros((0, 0), dtype=float)
    unique_times = {value: index for index, value in enumerate(sorted(set(time_bins)))}
    unique_clusters = {
        value: index
        for index, value in enumerate(sorted(set(int(label) for label in cluster_labels)))
    }
    counts = np.full((len(unique_times), len(unique_clusters)), alpha, dtype=float)
    for time_bin, cluster_label, weight in zip(time_bins, cluster_labels, weights, strict=True):
        counts[unique_times[time_bin], unique_clusters[int(cluster_label)]] += float(weight)
    return counts


def _normalized_time_sense_mi(counts: np.ndarray) -> float:
    total = float(counts.sum())
    if total <= 0.0 or counts.shape[0] <= 1 or counts.shape[1] <= 1:
        return 0.0
    probabilities = counts / total
    p_time = probabilities.sum(axis=1)
    p_cluster = probabilities.sum(axis=0)
    expected = np.outer(p_time, p_cluster)
    positive = probabilities > 0.0
    mutual_information = float(
        np.sum(probabilities[positive] * np.log(probabilities[positive] / expected[positive]))
    )
    cluster_positive = p_cluster > 0.0
    cluster_entropy = float(
        -np.sum(p_cluster[cluster_positive] * np.log(p_cluster[cluster_positive]))
    )
    if cluster_entropy <= 0.0:
        return 0.0
    return float(np.clip(mutual_information / cluster_entropy, 0.0, 1.0))


def _timeline_null_stats(
    *,
    time_bins: np.ndarray,
    cluster_labels: np.ndarray,
    weights: np.ndarray,
    observed: float,
    null_permutations: int,
    seed: int,
) -> tuple[float, float]:
    if null_permutations <= 0 or len(cluster_labels) <= 1:
        return 0.0, 0.0
    rng = np.random.default_rng(seed + 1009)
    null_scores = np.empty(null_permutations, dtype=float)
    for index in range(null_permutations):
        shuffled = np.asarray(cluster_labels).copy()
        rng.shuffle(shuffled)
        null_scores[index] = _normalized_time_sense_mi(
            _weighted_time_cluster_counts(
                time_bins=time_bins,
                cluster_labels=shuffled,
                weights=weights,
            )
        )
    null_mean = float(null_scores.mean())
    null_std = float(null_scores.std(ddof=1)) if null_permutations > 1 else 0.0
    null_z = (observed - null_mean) / null_std if null_std > 0.0 else 0.0
    return null_mean, float(null_z)


def _effective_sample_size(weights: np.ndarray) -> float:
    total = float(weights.sum())
    squared = float(np.square(weights).sum())
    if squared <= 0.0:
        return 0.0
    return (total * total) / squared


def _cluster_support_metrics(
    *,
    cluster_labels: np.ndarray,
    weights: np.ndarray,
) -> tuple[float, float, int]:
    if len(cluster_labels) == 0 or len(weights) == 0:
        return 0.0, 0.0, 0
    frame = pd.DataFrame({"cluster": cluster_labels, "weight": weights})
    masses = frame.groupby("cluster")["weight"].sum().to_numpy(dtype=float)
    distribution = _distribution(masses)
    if len(distribution) == 0:
        return 0.0, 0.0, 0
    sense_entropy = _entropy(distribution)
    non_dominant_mass = 1.0 - float(distribution.max())
    supported_clusters = int((distribution >= MIN_RANKING_CLUSTER_MASS).sum())
    return sense_entropy, non_dominant_mass, supported_clusters


def _ranking_ineligibility_reasons(
    *,
    effective_docs: float,
    active_bins: int,
    sense_entropy: float,
    non_dominant_mass: float,
    supported_clusters: int,
) -> tuple[str, ...]:
    reasons: list[str] = []
    if effective_docs < MIN_RANKING_EFFECTIVE_DOCS:
        reasons.append(f"N_eff < {MIN_RANKING_EFFECTIVE_DOCS:.0f}")
    if active_bins < MIN_RANKING_ACTIVE_BINS:
        reasons.append(f"active bins < {MIN_RANKING_ACTIVE_BINS}")
    if sense_entropy < MIN_RANKING_SENSE_ENTROPY:
        reasons.append(f"H(C) < {MIN_RANKING_SENSE_ENTROPY:.2f}")
    if non_dominant_mass < MIN_RANKING_NON_DOMINANT_MASS:
        reasons.append(f"non-dominant mass < {MIN_RANKING_NON_DOMINANT_MASS:.2f}")
    if supported_clusters < MIN_RANKING_SUPPORTED_CLUSTERS:
        reasons.append(
            f"clusters with >= {MIN_RANKING_CLUSTER_MASS:.0%} mass < "
            f"{MIN_RANKING_SUPPORTED_CLUSTERS}"
        )
    return tuple(reasons)


def _timeline_reliability(
    *,
    effective_docs: float,
    active_bins: int,
    sense_entropy: float,
    non_dominant_mass: float,
) -> float:
    return float(
        min(1.0, effective_docs / 1000.0)
        * min(1.0, active_bins / 8.0)
        * min(1.0, sense_entropy / 0.70)
        * min(1.0, non_dominant_mass / 0.25)
    )


def _early_late_jsd(counts: np.ndarray) -> float:
    active = counts[counts.sum(axis=1) > 0]
    if active.shape[0] < 2:
        return 0.0
    midpoint = max(1, active.shape[0] // 2)
    early = active[:midpoint].sum(axis=0)
    late = active[midpoint:].sum(axis=0)
    if late.sum() <= 0.0:
        return 0.0
    return _jensen_shannon_divergence(_distribution(early), _distribution(late))


def _max_emergence(counts: np.ndarray) -> float:
    active = counts[counts.sum(axis=1) > 0]
    if active.shape[0] < 2:
        return 0.0
    midpoint = max(1, active.shape[0] // 2)
    early = _distribution(active[:midpoint].sum(axis=0))
    late = _distribution(active[midpoint:].sum(axis=0))
    return float(np.max(late - early)) if len(late) else 0.0


def _max_cluster_concentration(counts: np.ndarray) -> float:
    total = float(counts.sum())
    if total <= 0.0 or counts.shape[0] <= 1:
        return 0.0
    p_time = counts.sum(axis=1) / total
    time_entropy = _entropy(p_time)
    if time_entropy <= 0.0:
        return 0.0
    cluster_totals = counts.sum(axis=0)
    concentrations = []
    for index, cluster_total in enumerate(cluster_totals):
        if cluster_total <= 0.0:
            continue
        time_given_cluster = counts[:, index] / cluster_total
        concentrations.append(1.0 - (_entropy(time_given_cluster) / time_entropy))
    return float(max(concentrations, default=0.0))


def _jensen_shannon_divergence(left: np.ndarray, right: np.ndarray) -> float:
    middle = 0.5 * (left + right)
    return 0.5 * _kl_divergence(left, middle) + 0.5 * _kl_divergence(right, middle)


def _kl_divergence(left: np.ndarray, right: np.ndarray) -> float:
    positive = (left > 0.0) & (right > 0.0)
    if not positive.any():
        return 0.0
    return float(np.sum(left[positive] * np.log(left[positive] / right[positive])))


def _distribution(values: np.ndarray) -> np.ndarray:
    total = float(values.sum())
    if total <= 0.0:
        return np.zeros_like(values, dtype=float)
    return values.astype(float) / total


def _entropy(probabilities: np.ndarray) -> float:
    positive = probabilities > 0.0
    if not positive.any():
        return 0.0
    return float(-np.sum(probabilities[positive] * np.log(probabilities[positive])))


def _dominant_change_type(
    *,
    early_late_jsd: float,
    max_emergence: float,
    max_cluster_concentration: float,
) -> str:
    diagnostics = [
        ("early-late redistribution", early_late_jsd),
        ("sense emergence", max_emergence),
        ("temporal concentration", max_cluster_concentration),
    ]
    label, value = max(diagnostics, key=lambda item: item[1])
    return label if value > 0.01 else "weak temporal dependence"


def _timeline_sense_plot_uri(
    frame: pd.DataFrame,
    labels: np.ndarray,
    communities: list[TimelineCommunitySummary],
) -> tuple[str, str]:
    import matplotlib.pyplot as plt

    working = frame.copy()
    working["timestamp"] = pd.to_datetime(working["timestamp"])
    ordered_labels = sorted(
        np.unique(labels),
        key=lambda value: (-int((labels == value).sum()), int(value)),
    )
    label_map = {
        int(raw_label): communities[index].label
        for index, raw_label in enumerate(ordered_labels)
        if index < len(communities)
    }
    working["_cluster"] = [label_map.get(int(label), str(label)) for label in labels]
    working["_day"] = working["timestamp"].dt.normalize()
    counts = (
        working.groupby(["_day", "_cluster"])
        .size()
        .unstack(fill_value=0)
        .sort_index()
    )
    if counts.empty:
        counts = pd.DataFrame()
    display_labels = [community.label for community in communities[:MAX_DISPLAY_SENSES]]
    smoothed = pd.DataFrame()
    smoothing_label = "28-day rolling mean of daily document-aggregate counts"
    if not counts.empty:
        full_index = pd.date_range(counts.index.min(), counts.index.max(), freq="D")
        daily = counts.reindex(full_index, fill_value=0).reindex(
            columns=display_labels,
            fill_value=0,
        )
        smoothed = daily.rolling(window=28, min_periods=1, center=True).mean()
        if len(smoothed) > 900:
            smoothed = smoothed.resample("W-MON").mean()
            smoothing_label += ", plotted weekly"

    fig, axis = plt.subplots(figsize=(14, 4.8))
    if smoothed.empty:
        axis.text(0.5, 0.5, "No timeline samples", ha="center", va="center")
    else:
        color_by_label = {community.label: community.color for community in communities}
        for label in smoothed.columns:
            axis.plot(
                smoothed.index,
                smoothed[label],
                linewidth=2.0,
                label=label,
                color=color_by_label.get(str(label)),
            )
        axis.legend(loc="upper left", ncol=min(4, max(1, len(smoothed.columns))), fontsize=8)
    axis.set_ylabel("Smoothed sampled documents")
    axis.set_xlabel("Time")
    axis.set_title("Whole-timeline sense mix")
    fig.autofmt_xdate()
    fig.tight_layout()
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=170)
    plt.close(fig)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}", smoothing_label


def _cluster_timeline_plot_uri(
    frame: pd.DataFrame,
    labels: np.ndarray,
    *,
    raw_label: int,
    label: str,
    color: str,
) -> str:
    import matplotlib.pyplot as plt

    working = frame.copy()
    working["timestamp"] = pd.to_datetime(working["timestamp"])
    working["_day"] = working["timestamp"].dt.normalize()
    working["_selected"] = labels == raw_label
    counts = working.groupby(["_day", "_selected"]).size().unstack(fill_value=0).sort_index()
    fig, axis = plt.subplots(figsize=(12.5, 3.8))
    if counts.empty:
        axis.text(0.5, 0.5, "No timeline samples", ha="center", va="center")
    else:
        full_index = pd.date_range(counts.index.min(), counts.index.max(), freq="D")
        selected = counts.reindex(full_index, fill_value=0).get(
            True,
            pd.Series(0, index=full_index),
        )
        smoothed = selected.rolling(window=28, min_periods=1, center=True).mean()
        if len(smoothed) > 900:
            smoothed = smoothed.resample("W-MON").mean()
        axis.plot(smoothed.index, smoothed.to_numpy(dtype=float), linewidth=2.2, color=color)
    axis.set_ylabel("Samples")
    axis.set_xlabel("Time")
    axis.set_title(f"{label} timeline")
    fig.autofmt_xdate()
    fig.tight_layout()
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=170)
    plt.close(fig)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _render_timeline_community_row(community: TimelineCommunitySummary) -> str:
    example_lines = "\n".join(
        f"<li>{_render_example(example)}</li>" for example in community.examples
    )
    return "\n".join(
        [
            '<div class="timelineSenseCluster">',
            '<div class="inventoryCommunityHeader">',
            (
                '<strong class="inventoryCommunityLabel" '
                f'style="color: {html_escape(community.color)}">'
                f"{html_escape(community.label)}</strong>"
            ),
            f'<span class="inventoryCommunitySize">{community.size} samples</span>',
            "</div>",
            (
                '<div class="inventoryBar inventoryBarCurrent">'
                f'<span style="width: {community.share * 100:.1f}%; '
                f'background: {html_escape(community.color)}"></span></div>'
            ),
            f'<div class="inventoryShare">{community.share * 100:.1f}% of sampled timeline</div>',
            '<div class="timelineSensePlot">',
            (
                f'<img src="{community.plot_uri}" '
                f'alt="Timeline for {html_escape(community.label)}">'
                if community.plot_uri
                else ""
            ),
            "</div>",
            '<ul class="inventoryExamples">',
            example_lines or '<li class="inventoryExampleEmpty">No examples available.</li>',
            "</ul>",
            "</div>",
        ]
    )


def _centered_snippet(context_text: str, term: str, *, width: int = 120) -> str:
    context_text = " ".join(context_text.split())
    match = re.search(rf"\b{re.escape(term)}\b", context_text, flags=re.IGNORECASE)
    if match is None:
        if len(context_text) <= width:
            return html_escape(context_text)
        return html_escape(context_text[:width].rstrip() + "...")
    return _centered_snippet_at(context_text, match.start(), match.end(), width=width)


def _centered_snippet_at(
    context_text: str,
    highlight_start: int,
    highlight_end: int,
    *,
    width: int = 120,
) -> str:
    highlight_start = max(0, min(highlight_start, len(context_text)))
    highlight_end = max(highlight_start, min(highlight_end, len(context_text)))
    matched_term = context_text[highlight_start:highlight_end]
    head = context_text[:highlight_start]
    tail = context_text[highlight_end:]
    budget = max(0, width - (highlight_end - highlight_start))
    head_budget = budget // 2
    tail_budget = budget - head_budget
    if len(head) <= head_budget:
        tail_budget += head_budget - len(head)
    elif len(tail) <= tail_budget:
        head_budget += tail_budget - len(tail)
    head_start = max(0, len(head) - head_budget)
    tail_end = min(len(tail), tail_budget)
    snippet_head = ("..." if head_start > 0 else "") + head[head_start:]
    snippet_tail = tail[:tail_end] + ("..." if tail_end < len(tail) else "")
    return (
        html_escape(snippet_head)
        + "<strong>"
        + html_escape(matched_term)
        + "</strong>"
        + html_escape(snippet_tail)
    )


def _community_examples(
    members: pd.DataFrame,
    centroid: np.ndarray,
    *,
    context_examples: dict[str, dict[str, object]] | None = None,
    fallback_term: str = "",
    max_examples: int = MAX_COMMUNITY_EXAMPLES,
    deduplicate_contexts: bool = False,
    require_context: bool = False,
) -> list[CommunityExample]:
    if members.empty:
        return []
    vectors = np.vstack([np.asarray(vector, dtype=float) for vector in members["vector"]])
    vectors = _normalize_rows(vectors)
    centroid = _normalize_vector(centroid)
    scores = vectors @ centroid
    ranked = np.argsort(-scores)
    examples: list[CommunityExample] = []
    seen_contexts: set[str] = set()
    for index in ranked:
        row = members.iloc[int(index)]
        document_id = str(row.get("document_id", ""))
        loaded = context_examples.get(document_id, {}) if context_examples is not None else {}
        if require_context and not loaded:
            continue
        timestamp = _format_date(_timestamp(row["timestamp"]))
        term = str(loaded.get("term", row.get("term", fallback_term)))
        context_text = str(loaded.get("context_text", row.get("context_text", term)))
        highlight_start = _optional_int(loaded.get("highlight_start", row.get("highlight_start")))
        highlight_end = _optional_int(loaded.get("highlight_end", row.get("highlight_end")))
        if deduplicate_contexts:
            context_key = _example_context_key(context_text)
            if context_key in seen_contexts:
                continue
            seen_contexts.add(context_key)
        examples.append(
            CommunityExample(
                timestamp=timestamp,
                context_text=context_text,
                highlight_start=highlight_start,
                highlight_end=highlight_end,
                term=term,
                document_id=document_id,
            )
        )
        if len(examples) >= max_examples:
            break
    return examples


def _example_context_key(context_text: str) -> str:
    return " ".join(context_text.casefold().split())


def _optional_int(value: object) -> int | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except TypeError:
        pass
    return int(cast(Any, value))


def _render_community_row(community: CommunitySummary) -> str:
    left = _render_community_side(
        label=community.label,
        size=community.baseline_size,
        share=community.baseline_share,
        examples=community.baseline_examples,
        side="baseline",
    )
    right = _render_community_side(
        label=community.label,
        size=community.current_size,
        share=community.current_share,
        examples=community.current_examples,
        side="current",
    )
    delta = community.current_size - community.baseline_size
    relation = "\n".join(
        [
            '<div class="inventoryRelation">',
            f"<span>{delta:+d}</span>",
            "</div>",
        ]
    )
    return "\n".join(
        [
            '<div class="inventoryPair">',
            left,
            relation,
            right,
            "</div>",
        ]
    )


def _render_example(example: CommunityExample) -> str:
    if example.highlight_start is not None and example.highlight_end is not None:
        snippet = _centered_snippet_at(
            example.context_text,
            example.highlight_start,
            example.highlight_end,
        )
    else:
        snippet = _centered_snippet(example.context_text, example.term)
    return f"{html_escape(example.timestamp)}: {snippet}"


def _render_community_side(
    *,
    label: str,
    size: int,
    share: float,
    examples: list[CommunityExample],
    side: str,
) -> str:
    if size == 0:
        return '<div class="inventoryCommunity inventoryCommunityEmpty"></div>'
    example_lines = "\n".join(
        f"<li>{_render_example(example)}</li>" for example in examples
    )
    return "\n".join(
        [
            f'<div class="inventoryCommunity inventoryCommunity{side.capitalize()}">',
            '<div class="inventoryCommunityHeader">',
            f'<strong class="inventoryCommunityLabel">{label}</strong>',
            f'<span class="inventoryCommunitySize">{size} occurrences</span>',
            "</div>",
            (
                f'<div class="inventoryBar inventoryBar{side.capitalize()}">'
                f'<span style="width: {share * 100:.1f}%"></span></div>'
            ),
            f'<div class="inventoryShare">{share * 100:.1f}% of {side} period</div>',
            '<ul class="inventoryExamples">',
            example_lines or '<li class="inventoryExampleEmpty">No examples available.</li>',
            "</ul>",
            "</div>",
        ]
    )


def _side_note(side: SideMetadata) -> str:
    original = f"{_format_date(side.original_start)} to {_format_date(side.original_end)}"
    expanded = f"{_format_date(side.expanded_start)} to {_format_date(side.expanded_end)}"
    if original == expanded:
        return (
            f"{side.side.capitalize()} side: {side.sampled_nodes} sampled nodes from "
            f"{side.expanded_nodes} available in {original}."
        )
    return (
        f"{side.side.capitalize()} side: {side.sampled_nodes} sampled nodes from "
        f"{side.expanded_nodes} available after expanding {original} to {expanded}."
    )


def _community_centroid(vectors: np.ndarray) -> np.ndarray:
    if vectors.size == 0:
        return np.zeros(1, dtype=float)
    centroid = np.asarray(vectors, dtype=float).mean(axis=0)
    return _normalize_vector(centroid)


def _normalize_rows(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return vectors / norms


def _normalize_vector(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        return np.asarray(vector, dtype=float)
    return np.asarray(vector, dtype=float) / norm


def _cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    left = _normalize_vector(left)
    right = _normalize_vector(right)
    return float(np.dot(left, right))


def _timestamp(value: object) -> pd.Timestamp:
    return cast(pd.Timestamp, pd.Timestamp(cast(Any, value)))


def _format_date(value: pd.Timestamp) -> str:
    return value.strftime("%Y-%m-%d")


def html_escape(value: str) -> str:
    import html

    return html.escape(value)
