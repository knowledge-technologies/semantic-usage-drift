"""Leiden sense inventory helpers for event reports."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from math import ceil
from typing import Any, cast

import duckdb
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CommunitySummary:
    label: str
    baseline_size: int
    current_size: int
    baseline_share: float
    current_share: float
    centroid: np.ndarray
    baseline_examples: list[str]
    current_examples: list[str]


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
    tiny_fraction: float
    has_sparse_current_support: bool = False


CURRENT_MIN_SUPPORTING_ITEMS = 50
MIN_RIGHT_COMMUNITY_SIZE = 5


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

    labels = _cluster_occurrences(
        joint,
        mutual_k=mutual_k,
        tiny_fraction=tiny_fraction,
        seed=seed,
    )
    communities = _summarize_joint_communities(
        joint,
        labels,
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
        tiny_fraction=tiny_fraction,
        has_sparse_current_support=bool(current_meta and current_meta.is_sparse),
    )


def render_sense_inventory_html(inventory: SenseInventory | None) -> str:
    if inventory is None:
        return ""

    notes: list[str] = [
        (
            f"Leiden inventory on a mutual k={inventory.mutual_k} cosine graph "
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
) -> np.ndarray:
    if len(frame) <= 1:
        return np.zeros(len(frame), dtype=int)

    vectors = np.vstack([np.asarray(vector, dtype=float) for vector in frame["vector"]])
    vectors = _normalize_rows(vectors)

    k = min(mutual_k, len(frame) - 1)
    if k <= 0:
        return np.arange(len(frame), dtype=int)

    import torch

    t_vecs = torch.from_numpy(vectors)
    similarity = t_vecs @ t_vecs.T
    similarity.fill_diagonal_(float("-inf"))

    _topk_values, topk_indices = similarity.topk(k, dim=1)

    node_count = len(frame)
    rank_matrix = torch.zeros(node_count, node_count)
    rank_matrix.scatter_(
        1,
        topk_indices,
        torch.arange(1, k + 1, dtype=torch.float32).unsqueeze(0).expand(node_count, -1),
    )

    mutual = (rank_matrix > 0) & (rank_matrix.T > 0)
    weight_matrix = torch.where(
        mutual,
        1.0 / (rank_matrix * rank_matrix.T).sqrt(),
        torch.zeros(node_count, node_count),
    )

    upper = torch.triu(torch.ones(node_count, node_count, dtype=torch.bool), diagonal=1)
    edge_mask = mutual & upper

    if not edge_mask.any():
        labels = np.arange(len(frame), dtype=int)
        return _merge_tiny_communities(frame, vectors, labels, tiny_fraction=tiny_fraction)

    edge_indices = edge_mask.nonzero(as_tuple=False)
    edge_weights = dict(
        zip(
            [tuple(pair) for pair in edge_indices.tolist()],
            weight_matrix[edge_mask].tolist(),
            strict=True,
        )
    )

    import igraph as ig
    import leidenalg

    graph = ig.Graph(n=len(frame), edges=list(edge_weights.keys()), directed=False)
    graph.es["weight"] = list(edge_weights.values())
    partition = leidenalg.find_partition(
        graph,
        leidenalg.CPMVertexPartition,
        weights=graph.es["weight"],
        resolution_parameter=0.1,
        seed=seed,
    )
    labels = np.asarray(partition.membership, dtype=int)
    return _merge_tiny_communities(frame, vectors, labels, tiny_fraction=tiny_fraction)


def _merge_tiny_communities(
    frame: pd.DataFrame,
    vectors: np.ndarray,
    labels: np.ndarray,
    *,
    tiny_fraction: float,
) -> np.ndarray:
    if len(labels) == 0:
        return labels
    threshold = max(10, ceil(len(labels) * tiny_fraction))
    unique_labels, counts = np.unique(labels, return_counts=True)
    tiny_labels = [
        int(label)
        for label, count in zip(unique_labels, counts, strict=True)
        if count < threshold
    ]
    large_labels = [
        int(label)
        for label, count in zip(unique_labels, counts, strict=True)
        if count >= threshold
    ]
    if not tiny_labels or not large_labels:
        return labels

    centroids = {
        label: _community_centroid(vectors[labels == label])
        for label in set(int(label) for label in unique_labels)
    }
    merged = labels.copy()
    for tiny_label in tiny_labels:
        tiny_centroid = centroids[tiny_label]
        best_label = max(
            large_labels,
            key=lambda label: _cosine_similarity(tiny_centroid, centroids[label]),
        )
        merged[merged == tiny_label] = best_label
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
            baseline_examples=cast(list[str], item["baseline_examples"]),
            current_examples=cast(list[str], item["current_examples"]),
        )
        for index, item in enumerate(displayed, start=1)
    ]


def _filter_display_communities(communities: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not communities:
        return []
    qualifying = [
        item for item in communities if int(item["current_size"]) >= MIN_RIGHT_COMMUNITY_SIZE
    ]
    if qualifying:
        return qualifying
    largest = max(communities, key=lambda item: int(item["current_size"]))
    return [largest]


_TERM_MARKER = "\x01"


def _centered_snippet(context_text: str, term: str, *, width: int = 90) -> str:
    context_text = " ".join(context_text.split())
    match = re.search(rf"\b{re.escape(term)}\b", context_text)
    if match is None:
        return _TERM_MARKER + html_escape(term) + _TERM_MARKER
    pos = match.start()
    end = match.end()
    head = context_text[:pos]
    tail = context_text[end:]
    budget = max(0, width - (end - pos))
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
        + _TERM_MARKER
        + html_escape(term)
        + _TERM_MARKER
        + html_escape(snippet_tail)
    )


def _community_examples(members: pd.DataFrame, centroid: np.ndarray) -> list[str]:
    if members.empty:
        return []
    vectors = np.vstack([np.asarray(vector, dtype=float) for vector in members["vector"]])
    vectors = _normalize_rows(vectors)
    centroid = _normalize_vector(centroid)
    scores = vectors @ centroid
    ranked = np.argsort(-scores)[:5]
    examples: list[str] = []
    for index in ranked:
        row = members.iloc[int(index)]
        timestamp = _format_date(_timestamp(row["timestamp"]))
        term = str(row.get("term", ""))
        context_text = str(row.get("context_text", term))
        snippet = _centered_snippet(context_text, term)
        examples.append(f"{html_escape(timestamp)}: {snippet}")
    return examples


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


def _render_example(example: str) -> str:
    parts = example.split(_TERM_MARKER)
    if len(parts) == 3:
        return f"{parts[0]}<strong>{parts[1]}</strong>{parts[2]}"
    return html_escape(example)


def _render_community_side(
    *,
    label: str,
    size: int,
    share: float,
    examples: list[str],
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
