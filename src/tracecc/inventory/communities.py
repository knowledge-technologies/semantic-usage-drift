"""Community summaries and representative examples."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import numpy as np
import pandas as pd

from tracecc.inventory.clustering import _community_centroid, _normalize_vector, normalize_rows
from tracecc.inventory.model import (
    EXAMPLE_POOL,
    MAX_DISPLAY_COMMUNITY_THRESHOLD,
    MAX_DISPLAY_SENSES,
    SENSE_PALETTE,
    BinnedCommunitySummary,
    CommunityExample,
    CommunitySummary,
)
from tracecc.inventory.selection import displayed_frame_labels


def summarize_joint_communities(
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


def _summarize_binned_communities(
    frame: pd.DataFrame,
    labels: np.ndarray,
    *,
    context_examples: dict[str, dict[str, object]] | None = None,
    fallback_term: str = "",
    categorical: bool = False,
    display_labels: Sequence[int] | None = None,
) -> list[BinnedCommunitySummary]:
    if frame.empty:
        return []
    if categorical:
        unique = ~frame["occurrence_id"].duplicated().to_numpy()
        frame = frame.iloc[np.flatnonzero(unique)]
        labels = labels[unique]
    if display_labels is None:
        display_labels = displayed_frame_labels(labels)
    vectors = np.vstack([np.asarray(vector, dtype=float) for vector in frame["vector"]])
    total = len(frame)
    summaries: list[BinnedCommunitySummary] = []
    for index, label in enumerate(display_labels, start=1):
        member_mask = labels == label
        members = cast(pd.DataFrame, frame[member_mask]).reset_index(drop=True)
        centroid = _community_centroid(vectors[member_mask])
        size = int(member_mask.sum())
        summaries.append(
            BinnedCommunitySummary(
                label=f"S{index}",
                raw_label=int(label),
                size=size,
                share=size / float(total) if total else 0.0,
                color=SENSE_PALETTE[(index - 1) % len(SENSE_PALETTE)],
                plot_uri="",
                examples=_community_examples(
                    members,
                    centroid,
                    context_examples=context_examples,
                    fallback_term=fallback_term,
                ),
            )
        )
    return summaries


def _community_examples(
    members: pd.DataFrame,
    centroid: np.ndarray,
    *,
    context_examples: dict[str, dict[str, object]] | None = None,
    fallback_term: str = "",
) -> list[CommunityExample]:
    if members.empty:
        return []
    vectors = np.vstack([np.asarray(vector, dtype=float) for vector in members["vector"]])
    vectors = normalize_rows(vectors)
    centroid = _normalize_vector(centroid)
    scores = vectors @ centroid
    ranked = np.argsort(-scores)[:EXAMPLE_POOL]
    examples: list[CommunityExample] = []
    for index in ranked:
        row = members.iloc[int(index)]
        occurrence_id = str(row.get("occurrence_id", ""))
        document_id = str(row.get("document_id", ""))
        loaded = context_examples.get(occurrence_id, {}) if context_examples is not None else {}
        label = _example_label(row)
        term = str(loaded.get("term", row.get("term", fallback_term)))
        context_text = str(loaded.get("context_text", row.get("context_text", term)))
        highlight_start = _optional_int(loaded.get("highlight_start", row.get("highlight_start")))
        highlight_end = _optional_int(loaded.get("highlight_end", row.get("highlight_end")))
        loaded_document_id = str(loaded.get("document_id", document_id))
        fields = tuple(
            str(value) for value in cast(Any, loaded.get("fields", row.get("fields", ())))
        )
        examples.append(
            CommunityExample(
                label=label,
                context_text=context_text,
                highlight_start=highlight_start,
                highlight_end=highlight_end,
                term=term,
                document_id=loaded_document_id,
                occurrence_id=occurrence_id,
                fields=fields,
            )
        )
    return examples


def _optional_int(value: object) -> int | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except TypeError:
        pass
    return int(cast(Any, value))


def _example_label(row: pd.Series) -> str:
    """The passage's own axis value, and the coordinate source when it differs.

    Rows from the report data layer carry raw values and positions and say
    whether the passage's own document passes the report filters; bare frames
    show their bin label.
    """
    if "coordinate_document_id" not in row.index:
        return str(row.get("bin_label", row.get("bin", "")))
    if row.get("axis_kind") == "category":
        own = "no category" if _missing(row.get("embedding_raw")) else str(row["embedding_raw"])
        label = f"{own} · group category {row['bin_label']}"
        if str(row["coordinate_document_id"]) != str(row.get("document_id", "")):
            label += f" by {row['coordinate_document_id']}"
        if not _missing(row.get("embedding_passes_filters")) and not bool(
            row["embedding_passes_filters"]
        ):
            label += " · passage's own source is outside the report filters"
        return label
    dated = "embedding_raw" in row.index and not _missing(row.get("coordinate_raw"))
    if dated:
        own = "no date" if _missing(row["embedding_raw"]) else str(row["embedding_raw"])
        source = str(row["coordinate_raw"])
    else:
        own = f"position {int(row['embedding_position']):,}"
        source = f"position {int(row['coordinate_position']):,}"
    label = own
    if str(row["coordinate_document_id"]) != str(row.get("document_id", "")):
        verb = "dated" if dated else "placed"
        label = f"{own} (group {verb} {source} by {row['coordinate_document_id']})"
    passes = row.get("embedding_passes_filters")
    if not _missing(passes) and not bool(passes):
        label += " · passage's own source is outside the report filters"
    return label


def _missing(value: object) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(cast(Any, value)))
    except (TypeError, ValueError):
        return False
