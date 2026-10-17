"""Geometry endpoints, sense-mix plots and PCA paths over the report's bins.

Every function works on ``frame["bin"]``, the report bin of each occurrence,
and the report's ``AnalysisAxis``: calendar bins for date axes, one bin per
category, or equal-width position bins in corpus order. Nothing here reads dates.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from tracecc.axis import AnalysisAxis
from tracecc.inventory.model import (
    GEOMETRY_MIN_CATEGORY_OCCURRENCES,
    GEOMETRY_MIN_FRAME_OCCURRENCES,
    GEOMETRY_PCA_SAMPLE,
    GEOMETRY_PERIODS,
    INTERVAL_LEVEL,
    MAX_DISPLAY_SENSES,
    MIN_SHARE_SAMPLES,
    OTHER_SENSE_COLOR,
    BinnedCommunitySummary,
    ChangePoints,
    GeometryEndpointSelection,
    GeometryProjection,
    GroupComparison,
    SenseMix,
)
from tracecc.inventory.uncertainty import share_intervals, weighted_tables


def _eligible_bins(bins: np.ndarray) -> list[int]:
    """Categories with enough occurrences to place a geometry point, in axis order."""
    counts = pd.Series(bins).value_counts()
    return sorted(
        int(key) for key, count in counts.items()
        if count >= GEOMETRY_MIN_CATEGORY_OCCURRENCES
    )


def _geometry_periods(
    bins: np.ndarray, axis: AnalysisAxis, change_points: ChangePoints | None,
    *, count: int = GEOMETRY_PERIODS,
) -> list[tuple[str, tuple[int, ...]]]:
    """The labelled spans of bins that centroid paths step through, in axis order.

    A category axis keeps each category with enough occurrences. Other axes use
    the change-point periods, so that the paths show the same periods as the
    change-point table; without a breakpoint, ``count`` spans of about equal
    occurrence counts.
    """
    if axis.is_category:
        return [(axis.label(key), (key,)) for key in _eligible_bins(bins)]
    if change_points is not None and change_points.breakpoints:
        spans = list(change_points.periods)
    else:
        counts = pd.Series(bins).value_counts().reindex(list(axis.keys), fill_value=0)
        before = counts.cumsum().to_numpy() - counts.to_numpy()
        chunks = np.minimum(
            (before * count) // max(int(counts.sum()), 1), count - 1
        )
        occupied = np.flatnonzero(counts.to_numpy() > 0)
        spans = [
            (int(members[0]), int(members[-1]))
            for chunk in np.unique(chunks[occupied])
            for members in [occupied[chunks[occupied] == chunk]]
        ]
    return [
        (
            axis.labels[first] if first == last else f"{axis.labels[first]} to {axis.labels[last]}",
            tuple(axis.keys[first:last + 1]),
        )
        for first, last in spans
    ]


def _period_index(bins: np.ndarray, periods: list[tuple[str, tuple[int, ...]]]) -> np.ndarray:
    """Each occurrence's period in ``periods``, or -1 outside them."""
    index = np.full(len(bins), -1, dtype=np.int64)
    for position, (_label, keys) in enumerate(periods):
        index[np.isin(bins, keys)] = position
    return index


def _document_weights(groups: np.ndarray, document_ids: pd.Series) -> np.ndarray:
    """Weights giving each document total weight one per group (period or category)."""
    multiplicity = pd.DataFrame({"group": groups, "document_id": document_ids.to_numpy()}).groupby(
        ["group", "document_id"]
    )["document_id"].transform("size").to_numpy(dtype=float)
    return 1.0 / multiplicity


def _geometry_endpoint_selections(
    frame: pd.DataFrame,
    labels: np.ndarray,
    communities: list[BinnedCommunitySummary],
    axis: AnalysisAxis,
    change_points: ChangePoints | None = None,
) -> list[GeometryEndpointSelection]:
    """Find the real occurrence nearest each plotted path endpoint in full vector space."""
    if frame.empty:
        return []
    periods = _geometry_periods(frame["bin"].to_numpy(dtype=np.int64), axis, change_points)
    if not periods:
        return []
    period = _period_index(frame["bin"].to_numpy(dtype=np.int64), periods)
    vectors = np.vstack([np.asarray(vector, dtype=np.float64) for vector in frame["vector"]])
    weights = _document_weights(period, frame["document_id"])
    selections: list[GeometryEndpointSelection] = []
    for community in communities:
        supported = [
            position for position in range(len(periods))
            if np.count_nonzero((period == position) & (labels == community.raw_label))
            >= GEOMETRY_MIN_FRAME_OCCURRENCES
        ]
        if not supported:
            continue
        endpoints = [("Category", position) for position in supported] if axis.is_category else [
            ("First", supported[0])
        ]
        if not axis.is_category and len(supported) > 1:
            endpoints.append(("Last", supported[-1]))
        for name, position in endpoints:
            indices = np.flatnonzero((period == position) & (labels == community.raw_label))
            centroid = np.average(vectors[indices], axis=0, weights=weights[indices])
            distances = np.sum(np.square(vectors[indices] - centroid), axis=1)
            selections.append(
                GeometryEndpointSelection(
                    frame_label=community.label,
                    color=community.color,
                    position=name,
                    bin_label=periods[position][0],
                    row_index=int(indices[int(np.argmin(distances))]),
                )
            )
    return selections


def _geometry_projection(
    frame: pd.DataFrame,
    labels: np.ndarray,
    communities: list[BinnedCommunitySummary],
    axis: AnalysisAxis,
    change_points: ChangePoints | None = None,
    *,
    seed: int,
) -> tuple[GeometryProjection, str]:
    """Frame locations and per-period centroid paths in one fixed PCA projection.

    Returns the data the report draws in the browser, and the chart caption.
    """
    vectors = np.vstack([np.asarray(vector, dtype=np.float64) for vector in frame["vector"]])
    bins = frame["bin"].to_numpy(dtype=np.int64)
    periods = _geometry_periods(bins, axis, change_points)
    period = _period_index(bins, periods)
    rng = np.random.default_rng(seed)
    if periods:
        per_period = max(1, GEOMETRY_PCA_SAMPLE // len(periods))
        sample = np.sort(np.concatenate([
            rng.choice(members, size=min(per_period, len(members)), replace=False)
            for position in range(len(periods))
            for members in [np.flatnonzero(period == position)]
        ]))
        unit = "category" if axis.is_category else "period"
        sample_note = f"up to {per_period:,} occurrences per {unit}, seed {seed}"
    else:
        sample = np.sort(rng.choice(
            len(frame), size=min(len(frame), GEOMETRY_PCA_SAMPLE), replace=False
        ))
        sample_note = f"up to {GEOMETRY_PCA_SAMPLE:,} occurrences, seed {seed}"

    fit = vectors[sample]
    center = fit.mean(axis=0)
    _, singular_values, components = np.linalg.svd(fit - center, full_matrices=False)
    coordinates = (vectors - center) @ components[:2].T
    if coordinates.shape[1] == 1:
        coordinates = np.column_stack([coordinates[:, 0], np.zeros(len(frame))])
    explained = (
        float(np.square(singular_values[:2]).sum() / np.square(singular_values).sum())
        if np.square(singular_values).sum() > 0
        else 0.0
    )

    weights = _document_weights(period, frame["document_id"])
    key_index = {key: index for index, key in enumerate(axis.keys)}
    sense_index = {community.raw_label: index for index, community in enumerate(communities)}
    senses = [(community.label, community.color) for community in communities]
    other = len(senses)
    sample_senses = np.array([sense_index.get(int(label), other) for label in labels[sample]])
    if (sample_senses == other).any():
        senses.append(("Other", OTHER_SENSE_COLOR))
    points = tuple(
        (round(float(x), 4), round(float(y), 4), int(sense), key_index[int(key)])
        for (x, y), sense, key in zip(
            coordinates[sample, :2], sample_senses, bins[sample], strict=True
        )
    )
    paths = []
    for index, community in enumerate(communities):
        path = []
        for position in range(len(periods)):
            indices = np.flatnonzero((period == position) & (labels == community.raw_label))
            if len(indices) < GEOMETRY_MIN_FRAME_OCCURRENCES:
                continue
            x, y = np.average(coordinates[indices, :2], axis=0, weights=weights[indices])
            path.append((round(float(x), 4), round(float(y), 4), position))
        if path:
            paths.append((index, tuple(path)))
    order = _order_words(axis)
    by_breakpoints = change_points is not None and bool(change_points.breakpoints)
    projection = GeometryProjection(
        senses=tuple(senses),
        points=points,
        paths=tuple(paths),
        bin_labels=tuple(axis.labels),
        period_labels=tuple(label for label, _keys in periods),
        categorical=axis.is_category,
        left_title=(
            "Category-balanced occurrence sample" if axis.is_category
            else "Period-balanced occurrence sample" if periods else "Occurrence sample"
        ),
        right_title=(
            f"Per-category frame centroids; {order['light']}" if axis.is_category
            else f"Per-period frame centroids; {order['light']}"
        ),
    )
    spans = (
        "the change-point periods" if by_breakpoints
        else f"{GEOMETRY_PERIODS} spans of about equal occurrence counts (no breakpoint passed)"
    )
    caption = (
        f"First two PCs explain {explained:.1%} of variation in the PCA fit sample "
        f"({sample_note}). Points are occurrences; paths join each frame's centroids over "
        f"{spans}, in {order['sequence']}, where the frame has at least "
        f"{GEOMETRY_MIN_FRAME_OCCURRENCES} occurrences. Black outlines mark the first and "
        "last points; arrows show the first and last steps. Each document contributes "
        "total weight one per period to the centroids. This 2D view leaves out variation "
        "in other dimensions."
    )
    if axis.is_category:
        caption = (
            f"First two PCs explain {explained:.1%} of variation in the PCA fit sample "
            f"({sample_note}). Left: occurrences colored by frame. Right: frame centroids "
            "labeled by category; categories have no temporal order and points are not joined. "
            "Each document contributes total weight one per category. This 2D view leaves "
            "out variation in other dimensions."
        )
    return projection, caption


def _order_words(axis: AnalysisAxis) -> dict[str, str]:
    if axis.is_category:
        return {"sequence": "categories", "light": "labeled by category"}
    if axis.metadata_dtype is None:
        return {"sequence": "corpus order", "light": "corpus order, earlier light"}
    return {"sequence": "chronological order", "light": "earlier light, later dark"}


def _bin_counts(frame: pd.DataFrame, columns: pd.Series, axis: AnalysisAxis) -> pd.DataFrame:
    """Occurrences per report bin (rows, every bin of the axis) and column value."""
    counts = (
        pd.DataFrame({"bin": frame["bin"].to_numpy(), "column": columns.to_numpy()})
        .groupby(["bin", "column"]).size().unstack(fill_value=0)
    )
    return counts.reindex(list(axis.keys), fill_value=0)


def _sense_mix(
    frame: pd.DataFrame,
    labels: np.ndarray,
    communities: list[BinnedCommunitySummary],
    axis: AnalysisAxis,
    groups: Sequence[str] = (),
    *,
    weights: np.ndarray | None = None,
) -> tuple[SenseMix, str]:
    """Sampled occurrences per report bin and displayed sense, and the chart caption.

    The report draws the sense-mix and per-sense charts from these counts in
    the browser, as shares, so that corpus growth does not hide shifts between
    senses; a reader can hide senses and see the shares of the rest. ``groups``
    names the comparison groups of ``frame["comparison_group"]``, in display
    order. ``weights`` are bootstrap weights (resamples x observations) for the
    intervals of the shares per bin and of the comparison.
    """
    label_map = {community.raw_label: community.label for community in communities}
    senses = pd.Series([label_map.get(int(label), str(label)) for label in labels])
    display = communities[:MAX_DISPLAY_SENSES]
    counts = (
        _bin_counts(frame, senses, axis)
        if len(frame)
        else pd.DataFrame(index=list(axis.keys))
    )
    shown = counts.reindex(columns=[community.label for community in display], fill_value=0)
    colors = [community.color for community in display]
    other = counts.sum(axis=1) - shown.sum(axis=1)
    if other.any():
        shown["Other"] = other
        colors.append(OTHER_SENSE_COLOR)
    caption = (
        f"each sense's share of the sampled occurrences per bin ({axis.description}), "
        "stacked; senses hidden with the checkboxes are left out and the shares are "
        "rescaled to the senses shown; the dashed line (right axis) is the number of "
        "shown occurrences sampled in each bin; not smoothed further"
    )
    group_counts = []
    if groups:
        for group in groups:
            mask = (frame["comparison_group"] == group).to_numpy()
            subset = _bin_counts(frame[mask], senses[mask], axis).reindex(
                columns=[community.label for community in display], fill_value=0
            )
            if "Other" in shown:
                subset["Other"] = _bin_totals(frame[mask], axis) - subset.sum(axis=1)
            group_counts.append(_count_rows(subset))
        caption += f"; the selector shows the mix within one of {', '.join(groups)}"
    if not axis.is_category:
        caption += (
            f"; in the per-sense charts, shares from fewer than {MIN_SHARE_SAMPLES} "
            "sampled occurrences in a bin are hollow dots off the line"
        )
    names = [str(label) for label in shown.columns]
    column = {name: position for position, name in enumerate(names)}
    observation_senses = np.asarray(
        [column.get(label, column.get("Other", 0)) for label in senses], dtype=np.int64
    )
    key_index = {key: position for position, key in enumerate(axis.keys)}
    observation_bins = np.asarray([key_index[int(key)] for key in frame["bin"]], dtype=np.int64)
    low: tuple[tuple[float, ...], ...] = ()
    high: tuple[tuple[float, ...], ...] = ()
    comparison = None
    if weights is not None and not axis.is_category and len(frame):
        tables = weighted_tables(
            observation_bins, observation_senses, weights, (len(axis.keys), len(names))
        )
        low, high = (_share_rows(bound) for bound in share_intervals(
            shown.to_numpy(dtype=float), tables
        ))
        if groups:
            comparison = _group_comparison(
                frame, groups, np.asarray(group_counts, dtype=float),
                observation_bins, observation_senses, weights,
            )
            caption += (
                "; the comparison pools the bins in which every group has at least "
                f"{MIN_SHARE_SAMPLES} sampled occurrences"
            )
        caption += f"; bands and comparison bars are {INTERVAL_LEVEL:.0%} intervals"
    sense_mix = SenseMix(
        bin_labels=tuple(axis.labels),
        senses=tuple(zip([str(label) for label in shown.columns], colors, strict=True)),
        counts=_count_rows(shown),
        categorical=axis.is_category,
        x_title=f"{axis.title}, {axis.description}",
        groups=tuple(groups),
        group_counts=tuple(group_counts),
        low=low,
        high=high,
        comparison=comparison,
    )
    return sense_mix, caption


def _group_comparison(
    frame: pd.DataFrame,
    groups: Sequence[str],
    group_counts: np.ndarray,
    observation_bins: np.ndarray,
    observation_senses: np.ndarray,
    weights: np.ndarray,
) -> GroupComparison | None:
    """Each sense's share within each group over the bins every group reaches."""
    common = np.flatnonzero((group_counts.sum(axis=2) >= MIN_SHARE_SAMPLES).all(axis=0))
    if not len(common):
        return None
    pooled = group_counts[:, common].sum(axis=1)
    group_index = {group: position for position, group in enumerate(groups)}
    observation_groups = np.asarray(
        [group_index[group] for group in frame["comparison_group"]], dtype=np.int64
    )
    inside = np.isin(observation_bins, common)
    tables = weighted_tables(
        observation_groups[inside], observation_senses[inside], weights[:, inside],
        pooled.shape,
    )
    low, high = share_intervals(pooled, tables)
    totals = pooled.sum(axis=1, keepdims=True)
    return GroupComparison(
        bins=tuple(int(key) for key in common),
        totals=tuple(int(total) for total in totals[:, 0]),
        shares=_share_rows(pooled / np.where(totals > 0, totals, 1.0)),
        low=_share_rows(low),
        high=_share_rows(high),
    )


def _share_rows(values: np.ndarray) -> tuple[tuple[float, ...], ...]:
    return tuple(tuple(round(float(value), 4) for value in row) for row in values)


def _bin_totals(frame: pd.DataFrame, axis: AnalysisAxis) -> pd.Series:
    """Occurrences per report bin."""
    return frame["bin"].value_counts().reindex(list(axis.keys), fill_value=0)


def _count_rows(counts: pd.DataFrame) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(int(value) for value in row) for row in counts.to_numpy())
