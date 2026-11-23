"""Sense-mix counts, intervals and group comparisons over the report's bins.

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
    INTERVAL_LEVEL,
    MAX_DISPLAY_SENSES,
    MIN_SHARE_SAMPLES,
    OTHER_SENSE_COLOR,
    OTHER_USAGE,
    BinnedCommunitySummary,
    GroupComparison,
    SenseMix,
)
from tracecc.inventory.uncertainty import share_intervals, weighted_tables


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
        shown[OTHER_USAGE] = other
        colors.append(OTHER_SENSE_COLOR)
    caption = (
        f"each usage's share of the sampled occurrences per bin ({axis.description}), "
        "stacked; usages hidden with the checkboxes are left out and the shares are "
        "rescaled to the usages shown; the dashed line (right axis) is the number of "
        "shown occurrences sampled in each bin; not smoothed further"
    )
    group_counts = []
    if groups:
        for group in groups:
            mask = (frame["comparison_group"] == group).to_numpy()
            subset = _bin_counts(frame[mask], senses[mask], axis).reindex(
                columns=[community.label for community in display], fill_value=0
            )
            if OTHER_USAGE in shown:
                subset[OTHER_USAGE] = _bin_totals(frame[mask], axis) - subset.sum(axis=1)
            group_counts.append(_count_rows(subset))
        caption += f"; the selector shows the mix within one of {', '.join(groups)}"
    if not axis.is_category:
        caption += (
            f"; in the per-usage charts, shares from fewer than {MIN_SHARE_SAMPLES} "
            "sampled occurrences in a bin are hollow dots off the line"
        )
    names = [str(label) for label in shown.columns]
    column = {name: position for position, name in enumerate(names)}
    observation_senses = np.asarray(
        [column.get(label, column.get(OTHER_USAGE, 0)) for label in senses], dtype=np.int64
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
