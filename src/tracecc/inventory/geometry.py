"""Geometry endpoints, sense-mix plots and PCA paths over the report's bins.

Every function works on ``frame["bin"]``, the report bin of each occurrence,
and the report's ``AnalysisAxis``: calendar bins for date axes, one bin per
category, or equal-width position bins in corpus order. Nothing here reads dates.
"""

from __future__ import annotations

import base64
from io import BytesIO
from typing import Any

import numpy as np
import pandas as pd

from tracecc.axis import AnalysisAxis
from tracecc.inventory.model import (
    GEOMETRY_MAX_PCA_PER_BIN,
    GEOMETRY_MIN_BIN_OCCURRENCES,
    GEOMETRY_MIN_FRAME_BIN_OCCURRENCES,
    MAX_DISPLAY_SENSES,
    BinnedCommunitySummary,
    GeometryEndpointSelection,
)


def _eligible_bins(bins: np.ndarray) -> list[int]:
    """Bins with enough occurrences to place a geometry point, in axis order."""
    counts = pd.Series(bins).value_counts()
    return sorted(
        int(key) for key, count in counts.items() if count >= GEOMETRY_MIN_BIN_OCCURRENCES
    )


def _document_weights(bins: np.ndarray, document_ids: pd.Series) -> np.ndarray:
    """Weights giving each document total weight one per bin."""
    multiplicity = pd.DataFrame({"bin": bins, "document_id": document_ids.to_numpy()}).groupby(
        ["bin", "document_id"]
    )["document_id"].transform("size").to_numpy(dtype=float)
    return 1.0 / multiplicity


def _geometry_endpoint_selections(
    frame: pd.DataFrame,
    labels: np.ndarray,
    communities: list[BinnedCommunitySummary],
    axis: AnalysisAxis,
) -> list[GeometryEndpointSelection]:
    """Find the real occurrence nearest each plotted path endpoint in full vector space."""
    if frame.empty:
        return []
    bins = frame["bin"].to_numpy(dtype=np.int64)
    eligible_bins = _eligible_bins(bins)
    if not eligible_bins:
        return []
    vectors = np.vstack([np.asarray(vector, dtype=np.float64) for vector in frame["vector"]])
    weights = _document_weights(bins, frame["document_id"])
    selections: list[GeometryEndpointSelection] = []
    for community in communities:
        supported_bins = [
            key for key in eligible_bins
            if np.count_nonzero((bins == key) & (labels == community.raw_label))
            >= GEOMETRY_MIN_FRAME_BIN_OCCURRENCES
        ]
        if not supported_bins:
            continue
        endpoint_bins = [("Category", key) for key in supported_bins] if axis.is_category else [
            ("First", supported_bins[0])
        ]
        if not axis.is_category and len(supported_bins) > 1:
            endpoint_bins.append(("Last", supported_bins[-1]))
        for position, key in endpoint_bins:
            indices = np.flatnonzero((bins == key) & (labels == community.raw_label))
            centroid = np.average(vectors[indices], axis=0, weights=weights[indices])
            distances = np.sum(np.square(vectors[indices] - centroid), axis=1)
            selected_index = int(indices[int(np.argmin(distances))])
            selections.append(
                GeometryEndpointSelection(
                    frame_label=community.label,
                    color=community.color,
                    position=position,
                    bin_label=axis.label(key),
                    row_index=selected_index,
                )
            )
    return selections


def _draw_centroid_path(
    axis: Any,
    points: np.ndarray,
    *,
    color: Any,
    label: str,
) -> None:
    """Draw points in axis order from light to dark with arrows at both ends."""
    from matplotlib.colors import to_rgb

    base = np.asarray(to_rgb(color), dtype=float)
    light = 0.68 * np.ones(3) + 0.32 * base
    dark = 0.72 * base
    if len(points) == 1:
        axis.scatter(points[0, 0], points[0, 1], color=dark, s=31,
                     edgecolors="black", linewidths=0.7, zorder=4)
        axis.text(points[0, 0], points[0, 1], label, color=dark, fontsize=8)
        return
    shades = np.stack([
        (1.0 - fraction) * light + fraction * dark
        for fraction in np.linspace(0.0, 1.0, len(points))
    ])
    for index in range(len(points) - 1):
        shade = (shades[index] + shades[index + 1]) / 2
        start, end = points[index], points[index + 1]
        if index == 0 or index == len(points) - 2:
            axis.annotate(
                "", xy=end, xytext=start,
                arrowprops={
                    "arrowstyle": "-|>", "color": shade, "lw": 1.5,
                    "mutation_scale": 10, "shrinkA": 2, "shrinkB": 2,
                },
            )
        else:
            axis.plot([start[0], end[0]], [start[1], end[1]],
                      color=shade, linewidth=1.35, zorder=2)
    if len(points) > 2:
        axis.scatter(points[1:-1, 0], points[1:-1, 1],
                     c=shades[1:-1], s=13, linewidths=0, zorder=3)
    axis.scatter(points[[0, -1], 0], points[[0, -1], 1],
                 c=shades[[0, -1]], s=31, edgecolors="black",
                 linewidths=0.7, zorder=4)
    axis.text(points[-1, 0], points[-1, 1], label, color=dark, fontsize=8)


def _geometry_pca_plot_uri(
    frame: pd.DataFrame,
    labels: np.ndarray,
    communities: list[BinnedCommunitySummary],
    axis: AnalysisAxis,
    *,
    seed: int,
) -> tuple[str, str]:
    """Show frame locations and per-bin paths in one fixed PCA projection."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    vectors = np.vstack([np.asarray(vector, dtype=np.float64) for vector in frame["vector"]])
    bins = frame["bin"].to_numpy(dtype=np.int64)
    eligible_bins = _eligible_bins(bins)
    rng = np.random.default_rng(seed)
    if eligible_bins:
        per_bin = min(GEOMETRY_MAX_PCA_PER_BIN, max(1, 6000 // len(eligible_bins)))
        sample = np.sort(np.concatenate([
            rng.choice(np.flatnonzero(bins == key), size=per_bin, replace=False)
            for key in eligible_bins
        ]))
        sample_note = (
            f"{per_bin} occurrences per bin with at least "
            f"{GEOMETRY_MIN_BIN_OCCURRENCES}, seed {seed}"
        )
    else:
        sample = np.sort(rng.choice(len(frame), size=min(len(frame), 6000), replace=False))
        sample_note = f"up to 6,000 occurrences, seed {seed}"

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

    weights = _document_weights(bins, frame["document_id"])
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), constrained_layout=True)
    display_labels = {community.raw_label for community in communities}
    unshown = sample[~np.isin(labels[sample], list(display_labels))]
    if len(unshown):
        axes[0].scatter(coordinates[unshown, 0], coordinates[unshown, 1],
                        s=5, alpha=0.18, color="#94a3b8", label="Other")
    for community in communities:
        member_sample = sample[labels[sample] == community.raw_label]
        if len(member_sample):
            axes[0].scatter(
                coordinates[member_sample, 0], coordinates[member_sample, 1],
                s=5, alpha=0.28, color=community.color, label=community.label,
            )
        path = []
        path_keys = []
        for key in eligible_bins:
            indices = np.flatnonzero((bins == key) & (labels == community.raw_label))
            if len(indices) < GEOMETRY_MIN_FRAME_BIN_OCCURRENCES:
                continue
            point = np.average(coordinates[indices, :2], axis=0, weights=weights[indices])
            path.append(point)
            path_keys.append(key)
        if path:
            points = np.stack(path)
            if axis.is_category:
                axes[1].scatter(points[:, 0], points[:, 1], color=community.color,
                                s=31, edgecolors="black", linewidths=0.7,
                                label=community.label)
                for key, point in zip(path_keys, points, strict=True):
                    axes[1].annotate(axis.label(key), point, fontsize=8,
                                     color=community.color, xytext=(4, 4),
                                     textcoords="offset points")
            else:
                _draw_centroid_path(
                    axes[1], points, color=community.color, label=community.label
                )
    order = _order_words(axis)
    axes[0].set_title("Bin-balanced occurrence sample" if eligible_bins else "Occurrence sample")
    axes[1].set_title(f"Per-bin frame centroids; {order['light']}")
    for plot in axes:
        plot.set_xlabel("PC1")
        plot.set_ylabel("PC2")
        plot.grid(alpha=0.15)
    if communities:
        axes[0].legend(ncol=2, fontsize=8, markerscale=3)
    if axis.is_category and axes[1].collections:
        axes[1].legend(fontsize=8)
    fig.savefig(buffer := BytesIO(), format="png", dpi=140)
    plt.close(fig)
    caption = (
        f"First two PCs explain {explained:.1%} of variation in the PCA fit sample "
        f"({sample_note}). Points are occurrences; paths join the frame centroids of "
        f"{axis.description} in {order['sequence']}. Black outlines mark the first and "
        "last points; arrows show the first and last steps. Each document contributes "
        "total weight one per bin to the centroids. This 2D view leaves out variation "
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
    return f"data:image/png;base64,{base64.b64encode(buffer.getvalue()).decode('ascii')}", caption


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


def _draw_bin_axis(axis_plot: Any, axis: AnalysisAxis) -> None:
    """Label the x axis with bin labels, thinned to about a dozen ticks."""
    step = 1 if axis.is_category else max(1, len(axis.keys) // 12)
    ticks = list(range(0, len(axis.keys), step))
    axis_plot.set_xticks(ticks)
    axis_plot.set_xticklabels(
        [axis.labels[index] for index in ticks], rotation=30, ha="right", fontsize=8
    )
    axis_plot.set_xlabel(f"{axis.title}, {axis.description}")


def _bin_sense_plot_uri(
    frame: pd.DataFrame,
    labels: np.ndarray,
    communities: list[BinnedCommunitySummary],
    axis: AnalysisAxis,
) -> tuple[str, str]:
    """Sampled occurrences of each displayed sense per report bin."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    label_map = {community.raw_label: community.label for community in communities}
    senses = pd.Series([label_map.get(int(label), str(label)) for label in labels])
    display_labels = [community.label for community in communities[:MAX_DISPLAY_SENSES]]
    counts = (
        _bin_counts(frame, senses, axis).reindex(columns=display_labels, fill_value=0)
        if len(frame)
        else pd.DataFrame()
    )
    smoothing_label = f"sampled occurrences per bin ({axis.description}), not smoothed further"

    fig, plot = plt.subplots(figsize=(11, 3.6))
    if counts.empty:
        plot.text(0.5, 0.5, "No sampled occurrences", ha="center", va="center")
    else:
        color_by_label = {community.label: community.color for community in communities}
        positions = np.arange(len(counts.index))
        for index, label in enumerate(counts.columns):
            if axis.is_category:
                width = 0.8 / len(counts.columns)
                plot.bar(positions - 0.4 + width * (index + 0.5), counts[label],
                         width=width, label=label, color=color_by_label.get(str(label)))
                continue
            plot.plot(
                positions,
                counts[label].to_numpy(dtype=float),
                linewidth=1.4,
                marker="o" if len(positions) <= 40 else None,
                markersize=3,
                label=label,
                color=color_by_label.get(str(label)),
            )
        plot.legend(loc="upper left", ncol=min(4, max(1, len(counts.columns))), fontsize=8)
        _draw_bin_axis(plot, axis)
    plot.set_ylabel("Sampled occurrences")
    plot.set_title(f"Sense mix in {_order_words(axis)['sequence']}")
    fig.tight_layout()
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=110)
    plt.close(fig)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}", smoothing_label


def _cluster_bin_plot_uri(
    frame: pd.DataFrame,
    labels: np.ndarray,
    axis: AnalysisAxis,
    *,
    raw_label: int,
    label: str,
    color: str,
) -> str:
    """One sense's sampled occurrences per report bin."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, plot = plt.subplots(figsize=(9.5, 2.8))
    if frame.empty:
        plot.text(0.5, 0.5, "No sampled occurrences", ha="center", va="center")
    else:
        counts = _bin_counts(frame, pd.Series(labels == raw_label), axis)
        selected = counts[True] if True in counts.columns else pd.Series(0, index=counts.index)
        positions = np.arange(len(selected))
        if axis.is_category:
            plot.bar(positions, selected.to_numpy(dtype=float), color=color)
        else:
            plot.plot(
                positions,
                selected.to_numpy(dtype=float),
                linewidth=1.5,
                marker="o" if len(positions) <= 40 else None,
                markersize=3,
                color=color,
            )
        _draw_bin_axis(plot, axis)
    plot.set_ylabel("Samples")
    plot.set_title(f"{label} in {_order_words(axis)['sequence']}")
    fig.tight_layout()
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=110)
    plt.close(fig)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"
