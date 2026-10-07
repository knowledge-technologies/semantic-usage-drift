"""Geometry endpoints and timeline and PCA plots."""

from __future__ import annotations

import base64
from io import BytesIO
from typing import Any

import numpy as np
import pandas as pd

from tracecc.inventory.model import (
    GEOMETRY_MAX_PCA_PER_YEAR,
    GEOMETRY_MIN_FRAME_YEAR_OCCURRENCES,
    GEOMETRY_MIN_YEAR_OCCURRENCES,
    MAX_DISPLAY_SENSES,
    GeometryEndpointSelection,
    TimelineCommunitySummary,
)


def _geometry_endpoint_selections(
    frame: pd.DataFrame,
    labels: np.ndarray,
    communities: list[TimelineCommunitySummary],
) -> list[GeometryEndpointSelection]:
    """Find the real occurrence nearest each plotted path endpoint in full vector space."""
    if frame.empty:
        return []
    years = pd.to_datetime(frame["timestamp"]).dt.year.to_numpy(dtype=int)
    counts = pd.Series(years).value_counts()
    eligible_years = sorted(
        int(year) for year, count in counts.items()
        if count >= GEOMETRY_MIN_YEAR_OCCURRENCES
    )
    if not eligible_years:
        return []
    vectors = np.vstack([np.asarray(vector, dtype=np.float64) for vector in frame["vector"]])
    year_document_count = pd.DataFrame({"year": years, "document_id": frame["document_id"]})
    document_multiplicity = year_document_count.groupby(["year", "document_id"])[
        "document_id"
    ].transform("size").to_numpy(dtype=float)
    weights = 1.0 / document_multiplicity
    selections: list[GeometryEndpointSelection] = []
    for community in communities:
        supported_years = [
            year for year in eligible_years
            if np.count_nonzero((years == year) & (labels == community.raw_label))
            >= GEOMETRY_MIN_FRAME_YEAR_OCCURRENCES
        ]
        if not supported_years:
            continue
        endpoint_years = [("First", supported_years[0])]
        if len(supported_years) > 1:
            endpoint_years.append(("Last", supported_years[-1]))
        for position, year in endpoint_years:
            indices = np.flatnonzero((years == year) & (labels == community.raw_label))
            centroid = np.average(vectors[indices], axis=0, weights=weights[indices])
            distances = np.sum(np.square(vectors[indices] - centroid), axis=1)
            selected_index = int(indices[int(np.argmin(distances))])
            selections.append(
                GeometryEndpointSelection(
                    frame_label=community.label,
                    color=community.color,
                    position=position,
                    year=year,
                    row_index=selected_index,
                )
            )
    return selections


def _draw_temporal_centroid_path(
    axis: Any,
    points: np.ndarray,
    *,
    color: Any,
    label: str,
) -> None:
    """Draw chronological points from light to dark with arrows at both ends."""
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
    communities: list[TimelineCommunitySummary],
    *,
    seed: int,
) -> tuple[str, str]:
    """Show frame locations and annual paths in one fixed PCA projection."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    vectors = np.vstack([np.asarray(vector, dtype=np.float64) for vector in frame["vector"]])
    years = pd.to_datetime(frame["timestamp"]).dt.year.to_numpy(dtype=int)
    counts = pd.Series(years).value_counts()
    eligible_years = sorted(
        int(year) for year, count in counts.items()
        if count >= GEOMETRY_MIN_YEAR_OCCURRENCES
    )
    rng = np.random.default_rng(seed)
    if eligible_years:
        per_year = min(GEOMETRY_MAX_PCA_PER_YEAR, max(1, 6000 // len(eligible_years)))
        sample = np.sort(np.concatenate([
            rng.choice(np.flatnonzero(years == year), size=per_year, replace=False)
            for year in eligible_years
        ]))
        sample_note = (
            f"{per_year} occurrences per year with at least "
            f"{GEOMETRY_MIN_YEAR_OCCURRENCES}, seed {seed}"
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

    year_document_count = pd.DataFrame({"year": years, "document_id": frame["document_id"]})
    document_multiplicity = year_document_count.groupby(["year", "document_id"])[
        "document_id"
    ].transform("size").to_numpy(dtype=float)
    weights = 1.0 / document_multiplicity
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
        for year in eligible_years:
            indices = np.flatnonzero((years == year) & (labels == community.raw_label))
            if len(indices) < GEOMETRY_MIN_FRAME_YEAR_OCCURRENCES:
                continue
            point = np.average(coordinates[indices, :2], axis=0, weights=weights[indices])
            path.append(point)
        if path:
            points = np.stack(path)
            _draw_temporal_centroid_path(
                axes[1], points, color=community.color, label=community.label
            )
    axes[0].set_title("Time-balanced occurrence sample" if eligible_years else "Occurrence sample")
    axes[1].set_title("Annual frame centroids; earlier light, later dark")
    for axis in axes:
        axis.set_xlabel("PC1")
        axis.set_ylabel("PC2")
        axis.grid(alpha=0.15)
    if communities:
        axes[0].legend(ncol=2, fontsize=8, markerscale=3)
    fig.savefig(buffer := BytesIO(), format="png", dpi=140)
    plt.close(fig)
    caption = (
        f"First two PCs explain {explained:.1%} of variation in the PCA fit sample "
        f"({sample_note}). Points are occurrences; paths join yearly frame centroids "
        "in chronological order. Black outlines mark the first and last points; "
        "arrows show the first and last steps. Each document contributes total weight "
        "one per year "
        "to the centroids. This 2D view leaves out variation in other dimensions."
    )
    return f"data:image/png;base64,{base64.b64encode(buffer.getvalue()).decode('ascii')}", caption


def _timeline_sense_plot_uri(
    frame: pd.DataFrame,
    labels: np.ndarray,
    communities: list[TimelineCommunitySummary],
) -> tuple[str, str]:
    import matplotlib

    matplotlib.use("Agg")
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
    counts = working.groupby(["_day", "_cluster"]).size().unstack(fill_value=0).sort_index()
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

    fig, axis = plt.subplots(figsize=(11, 3.6))
    if smoothed.empty:
        axis.text(0.5, 0.5, "No timeline samples", ha="center", va="center")
    else:
        color_by_label = {community.label: community.color for community in communities}
        for label in smoothed.columns:
            axis.plot(
                smoothed.index,
                smoothed[label],
                linewidth=1.4,
                label=label,
                color=color_by_label.get(str(label)),
            )
        axis.legend(loc="upper left", ncol=min(4, max(1, len(smoothed.columns))), fontsize=8)
    axis.set_ylabel("Smoothed sampled occurrences")
    axis.set_xlabel("Time")
    axis.set_title("Whole-timeline sense mix")
    fig.autofmt_xdate()
    fig.tight_layout()
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=110)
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
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    working = frame.copy()
    working["timestamp"] = pd.to_datetime(working["timestamp"])
    working["_day"] = working["timestamp"].dt.normalize()
    working["_selected"] = labels == raw_label
    counts = working.groupby(["_day", "_selected"]).size().unstack(fill_value=0).sort_index()
    fig, axis = plt.subplots(figsize=(9.5, 2.8))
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
        axis.plot(smoothed.index, smoothed.to_numpy(dtype=float), linewidth=1.5, color=color)
    axis.set_ylabel("Samples")
    axis.set_xlabel("Time")
    axis.set_title(f"{label} timeline")
    fig.autofmt_xdate()
    fig.tight_layout()
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=110)
    plt.close(fig)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"
