"""Visualization helpers for drift score reports."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd


def load_scores(path: Path) -> pd.DataFrame:
    """Load a drift score CSV or Parquet report."""
    scores = pd.read_parquet(path) if path.suffix.lower() == ".parquet" else pd.read_csv(path)
    if "window_start" not in scores.columns:
        raise ValueError("score file must contain a window_start column")
    scores["window_start"] = pd.to_datetime(scores["window_start"])
    return scores


def heatmap_matrix(
    scores: pd.DataFrame,
    *,
    top: int = 40,
    min_support: int = 20,
) -> pd.DataFrame:
    """Create a concept-by-window score matrix for heatmap plotting."""
    if top <= 0:
        raise ValueError("top must be positive")
    if min_support < 0:
        raise ValueError("min_support must be non-negative")
    if scores.empty:
        return pd.DataFrame()

    frame = scores.copy()
    frame["date"] = pd.to_datetime(frame["window_start"]).dt.date
    if "right_count" in frame.columns:
        support = cast(pd.Series, frame.groupby("concept_id")["right_count"].median())
        supported = list(cast(pd.Series, support[support >= min_support]).index)
        concept_ids = cast(pd.Series, frame["concept_id"])
        frame = cast(pd.DataFrame, frame[concept_ids.isin(supported)])
    if frame.empty:
        return pd.DataFrame()

    concept_order = (
        cast(pd.Series, frame.groupby("concept_id")["score"].max())
        .sort_values(ascending=False)
        .head(top)
        .index
    )
    concept_ids = cast(pd.Series, frame["concept_id"])
    selected = cast(pd.DataFrame, frame[concept_ids.isin(list(concept_order))])
    matrix = selected.pivot_table(
        index="concept_id",
        columns="date",
        values="score",
        aggfunc="max",
    )
    return matrix.fillna(0.0).reindex(concept_order)


def write_heatmap(
    input_path: Path,
    output_path: Path,
    *,
    top: int = 40,
    min_support: int = 20,
    title: str = "Dense SRP/RACE Drift Scores",
) -> Path:
    """Write a drift heatmap PNG and return its path."""
    _configure_matplotlib_cache()
    import matplotlib.pyplot as plt

    scores = load_scores(input_path)
    matrix = heatmap_matrix(scores, top=top, min_support=min_support)
    if matrix.empty:
        raise ValueError("no scores remain after applying heatmap filters")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig_width = max(12.0, min(28.0, matrix.shape[1] * 0.28))
    fig_height = max(7.0, min(18.0, matrix.shape[0] * 0.32))
    fig, axis = plt.subplots(figsize=(fig_width, fig_height))
    image = axis.imshow(matrix.to_numpy(), aspect="auto", interpolation="nearest", cmap="magma")

    axis.set_yticks(range(len(matrix.index)))
    axis.set_yticklabels(matrix.index)

    step = max(1, matrix.shape[1] // 12)
    x_positions = np.arange(0, matrix.shape[1], step)
    axis.set_xticks(x_positions)
    axis.set_xticklabels([str(value) for value in matrix.columns[::step]], rotation=45, ha="right")

    axis.set_title(title)
    axis.set_xlabel("Window start")
    axis.set_ylabel("Concept")
    fig.colorbar(image, ax=axis, label="Drift score")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def write_timeline(
    input_path: Path,
    output_path: Path,
    *,
    concept_id: str,
    title: str | None = None,
) -> Path:
    """Write a one-concept score timeline PNG and return its path."""
    _configure_matplotlib_cache()
    import matplotlib.pyplot as plt

    scores = load_scores(input_path)
    frame = cast(pd.DataFrame, scores[scores["concept_id"] == concept_id]).sort_values(
        "window_start"
    )
    if frame.empty:
        raise ValueError(f"no scores found for concept_id {concept_id!r}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(14, 5))
    axis.plot(frame["window_start"], frame["score"], marker="o", linewidth=1.5)
    axis.set_ylabel("Drift score")
    axis.set_xlabel("Window start")
    axis.set_title(title or f"Drift timeline: {concept_id}")

    if "right_count" in frame.columns:
        count_axis = axis.twinx()
        count_axis.plot(frame["window_start"], frame["right_count"], color="gray", alpha=0.35)
        count_axis.set_ylabel("Current window count")

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def _configure_matplotlib_cache() -> None:
    """Keep matplotlib cache writes inside /tmp when the user config dir is read-only."""
    import os

    os.environ.setdefault("MPLCONFIGDIR", "/tmp")
