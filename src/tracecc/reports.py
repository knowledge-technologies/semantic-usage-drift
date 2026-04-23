"""Shared report file loading helpers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_scores(path: Path) -> pd.DataFrame:
    """Load a drift score CSV or Parquet report."""
    scores = pd.read_parquet(path) if path.suffix.lower() == ".parquet" else pd.read_csv(path)
    if "window_start" not in scores.columns:
        raise ValueError("score file must contain a window_start column")
    if "min_support" not in scores.columns:
        scores["min_support"] = 0
    scores["min_support"] = scores["min_support"].fillna(0).astype(int)
    for column in [
        "window_start",
        "window_end",
        "comparison_start",
        "comparison_end",
        "anchor_start",
        "anchor_end",
        "evidence_start",
        "evidence_end",
        "support_start",
        "support_end",
        "comparison_anchor_start",
        "comparison_anchor_end",
    ]:
        if column in scores.columns:
            scores[column] = pd.to_datetime(scores[column])
    return scores
