"""Visualization helpers for drift score reports."""

from __future__ import annotations

import base64
import html
from io import BytesIO
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from tracecc.inventory import (
    SenseInventory,
    build_sense_inventory,
    render_sense_inventory_html,
)
from tracecc.reports import load_scores
from tracecc.sketch import parse_window_spec

EVENT_RANK_SCORE_COLUMN = "event_rank_score"


def load_snippets(path: Path) -> pd.DataFrame:
    """Load representative snippet rows."""
    frame = pd.read_parquet(path) if path.suffix.lower() == ".parquet" else pd.read_csv(path)
    required = {
        "concept_id",
        "window_start",
        "window_end",
        "comparison_start",
        "comparison_end",
        "side",
        "timestamp",
        "term",
        "snippet",
        "contribution_score",
        "rank",
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"snippet file is missing columns: {', '.join(missing)}")
    if "display_snippet" not in frame.columns:
        frame["display_snippet"] = frame["snippet"]
    for column in ["window_start", "window_end", "comparison_start", "comparison_end", "timestamp"]:
        frame[column] = pd.to_datetime(frame[column])
    return frame


def heatmap_matrix(
    scores: pd.DataFrame,
    *,
    top: int = 40,
    min_support: int = 0,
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
    min_support: int = 0,
    title: str = "Concept Drift Scores",
) -> Path:
    """Write a drift heatmap PNG and return its path."""
    scores = load_scores(input_path)
    return write_heatmap_from_scores(
        scores,
        output_path,
        top=top,
        min_support=min_support,
        title=title,
    )


def write_heatmap_from_scores(
    scores: pd.DataFrame,
    output_path: Path,
    *,
    top: int = 40,
    min_support: int = 0,
    title: str = "Concept Drift Scores",
) -> Path:
    """Write a drift heatmap PNG from an in-memory score frame."""
    _configure_matplotlib_cache()
    import matplotlib.pyplot as plt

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
    periods: pd.DataFrame | None = None,
) -> Path:
    """Write a one-concept score timeline PNG and return its path."""
    _configure_matplotlib_cache()
    import matplotlib.pyplot as plt

    scores = load_scores(input_path)
    frame = cast(pd.DataFrame, scores[scores["concept_id"] == concept_id]).copy()
    if frame.empty:
        raise ValueError(f"no scores found for concept_id {concept_id!r}")
    frame["_timeline_x"] = _timeline_x_values(frame)
    frame = frame.sort_values(["_timeline_x", "min_support" if "min_support" in frame else "score"])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(14, 5))
    _draw_timeline(axis, frame, periods=periods)
    axis.set_ylabel("Drift score")
    axis.set_xlabel(_timeline_x_label(frame))
    axis.set_title(title or f"Drift timeline: {concept_id}")

    supports = _timeline_support_values(frame)
    if "right_count" in frame.columns and len(supports) <= 1:
        count_axis = axis.twinx()
        count_axis.plot(_timeline_x_values(frame), frame["right_count"], color="gray", alpha=0.35)
        count_axis.set_ylabel("Current window count")

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def write_snippet_report(
    input_path: Path,
    output_path: Path,
    *,
    db: Path | None = None,
    concept_id: str | None = None,
    top_periods: int = 3,
    top_snippets: int = 5,
    title: str = "High-Drift Representative Snippets",
    timeline_scores: Path | None = None,
    period_selection: str = "top",
    inventory_renderer: Any | None = None,
    concept_renderer: Any | None = None,
) -> Path:
    """Write a self-contained HTML report for presenting representative snippets."""
    if top_periods <= 0:
        raise ValueError("top_periods must be positive")
    if top_snippets <= 0:
        raise ValueError("top_snippets must be positive")
    if period_selection not in {"top", "auto"}:
        raise ValueError("period_selection must be 'top' or 'auto'")

    frame = load_snippets(input_path)
    if concept_id is not None:
        concept_values = cast(pd.Series, frame["concept_id"])
        frame = cast(pd.DataFrame, frame[concept_values == concept_id])
    if frame.empty:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            empty_snippet_report_html(title=title, concept_id=concept_id),
            encoding="utf-8",
        )
        return output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)
    inventory_connection = None
    if db is not None:
        from tracecc.db import connect

        inventory_connection = connect(db)
    try:
        output_path.write_text(
            snippet_report_html(
                frame,
                title=title,
                top_periods=top_periods,
                timeline_scores=timeline_scores,
                top_snippets=top_snippets,
                period_selection=period_selection,
                inventory_connection=inventory_connection,
                inventory_renderer=inventory_renderer,
                concept_renderer=concept_renderer,
            ),
            encoding="utf-8",
        )
    finally:
        if inventory_connection is not None:
            inventory_connection.close()
    return output_path


def empty_snippet_report_html(*, title: str, concept_id: str | None = None) -> str:
    """Render a valid report when no representative snippets are available."""
    scope = f" for {concept_id}" if concept_id is not None else ""
    return "\n".join(
        [
            "<!doctype html>",
            '<html lang="en">',
            "<head>",
            '<meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width, initial-scale=1">',
            f"<title>{html.escape(title)}</title>",
            "<style>",
            _SNIPPET_REPORT_CSS,
            "</style>",
            "</head>",
            "<body>",
            '<main class="page">',
            '<header class="hero">',
            f"<h1>{html.escape(title)}</h1>",
            f"<p>0 targets, 0 periods, 0 representative snippets{html.escape(scope)}.</p>",
            "</header>",
            '<section class="legend">',
            "<h2>No Representative Snippets</h2>",
            (
                "<p>No snippet rows were available for the selected drift events. "
                "The upstream event or snippet step may have produced an empty result.</p>"
            ),
            "</section>",
            "</main>",
            "</body>",
            "</html>",
        ]
    )


def snippet_report_html(
    frame: pd.DataFrame,
    *,
    title: str,
    top_periods: int,
    timeline_scores: Path | None = None,
    top_snippets: int = 5,
    period_selection: str = "top",
    inventory_connection: Any | None = None,
    inventory_renderer: Any | None = None,
    concept_renderer: Any | None = None,
) -> str:
    """Render snippet rows as presentation-friendly HTML."""
    period_columns = [
        "concept_id",
        "window_start",
        "window_end",
        "comparison_start",
        "comparison_end",
    ]
    optional_period_columns = [
        "scale",
        "drift_score",
        "score",
        "source_window_count",
        "source_score_max",
        "source_score_median",
        "source_score_mean",
        "source_score_prominence",
        "source_prominence_area",
        "apd_left_right",
        "apd_right_right",
    ]
    period_columns.extend(column for column in optional_period_columns if column in frame.columns)
    period_frame = cast(pd.DataFrame, frame.loc[:, period_columns])
    periods = _materialize_period_rank_scores(period_frame.drop_duplicates())
    score_column = _period_score_column(periods)
    periods = cast(
        pd.DataFrame,
        cast(Any, periods).sort_values(["concept_id", score_column], ascending=[True, False])
        if score_column is not None
        else cast(Any, periods).sort_values(["concept_id", "window_start"]),
    )
    max_drift = (
        float(cast(pd.Series, periods[score_column]).max()) if score_column is not None else 1.0
    )
    sections: list[str] = []
    selected_periods_by_concept = selected_snippet_periods_by_concept(
        periods,
        top_periods=top_periods,
        score_column=score_column,
        period_selection=period_selection,
    )
    unsorted_concepts = sorted(selected_periods_by_concept)
    timeline_frames = _timeline_frames(timeline_scores, unsorted_concepts)
    shift_scores = _concept_total_auc_scores(
        selected_periods_by_concept,
        timeline_frames=timeline_frames,
    )
    concept_order = sorted(
        selected_periods_by_concept,
        key=lambda concept: (
            -float(shift_scores.get(concept, 0.0)),
            _as_timestamp(selected_periods_by_concept[concept]["window_start"].min()),
            concept,
        ),
    )
    for concept in concept_order:
        concept_periods = selected_periods_by_concept[concept]
        concept_extra_html = concept_renderer(concept) if concept_renderer is not None else ""
        period_cards = []
        for _, period in concept_periods.iterrows():
            if inventory_renderer is not None:
                inventory_html, inventory = inventory_renderer(period)
            else:
                inventory_html, inventory = _period_inventory_html(inventory_connection, period)
            period_cards.append(
                _snippet_period_card(
                    frame,
                    period,
                    max_drift,
                    top_snippets,
                    timeline_frame=timeline_frames.get(concept),
                    score_column=score_column,
                    inventory_html=inventory_html,
                    inventory=inventory,
                )
            )
        sections.append(
            "\n".join(
                [
                    '<details class="target">',
                    (
                        "<summary>"
                        f"<h2>{html.escape(concept)}</h2>"
                        f'<span class="targetSummaryMeta">{len(concept_periods)} periods</span>'
                    "</summary>"
                    ),
                    concept_extra_html,
                    *period_cards,
                    "</details>",
                ]
            )
        )

    return "\n".join(
        [
            "<!doctype html>",
            '<html lang="en">',
            "<head>",
            '<meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width, initial-scale=1">',
            f"<title>{html.escape(title)}</title>",
            "<style>",
            _SNIPPET_REPORT_CSS,
            "</style>",
            "</head>",
            "<body>",
            '<main class="page">',
            '<header class="hero">',
            f"<h1>{html.escape(title)}</h1>",
            (
                f"<p>{len(concept_order)} targets, {len(periods)} periods, "
                f"{len(frame)} representative snippets.</p>"
            ),
            "</header>",
            '<section class="legend">',
            "<h2>How to Read This</h2>",
            (
                "<p>Each card compares two periods for one target word: the earlier baseline "
                "period on the left and the later evidence period on the right.</p>"
            ),
            (
                "<p>Snippet scores rank individual target occurrences by their distance "
                "from the opposite period representation. Current snippets are far from "
                "the baseline; baseline snippets are far from the current period.</p>"
            ),
            "</section>",
            *sections,
            "</main>",
            "</body>",
            "</html>",
        ]
    )


def selected_snippet_periods_by_concept(
    periods: pd.DataFrame,
    *,
    top_periods: int,
    score_column: str | None = None,
    period_selection: str = "top",
) -> dict[str, pd.DataFrame]:
    """Select strongest snippet periods per concept and order each concept timeline by time."""
    periods = _materialize_period_rank_scores(periods).reset_index(drop=True)
    if period_selection == "auto":
        return _selected_auto_periods_by_concept(
            periods,
            top_periods=top_periods,
            score_column=score_column,
        )

    selected: dict[str, pd.DataFrame] = {}
    concepts = sorted(str(value) for value in periods["concept_id"].unique())
    for concept in concepts:
        concept_periods = cast(pd.DataFrame, periods[periods["concept_id"] == concept])
        selected[concept] = _select_periods_by_scale(
            concept_periods,
            top_periods=top_periods,
            score_column=score_column,
            period_selection=period_selection,
        )
    return selected


def _selected_auto_periods_by_concept(
    periods: pd.DataFrame,
    *,
    top_periods: int,
    score_column: str | None,
) -> dict[str, pd.DataFrame]:
    if periods.empty:
        return {}
    selected: dict[str, pd.DataFrame] = {}
    for concept in sorted(str(value) for value in periods["concept_id"].unique()):
        concept_periods = cast(pd.DataFrame, periods[periods["concept_id"].astype(str).eq(concept)])
        selected[concept] = _select_periods_by_scale(
            concept_periods,
            top_periods=top_periods,
            score_column=score_column,
            period_selection="auto",
        )
    return selected


def _select_periods_by_scale(
    periods: pd.DataFrame,
    *,
    top_periods: int,
    score_column: str | None,
    period_selection: str,
) -> pd.DataFrame:
    if periods.empty:
        return periods
    selected_groups: list[pd.DataFrame] = []
    for _scale_key, scale_periods in _period_scale_groups(periods):
        if period_selection == "auto":
            selected_groups.append(
                _auto_select_periods_for_group(
                    scale_periods,
                    top_periods=top_periods,
                    score_column=score_column,
                )
            )
            continue
        ordered = scale_periods
        if score_column is not None:
            ordered = cast(
                pd.DataFrame,
                cast(Any, scale_periods).sort_values(score_column, ascending=False),
            )
        period_count = _selected_period_count(
            ordered,
            score_column=score_column,
            max_periods=top_periods,
            period_selection=period_selection,
        )
        selected_groups.append(ordered.head(period_count))
    if not selected_groups:
        return periods.iloc[0:0].copy()
    combined = pd.concat(selected_groups, ignore_index=False)
    return _sort_periods_for_report(combined)


def _auto_select_periods_for_group(
    periods: pd.DataFrame,
    *,
    top_periods: int,
    score_column: str | None,
) -> pd.DataFrame:
    ranked = periods.copy()
    ranked["_auto_salience"] = _auto_salience_scores(ranked, fallback_column=score_column)
    ranked = cast(
        pd.DataFrame,
        cast(Any, ranked).sort_values(
            ["_auto_salience", "window_start"],
            ascending=[False, True],
        ),
    )
    selected_indices = set(ranked.head(top_periods).index.tolist())
    if not selected_indices and not ranked.empty:
        selected_indices.add(int(ranked.index[0]))
    return ranked.loc[sorted(selected_indices)].drop(columns=["_auto_salience"])


def _period_scale_groups(periods: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    if "scale" not in periods.columns:
        return [("", periods)]
    normalized = periods.assign(_scale_key=periods["scale"].fillna("").astype(str))
    non_empty = bool(cast(pd.Series, normalized["_scale_key"]).str.len().any())
    if not non_empty:
        return [("", periods)]
    groups: list[tuple[str, pd.DataFrame]] = []
    scale_keys = sorted(
        (str(value) for value in normalized["_scale_key"].unique()),
        key=_scale_group_sort_key,
    )
    for scale_key in scale_keys:
        scale_periods = cast(
            pd.DataFrame,
            normalized[normalized["_scale_key"] == scale_key],
        )
        groups.append((str(scale_key), cast(pd.DataFrame, scale_periods.drop(columns=["_scale_key"]))))
    return groups


def _sort_periods_for_report(periods: pd.DataFrame) -> pd.DataFrame:
    ordered = periods.copy()
    sort_columns: list[str] = []
    ascending: list[bool] = []
    if "scale" in ordered.columns:
        ordered["_scale_order"] = (
            cast(pd.Series, ordered["scale"]).fillna("").astype(str).map(_scale_sort_rank)
        )
        sort_columns.append("_scale_order")
        ascending.append(True)
    sort_columns.append("window_start")
    ascending.append(True)
    if "window_end" in ordered.columns:
        sort_columns.append("window_end")
        ascending.append(True)
    sorted_periods = cast(
        pd.DataFrame,
        cast(Any, ordered).sort_values(sort_columns, ascending=ascending, kind="stable"),
    )
    return (
        sorted_periods.drop(columns=["_scale_order"])
        if "_scale_order" in sorted_periods.columns
        else sorted_periods
    )


def _scale_group_sort_key(scale: str) -> tuple[int, str]:
    return (_scale_sort_rank(scale), scale)


def _scale_sort_rank(scale: str) -> int:
    normalized = scale.strip()
    if not normalized:
        return -1
    try:
        _label, delta = parse_window_spec(normalized)
    except ValueError:
        return int(pd.Timedelta.max.value)
    return int(delta.value)


def _auto_salience_scores(
    periods: pd.DataFrame,
    *,
    fallback_column: str | None,
) -> pd.Series:
    columns = [
        EVENT_RANK_SCORE_COLUMN,
        "source_score_max",
        "source_score_prominence",
    ]
    normalized: list[pd.Series] = []
    for column in columns:
        if column not in periods.columns:
            continue
        series = (
            cast(pd.Series, periods[column])
            .astype(float)
            .replace([np.inf, -np.inf], np.nan)
        )
        if not series.notna().any():
            continue
        normalized.append(_normalize_salience_component(series))
    if normalized:
        return pd.concat(normalized, axis=1).max(axis=1).fillna(0.0)
    if fallback_column is not None and fallback_column in periods.columns:
        fallback = (
            cast(pd.Series, periods[fallback_column])
            .astype(float)
            .replace([np.inf, -np.inf], np.nan)
        )
        return _normalize_salience_component(fallback)
    return pd.Series(np.ones(len(periods), dtype=float), index=periods.index)


def _normalize_salience_component(series: pd.Series) -> pd.Series:
    finite = series.dropna()
    if finite.empty:
        return pd.Series(np.zeros(len(series), dtype=float), index=series.index)
    minimum = float(finite.min())
    maximum = float(finite.max())
    if maximum <= minimum:
        return pd.Series(np.ones(len(series), dtype=float), index=series.index).where(
            series.notna(),
            0.0,
        )
    return ((series - minimum) / (maximum - minimum)).fillna(0.0)


def _period_inventory_html(
    connection: Any | None,
    period: pd.Series,
) -> tuple[str, SenseInventory | None]:
    if connection is None:
        return "", None
    inventory = build_sense_inventory(connection, period)
    return render_sense_inventory_html(inventory), inventory


def _selected_period_count(
    periods: pd.DataFrame,
    *,
    score_column: str | None,
    max_periods: int,
    period_selection: str,
) -> int:
    if period_selection == "top" or score_column is None:
        return min(max_periods, len(periods))
    scores = (
        cast(pd.Series, periods[score_column])
        .astype(float)
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
        .to_numpy(dtype=float)
    )
    minimum_periods = _auto_min_period_count(
        score_column=score_column,
        available=len(scores),
        max_periods=max_periods,
    )
    if len(scores) <= 2:
        return min(max_periods, len(periods))
    score_range = float(scores[0] - scores[-1])
    if score_range <= 0.0:
        return min(max_periods, len(periods))

    normalized = (scores - scores[-1]) / score_range
    gaps = normalized[:-1] - normalized[1:]
    median_gap = float(np.median(gaps))
    largest_gap_index = int(np.argmax(gaps))
    largest_gap = float(gaps[largest_gap_index])
    if largest_gap > max(0.05, median_gap * 2.0):
        return max(minimum_periods, min(max_periods, largest_gap_index + 1))

    x = np.linspace(0.0, 1.0, len(normalized))
    straight_line = 1.0 - x
    knee_scores = normalized - straight_line
    knee_index = int(np.argmax(knee_scores))
    if float(knee_scores[knee_index]) > 0.05:
        return max(minimum_periods, min(max_periods, knee_index + 1))
    return min(max_periods, len(periods))


def _auto_min_period_count(
    *,
    score_column: str,
    available: int,
    max_periods: int,
) -> int:
    if score_column not in {
        EVENT_RANK_SCORE_COLUMN,
        "source_prominence_area",
        "source_score_prominence",
    }:
        return 1
    if available >= 8:
        return min(max_periods, 4)
    if available >= 5:
        return min(max_periods, 3)
    return 1


def _timeline_frames(
    timeline_scores: Path | None,
    concept_order: list[str],
) -> dict[str, pd.DataFrame]:
    if timeline_scores is None:
        return {}
    scores = load_scores(timeline_scores)
    return {
        concept: cast(
            pd.DataFrame,
            scores[scores["concept_id"] == concept],
        ).assign(_timeline_x=lambda frame: _timeline_x_values(frame)).sort_values("_timeline_x")
        for concept in concept_order
    }


def _concept_total_auc_scores(
    selected_periods_by_concept: dict[str, pd.DataFrame],
    *,
    timeline_frames: dict[str, pd.DataFrame],
) -> dict[str, float]:
    scores: dict[str, float] = {}
    for concept, periods in selected_periods_by_concept.items():
        source = timeline_frames.get(concept)
        frame = source if source is not None and not source.empty else periods
        scores[concept] = _word_total_auc(frame)
    return scores


def _word_total_auc(frame: pd.DataFrame) -> float:
    if frame.empty or "score" not in frame.columns:
        return 0.0
    clean = frame.copy()
    if "scale" not in clean.columns:
        clean["scale"] = ""
    clean["score"] = pd.to_numeric(clean["score"], errors="coerce")
    clean = cast(pd.DataFrame, clean[clean["score"].notna()])
    if clean.empty:
        return 0.0
    total = 0.0
    for _scale_key, scale_rows in _period_scale_groups(clean):
        ordered = cast(pd.DataFrame, scale_rows.sort_values("window_start"))
        values = cast(pd.Series, ordered["score"]).to_numpy(dtype=float)
        if len(values) <= 1:
            total += float(values.sum())
        else:
            total += float(np.trapezoid(values, np.arange(len(values), dtype=float)))
    return total


def _word_self_normalized_shift(frame: pd.DataFrame, *, threshold: float = 1.5) -> float:
    if frame.empty:
        return 0.0
    if "score" not in frame.columns:
        return 0.0
    clean = frame.copy()
    if "scale" not in clean.columns:
        clean["scale"] = ""
    clean["score"] = pd.to_numeric(clean["score"], errors="coerce")
    clean = cast(pd.DataFrame, clean[clean["score"].notna()])
    if clean.empty:
        return 0.0
    shifts: list[float] = []
    for _scale_key, scale_rows in _period_scale_groups(clean):
        scale_shift = _scale_self_normalized_shift(scale_rows, threshold=threshold)
        shifts.append(scale_shift)
    return max(shifts, default=0.0)


def _scale_self_normalized_shift(scale_rows: pd.DataFrame, *, threshold: float) -> float:
    if scale_rows.empty:
        return 0.0
    scores = cast(pd.Series, pd.to_numeric(scale_rows["score"], errors="coerce")).dropna()
    if scores.empty:
        return 0.0
    center = float(scores.median())
    spread = _robust_scale(scores)
    if spread <= 0.0:
        return 0.0
    z_excess = np.maximum(0.0, ((scores.to_numpy(dtype=float) - center) / spread) - threshold)
    if not np.any(z_excess > 0.0):
        return 0.0
    durations = _event_duration_days(scale_rows).to_numpy(dtype=float)
    if len(durations) != len(z_excess):
        durations = np.ones_like(z_excess, dtype=float)
    return float(np.average(z_excess, weights=durations))


def _robust_scale(scores: pd.Series) -> float:
    centered = scores - float(scores.median())
    mad = float(np.median(np.abs(centered.to_numpy(dtype=float))))
    if mad > 0.0:
        return 1.4826 * mad
    q1 = float(scores.quantile(0.25))
    q3 = float(scores.quantile(0.75))
    iqr = q3 - q1
    if iqr > 0.0:
        return iqr / 1.349
    std = float(scores.std(ddof=0))
    return std if std > 0.0 else 0.0


def _event_duration_days(frame: pd.DataFrame) -> pd.Series:
    if "window_start" not in frame.columns or "window_end" not in frame.columns:
        return pd.Series(np.ones(len(frame), dtype=float), index=frame.index)
    starts = pd.to_datetime(cast(pd.Series, frame["window_start"]), errors="coerce")
    ends = pd.to_datetime(cast(pd.Series, frame["window_end"]), errors="coerce")
    durations = (ends - starts).dt.total_seconds() / 86400.0
    return cast(pd.Series, durations.clip(lower=1.0).fillna(1.0))


def _period_timeline_html(
    timeline_frame: pd.DataFrame | None,
    *,
    concept: str,
    period: pd.Series,
    expanded_baseline_start: pd.Timestamp | None = None,
    expanded_baseline_end: pd.Timestamp | None = None,
    expanded_current_start: pd.Timestamp | None = None,
    expanded_current_end: pd.Timestamp | None = None,
) -> str:
    if timeline_frame is None or timeline_frame.empty:
        return ""
    period_frame = pd.DataFrame([period.to_dict()])
    image = _timeline_data_uri(
        timeline_frame,
        concept=concept,
        periods=period_frame,
        expanded_baseline_start=expanded_baseline_start,
        expanded_baseline_end=expanded_baseline_end,
        expanded_current_start=expanded_current_start,
        expanded_current_end=expanded_current_end,
    )
    has_expansion = any(
        [
            expanded_baseline_start is not None
            and (
                expanded_baseline_start != _as_timestamp(period["comparison_start"])
                or expanded_baseline_end != _as_timestamp(period["comparison_end"])
            ),
            expanded_current_start is not None
            and (
                expanded_current_start != _as_timestamp(period["window_start"])
                or expanded_current_end != _as_timestamp(period["window_end"])
            ),
        ]
    )
    legend = (
        "solid: original range · shaded: expanded"
        if has_expansion
        else "red baseline, blue current"
    )
    return "\n".join(
        [
            '<div class="periodTimeline">',
            '<div class="periodTimelineHeader">',
            "<span>timeline</span>",
            f"<strong>{legend}</strong>",
            "</div>",
            f'<img src="{image}" alt="Drift timeline for {html.escape(concept)} event">',
            "</div>",
        ]
    )


def _timeline_data_uri(
    frame: pd.DataFrame,
    *,
    concept: str,
    periods: pd.DataFrame,
    expanded_baseline_start: pd.Timestamp | None = None,
    expanded_baseline_end: pd.Timestamp | None = None,
    expanded_current_start: pd.Timestamp | None = None,
    expanded_current_end: pd.Timestamp | None = None,
) -> str:
    _configure_matplotlib_cache()
    import matplotlib.pyplot as plt

    fig, axis = plt.subplots(figsize=(14, 5.4))
    _draw_timeline(
        axis,
        frame,
        periods=periods,
        expanded_baseline_start=expanded_baseline_start,
        expanded_baseline_end=expanded_baseline_end,
        expanded_current_start=expanded_current_start,
        expanded_current_end=expanded_current_end,
    )
    _format_timeline_xaxis(axis, frame)
    axis.set_ylabel("Drift score")
    axis.set_xlabel(_timeline_x_label(frame))
    axis.set_title(f"Drift timeline: {concept}")
    fig.tight_layout()
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=180)
    plt.close(fig)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _draw_timeline(
    axis: Any,
    frame: pd.DataFrame,
    *,
    periods: pd.DataFrame | None = None,
    expanded_baseline_start: pd.Timestamp | None = None,
    expanded_baseline_end: pd.Timestamp | None = None,
    expanded_current_start: pd.Timestamp | None = None,
    expanded_current_end: pd.Timestamp | None = None,
) -> None:
    _style_timeline_axis(axis)
    highlighted_scale: str | None = None
    if periods is not None:
        for _, period in periods.iterrows():
            if highlighted_scale is None and "scale" in period.index and pd.notna(period["scale"]):
                scale_text = str(period["scale"]).strip()
                highlighted_scale = scale_text or None
            if expanded_baseline_start is not None and expanded_baseline_end is not None:
                axis.axvspan(
                    expanded_baseline_start,
                    expanded_baseline_end,
                    facecolor="#dc2626",
                    alpha=0.04,
                    edgecolor="#dc2626",
                    linewidth=0.6,
                    linestyle="--",
                )
            axis.axvspan(
                _as_timestamp(period["comparison_start"]),
                _as_timestamp(period["comparison_end"]),
                color="#dc2626",
                alpha=0.10,
                linewidth=0,
            )
            if expanded_current_start is not None and expanded_current_end is not None:
                axis.axvspan(
                    expanded_current_start,
                    expanded_current_end,
                    facecolor="#2563eb",
                    alpha=0.04,
                    edgecolor="#2563eb",
                    linewidth=0.6,
                    linestyle="--",
                )
            axis.axvspan(
                _as_timestamp(period["window_start"]),
                _as_timestamp(period["window_end"]),
                facecolor="none",
                edgecolor="#1d4ed8",
                linewidth=1.2,
                linestyle="-",
                alpha=0.9,
            )
    supports = _timeline_support_values(frame)
    timeline_x = _timeline_x_values(frame)
    if "scale" in frame.columns and cast(pd.Series, frame["scale"]).astype(str).str.len().any():
        _draw_multiscale_timeline(axis, frame, highlighted_scale=highlighted_scale)
        return
    if len(supports) <= 1:
        smoothed = _smooth_timeline_series(cast(pd.Series, frame["score"]))
        axis.plot(
            timeline_x,
            smoothed,
            marker="o" if len(frame) <= 6 else None,
            markersize=3.2,
            linewidth=2.4,
            color="#111827",
            alpha=0.78,
            zorder=12,
        )
        return

    colors = [
        "#64748b",
        "#3b82f6",
        "#ef4444",
        "#10b981",
        "#8b5cf6",
        "#f97316",
        "#06b6d4",
        "#ec4899",
    ]
    aggregate_frame = _aggregate_timeline_series(frame)
    aggregate_x = _timeline_x_values(aggregate_frame)
    aggregate_y = _smooth_timeline_series(cast(pd.Series, aggregate_frame["score"]))
    axis.plot(
        aggregate_x,
        aggregate_y,
        linewidth=2.8,
        color="#111827",
        alpha=0.82,
        label="overall trend",
        zorder=18,
    )
    for index, support in enumerate(supports):
        support_frame = cast(
            pd.DataFrame,
            frame[frame["min_support"].fillna(0).astype(int).eq(support)],
        ).sort_values("_timeline_x" if "_timeline_x" in frame.columns else "window_start")
        support_y = _smooth_timeline_series(cast(pd.Series, support_frame["score"]))
        axis.plot(
            _timeline_x_values(support_frame),
            support_y,
            linewidth=1.45,
            alpha=0.30,
            color=colors[index % len(colors)],
            label=f"support {support}",
            zorder=10 + index,
        )
    axis.legend(title="Support context", loc="best", frameon=False)


def _draw_multiscale_timeline(
    axis: Any,
    frame: pd.DataFrame,
    *,
    highlighted_scale: str | None = None,
) -> None:
    palette = [
        "#2563eb",
        "#f97316",
        "#10b981",
        "#8b5cf6",
        "#ec4899",
        "#06b6d4",
        "#eab308",
        "#ef4444",
    ]
    scale_order = sorted(
        (str(value) for value in cast(pd.Series, frame["scale"]).dropna().astype(str).unique()),
        key=_scale_group_sort_key,
    )
    colors = {scale: palette[index % len(palette)] for index, scale in enumerate(scale_order)}
    for scale in scale_order:
        scale_frame = cast(pd.DataFrame, frame[frame["scale"].astype(str) == scale])
        ordered = cast(
            pd.DataFrame,
            scale_frame.sort_values("_timeline_x" if "_timeline_x" in scale_frame.columns else "window_start"),
        )
        color = colors.get(str(scale), "#64748b")
        label_prefix = str(scale)
        is_highlighted = highlighted_scale is None or str(scale) == highlighted_scale
        raw_alpha = 0.35 if is_highlighted else 0.10
        weighted_alpha = 0.78 if is_highlighted else 0.18
        axis.plot(
            _timeline_x_values(ordered),
            _smooth_timeline_series(cast(pd.Series, ordered["score"])),
            linewidth=1.5,
            alpha=raw_alpha,
            color=color,
            linestyle="--",
            label=f"{label_prefix} raw",
            zorder=10 if is_highlighted else 8,
        )
        weighted = cast(pd.Series, ordered.get("weighted_score", ordered["score"]))
        normalized_weighted = _normalize_display_weighted_score(weighted)
        axis.plot(
            _timeline_x_values(ordered),
            _smooth_timeline_series(normalized_weighted),
            linewidth=2.3,
            alpha=weighted_alpha,
            color=color,
            label=f"{label_prefix} weighted (scaled)",
            zorder=12 if is_highlighted else 9,
        )
    axis.legend(title="Scale and signal", loc="best", frameon=False)


def _normalize_display_weighted_score(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce").astype(float)
    finite = values[np.isfinite(values)]
    if finite.empty:
        return pd.Series(np.zeros(len(values), dtype=float), index=series.index, dtype=float)
    scale = float(finite.quantile(0.95))
    if scale <= 0.0:
        scale = float(finite.max())
    if scale <= 0.0:
        return pd.Series(np.zeros(len(values), dtype=float), index=series.index, dtype=float)
    normalized = np.clip(values / scale, 0.0, 1.0)
    return pd.Series(normalized, index=series.index, dtype=float)


def _style_timeline_axis(axis: Any) -> None:
    axis.grid(axis="y", color="#cbd5e1", linewidth=0.8, alpha=0.55)
    axis.set_axisbelow(True)
    for side in ["top", "right"]:
        spine = getattr(axis, "spines", {}).get(side)
        if spine is not None:
            spine.set_visible(False)


def _smooth_timeline_series(series: pd.Series) -> pd.Series:
    if series.empty:
        return series
    window = 5 if len(series) >= 8 else 3
    return cast(
        pd.Series,
        series.astype(float).rolling(window=window, center=True, min_periods=1).mean(),
    )


def _aggregate_timeline_series(frame: pd.DataFrame) -> pd.DataFrame:
    aggregated = (
        frame.assign(_timeline_x=_timeline_x_values(frame))
        .groupby("_timeline_x", as_index=False)["score"]
        .median()
        .sort_values("_timeline_x")
    )
    return cast(pd.DataFrame, aggregated)


def _timeline_support_values(frame: pd.DataFrame) -> list[int]:
    if "min_support" not in frame.columns:
        return [0]
    return sorted(int(value) for value in frame["min_support"].fillna(0).unique())


def _timeline_x_values(frame: pd.DataFrame) -> pd.Series:
    if "window_start" in frame.columns and "window_end" in frame.columns:
        starts = pd.to_datetime(cast(pd.Series, frame["window_start"]))
        ends = pd.to_datetime(cast(pd.Series, frame["window_end"]))
        return starts + ((ends - starts) / 2)
    if "_timeline_x" in frame.columns:
        return pd.to_datetime(cast(pd.Series, frame["_timeline_x"]))
    return pd.to_datetime(cast(pd.Series, frame["window_start"]))


def _timeline_x_label(frame: pd.DataFrame) -> str:
    if "window_start" in frame.columns and "window_end" in frame.columns:
        return "Window midpoint"
    return "Window start"


def _format_timeline_xaxis(axis: Any, frame: pd.DataFrame) -> None:
    if frame.empty:
        return
    dates = _timeline_x_values(frame)
    first = cast(pd.Timestamp, dates.min())
    last = cast(pd.Timestamp, dates.max())
    years = range(first.year, last.year + 1)
    ticks = [
        first,
        *[cast(pd.Timestamp, pd.Timestamp(year=year, month=1, day=1)) for year in years],
    ]
    unique_ticks = sorted(set(tick for tick in ticks if first <= tick <= last))
    labels = [_timeline_tick_label(tick, first=first) for tick in unique_ticks]
    axis.set_xticks(unique_ticks)
    axis.set_xticklabels(labels, rotation=45, ha="right")


def _timeline_tick_label(tick: pd.Timestamp, *, first: pd.Timestamp) -> str:
    if tick == first:
        return tick.strftime("%Y-%m")
    if tick.year % 10 == 0:
        return tick.strftime("%Y")
    return tick.strftime("'%y")


def _snippet_period_card(
    frame: pd.DataFrame,
    period: pd.Series,
    max_drift: float,
    top_snippets: int,
    *,
    timeline_frame: pd.DataFrame | None = None,
    score_column: str | None = None,
    inventory_html: str = "",
    inventory: SenseInventory | None = None,
) -> str:
    concept = str(period["concept_id"])
    window_start = _as_timestamp(period["window_start"])
    window_end = _as_timestamp(period["window_end"])
    comparison_start = _as_timestamp(period["comparison_start"])
    comparison_end = _as_timestamp(period["comparison_end"])
    drift_score = _float_cell(period, score_column) if score_column is not None else 0.0
    drift_width = 0.0 if max_drift <= 0 else min(100.0, (drift_score / max_drift) * 100.0)

    expanded_baseline_start = (
        inventory.baseline.expanded_start if inventory and inventory.baseline else None
    )
    expanded_baseline_end = (
        inventory.baseline.expanded_end if inventory and inventory.baseline else None
    )
    expanded_current_start = (
        inventory.current.expanded_start if inventory and inventory.current else None
    )
    expanded_current_end = (
        inventory.current.expanded_end if inventory and inventory.current else None
    )

    timeline_html = _period_timeline_html(
        timeline_frame,
        concept=concept,
        period=period,
        expanded_baseline_start=expanded_baseline_start,
        expanded_baseline_end=expanded_baseline_end,
        expanded_current_start=expanded_current_start,
        expanded_current_end=expanded_current_end,
    )
    period_note = _period_interval_note(period)
    score_html = (
        f'<div class="driftBadge">{_score_badge_label(score_column)} {drift_score:.3f}</div>'
        if score_column is not None
        else '<div class="driftBadge">evidence</div>'
    )
    stat_html = _period_stat_badges(period)
    scale_html = _period_scale_badge(period)
    display_baseline_start = expanded_baseline_start if expanded_baseline_start is not None else comparison_start
    display_baseline_end = expanded_baseline_end if expanded_baseline_end is not None else comparison_end
    display_current_start = expanded_current_start if expanded_current_start is not None else window_start
    display_current_end = expanded_current_end if expanded_current_end is not None else window_end
    return "\n".join(
        [
            '<article class="period">',
            '<div class="periodHeader">',
            '<div class="periodCompare">',
            '<div class="periodSide baselineSide">',
            "<span>baseline</span>",
            f"<strong>{_format_date(display_baseline_start)} to {_format_date(display_baseline_end)}</strong>",
            "</div>",
            '<div class="periodVs">vs</div>',
            '<div class="periodSide currentSide">',
            "<span>current</span>",
            f"<strong>{_format_date(display_current_start)} to {_format_date(display_current_end)}</strong>",
            "</div>",
            "</div>",
            '<div class="periodMetrics">',
            scale_html,
            score_html,
            stat_html,
            "</div>",
            (
                '<div class="driftMeter" aria-hidden="true">'
                f'<span style="width: {drift_width:.1f}%"></span>'
                "</div>"
            ),
            "</div>",
            period_note,
            timeline_html,
            inventory_html,
            "</article>",
        ]
    )


def _period_interval_note(period: pd.Series) -> str:
    parts: list[str] = []
    if "source_window_count" in period.index and not pd.isna(period["source_window_count"]):
        parts.append(f"segment windows {int(period['source_window_count'])}")
    if "source_score_max" in period.index and not pd.isna(period["source_score_max"]):
        parts.append(f"peak {_float_cell(period, 'source_score_max'):.3f}")
    if "source_score_mean" in period.index and not pd.isna(period["source_score_mean"]):
        parts.append(f"mean {_float_cell(period, 'source_score_mean'):.3f}")
    if not parts:
        return ""
    return f'<p class="periodNote">{"; ".join(parts)}</p>'


def _period_scale_badge(period: pd.Series) -> str:
    if "scale" not in period.index or pd.isna(period["scale"]):
        return ""
    scale = str(period["scale"]).strip()
    if not scale:
        return ""
    return f'<span class="periodStat"><strong>Scale</strong> {html.escape(scale)}</span>'


def _period_score_column(periods: pd.DataFrame) -> str | None:
    for column in [
        EVENT_RANK_SCORE_COLUMN,
        "source_prominence_area",
        "source_score_prominence",
        "source_score_max",
        "drift_score",
        "score",
    ]:
        if column in periods.columns and cast(pd.Series, periods[column]).notna().any():
            return column
    return None


def _period_stat_badges(period: pd.Series) -> str:
    badges: list[str] = []
    for column, label in [
        ("apd_left_right", "APD(left,right)"),
        ("apd_right_right", "APD(right,right)"),
    ]:
        if column not in period.index or pd.isna(period[column]):
            continue
        badges.append(
            f'<span class="periodStat"><strong>{label}</strong> '
            f'{_float_cell(period, column):.3f}</span>'
        )
    if not badges:
        return ""
    return '<div class="periodStats">' + "".join(badges) + "</div>"


def _score_badge_label(score_column: str | None) -> str:
    if score_column in {
        EVENT_RANK_SCORE_COLUMN,
        "source_prominence_area",
        "source_score_prominence",
    }:
        return "event"
    return "drift"


def _materialize_period_rank_scores(periods: pd.DataFrame) -> pd.DataFrame:
    frame = periods.copy()
    if EVENT_RANK_SCORE_COLUMN in frame.columns:
        return frame
    mean_score = _period_average_score(frame)
    duration_days = _period_duration_days(frame)
    if mean_score is None or duration_days is None:
        return frame
    frame[EVENT_RANK_SCORE_COLUMN] = np.sqrt(mean_score * duration_days)
    return frame


def _period_average_score(periods: pd.DataFrame) -> pd.Series | None:
    for column in ["source_score_mean", "source_score_max", "score"]:
        if column not in periods.columns:
            continue
        series = (
            cast(pd.Series, periods[column]).astype(float).replace([np.inf, -np.inf], np.nan)
        )
        if series.notna().any():
            return series.clip(lower=0.0)
    return None


def _period_duration_days(periods: pd.DataFrame) -> pd.Series | None:
    start_column = "window_start"
    end_column = "window_end"
    if start_column not in periods.columns or end_column not in periods.columns:
        return None
    starts = pd.to_datetime(cast(pd.Series, periods[start_column]), errors="coerce")
    ends = pd.to_datetime(cast(pd.Series, periods[end_column]), errors="coerce")
    durations = (ends - starts).dt.total_seconds() / 86400.0
    return durations.clip(lower=1.0).fillna(1.0)


def _as_timestamp(value: object) -> pd.Timestamp:
    return cast(pd.Timestamp, pd.Timestamp(cast(Any, value)))


def _has_timestamp_value(row: pd.Series, column: str) -> bool:
    if column not in row.index:
        return False
    value = row[column]
    if pd.isna(value):
        return False
    return not pd.isna(_as_timestamp(value))


def _float_cell(row: pd.Series, column: str) -> float:
    return float(cast(Any, row)[column])


def _int_cell(row: pd.Series, column: str) -> int:
    return int(cast(Any, row)[column])


def _format_date(value: pd.Timestamp) -> str:
    return value.strftime("%Y-%m-%d")


def _configure_matplotlib_cache() -> None:
    """Keep matplotlib headless and cache writes inside /tmp."""
    import os

    os.environ["MPLCONFIGDIR"] = "/tmp"
    os.environ["MPLBACKEND"] = "Agg"
    import matplotlib

    matplotlib.use("Agg", force=True)


_SNIPPET_REPORT_CSS = """
:root {
  color-scheme: light;
  --ink: #202124;
  --muted: #5f6368;
  --line: #d8dee4;
  --panel: #ffffff;
  --page: #f6f8fa;
  --accent: #0b7285;
  --accent-soft: #d8f3f7;
  --accent-strong: #084c61;
  --baseline: #9a3412;
  --baseline-soft: #ffedd5;
  --current: #2563eb;
  --current-soft: #dbeafe;
}

* {
  box-sizing: border-box;
}

body {
  margin: 0;
  background: var(--page);
  color: var(--ink);
  font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont,
    "Segoe UI", sans-serif;
  line-height: 1.45;
}

.page {
  width: min(1180px, calc(100% - 48px));
  margin: 0 auto;
  padding: 40px 0 64px;
}

.hero {
  margin-bottom: 28px;
  border-bottom: 1px solid var(--line);
  padding-bottom: 22px;
}

h1 {
  margin: 0 0 8px;
  font-size: 38px;
  font-weight: 760;
}

.hero p,
.periodHeader p,
.legend p {
  margin: 0;
  color: var(--muted);
}

.legend {
  margin: 0 0 28px;
  padding: 16px 18px;
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 8px;
}

.legend h2 {
  margin-bottom: 8px;
}

.legend p + p {
  margin-top: 8px;
}

.periodTimeline {
  margin-top: 16px;
}

.periodTimelineHeader {
  display: flex;
  justify-content: space-between;
  gap: 12px;
  margin-bottom: 8px;
}

.periodTimelineHeader span {
  color: var(--muted);
  font-size: 12px;
  text-transform: uppercase;
  letter-spacing: 0.04em;
}

.periodTimelineHeader strong {
  color: var(--muted);
  font-size: 13px;
}

.periodTimeline img {
  display: block;
  width: 100%;
  height: auto;
  border: 1px solid var(--line);
  border-radius: 6px;
}

.timelineSenseInventory {
  margin: 14px 16px 18px;
}

.timelineSensePlot img {
  display: block;
  width: 100%;
  height: auto;
  border: 1px solid var(--line);
  border-radius: 6px;
  background: white;
}

.timelineSenseClusters {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
  gap: 12px;
  margin-top: 12px;
}

.timelineSenseCluster {
  display: grid;
  gap: 8px;
  padding: 12px;
  border: 1px solid var(--line);
  border-radius: 6px;
  background: white;
}

.senseInventory {
  margin-top: 16px;
  padding: 14px;
  border: 1px solid var(--line);
  border-radius: 6px;
  background: #fafafa;
}

.senseInventory h4 {
  margin: 0 0 10px;
  color: var(--accent-strong);
  font-size: 13px;
  text-transform: uppercase;
  letter-spacing: 0.04em;
}

.senseInventoryIntro {
  display: grid;
  gap: 6px;
  margin-bottom: 12px;
}

.senseInventoryIntro p {
  margin: 0;
  color: var(--muted);
  font-size: 13px;
}

.inventoryPairs {
  display: grid;
  gap: 12px;
}

.inventoryPair {
  display: grid;
  grid-template-columns: minmax(0, 1fr) 96px minmax(0, 1fr);
  gap: 12px;
  align-items: stretch;
}
.inventoryPair > .inventoryCommunityBaseline { grid-column: 1; }
.inventoryPair > .inventoryRelation { grid-column: 2; }
.inventoryPair > .inventoryCommunityCurrent { grid-column: 3; }

.inventoryCommunity {
  display: grid;
  gap: 8px;
  padding: 12px;
  border: 1px solid var(--line);
  border-radius: 6px;
  background: white;
}

.inventoryCommunityHeader {
  display: flex;
  justify-content: space-between;
  gap: 12px;
  align-items: baseline;
}

.inventoryCommunityLabel {
  font-size: 14px;
}

.inventoryCommunitySize,
.inventoryShare {
  color: var(--muted);
  font-size: 12px;
}

.inventoryBar {
  overflow: hidden;
  height: 10px;
  border-radius: 999px;
  background: var(--baseline-soft);
}

.inventoryBar span {
  display: block;
  height: 100%;
  border-radius: 999px;
}

.inventoryBarBaseline span {
  background: var(--baseline);
}

.inventoryBarCurrent {
  background: var(--current-soft);
}

.inventoryBarCurrent span {
  background: var(--current);
}

.inventoryRelation {
  display: grid;
  align-content: center;
  justify-items: center;
  gap: 4px;
  color: var(--muted);
  font-size: 12px;
}

.inventoryRelation strong {
  color: var(--accent-strong);
  font-size: 16px;
}

.inventoryExamples {
  margin: 0;
  padding-left: 18px;
  color: var(--ink);
  font-size: 12px;
}

.inventoryExamples li + li {
  margin-top: 4px;
}

.inventoryCommunityEmpty,
.inventoryEmpty {
  display: none;
}

.target {
  margin: 0 0 18px;
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 8px;
  box-shadow: 0 1px 2px rgba(31, 35, 40, 0.06);
}

.target > summary {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 14px 18px;
  cursor: pointer;
}

.target > summary::-webkit-details-marker {
  display: none;
}

.target > summary::before {
  content: "▸";
  color: var(--muted);
  font-size: 14px;
}

.target[open] > summary::before {
  content: "▾";
}

.target > summary h2 {
  margin: 0;
  font-size: 25px;
}

.targetSummaryMeta {
  margin-left: auto;
  color: var(--muted);
  font-size: 12px;
  text-transform: uppercase;
  letter-spacing: 0.04em;
}

.target .period:first-of-type {
  margin-top: 0;
}

.period {
  margin: 0 0 18px;
  padding: 18px;
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 8px;
  box-shadow: 0 1px 2px rgba(31, 35, 40, 0.06);
}

.periodHeader {
  display: grid;
  grid-template-columns: minmax(0, 1fr) minmax(160px, 220px) 180px;
  gap: 18px;
  align-items: center;
  margin-bottom: 14px;
}

.periodCompare {
  display: grid;
  grid-template-columns: minmax(0, 1fr) auto minmax(0, 1fr);
  gap: 12px;
  align-items: center;
}

.periodSide {
  display: grid;
  gap: 2px;
}

.periodSide span,
.barScale {
  color: var(--muted);
  font-size: 12px;
  text-transform: uppercase;
  letter-spacing: 0.04em;
}

.periodSide strong {
  font-size: 18px;
}

.baselineSide {
  text-align: right;
}

.periodVs {
  color: var(--muted);
  font-weight: 700;
}

.driftBadge {
  color: var(--accent-strong);
  font-weight: 700;
}

.periodMetrics {
  display: grid;
  gap: 8px;
}

.periodStats {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}

.periodStat {
  display: inline-flex;
  gap: 6px;
  align-items: baseline;
  padding: 4px 8px;
  border: 1px solid var(--line);
  border-radius: 999px;
  color: var(--muted);
  font-size: 12px;
  white-space: nowrap;
}

.periodStat strong {
  color: var(--ink);
  font-weight: 600;
}

.driftMeter {
  overflow: hidden;
  height: 12px;
  border-radius: 999px;
  background: var(--accent-soft);
}

.driftMeter span {
  display: block;
  height: 100%;
  border-radius: 999px;
  background: var(--accent);
}

.periodNote {
  margin: -8px 0 12px;
  color: var(--muted);
  font-size: 13px;
}

.snippetPanel {
  margin: 14px 0 18px;
  padding: 14px;
  border: 1px solid var(--line);
  border-radius: 6px;
  background: #f8fafc;
}

.snippetPanel h4 {
  margin: 0 0 10px;
  color: var(--accent-strong);
  font-size: 13px;
  text-transform: uppercase;
  letter-spacing: 0.04em;
}

.snippetSides {
  display: grid;
  grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
  gap: 18px;
}

.snippetSide h5 {
  margin: 0 0 8px;
  color: var(--muted);
  font-size: 12px;
  text-transform: uppercase;
  letter-spacing: 0.04em;
}

.baselineSnippetSide h5 {
  color: var(--baseline);
}

.currentSnippetSide h5 {
  color: var(--accent-strong);
}

.snippetItem + .snippetItem {
  margin-top: 10px;
  padding-top: 10px;
  border-top: 1px solid var(--line);
}

.snippetMeta {
  color: var(--muted);
  font-size: 12px;
  margin-bottom: 4px;
}

.snippetItem blockquote {
  margin: 0;
  color: var(--ink);
  font-size: 15px;
}

 .emptySide {
  margin: 0;
  color: var(--muted);
  font-size: 13px;
}

@media print {
  body {
    background: white;
  }

  .period {
    break-inside: avoid;
    box-shadow: none;
  }
}

@media (max-width: 780px) {
  .page {
    width: min(100% - 28px, 1180px);
  }

  .periodHeader,
  .snippetSides {
    grid-template-columns: 1fr;
  }

  .periodCompare {
    grid-template-columns: 1fr;
  }

  .inventoryPair {
    grid-template-columns: 1fr;
  }

  .baselineSide {
    text-align: left;
  }

  .periodVs {
    display: none;
  }

  .inventoryRelation {
    justify-items: start;
  }

}
"""
