"""Visualization helpers for drift score reports."""

from __future__ import annotations

import base64
import html
from io import BytesIO
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from tracecc.inventory import SenseInventory, build_sense_inventory, render_sense_inventory_html
from tracecc.reports import load_scores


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
    periods: pd.DataFrame | None = None,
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
    _draw_timeline(axis, frame, periods=periods)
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
) -> Path:
    """Write a self-contained HTML report for presenting representative snippets."""
    if top_periods <= 0:
        raise ValueError("top_periods must be positive")
    if top_snippets <= 0:
        raise ValueError("top_snippets must be positive")

    frame = load_snippets(input_path)
    if concept_id is not None:
        concept_values = cast(pd.Series, frame["concept_id"])
        frame = cast(pd.DataFrame, frame[concept_values == concept_id])
        if frame.empty:
            raise ValueError(f"no snippets found for concept_id {concept_id!r}")
    if frame.empty:
        raise ValueError("snippet report is empty")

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
                inventory_connection=inventory_connection,
            ),
            encoding="utf-8",
        )
    finally:
        if inventory_connection is not None:
            inventory_connection.close()
    return output_path


def snippet_report_html(
    frame: pd.DataFrame,
    *,
    title: str,
    top_periods: int,
    timeline_scores: Path | None = None,
    top_snippets: int = 5,
    inventory_connection: Any | None = None,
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
        "drift_score",
        "score",
        "anchor_start",
        "anchor_end",
        "evidence_start",
        "evidence_end",
        "support_start",
        "support_end",
        "comparison_anchor_start",
        "comparison_anchor_end",
        "evidence_mode",
        "source_window_count",
        "source_score_max",
        "source_score_median",
    ]
    period_columns.extend(column for column in optional_period_columns if column in frame.columns)
    period_frame = cast(pd.DataFrame, frame.loc[:, period_columns])
    periods = period_frame.drop_duplicates()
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
    )
    concept_order = sorted(
        selected_periods_by_concept,
        key=lambda concept: (
            _as_timestamp(selected_periods_by_concept[concept]["window_start"].min()),
            concept,
        ),
    )
    timeline_frames = _timeline_frames(timeline_scores, concept_order)
    for concept in concept_order:
        concept_periods = selected_periods_by_concept[concept]
        period_cards = []
        for _, period in concept_periods.iterrows():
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
                    '<section class="target">',
                    f"<h2>{html.escape(concept)}</h2>",
                    *period_cards,
                    "</section>",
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
) -> dict[str, pd.DataFrame]:
    """Select strongest snippet periods per concept and order each concept timeline by time."""
    selected: dict[str, pd.DataFrame] = {}
    concepts = sorted(str(value) for value in periods["concept_id"].unique())
    for concept in concepts:
        concept_periods = cast(pd.DataFrame, periods[periods["concept_id"] == concept])
        if score_column is not None:
            concept_periods = cast(
                pd.DataFrame,
                cast(Any, concept_periods).sort_values(score_column, ascending=False),
            )
        selected[concept] = concept_periods.head(top_periods).sort_values("window_start")
    return selected


def _period_inventory_html(
    connection: Any | None,
    period: pd.Series,
) -> tuple[str, SenseInventory | None]:
    if connection is None:
        return "", None
    inventory = build_sense_inventory(connection, period)
    return render_sense_inventory_html(inventory), inventory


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
        ).sort_values("window_start")
        for concept in concept_order
    }


def _period_timeline_html(
    timeline_frame: pd.DataFrame | None,
    *,
    concept: str,
    period: pd.Series,
) -> str:
    if timeline_frame is None or timeline_frame.empty:
        return ""
    period_frame = pd.DataFrame([period.to_dict()])
    image = _timeline_data_uri(timeline_frame, concept=concept, periods=period_frame)
    return "\n".join(
        [
            '<div class="periodTimeline">',
            '<div class="periodTimelineHeader">',
            "<span>timeline</span>",
            "<strong>red baseline, blue current</strong>",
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
) -> str:
    _configure_matplotlib_cache()
    import matplotlib.pyplot as plt

    fig, axis = plt.subplots(figsize=(14, 4.8))
    _draw_timeline(axis, frame, periods=periods)
    _format_timeline_xaxis(axis, frame)
    axis.set_ylabel("Drift score")
    axis.set_xlabel("Window start")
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
) -> None:
    if periods is not None:
        for _, period in periods.iterrows():
            axis.axvspan(
                _as_timestamp(period["comparison_start"]),
                _as_timestamp(period["comparison_end"]),
                color="#dc2626",
                alpha=0.16,
                linewidth=0,
            )
            axis.axvspan(
                _as_timestamp(period["window_start"]),
                _as_timestamp(period["window_end"]),
                color="#2563eb",
                alpha=0.14,
                linewidth=0,
            )
    axis.plot(frame["window_start"], frame["score"], marker="o", linewidth=1.5, color="#111827")


def _format_timeline_xaxis(axis: Any, frame: pd.DataFrame) -> None:
    if frame.empty:
        return
    dates = pd.to_datetime(frame["window_start"])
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
    timeline_html = _period_timeline_html(timeline_frame, concept=concept, period=period)
    snippet_html = _period_snippet_html(
        frame,
        concept=concept,
        window_start=window_start,
        window_end=window_end,
        comparison_start=comparison_start,
        comparison_end=comparison_end,
        top=top_snippets,
    )
    period_note = _period_anchor_note(period)
    score_html = (
        f'<div class="driftBadge">drift {drift_score:.3f}</div>'
        if score_column is not None
        else '<div class="driftBadge">evidence</div>'
    )
    return "\n".join(
        [
            '<article class="period">',
            '<div class="periodHeader">',
            '<div class="periodCompare">',
            '<div class="periodSide baselineSide">',
            "<span>baseline</span>",
            f"<strong>{_format_date(comparison_start)} to {_format_date(comparison_end)}</strong>",
            "</div>",
            '<div class="periodVs">vs</div>',
            '<div class="periodSide currentSide">',
            "<span>current</span>",
            f"<strong>{_format_date(window_start)} to {_format_date(window_end)}</strong>",
            "</div>",
            "</div>",
            score_html,
            f'<div class="driftMeter"><span style="width: {drift_width:.1f}%"></span></div>',
            "</div>",
            period_note,
            timeline_html,
            snippet_html,
            inventory_html,
            "</article>",
        ]
    )


def _period_snippet_html(
    snippet_frame: pd.DataFrame | None,
    *,
    concept: str,
    window_start: pd.Timestamp,
    window_end: pd.Timestamp,
    comparison_start: pd.Timestamp,
    comparison_end: pd.Timestamp,
    top: int,
) -> str:
    if snippet_frame is None or snippet_frame.empty:
        return ""
    mask = (
        (snippet_frame["concept_id"] == concept)
        & (snippet_frame["window_start"] == window_start)
        & (snippet_frame["window_end"] == window_end)
        & (snippet_frame["comparison_start"] == comparison_start)
        & (snippet_frame["comparison_end"] == comparison_end)
    )
    rows = cast(pd.DataFrame, snippet_frame[mask]).sort_values("rank")
    if rows.empty:
        return ""
    baseline_rows = cast(pd.DataFrame, rows[rows["side"].astype(str).eq("baseline")]).head(top)
    current_rows = cast(pd.DataFrame, rows[rows["side"].astype(str).eq("current")]).head(top)
    baseline_snippets = [_snippet_item(row) for _, row in baseline_rows.iterrows()]
    current_snippets = [_snippet_item(row) for _, row in current_rows.iterrows()]
    return "\n".join(
        [
            '<section class="snippetPanel">',
            "<h4>Representative evidence snippets</h4>",
            '<div class="snippetSides">',
            '<div class="snippetSide baselineSnippetSide">',
            "<h5>Baseline examples</h5>",
            *(baseline_snippets or ['<p class="emptySide">No baseline snippets.</p>']),
            "</div>",
            '<div class="snippetSide currentSnippetSide">',
            "<h5>Current examples</h5>",
            *(current_snippets or ['<p class="emptySide">No current snippets.</p>']),
            "</div>",
            "</div>",
            "</section>",
        ]
    )


def _snippet_item(row: pd.Series) -> str:
    timestamp = _as_timestamp(row["timestamp"])
    term = html.escape(str(row["term"]))
    snippet = html.escape(str(row["snippet"]))
    score = _float_cell(row, "contribution_score")
    return "\n".join(
        [
            '<div class="snippetItem">',
            (
                '<div class="snippetMeta">'
                f"{_format_date(timestamp)} · {term} · score {score:.3f}"
                "</div>"
            ),
            f"<blockquote>{snippet}</blockquote>",
            "</div>",
        ]
    )


def _period_anchor_note(period: pd.Series) -> str:
    if "anchor_start" not in period.index or "evidence_start" not in period.index:
        return ""
    required = ["anchor_start", "anchor_end", "evidence_start", "evidence_end"]
    if any(not _has_timestamp_value(period, column) for column in required):
        return ""
    anchor_start = _as_timestamp(period["anchor_start"])
    anchor_end = _as_timestamp(period["anchor_end"])
    evidence_start = _as_timestamp(period["evidence_start"])
    evidence_end = _as_timestamp(period["evidence_end"])
    parts = [
        f"timeline anchors {_format_date(anchor_start)} to {_format_date(anchor_end)}",
        f"evidence {_format_date(evidence_start)} to {_format_date(evidence_end)}",
    ]
    if _has_timestamp_value(period, "support_start") and _has_timestamp_value(
        period,
        "support_end",
    ):
        support_start = _as_timestamp(period["support_start"])
        support_end = _as_timestamp(period["support_end"])
        parts.append(
            f"support coverage {_format_date(support_start)} to {_format_date(support_end)}"
        )
    if "evidence_mode" in period.index and not pd.isna(period["evidence_mode"]):
        parts.append(f"mode {html.escape(str(period['evidence_mode']))}")
    return f'<p class="periodNote">{"; ".join(parts)}</p>'


def _period_score_column(periods: pd.DataFrame) -> str | None:
    for column in ["source_score_max", "drift_score", "score"]:
        if column in periods.columns and cast(pd.Series, periods[column]).notna().any():
            return column
    return None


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
    """Keep matplotlib cache writes inside /tmp when the user config dir is read-only."""
    import os

    os.environ.setdefault("MPLCONFIGDIR", "/tmp")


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

.target {
  margin: 0 0 34px;
}

h2 {
  margin: 0 0 14px;
  font-size: 25px;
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
  grid-template-columns: 1fr 90px 180px;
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

  .baselineSide {
    text-align: left;
  }

  .periodVs {
    display: none;
  }

}
"""
