"""Visualization helpers for drift score reports."""

from __future__ import annotations

import base64
import html
from io import BytesIO
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd


def load_scores(path: Path) -> pd.DataFrame:
    """Load a drift score CSV or Parquet report."""
    scores = pd.read_parquet(path) if path.suffix.lower() == ".parquet" else pd.read_csv(path)
    if "window_start" not in scores.columns:
        raise ValueError("score file must contain a window_start column")
    scores["window_start"] = pd.to_datetime(scores["window_start"])
    return scores


def load_collocates(path: Path) -> pd.DataFrame:
    """Load a collocate CSV or Parquet report."""
    frame = pd.read_parquet(path) if path.suffix.lower() == ".parquet" else pd.read_csv(path)
    required = {
        "concept_id",
        "window_start",
        "window_end",
        "comparison_start",
        "comparison_end",
        "drift_score",
        "collocate",
        "current_count",
        "baseline_count",
        "current_rate",
        "baseline_rate",
        "log_ratio",
        "keyness",
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"collocate file is missing columns: {', '.join(missing)}")
    for column in ["window_start", "window_end", "comparison_start", "comparison_end"]:
        frame[column] = pd.to_datetime(frame[column])
    return frame


def load_snippets(path: Path) -> pd.DataFrame:
    """Load representative snippet rows."""
    frame = pd.read_parquet(path) if path.suffix.lower() == ".parquet" else pd.read_csv(path)
    required = {
        "concept_id",
        "window_start",
        "window_end",
        "comparison_start",
        "comparison_end",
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


def write_collocate_report(
    input_path: Path,
    output_path: Path,
    *,
    concept_id: str | None = None,
    top_periods: int = 3,
    top_collocates: int = 12,
    title: str = "High-Drift Collocates",
    timeline_scores: Path | None = None,
    snippets: Path | None = None,
) -> Path:
    """Write a self-contained HTML report for presenting high-drift collocates."""
    if top_periods <= 0:
        raise ValueError("top_periods must be positive")
    if top_collocates <= 0:
        raise ValueError("top_collocates must be positive")

    frame = load_collocates(input_path)
    if concept_id is not None:
        concept_values = cast(pd.Series, frame["concept_id"])
        frame = cast(pd.DataFrame, frame[concept_values == concept_id])
        if frame.empty:
            raise ValueError(f"no collocates found for concept_id {concept_id!r}")
    if frame.empty:
        raise ValueError("collocate report is empty")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        collocate_report_html(
            frame,
            title=title,
            top_periods=top_periods,
            top_collocates=top_collocates,
            timeline_scores=timeline_scores,
            snippets=snippets,
        ),
        encoding="utf-8",
    )
    return output_path


def collocate_report_html(
    frame: pd.DataFrame,
    *,
    title: str,
    top_periods: int,
    top_collocates: int,
    timeline_scores: Path | None = None,
    snippets: Path | None = None,
) -> str:
    """Render collocate rows as presentation-friendly HTML."""
    period_columns = [
        "concept_id",
        "window_start",
        "window_end",
        "comparison_start",
        "comparison_end",
        "drift_score",
    ]
    period_frame = cast(pd.DataFrame, frame.loc[:, period_columns])
    periods = period_frame.drop_duplicates()
    periods = cast(
        pd.DataFrame,
        cast(Any, periods).sort_values(["concept_id", "drift_score"], ascending=[True, False]),
    )
    max_drift = float(cast(pd.Series, periods["drift_score"]).max())
    sections: list[str] = []
    selected_periods_by_concept = selected_collocate_periods_by_concept(
        periods,
        top_periods=top_periods,
    )
    concept_order = sorted(
        selected_periods_by_concept,
        key=lambda concept: (
            _as_timestamp(selected_periods_by_concept[concept]["window_start"].min()),
            concept,
        ),
    )
    timeline_frames = _timeline_frames(timeline_scores, concept_order)
    snippet_frame = load_snippets(snippets) if snippets is not None else None
    for concept in concept_order:
        concept_periods = selected_periods_by_concept[concept]
        period_cards = [
            _collocate_period_card(
                frame,
                period,
                max_drift,
                top_collocates,
                timeline_frame=timeline_frames.get(concept),
                snippet_frame=snippet_frame,
            )
            for _, period in concept_periods.iterrows()
        ]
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
            _COLLOCATE_REPORT_CSS,
            "</style>",
            "</head>",
            "<body>",
            '<main class="page">',
            '<header class="hero">',
            f"<h1>{html.escape(title)}</h1>",
            (
                f"<p>{len(concept_order)} targets, {len(periods)} high-drift periods, "
                f"{len(frame)} collocate rows.</p>"
            ),
            "</header>",
            '<section class="legend">',
            "<h2>How to Read This</h2>",
            (
                "<p>Each card compares two periods for one target word: the earlier baseline "
                "period on the left and the later high-drift period on the right. A bar points "
                "toward the period where the collocate is more common.</p>"
            ),
            (
                "<p><strong>key</strong> is signed log-likelihood keyness: larger absolute "
                "values mean a stronger period difference. <strong>current</strong> and "
                "<strong>baseline</strong> are raw context-token counts. <strong>log2</strong> "
                "is the log2 ratio of current rate to baseline rate after smoothing; positive "
                "values point right, negative values point left.</p>"
            ),
            (
                "<p>For sparse evidence periods, representative snippets are often more "
                "reliable than collocate bars. Snippet scores rank individual target "
                "occurrences by their RACE distance from the baseline period.</p>"
            ),
            "</section>",
            *sections,
            "</main>",
            "</body>",
            "</html>",
        ]
    )


def selected_collocate_periods_by_concept(
    periods: pd.DataFrame,
    *,
    top_periods: int,
) -> dict[str, pd.DataFrame]:
    """Select strongest periods per concept and order each concept timeline by time."""
    selected: dict[str, pd.DataFrame] = {}
    concepts = sorted(str(value) for value in periods["concept_id"].unique())
    for concept in concepts:
        concept_periods = cast(pd.DataFrame, periods[periods["concept_id"] == concept])
        selected[concept] = concept_periods.head(top_periods).sort_values("window_start")
    return selected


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


def _collocate_period_card(
    frame: pd.DataFrame,
    period: pd.Series,
    max_drift: float,
    top_collocates: int,
    *,
    timeline_frame: pd.DataFrame | None = None,
    snippet_frame: pd.DataFrame | None = None,
) -> str:
    concept = str(period["concept_id"])
    window_start = _as_timestamp(period["window_start"])
    window_end = _as_timestamp(period["window_end"])
    comparison_start = _as_timestamp(period["comparison_start"])
    comparison_end = _as_timestamp(period["comparison_end"])
    drift_score = _float_cell(period, "drift_score")

    baseline_rows, current_rows = _period_collocate_sides(
        frame,
        concept=concept,
        window_start=window_start,
        window_end=window_end,
        comparison_start=comparison_start,
        comparison_end=comparison_end,
        top=top_collocates,
    )
    max_keyness = max(
        _max_abs_keyness(baseline_rows),
        _max_abs_keyness(current_rows),
        1.0,
    )
    drift_width = 0.0 if max_drift <= 0 else min(100.0, (drift_score / max_drift) * 100.0)
    baseline_bars = [_side_collocate_bar(row, max_keyness) for _, row in baseline_rows.iterrows()]
    current_bars = [_side_collocate_bar(row, max_keyness) for _, row in current_rows.iterrows()]
    timeline_html = _period_timeline_html(timeline_frame, concept=concept, period=period)
    snippet_html = _period_snippet_html(
        snippet_frame,
        concept=concept,
        window_start=window_start,
        window_end=window_end,
        comparison_start=comparison_start,
        comparison_end=comparison_end,
    )
    collocate_html = ""
    if not snippet_html:
        collocate_html = "\n".join(
            [
                '<div class="sideBars">',
                '<section class="sidePanel baselinePanel">',
                "<h4>More common in baseline</h4>",
                *(
                    baseline_bars
                    or ['<p class="emptySide">No baseline-prominent collocates kept.</p>']
                ),
                "</section>",
                '<section class="sidePanel currentPanel">',
                "<h4>More common in current period</h4>",
                *(
                    current_bars
                    or ['<p class="emptySide">No current-prominent collocates kept.</p>']
                ),
                "</section>",
                "</div>",
            ]
        )
    period_note = _period_anchor_note(period)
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
            f'<div class="driftBadge">drift {drift_score:.3f}</div>',
            f'<div class="driftMeter"><span style="width: {drift_width:.1f}%"></span></div>',
            "</div>",
            period_note,
            timeline_html,
            snippet_html,
            collocate_html,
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
    baseline_rows = cast(pd.DataFrame, rows[rows["side"].astype(str).eq("baseline")])
    current_rows = cast(pd.DataFrame, rows[rows["side"].astype(str).eq("current")])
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
    anchor_start = _as_timestamp(period["anchor_start"])
    anchor_end = _as_timestamp(period["anchor_end"])
    evidence_start = _as_timestamp(period["evidence_start"])
    evidence_end = _as_timestamp(period["evidence_end"])
    parts = [
        f"timeline anchors {_format_date(anchor_start)} to {_format_date(anchor_end)}",
        f"evidence {_format_date(evidence_start)} to {_format_date(evidence_end)}",
    ]
    if "support_start" in period.index and not pd.isna(period["support_start"]):
        support_start = _as_timestamp(period["support_start"])
        support_end = _as_timestamp(period["support_end"])
        parts.append(
            f"support coverage {_format_date(support_start)} to {_format_date(support_end)}"
        )
    if "evidence_mode" in period.index and not pd.isna(period["evidence_mode"]):
        parts.append(f"mode {html.escape(str(period['evidence_mode']))}")
    return f'<p class="periodNote">{"; ".join(parts)}</p>'


def _period_collocate_sides(
    frame: pd.DataFrame,
    *,
    concept: str,
    window_start: pd.Timestamp,
    window_end: pd.Timestamp,
    comparison_start: pd.Timestamp,
    comparison_end: pd.Timestamp,
    top: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    mask = (
        (frame["concept_id"] == concept)
        & (frame["window_start"] == window_start)
        & (frame["window_end"] == window_end)
        & (frame["comparison_start"] == comparison_start)
        & (frame["comparison_end"] == comparison_end)
    )
    rows = cast(pd.DataFrame, frame[mask]).copy()
    rows["abs_keyness"] = rows["keyness"].abs()
    baseline_rows = cast(pd.DataFrame, rows[rows["keyness"] < 0.0])
    current_rows = cast(pd.DataFrame, rows[rows["keyness"] > 0.0])
    baseline_rows = baseline_rows.sort_values("abs_keyness", ascending=False).head(top)
    current_rows = current_rows.sort_values("abs_keyness", ascending=False).head(top)
    return baseline_rows, current_rows


def _side_collocate_bar(row: pd.Series, max_keyness: float) -> str:
    keyness = _float_cell(row, "keyness")
    magnitude = abs(keyness)
    width = min(100.0, (magnitude / max_keyness) * 100.0)
    label = html.escape(str(row["collocate"]))
    current_count = _int_cell(row, "current_count")
    baseline_count = _int_cell(row, "baseline_count")
    log_ratio = _float_cell(row, "log_ratio")
    direction_class = "rightFill" if keyness >= 0 else "leftFill"
    side_class = "currentBar" if keyness >= 0 else "baselineBar"
    return "\n".join(
        [
            f'<div class="sideBar {side_class}">',
            '<div class="sideBarHeader">',
            f"<strong>{label}</strong>",
            f"<span>key {keyness:.1f}</span>",
            "</div>",
            '<div class="sideTrack">',
            f'<span class="barFill {direction_class}" style="width: {width:.1f}%"></span>',
            "</div>",
            (
                f'<div class="metrics">baseline {baseline_count} &middot; '
                f"current {current_count} &middot; log2 {log_ratio:.1f}</div>"
            ),
            "</div>",
        ]
    )


def _max_abs_keyness(rows: pd.DataFrame) -> float:
    if rows.empty:
        return 0.0
    return float(cast(pd.Series, rows["keyness"].abs()).max())


def _as_timestamp(value: object) -> pd.Timestamp:
    return cast(pd.Timestamp, pd.Timestamp(cast(Any, value)))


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


_COLLOCATE_REPORT_CSS = """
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

.driftMeter span,
.barFill {
  display: block;
  height: 100%;
  border-radius: 999px;
  background: var(--accent);
}

.sideBars {
  display: grid;
  grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
  gap: 18px;
}

.sidePanel {
  display: grid;
  align-content: start;
  gap: 10px;
  min-width: 0;
}

.sidePanel h4 {
  margin: 0;
  color: var(--muted);
  font-size: 13px;
  text-transform: uppercase;
  letter-spacing: 0.04em;
}

.baselinePanel h4 {
  color: var(--baseline);
}

.currentPanel h4 {
  color: var(--accent-strong);
}

.sideBar {
  display: grid;
  gap: 4px;
}

.sideBarHeader {
  display: grid;
  grid-template-columns: minmax(0, 1fr) auto;
  gap: 10px;
  align-items: baseline;
}

.sideBarHeader strong {
  overflow-wrap: anywhere;
}

.sideBarHeader span {
  color: var(--muted);
  font-size: 12px;
}

.sideTrack {
  overflow: hidden;
  height: 12px;
  border-radius: 999px;
  background: var(--accent-soft);
}

.baselineBar .sideTrack {
  background: var(--baseline-soft);
}

.baselineBar .barFill {
  margin-left: auto;
}

.leftFill {
  background: var(--baseline);
}

.rightFill {
  background: var(--accent);
}

.metrics {
  color: var(--muted);
  font-size: 13px;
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
  .sideBars {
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

  .metrics {
    font-size: 12px;
  }
}
"""
