"""Dash-based interactive explorer for manual concept period comparison."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pandas as pd

from tracecc.db import connect
from tracecc.explorer_data import (
    ManualSenseAnalysis,
    analyze_manual_selection,
    concept_multiscale_scores,
    concept_timeline,
    search_terms,
    smooth_series,
)
from tracecc.visualize import _normalize_display_weighted_score


def run_explorer(
    db: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8050,
    debug: bool = False,
) -> None:
    """Launch the interactive Dash explorer."""
    try:
        import plotly.graph_objects as go
        from dash import (
            Dash,
            Input,
            Output,
            State,
            callback_context,
            dash_table,
            dcc,
            html,
            no_update,
        )
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "The explorer UI requires dash and plotly. Install project dependencies first."
        ) from error

    explorer = Dash(__name__)
    explorer.title = "TRACE Explorer"

    def _option_list(query: str = "") -> list[dict[str, str]]:
        connection = connect(db)
        try:
            return search_terms(connection, query=query, limit=50)
        finally:
            connection.close()

    def _term_status_text(query: str = "") -> str:
        options = _option_list(query)
        if options:
            return ""
        if query.strip():
            return f"No terms matched {query!r}."
        return "No terms are available in this database yet."

    explorer.layout = html.Div(
        className="explorerPage",
        children=[
            dcc.Store(id="brush-store"),
            html.H1("TRACE Sense Explorer"),
            html.P(
                "Select a term, brush the timeline to add multiple baseline/current ranges, "
                "then compare clustered senses and representative snippets."
            ),
            html.Div(
                className="controlRow",
                children=[
                    dcc.Dropdown(
                        id="concept-dropdown",
                        options=_option_list(),
                        placeholder="Type a term or concept id",
                        clearable=True,
                    ),
                    dcc.RadioItems(
                        id="active-side",
                        options=[
                            {"label": "Baseline", "value": "baseline"},
                            {"label": "Current", "value": "current"},
                        ],
                        value="current",
                        inline=True,
                    ),
                    html.Button("Add brushed range", id="add-range", n_clicks=0),
                    html.Button("Clear baseline", id="clear-baseline", n_clicks=0),
                    html.Button("Clear current", id="clear-current", n_clicks=0),
                    html.Button("Analyze", id="analyze", n_clicks=0, className="primaryButton"),
                ],
            ),
            html.Div(id="term-status", className="statusLine"),
            html.Div(id="brush-preview", className="statusLine"),
            dcc.Graph(id="timeline-graph", config={"displayModeBar": True}),
            html.Div(
                className="tableRow",
                children=[
                    html.Div(
                        className="tablePanel",
                        children=[
                            html.H3("Baseline ranges"),
                            dash_table.DataTable(
                                id="baseline-table",
                                columns=[
                                    {"name": "Start date", "id": "start_date"},
                                    {"name": "End date", "id": "end_date"},
                                ],
                                data=[],
                                editable=True,
                                row_deletable=True,
                            ),
                        ],
                    ),
                    html.Div(
                        className="tablePanel",
                        children=[
                            html.H3("Current ranges"),
                            dash_table.DataTable(
                                id="current-table",
                                columns=[
                                    {"name": "Start date", "id": "start_date"},
                                    {"name": "End date", "id": "end_date"},
                                ],
                                data=[],
                                editable=True,
                                row_deletable=True,
                            ),
                        ],
                    ),
                ],
            ),
            html.Div(id="error-message", className="errorBox"),
            html.Div(id="analysis-summary"),
            html.Div(id="community-results", className="communityGrid"),
            html.Div(id="snippet-results", className="snippetGrid"),
        ],
    )

    @explorer.callback(
        Output("concept-dropdown", "options"),
        Input("concept-dropdown", "search_value"),
    )
    def update_term_options(search_value: str | None) -> list[dict[str, str]]:
        return _option_list(search_value or "")

    @explorer.callback(
        Output("term-status", "children"),
        Input("concept-dropdown", "search_value"),
    )
    def update_term_status(search_value: str | None) -> str:
        return _term_status_text(search_value or "")

    @explorer.callback(
        Output("timeline-graph", "figure"),
        Input("concept-dropdown", "value"),
    )
    def update_timeline(concept_id: str | None) -> Any:
        fig = go.Figure()
        fig.update_layout(
            template="plotly_white",
            dragmode="select",
            margin={"l": 40, "r": 20, "t": 30, "b": 40},
            xaxis_title="Date",
            yaxis_title="Occurrences",
            yaxis2={
                "title": "Drift score / scaled weighted",
                "overlaying": "y",
                "side": "right",
                "showgrid": False,
                "rangemode": "tozero",
            },
            legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0.0},
        )
        if not concept_id:
            fig.update_layout(title="Select a term to load its timeline")
            return fig
        connection = connect(db)
        try:
            frame = concept_timeline(connection, concept_id=concept_id)
            scores = concept_multiscale_scores(connection, concept_id=concept_id)
        finally:
            connection.close()
        if frame.empty:
            fig.update_layout(title=f"No occurrences for {concept_id}")
            return fig
        fig.add_trace(
            go.Bar(
                x=frame["day"],
                y=frame["occurrence_count"],
                marker_color="#1f77b4",
                name="occurrences",
                hovertemplate="%{x|%Y-%m-%d}<br>%{y} occurrences<extra></extra>",
            )
        )
        if not scores.empty:
            scales = sorted(
                scale for scale in scores["scale"].fillna("").astype(str).unique() if scale
            )
            if scales:
                colors = {
                    "30D": "#2563eb",
                    "6M": "#f97316",
                    "2Y": "#10b981",
                }
                for scale in scales:
                    scale_frame = cast(
                        pd.DataFrame,
                        scores[scores["scale"].astype(str).eq(scale)].sort_values("timeline_x"),
                    )
                    weighted = cast(pd.Series, scale_frame.get("weighted_score", scale_frame["score"]))
                    weighted_scaled = _normalize_display_weighted_score(weighted)
                    fig.add_trace(
                        go.Scatter(
                            x=scale_frame["timeline_x"],
                            y=smooth_series(weighted_scaled),
                            mode="lines",
                            name=f"{scale} weighted (scaled)",
                            yaxis="y2",
                            line={"color": colors.get(scale, "#64748b"), "width": 2.4},
                            opacity=0.78,
                            hovertemplate=(
                                "%{x|%Y-%m-%d}<br>"
                                f"{scale} scaled weighted drift %{{y:.4f}}<extra></extra>"
                            ),
                        )
                    )
                    fig.add_trace(
                        go.Scatter(
                            x=scale_frame["timeline_x"],
                            y=smooth_series(cast(pd.Series, scale_frame["score"])),
                            mode="lines",
                            name=f"{scale} raw",
                            yaxis="y2",
                            line={
                                "color": colors.get(scale, "#64748b"),
                                "width": 1.4,
                                "dash": "dash",
                            },
                            opacity=0.4,
                            hovertemplate=(
                                "%{x|%Y-%m-%d}<br>"
                                f"{scale} raw drift %{{y:.4f}}<extra></extra>"
                            ),
                        )
                    )
            else:
                support_values = sorted(int(value) for value in scores["min_support"].unique())
                colors = [
                    "#111827",
                    "#3b82f6",
                    "#ef4444",
                    "#10b981",
                    "#8b5cf6",
                    "#f97316",
                    "#06b6d4",
                    "#ec4899",
                ]
                aggregate = (
                    scores.groupby("timeline_x", as_index=False)["score"]
                    .median()
                    .sort_values("timeline_x")
                )
                fig.add_trace(
                    go.Scatter(
                        x=aggregate["timeline_x"],
                        y=smooth_series(cast(pd.Series, aggregate["score"])),
                        mode="lines",
                        name="overall drift",
                        yaxis="y2",
                        line={"color": colors[0], "width": 3},
                        opacity=0.82,
                        hovertemplate="%{x|%Y-%m-%d}<br>overall drift %{y:.4f}<extra></extra>",
                    )
                )
                for index, support in enumerate(support_values):
                    support_frame = cast(
                        pd.DataFrame,
                        scores[scores["min_support"].eq(support)].sort_values("timeline_x"),
                    )
                    fig.add_trace(
                        go.Scatter(
                            x=support_frame["timeline_x"],
                            y=smooth_series(cast(pd.Series, support_frame["score"])),
                            mode="lines",
                            name=f"support {support}",
                            yaxis="y2",
                            line={
                                "color": colors[(index + 1) % len(colors)],
                                "width": 1.8,
                            },
                            opacity=0.45,
                            hovertemplate=(
                                "%{x|%Y-%m-%d}<br>"
                                f"support {support} drift %{{y:.4f}}<extra></extra>"
                            ),
                        )
                    )
        fig.update_layout(title=f"Occurrence timeline: {concept_id}")
        return fig

    @explorer.callback(
        Output("brush-store", "data"),
        Output("brush-preview", "children"),
        Input("timeline-graph", "selectedData"),
    )
    def capture_brush(selected_data: dict[str, object] | None) -> tuple[dict[str, str] | None, str]:
        if not selected_data or "points" not in selected_data:
            return None, "Brush the timeline to stage one date range."
        points = cast(list[dict[str, object]], selected_data["points"])
        if not points:
            return None, "Brush the timeline to stage one date range."
        dates = sorted(pd.to_datetime(point["x"]).normalize() for point in points)
        start = cast(pd.Timestamp, dates[0])
        end = cast(pd.Timestamp, dates[-1])
        data = {"start_date": start.strftime("%Y-%m-%d"), "end_date": end.strftime("%Y-%m-%d")}
        return data, f"Staged range: {data['start_date']} to {data['end_date']}"

    @explorer.callback(
        Output("baseline-table", "data"),
        Output("current-table", "data"),
        Input("add-range", "n_clicks"),
        Input("clear-baseline", "n_clicks"),
        Input("clear-current", "n_clicks"),
        State("active-side", "value"),
        State("brush-store", "data"),
        State("baseline-table", "data"),
        State("current-table", "data"),
        prevent_initial_call=True,
    )
    def update_tables(
        _add_clicks: int,
        _clear_baseline: int,
        _clear_current: int,
        active_side: str,
        brush_data: dict[str, str] | None,
        baseline_data: list[dict[str, str]] | None,
        current_data: list[dict[str, str]] | None,
    ) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
        baseline_rows = list(baseline_data or [])
        current_rows = list(current_data or [])
        trigger = callback_context.triggered_id
        if trigger == "clear-baseline":
            return [], current_rows
        if trigger == "clear-current":
            return baseline_rows, []
        if trigger != "add-range" or brush_data is None:
            return baseline_rows, current_rows
        row = {"start_date": brush_data["start_date"], "end_date": brush_data["end_date"]}
        if active_side == "baseline":
            baseline_rows.append(row)
        else:
            current_rows.append(row)
        return baseline_rows, current_rows

    @explorer.callback(
        Output("error-message", "children"),
        Output("analysis-summary", "children"),
        Output("community-results", "children"),
        Output("snippet-results", "children"),
        Input("analyze", "n_clicks"),
        State("concept-dropdown", "value"),
        State("baseline-table", "data"),
        State("current-table", "data"),
        prevent_initial_call=True,
    )
    def analyze(
        _clicks: int,
        concept_id: str | None,
        baseline_data: list[dict[str, object]] | None,
        current_data: list[dict[str, object]] | None,
    ) -> tuple[str, Any, Any, Any]:
        if not concept_id:
            return "Select a term first.", no_update, no_update, no_update
        connection = connect(db)
        try:
            result = analyze_manual_selection(
                connection,
                concept_id=concept_id,
                baseline_periods=cast(list[dict[str, object]] | None, baseline_data),
                current_periods=cast(list[dict[str, object]] | None, current_data),
            )
        except ValueError as error:
            connection.close()
            return str(error), [], [], []
        finally:
            if connection is not None:
                connection.close()
        return "", _summary_block(result), _community_cards(result), _snippet_panels(result)

    explorer.index_string = _index_html()
    explorer.run(host=host, port=port, debug=debug)


def _summary_block(result: ManualSenseAnalysis) -> Any:
    from dash import html

    return [
        html.Div(
            className="summaryRow",
            children=[
                _metric("Baseline intervals", str(len(result.baseline.intervals))),
                _metric("Current intervals", str(len(result.current.intervals))),
                _metric("Baseline occurrences", str(result.baseline.occurrence_count)),
                _metric("Current occurrences", str(result.current.occurrence_count)),
                _metric("Balanced sample", str(result.current.sampled_count)),
                _metric("Mutual k", str(result.realized_mutual_k)),
                _metric("Graph density", f"{result.graph_density:.3f}"),
            ],
        )
    ]


def _community_cards(result: ManualSenseAnalysis) -> list[Any]:
    from dash import html

    if not result.communities:
        return [html.P("No communities were detected for the selected ranges.")]
    cards: list[Any] = []
    for community in result.communities:
        cards.append(
            html.Div(
                className="communityCard",
                children=[
                    html.Div(
                        className="communityHeader",
                        children=[
                            html.Strong(community.label),
                            html.Span(
                                f"baseline {community.baseline_size} / "
                                f"current {community.current_size}"
                            ),
                        ],
                    ),
                    html.Div(
                        className="communityColumns",
                        children=[
                            html.Div(
                                children=[
                                    html.H4(f"Baseline {community.baseline_share * 100:.1f}%"),
                                    html.Ul(
                                        [
                                            html.Li(example.replace("\x01", ""))
                                            for example in community.baseline_examples
                                        ]
                                        or [html.Li("No examples")],
                                    ),
                                ]
                            ),
                            html.Div(
                                children=[
                                    html.H4(f"Current {community.current_share * 100:.1f}%"),
                                    html.Ul(
                                        [
                                            html.Li(example.replace("\x01", ""))
                                            for example in community.current_examples
                                        ]
                                        or [html.Li("No examples")],
                                    ),
                                ]
                            ),
                        ],
                    ),
                ],
            )
        )
    return cards


def _snippet_panels(result: ManualSenseAnalysis) -> list[Any]:
    from dash import html

    if result.snippets.empty:
        return [html.P("No representative snippets were available.")]
    panels: list[Any] = []
    for side in ["baseline", "current"]:
        frame = cast(pd.DataFrame, result.snippets[result.snippets["side"] == side]).copy()
        panels.append(
            html.Div(
                className="snippetPanel",
                children=[
                    html.H3(f"{side.capitalize()} snippets"),
                    html.Ul(
                        [
                            html.Li(
                                f"{row['rank']}. "
                                f"{pd.Timestamp(row['timestamp']).strftime('%Y-%m-%d')} "
                                f"[{float(row['contribution_score']):.3f}] {row['snippet']}"
                            )
                            for _index, row in frame.iterrows()
                        ]
                    ),
                ],
            )
        )
    return panels


def _metric(label: str, value: str) -> Any:
    from dash import html

    return html.Div(
        className="metricCard",
        children=[html.Div(label, className="metricLabel"), html.Strong(value)],
    )


def _index_html() -> str:
    styles = "\n".join(
        [
            'body { font-family: "IBM Plex Sans", "Segoe UI", sans-serif; margin: 0; '
            "background: linear-gradient(180deg, #f4efe7, #fcfbf8); color: #17202a; }",
            ".explorerPage { max-width: 1380px; margin: 0 auto; padding: 24px; }",
            ".controlRow { display: grid; grid-template-columns: minmax(320px, 1.7fr) "
            "repeat(5, auto); gap: 12px; align-items: center; margin-bottom: 16px; }",
            ".tableRow, .communityGrid, .snippetGrid, .summaryRow { display: grid; gap: 16px; }",
            ".tableRow { grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); "
            "margin: 18px 0; }",
            ".tablePanel, .communityCard, .snippetPanel, .metricCard { "
            "background: rgba(255, 255, 255, 0.92); border: 1px solid #ded6ca; "
            "border-radius: 16px; box-shadow: 0 10px 30px rgba(23, 32, 42, 0.06); }",
            ".tablePanel, .snippetPanel, .communityCard { padding: 16px; }",
            ".summaryRow { grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); "
            "margin: 18px 0; }",
            ".metricCard { padding: 14px 16px; }",
            ".metricLabel { color: #6b7280; font-size: 0.9rem; margin-bottom: 6px; }",
            ".communityGrid { grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); "
            "margin-top: 12px; }",
            ".communityColumns { display: grid; grid-template-columns: repeat(2, 1fr); "
            "gap: 14px; }",
            ".communityHeader { display: flex; justify-content: space-between; "
            "align-items: baseline; margin-bottom: 8px; }",
            ".snippetGrid { grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); "
            "margin: 18px 0 40px; }",
            ".statusLine { margin: 8px 0 12px; color: #6b7280; }",
            ".errorBox { color: #9f1239; font-weight: 600; margin-top: 8px; min-height: 1.4em; }",
            ".primaryButton { background: #0f766e; color: white; border: 0; }",
            "button { border-radius: 999px; border: 1px solid #d1d5db; background: white; "
            "padding: 10px 14px; cursor: pointer; }",
            "ul { padding-left: 18px; margin-bottom: 0; }",
            "@media (max-width: 960px) { .controlRow { grid-template-columns: 1fr; } "
            ".communityColumns { grid-template-columns: 1fr; } }",
        ]
    )
    return "\n".join(
        [
            "<!DOCTYPE html>",
            "<html>",
            "    <head>",
            "        {%metas%}",
            "        <title>{%title%}</title>",
            "        {%favicon%}",
            "        {%css%}",
            "        <style>",
            styles,
            "        </style>",
            "    </head>",
            "    <body>",
            "        {%app_entry%}",
            "        <footer>",
            "            {%config%}",
            "            {%scripts%}",
            "            {%renderer%}",
            "        </footer>",
            "    </body>",
            "</html>",
        ]
    )
