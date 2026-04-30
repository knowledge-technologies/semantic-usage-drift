import os
from pathlib import Path
from typing import cast

import pandas as pd
import pytest

from tracecc.reports import load_scores
from tracecc.visualize import (
    _aggregate_timeline_series,
    _configure_matplotlib_cache,
    _draw_timeline,
    _materialize_period_rank_scores,
    _normalize_display_weighted_score,
    _period_score_column,
    _selected_period_count,
    _smooth_timeline_series,
    _timeline_x_values,
    _timeline_tick_label,
    heatmap_matrix,
    load_snippets,
    selected_snippet_periods_by_concept,
    write_snippet_report,
)


class _FakeSpine:
    def __init__(self) -> None:
        self.visible = True

    def set_visible(self, visible: bool) -> None:
        self.visible = visible


class _FakeAxis:
    def __init__(self) -> None:
        self.plot_count = 0
        self.legend_called = False
        self.plot_args: list[tuple[object, ...]] = []
        self.plot_kwargs: list[dict[str, object]] = []
        self.span_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []
        self.grid_calls: list[dict[str, object]] = []
        self.axis_below: bool | None = None
        self.spines = {"top": _FakeSpine(), "right": _FakeSpine()}

    def plot(self, *args: object, **kwargs: object) -> None:
        self.plot_count += 1
        self.plot_args.append(args)
        self.plot_kwargs.append(kwargs)

    def legend(self, *_args: object, **_kwargs: object) -> None:
        self.legend_called = True

    def axvspan(self, *args: object, **kwargs: object) -> None:
        self.span_calls.append((args, kwargs))

    def grid(self, **kwargs: object) -> None:
        self.grid_calls.append(kwargs)

    def set_axisbelow(self, value: bool) -> None:
        self.axis_below = value


def test_load_scores_reads_csv_dates(tmp_path: Path) -> None:
    path = tmp_path / "scores.csv"
    pd.DataFrame(
        [
            {
                "concept_id": "a",
                "window_start": "2020-01-01",
                "window_end": "2020-01-02",
                "comparison_start": "2019-12-30",
                "comparison_end": "2019-12-31",
                "score": 0.5,
                "right_count": 10,
            }
        ]
    ).to_csv(path, index=False)

    scores = load_scores(path)

    assert pd.api.types.is_datetime64_any_dtype(scores["window_start"])
    assert pd.api.types.is_datetime64_any_dtype(scores["comparison_start"])


def test_configure_matplotlib_cache_sets_headless_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MPLCONFIGDIR", raising=False)
    monkeypatch.delenv("MPLBACKEND", raising=False)

    _configure_matplotlib_cache()

    assert os.environ["MPLCONFIGDIR"] == "/tmp"
    assert os.environ["MPLBACKEND"] == "Agg"


def test_configure_matplotlib_cache_preserves_explicit_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MPLBACKEND", "module://custom.backend")

    _configure_matplotlib_cache()

    assert os.environ["MPLBACKEND"] == "Agg"


def test_heatmap_matrix_filters_support_and_orders_by_max_score() -> None:
    scores = pd.DataFrame(
        [
            {"concept_id": "a", "window_start": "2020-01-01", "score": 0.2, "right_count": 20},
            {"concept_id": "a", "window_start": "2020-01-02", "score": 0.8, "right_count": 20},
            {"concept_id": "b", "window_start": "2020-01-01", "score": 0.9, "right_count": 5},
            {"concept_id": "c", "window_start": "2020-01-01", "score": 0.4, "right_count": 30},
        ]
    )

    matrix = heatmap_matrix(scores, top=2, min_support=20)

    assert list(matrix.index) == ["a", "c"]
    assert matrix.loc["a"].max() == 0.8
    assert "b" not in matrix.index


def test_smooth_timeline_series_preserves_length_without_mutating_source() -> None:
    series = pd.Series([0.0, 3.0, 0.0, 3.0, 0.0], dtype=float)
    original = series.copy()

    smoothed = _smooth_timeline_series(series)

    assert len(smoothed) == len(series)
    assert series.equals(original)
    assert smoothed.iloc[1] < series.iloc[1]
    assert smoothed.iloc[2] > series.iloc[2]


def test_aggregate_timeline_series_uses_median_per_x_value() -> None:
    frame = pd.DataFrame(
        [
            {"window_start": "2020-01-01", "score": 0.1, "min_support": 10},
            {"window_start": "2020-01-01", "score": 0.7, "min_support": 20},
            {"window_start": "2020-01-02", "score": 0.2, "min_support": 10},
            {"window_start": "2020-01-02", "score": 0.8, "min_support": 20},
        ]
    )
    frame["window_start"] = pd.to_datetime(frame["window_start"])

    aggregated = _aggregate_timeline_series(frame)

    assert aggregated["score"].tolist() == pytest.approx([0.4, 0.5])


def test_draw_timeline_draws_aggregate_and_context_lines_for_support_scales() -> None:
    frame = pd.DataFrame(
        [
            {"window_start": "2020-01-01", "score": 0.2, "min_support": 10},
            {"window_start": "2020-01-02", "score": 0.3, "min_support": 10},
            {"window_start": "2020-01-01", "score": 0.4, "min_support": 20},
            {"window_start": "2020-01-02", "score": 0.5, "min_support": 20},
        ]
    )
    frame["window_start"] = pd.to_datetime(frame["window_start"])
    axis = _FakeAxis()

    _draw_timeline(axis, frame)

    assert axis.plot_count == 3
    assert axis.legend_called


def test_timeline_x_values_use_window_midpoint() -> None:
    frame = pd.DataFrame(
        [
            {
                "window_start": pd.Timestamp("2021-07-01"),
                "window_end": pd.Timestamp("2022-04-09"),
                "comparison_start": pd.Timestamp("2020-10-23"),
                "method": "prototype32_adjacent",
            }
        ]
    )

    anchors = _timeline_x_values(frame)

    assert anchors.iloc[0] == pd.Timestamp("2021-11-19 00:00:00")


def test_draw_timeline_uses_window_midpoints_for_x_axis() -> None:
    frame = pd.DataFrame(
        [
            {
                "window_start": "2020-01-01",
                "window_end": "2020-03-01",
                "comparison_start": "2020-02-01",
                "score": 0.2,
                "min_support": 10,
                "method": "prototype32_adjacent",
            },
            {
                "window_start": "2020-01-10",
                "window_end": "2020-03-10",
                "comparison_start": "2020-02-10",
                "score": 0.3,
                "min_support": 10,
                "method": "prototype32_adjacent",
            },
        ]
    )
    frame["window_start"] = pd.to_datetime(frame["window_start"])
    frame["comparison_start"] = pd.to_datetime(frame["comparison_start"])
    axis = _FakeAxis()

    _draw_timeline(axis, frame)

    plotted_x = pd.Series(axis.plot_args[0][0])
    assert plotted_x.tolist() == [
        pd.Timestamp("2020-01-31 00:00:00"),
        pd.Timestamp("2020-02-09 00:00:00"),
    ]


def test_draw_timeline_single_support_draws_smoothed_primary_line() -> None:
    frame = pd.DataFrame(
        [
            {"window_start": "2020-01-01", "score": 0.0},
            {"window_start": "2020-01-02", "score": 2.0},
            {"window_start": "2020-01-03", "score": 0.0},
        ]
    )
    frame["window_start"] = pd.to_datetime(frame["window_start"])
    axis = _FakeAxis()

    _draw_timeline(axis, frame)

    plotted_y = pd.Series(axis.plot_args[0][1], dtype=float)
    assert axis.plot_count == 1
    assert plotted_y.tolist() == [1.0, 2.0 / 3.0, 1.0]


def test_draw_timeline_highlights_selected_multiscale_period() -> None:
    frame = pd.DataFrame(
        [
            {
                "window_start": "2020-01-01",
                "window_end": "2020-01-15",
                "comparison_start": "2020-01-15",
                "comparison_end": "2020-01-29",
                "score": 0.2,
                "weighted_score": 0.4,
                "scale": "14D",
                "method": "prototype32_adjacent",
            },
            {
                "window_start": "2020-01-15",
                "window_end": "2020-01-29",
                "comparison_start": "2020-01-29",
                "comparison_end": "2020-02-12",
                "score": 0.3,
                "weighted_score": 0.5,
                "scale": "14D",
                "method": "prototype32_adjacent",
            },
            {
                "window_start": "2020-01-01",
                "window_end": "2020-01-31",
                "comparison_start": "2020-01-31",
                "comparison_end": "2020-03-01",
                "score": 0.1,
                "weighted_score": 0.2,
                "scale": "30D",
                "method": "prototype32_adjacent",
            },
            {
                "window_start": "2020-01-31",
                "window_end": "2020-03-01",
                "comparison_start": "2020-03-01",
                "comparison_end": "2020-03-31",
                "score": 0.15,
                "weighted_score": 0.25,
                "scale": "30D",
                "method": "prototype32_adjacent",
            },
        ]
    )
    for column in ["window_start", "window_end", "comparison_start", "comparison_end"]:
        frame[column] = pd.to_datetime(frame[column])
    periods = pd.DataFrame(
        [
            {
                "window_start": pd.Timestamp("2020-01-31"),
                "window_end": pd.Timestamp("2020-03-31"),
                "comparison_start": pd.Timestamp("2020-01-01"),
                "comparison_end": pd.Timestamp("2020-01-31"),
                "scale": "30D",
            }
        ]
    )
    axis = _FakeAxis()

    _draw_timeline(axis, frame, periods=periods)

    alphas_by_label = {
        str(kwargs["label"]): float(kwargs["alpha"])
        for kwargs in axis.plot_kwargs
        if "label" in kwargs and "alpha" in kwargs
    }
    assert alphas_by_label["30D weighted (scaled)"] > alphas_by_label["14D weighted (scaled)"]
    assert alphas_by_label["30D raw"] > alphas_by_label["14D raw"]


def test_normalize_display_weighted_score_scales_per_series_with_robust_cap() -> None:
    normalized = _normalize_display_weighted_score(pd.Series([1.0, 2.0, 100.0], dtype=float))

    assert normalized.iloc[0] > 0.0
    assert normalized.iloc[1] > normalized.iloc[0]
    assert normalized.iloc[2] == pytest.approx(1.0)
    assert float(normalized.max()) <= 1.0


def test_load_snippets_reads_dates(tmp_path: Path) -> None:
    path = tmp_path / "snippets.csv"
    snippet_frame().to_csv(path, index=False)

    snippets = load_snippets(path)

    assert pd.api.types.is_datetime64_any_dtype(snippets["window_start"])
    assert pd.api.types.is_datetime64_any_dtype(snippets["timestamp"])


def test_write_snippet_report_creates_html(tmp_path: Path) -> None:
    path = tmp_path / "snippets.csv"
    output = tmp_path / "report.html"
    snippet_frame().to_csv(path, index=False)

    written = write_snippet_report(path, output, top_periods=1, top_snippets=1)

    content = written.read_text(encoding="utf-8")
    assert "High-Drift Representative Snippets" in content
    assert "Representative evidence snippets" not in content
    assert "2020-01-01 to 2020-02-01" in content
    assert "2020-02-01 to 2020-03-01" in content


def test_write_snippet_report_shows_event_scale_when_present(tmp_path: Path) -> None:
    path = tmp_path / "snippets.csv"
    output = tmp_path / "report.html"
    rows = []
    for row in snippet_frame().to_dict("records"):
        rows.append({**row, "scale": "30D"})
    pd.DataFrame(rows).to_csv(path, index=False)

    write_snippet_report(path, output, top_periods=1, top_snippets=1)

    content = output.read_text(encoding="utf-8")
    assert "Scale" in content
    assert "30D" in content


def test_write_snippet_report_shows_apd_diagnostics_when_present(tmp_path: Path) -> None:
    path = tmp_path / "snippets.csv"
    output = tmp_path / "report.html"
    rows = []
    for row in snippet_frame().to_dict("records"):
        rows.append({**row, "apd_left_right": 0.875, "apd_right_right": 0.125})
    pd.DataFrame(rows).to_csv(path, index=False)

    write_snippet_report(path, output, top_periods=1, top_snippets=1)

    content = output.read_text(encoding="utf-8")
    assert "APD(left,right)" in content
    assert "0.875" in content
    assert "APD(right,right)" in content
    assert "0.125" in content


def test_write_snippet_report_creates_empty_report(tmp_path: Path) -> None:
    path = tmp_path / "snippets.csv"
    output = tmp_path / "report.html"
    snippet_frame().iloc[0:0].to_csv(path, index=False)

    written = write_snippet_report(path, output, top_periods=1, top_snippets=1)

    content = written.read_text(encoding="utf-8")
    assert "No Representative Snippets" in content
    assert "0 targets, 0 periods, 0 representative snippets" in content


def test_write_snippet_report_orders_selected_periods_chronologically(tmp_path: Path) -> None:
    path = tmp_path / "snippets.csv"
    output = tmp_path / "report.html"
    rows = [
        {
            **base_snippet_row(),
            "window_start": "2020-03-01",
            "window_end": "2020-04-01",
            "comparison_start": "2020-02-01",
            "comparison_end": "2020-03-01",
            "drift_score": 0.9,
            "snippet": "late selected event",
        },
        {
            **base_snippet_row(),
            "window_start": "2020-01-01",
            "window_end": "2020-02-01",
            "comparison_start": "2019-12-01",
            "comparison_end": "2020-01-01",
            "drift_score": 0.8,
            "snippet": "early selected event",
        },
        {
            **base_snippet_row(),
            "window_start": "2019-01-01",
            "window_end": "2019-02-01",
            "comparison_start": "2018-12-01",
            "comparison_end": "2019-01-01",
            "drift_score": 0.1,
            "snippet": "unselected event",
        },
    ]
    pd.DataFrame(rows).to_csv(path, index=False)

    write_snippet_report(path, output, top_periods=2, top_snippets=1)

    content = output.read_text(encoding="utf-8")
    assert content.index("2020-01-01 to 2020-02-01") < content.index("2020-03-01 to 2020-04-01")
    assert "unselected event" not in content


def test_write_snippet_report_prefers_source_drift_for_period_selection(tmp_path: Path) -> None:
    path = tmp_path / "snippets.csv"
    output = tmp_path / "report.html"
    rows = [
        {
            **base_snippet_row(),
            "window_start": "2020-01-01",
            "window_end": "2020-02-01",
            "comparison_start": "2019-12-01",
            "comparison_end": "2020-01-01",
            "score": 0.9,
            "source_score_max": 0.1,
            "snippet": "local boundary spike",
        },
        {
            **base_snippet_row(),
            "window_start": "2021-01-01",
            "window_end": "2021-02-01",
            "comparison_start": "2020-12-01",
            "comparison_end": "2021-01-01",
            "score": 0.2,
            "source_score_max": 0.8,
            "snippet": "timeline drift event",
        },
    ]
    pd.DataFrame(rows).to_csv(path, index=False)

    write_snippet_report(path, output, top_periods=1, top_snippets=1)

    content = output.read_text(encoding="utf-8")
    assert "2020-12-01 to 2021-01-01" in content
    assert "2021-01-01 to 2021-02-01" in content
    assert "2019-12-01 to 2020-01-01" not in content
    assert "2020-01-01 to 2020-02-01" not in content
    assert "event 4.980" in content


def test_write_snippet_report_prefers_sustained_prominence_for_period_selection(
    tmp_path: Path,
) -> None:
    path = tmp_path / "snippets.csv"
    output = tmp_path / "report.html"
    rows = [
        {
            **base_snippet_row(),
            "window_start": "2020-01-01",
            "window_end": "2020-01-03",
            "comparison_start": "2019-12-01",
            "comparison_end": "2020-01-01",
            "score": 0.95,
            "source_score_max": 0.95,
            "source_prominence_area": 0.05,
            "snippet": "short sharp spike",
        },
        {
            **base_snippet_row(),
            "window_start": "2020-04-01",
            "window_end": "2020-07-01",
            "comparison_start": "2020-01-01",
            "comparison_end": "2020-04-01",
            "score": 0.60,
            "source_score_max": 0.60,
            "source_prominence_area": 0.40,
            "snippet": "sustained plateau",
        },
    ]
    pd.DataFrame(rows).to_csv(path, index=False)

    write_snippet_report(path, output, top_periods=1, top_snippets=1)

    content = output.read_text(encoding="utf-8")
    assert "2020-01-01 to 2020-04-01" in content
    assert "2020-04-01 to 2020-07-01" in content
    assert "2019-12-01 to 2020-01-01" not in content
    assert "2020-01-01 to 2020-01-03" not in content
    assert "event 7.389" in content


def test_period_score_column_prefers_geometric_event_rank_score() -> None:
    periods = pd.DataFrame(
        [
            {
                "concept_id": "concept",
                "window_start": pd.Timestamp("2020-01-01"),
                "window_end": pd.Timestamp("2020-01-04"),
                "source_score_mean": 0.25,
                "source_prominence_area": 10.0,
            }
        ]
    )

    score_column = _period_score_column(_materialize_period_rank_scores(periods))

    assert score_column == "event_rank_score"


def test_write_snippet_report_auto_selects_periods_before_score_elbow(
    tmp_path: Path,
) -> None:
    path = tmp_path / "snippets.csv"
    output = tmp_path / "report.html"
    rows = [
        {
            **base_snippet_row(),
            "window_start": "2020-01-01",
            "window_end": "2020-02-01",
            "comparison_start": "2019-12-01",
            "comparison_end": "2020-01-01",
            "source_prominence_area": 0.90,
            "snippet": "strong event",
        },
        {
            **base_snippet_row(),
            "window_start": "2020-03-01",
            "window_end": "2020-04-01",
            "comparison_start": "2020-02-01",
            "comparison_end": "2020-03-01",
            "source_prominence_area": 0.80,
            "snippet": "second event",
        },
        {
            **base_snippet_row(),
            "window_start": "2020-05-01",
            "window_end": "2020-06-01",
            "comparison_start": "2020-04-01",
            "comparison_end": "2020-05-01",
            "source_prominence_area": 0.10,
            "snippet": "tail event",
        },
    ]
    pd.DataFrame(rows).to_csv(path, index=False)

    write_snippet_report(
        path,
        output,
        top_periods=2,
        top_snippets=1,
        period_selection="auto",
    )

    content = output.read_text(encoding="utf-8")
    assert "2019-12-01 to 2020-01-01" in content
    assert "2020-01-01 to 2020-02-01" in content
    assert "2020-02-01 to 2020-03-01" in content
    assert "2020-03-01 to 2020-04-01" in content
    assert "2020-04-01 to 2020-05-01" not in content
    assert "2020-05-01 to 2020-06-01" not in content


def test_auto_period_selection_ranks_globally_with_concept_floor() -> None:
    periods = pd.DataFrame(
        [
            {
                "concept_id": "dense",
                "window_start": pd.Timestamp("2020-01-01"),
                "source_prominence_area": 10.0,
                "source_score_max": 0.05,
                "source_score_prominence": 0.02,
            },
            {
                "concept_id": "dense",
                "window_start": pd.Timestamp("2020-02-01"),
                "source_prominence_area": 0.10,
                "source_score_max": 0.50,
                "source_score_prominence": 0.40,
            },
            {
                "concept_id": "sparse",
                "window_start": pd.Timestamp("2020-03-01"),
                "source_prominence_area": 0.20,
                "source_score_max": 0.02,
                "source_score_prominence": 0.01,
            },
        ]
    )

    selected = selected_snippet_periods_by_concept(
        periods,
        top_periods=2,
        score_column="source_prominence_area",
        period_selection="auto",
    )

    assert selected["dense"]["window_start"].tolist() == [
        pd.Timestamp("2020-01-01"),
        pd.Timestamp("2020-02-01"),
    ]
    assert selected["sparse"]["window_start"].tolist() == [pd.Timestamp("2020-03-01")]


def test_selected_periods_are_chosen_independently_per_scale() -> None:
    periods = pd.DataFrame(
        [
            {
                "concept_id": "term",
                "scale": "90D",
                "window_start": pd.Timestamp("2021-03-01"),
                "window_end": pd.Timestamp("2021-06-01"),
                "comparison_start": pd.Timestamp("2020-12-01"),
                "comparison_end": pd.Timestamp("2021-03-01"),
                "source_prominence_area": 3.0,
                "source_score_max": 0.65,
            },
            {
                "concept_id": "term",
                "scale": "18M",
                "window_start": pd.Timestamp("2020-01-01"),
                "window_end": pd.Timestamp("2021-07-01"),
                "comparison_start": pd.Timestamp("2018-07-01"),
                "comparison_end": pd.Timestamp("2020-01-01"),
                "source_prominence_area": 12.0,
                "source_score_max": 0.95,
            },
            {
                "concept_id": "term",
                "scale": "18M",
                "window_start": pd.Timestamp("2021-01-01"),
                "window_end": pd.Timestamp("2022-07-01"),
                "comparison_start": pd.Timestamp("2019-07-01"),
                "comparison_end": pd.Timestamp("2021-01-01"),
                "source_prominence_area": 11.0,
                "source_score_max": 0.90,
            },
            {
                "concept_id": "term",
                "scale": "14D",
                "window_start": pd.Timestamp("2021-06-01"),
                "window_end": pd.Timestamp("2021-06-15"),
                "comparison_start": pd.Timestamp("2021-05-18"),
                "comparison_end": pd.Timestamp("2021-06-01"),
                "source_prominence_area": 0.40,
                "source_score_max": 0.45,
            },
            {
                "concept_id": "term",
                "scale": "14D",
                "window_start": pd.Timestamp("2021-08-01"),
                "window_end": pd.Timestamp("2021-08-15"),
                "comparison_start": pd.Timestamp("2021-07-18"),
                "comparison_end": pd.Timestamp("2021-08-01"),
                "source_prominence_area": 0.30,
                "source_score_max": 0.35,
            },
        ]
    )

    selected = selected_snippet_periods_by_concept(
        periods,
        top_periods=2,
        score_column="source_prominence_area",
        period_selection="top",
    )

    selected_rows = selected["term"]
    assert selected_rows["scale"].tolist() == ["14D", "14D", "90D", "18M", "18M"]
    assert selected_rows["window_start"].tolist() == [
        pd.Timestamp("2021-06-01"),
        pd.Timestamp("2021-08-01"),
        pd.Timestamp("2021-03-01"),
        pd.Timestamp("2020-01-01"),
        pd.Timestamp("2021-01-01"),
    ]


def test_auto_period_selection_keeps_small_floor_for_long_event_rankings() -> None:
    periods = pd.DataFrame(
        [
            {"concept_id": "val", "window_start": "2021-01-01", "source_prominence_area": 0.188558},
            {"concept_id": "val", "window_start": "2021-02-01", "source_prominence_area": 0.186435},
            {"concept_id": "val", "window_start": "2021-03-01", "source_prominence_area": 0.140842},
            {"concept_id": "val", "window_start": "2021-04-01", "source_prominence_area": 0.134467},
            {"concept_id": "val", "window_start": "2021-05-01", "source_prominence_area": 0.111565},
            {"concept_id": "val", "window_start": "2021-06-01", "source_prominence_area": 0.095941},
            {"concept_id": "val", "window_start": "2021-07-01", "source_prominence_area": 0.074032},
            {"concept_id": "val", "window_start": "2021-08-01", "source_prominence_area": 0.068068},
            {"concept_id": "val", "window_start": "2021-09-01", "source_prominence_area": 0.058539},
            {"concept_id": "val", "window_start": "2021-10-01", "source_prominence_area": 0.056188},
        ]
    )

    count = _selected_period_count(
        periods,
        score_column="source_prominence_area",
        max_periods=20,
        period_selection="auto",
    )

    assert count == 4


def test_write_snippet_report_orders_target_sections_by_self_normalized_shift(
    tmp_path: Path,
) -> None:
    path = tmp_path / "snippets.csv"
    timeline_path = tmp_path / "timeline_scores.csv"
    output = tmp_path / "report.html"
    rows = [
        {
            **base_snippet_row(),
            "concept_id": "late",
            "window_start": "2020-01-01",
            "window_end": "2020-02-01",
        },
        {
            **base_snippet_row(),
            "concept_id": "early",
            "window_start": "2010-01-01",
            "window_end": "2010-02-01",
        },
    ]
    pd.DataFrame(rows).to_csv(path, index=False)
    timeline_rows = [
        {
            "concept_id": "early",
            "window_start": "2010-01-01",
            "window_end": "2010-02-01",
            "score": 0.08,
            "scale": "30D",
        },
        {
            "concept_id": "early",
            "window_start": "2010-02-01",
            "window_end": "2010-03-01",
            "score": 0.10,
            "scale": "30D",
        },
        {
            "concept_id": "early",
            "window_start": "2010-03-01",
            "window_end": "2010-04-01",
            "score": 0.12,
            "scale": "30D",
        },
        {
            "concept_id": "late",
            "window_start": "2020-01-01",
            "window_end": "2020-02-01",
            "score": 0.08,
            "scale": "30D",
        },
        {
            "concept_id": "late",
            "window_start": "2020-02-01",
            "window_end": "2020-03-01",
            "score": 0.10,
            "scale": "30D",
        },
        {
            "concept_id": "late",
            "window_start": "2020-03-01",
            "window_end": "2020-04-01",
            "score": 0.80,
            "scale": "30D",
        },
    ]
    pd.DataFrame(timeline_rows).to_csv(timeline_path, index=False)

    write_snippet_report(
        path,
        output,
        top_periods=1,
        top_snippets=1,
        timeline_scores=timeline_path,
    )

    content = output.read_text(encoding="utf-8")
    assert content.index("<h2>late</h2>") < content.index("<h2>early</h2>")


def test_write_snippet_report_ignores_empty_event_interval_fields(tmp_path: Path) -> None:
    path = tmp_path / "snippets.csv"
    output = tmp_path / "report.html"
    rows = []
    for row in snippet_frame().to_dict("records"):
        rows.append({**row, "source_score_max": pd.NA, "source_score_mean": pd.NA})
    pd.DataFrame(rows).to_csv(path, index=False)

    written = write_snippet_report(path, output, top_periods=1, top_snippets=1)

    content = written.read_text(encoding="utf-8")
    assert "event evidence" not in content
    assert "High-Drift Representative Snippets" in content


def test_write_snippet_report_summarizes_segment_peak_and_mean(tmp_path: Path) -> None:
    path = tmp_path / "snippets.csv"
    output = tmp_path / "report.html"
    rows = []
    for row in snippet_frame().to_dict("records"):
        rows.append(
            {
                **row,
                "source_window_count": 4,
                "source_score_max": 0.42,
                "source_score_mean": 0.21,
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False)

    written = write_snippet_report(path, output, top_periods=1, top_snippets=1)

    content = written.read_text(encoding="utf-8")
    assert "segment windows 4" in content
    assert "peak 0.420" in content
    assert "mean 0.210" in content


def test_timeline_tick_label_formats_first_decades_and_years() -> None:
    first = cast(pd.Timestamp, pd.Timestamp("2014-08-28"))

    assert _timeline_tick_label(first, first=first) == "2014-08"
    assert (
        _timeline_tick_label(
            cast(pd.Timestamp, pd.Timestamp("2020-01-01")),
            first=first,
        )
        == "2020"
    )
    assert (
        _timeline_tick_label(
            cast(pd.Timestamp, pd.Timestamp("2021-01-01")),
            first=first,
        )
        == "'21"
    )


def snippet_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {**base_snippet_row(), "side": "baseline", "snippet": "baseline example"},
            {
                **base_snippet_row(),
                "side": "current",
                "snippet": "current example",
                "rank": 1,
                "contribution_score": 1.1,
            },
        ]
    )


def base_snippet_row() -> dict[str, object]:
    return {
        "concept_id": "patient",
        "window_start": "2020-02-01",
        "window_end": "2020-03-01",
        "comparison_start": "2020-01-01",
        "comparison_end": "2020-02-01",
        "drift_score": 0.8,
        "side": "baseline",
        "occurrence_id": "o1",
        "document_id": "d1",
        "timestamp": "2020-01-15",
        "term": "patient",
        "snippet": "baseline example",
        "contribution_score": 0.9,
        "rank": 1,
    }
