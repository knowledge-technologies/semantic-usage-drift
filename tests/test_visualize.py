from pathlib import Path
from typing import cast

import pandas as pd

from tracecc.reports import load_scores
from tracecc.visualize import (
    _draw_timeline,
    _timeline_tick_label,
    heatmap_matrix,
    load_snippets,
    write_snippet_report,
)


class _FakeAxis:
    def __init__(self) -> None:
        self.plot_count = 0
        self.legend_called = False
        self.plot_args: list[tuple[object, ...]] = []
        self.plot_kwargs: list[dict[str, object]] = []

    def plot(self, *args: object, **kwargs: object) -> None:
        self.plot_count += 1
        self.plot_args.append(args)
        self.plot_kwargs.append(kwargs)

    def legend(self, *_args: object, **_kwargs: object) -> None:
        self.legend_called = True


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


def test_draw_timeline_draws_one_line_per_support_scale() -> None:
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

    assert axis.plot_count == 2
    assert axis.legend_called
    assert all(kwargs["alpha"] == 0.32 for kwargs in axis.plot_kwargs)
    assert all(kwargs["linewidth"] == 2.1 for kwargs in axis.plot_kwargs)


def test_draw_timeline_uses_adjacent_breakpoint_for_x_axis() -> None:
    frame = pd.DataFrame(
        [
            {
                "window_start": "2020-01-01",
                "comparison_start": "2020-02-01",
                "score": 0.2,
                "min_support": 10,
                "method": "prototype32_adjacent",
            },
            {
                "window_start": "2020-01-10",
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
        pd.Timestamp("2020-02-01"),
        pd.Timestamp("2020-02-10"),
    ]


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
    assert "drift 0.800" in content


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
    assert "event 0.400" in content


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
        top_periods=5,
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


def test_write_snippet_report_orders_target_sections_by_first_selected_period(
    tmp_path: Path,
) -> None:
    path = tmp_path / "snippets.csv"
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

    write_snippet_report(path, output, top_periods=1, top_snippets=1)

    content = output.read_text(encoding="utf-8")
    assert content.index("<h2>early</h2>") < content.index("<h2>late</h2>")


def test_write_snippet_report_ignores_empty_anchor_fields(tmp_path: Path) -> None:
    path = tmp_path / "snippets.csv"
    output = tmp_path / "report.html"
    rows = []
    for row in snippet_frame().to_dict("records"):
        rows.append(
            {
                **row,
                "anchor_start": pd.NaT,
                "anchor_end": pd.NaT,
                "evidence_start": pd.NaT,
                "evidence_end": pd.NaT,
                "support_start": pd.NaT,
                "support_end": pd.NaT,
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False)

    written = write_snippet_report(path, output, top_periods=1, top_snippets=1)

    content = written.read_text(encoding="utf-8")
    assert "timeline anchors" not in content
    assert "High-Drift Representative Snippets" in content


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
