from pathlib import Path
from typing import cast

import pandas as pd

from tracecc.reports import load_scores
from tracecc.visualize import (
    _timeline_tick_label,
    heatmap_matrix,
    load_snippets,
    write_snippet_report,
)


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
    assert "baseline example" in content
    assert "current example" in content
    assert "2020-01-01 to 2020-02-01" in content
    assert "2020-02-01 to 2020-03-01" in content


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
    assert "timeline drift event" in content
    assert "local boundary spike" not in content
    assert "drift 0.800" in content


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
