from pathlib import Path
from typing import cast

import pandas as pd

from tracecc.visualize import (
    _timeline_tick_label,
    heatmap_matrix,
    load_collocates,
    load_scores,
    write_collocate_report,
)


def test_load_scores_reads_csv_dates(tmp_path: Path) -> None:
    path = tmp_path / "scores.csv"
    pd.DataFrame(
        [
            {
                "concept_id": "a",
                "window_start": "2020-01-01",
                "score": 0.5,
                "right_count": 10,
            }
        ]
    ).to_csv(path, index=False)

    scores = load_scores(path)

    assert pd.api.types.is_datetime64_any_dtype(scores["window_start"])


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


def test_load_collocates_reads_dates(tmp_path: Path) -> None:
    path = tmp_path / "collocates.csv"
    collocate_frame().to_csv(path, index=False)

    collocates = load_collocates(path)

    assert pd.api.types.is_datetime64_any_dtype(collocates["window_start"])


def test_write_collocate_report_creates_html(tmp_path: Path) -> None:
    path = tmp_path / "collocates.csv"
    output = tmp_path / "report.html"
    collocate_frame().to_csv(path, index=False)

    written = write_collocate_report(path, output, top_periods=1, top_collocates=1)

    content = written.read_text(encoding="utf-8")
    assert "High-Drift Collocates" in content
    assert "fever" in content
    assert "2020-01-01 to 2020-02-01" in content
    assert "baseline" in content
    assert "current" in content


def test_write_collocate_report_orders_selected_periods_chronologically(tmp_path: Path) -> None:
    path = tmp_path / "collocates.csv"
    output = tmp_path / "report.html"
    rows = [
        {
            **base_collocate_row(),
            "window_start": "2020-03-01",
            "window_end": "2020-04-01",
            "comparison_start": "2020-02-01",
            "comparison_end": "2020-03-01",
            "drift_score": 0.9,
            "collocate": "fever",
            "keyness": 20.0,
        },
        {
            **base_collocate_row(),
            "window_start": "2020-01-01",
            "window_end": "2020-02-01",
            "comparison_start": "2019-12-01",
            "comparison_end": "2020-01-01",
            "drift_score": 0.8,
            "collocate": "illness",
            "keyness": 10.0,
        },
        {
            **base_collocate_row(),
            "window_start": "2019-01-01",
            "window_end": "2019-02-01",
            "comparison_start": "2018-12-01",
            "comparison_end": "2019-01-01",
            "drift_score": 0.1,
            "collocate": "care",
            "keyness": 5.0,
        },
    ]
    pd.DataFrame(rows).to_csv(path, index=False)

    write_collocate_report(path, output, top_periods=2, top_collocates=1)

    content = output.read_text(encoding="utf-8")
    assert content.index("2020-01-01 to 2020-02-01") < content.index("2020-03-01 to 2020-04-01")
    assert "2019-01-01 to 2019-02-01" not in content


def test_write_collocate_report_orders_target_sections_by_first_selected_period(
    tmp_path: Path,
) -> None:
    path = tmp_path / "collocates.csv"
    output = tmp_path / "report.html"
    rows = [
        {
            **base_collocate_row(),
            "concept_id": "late",
            "window_start": "2020-01-01",
            "window_end": "2020-02-01",
        },
        {
            **base_collocate_row(),
            "concept_id": "early",
            "window_start": "2010-01-01",
            "window_end": "2010-02-01",
        },
    ]
    pd.DataFrame(rows).to_csv(path, index=False)

    write_collocate_report(path, output, top_periods=1, top_collocates=1)

    content = output.read_text(encoding="utf-8")
    assert content.index("<h2>early</h2>") < content.index("<h2>late</h2>")


def test_write_collocate_report_renders_left_and_right_bars(tmp_path: Path) -> None:
    path = tmp_path / "collocates.csv"
    output = tmp_path / "report.html"
    rows = [
        {**base_collocate_row(), "collocate": "current_term", "keyness": 12.0, "log_ratio": 2.0},
        {
            **base_collocate_row(),
            "collocate": "baseline_term",
            "current_count": 1,
            "baseline_count": 5,
            "current_rate": 0.05,
            "baseline_rate": 0.2,
            "log_ratio": -2.0,
            "keyness": -8.0,
        },
    ]
    pd.DataFrame(rows).to_csv(path, index=False)

    write_collocate_report(path, output, top_periods=1, top_collocates=2)

    content = output.read_text(encoding="utf-8")
    assert "current_term" in content
    assert "baseline_term" in content
    assert "rightFill" in content
    assert "leftFill" in content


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


def collocate_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {**base_collocate_row(), "collocate": "fever", "keyness": 12.0},
            {
                **base_collocate_row(),
                "collocate": "care",
                "current_count": 3,
                "baseline_count": 2,
                "current_rate": 0.12,
                "baseline_rate": 0.1,
                "log_ratio": 0.3,
                "keyness": 1.0,
            },
        ]
    )


def base_collocate_row() -> dict[str, object]:
    return {
        "concept_id": "patient",
        "window_start": "2020-02-01",
        "window_end": "2020-03-01",
        "comparison_start": "2020-01-01",
        "comparison_end": "2020-02-01",
        "drift_score": 0.8,
        "collocate": "fever",
        "current_count": 5,
        "baseline_count": 1,
        "current_rate": 0.2,
        "baseline_rate": 0.05,
        "log_ratio": 2.0,
        "keyness": 12.0,
    }
