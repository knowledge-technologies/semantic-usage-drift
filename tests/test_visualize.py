from pathlib import Path

import pandas as pd

from tracecc.visualize import heatmap_matrix, load_scores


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
