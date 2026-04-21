"""Representative occurrence snippets for drift-event evidence."""

from __future__ import annotations

from numbers import Real
from pathlib import Path
from typing import Any, cast

import duckdb
import numpy as np
import pandas as pd

from tracecc.progress import progress_iter
from tracecc.sketch import (
    DEFAULT_MOM_GROUPS,
    DEFAULT_RACE_BITS,
    DEFAULT_RACE_ROWS,
    DEFAULT_RACE_VECTOR_DIM,
    DEFAULT_SEGMENT_KEY,
    _interval_sketch,
    _prefix_map,
    _prefix_table,
    dense_race_score,
    l2_normalize_prefix,
    race_config_id,
    random_hyperplanes,
    srp_buckets,
)
from tracecc.text import TextSpan, context_window

SNIPPET_COLUMNS = [
    "concept_id",
    "window_start",
    "window_end",
    "comparison_start",
    "comparison_end",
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
    "side",
    "occurrence_id",
    "document_id",
    "timestamp",
    "term",
    "snippet",
    "contribution_score",
    "rank",
]

PERIOD_METADATA_COLUMNS = [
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
]


def extract_evidence_snippets(
    connection: duckdb.DuckDBPyConnection,
    periods: pd.DataFrame,
    *,
    top: int = 5,
    context_words: int = 3,
    num_rows: int = DEFAULT_RACE_ROWS,
    num_bits: int = DEFAULT_RACE_BITS,
    vector_dim: int = DEFAULT_RACE_VECTOR_DIM,
    mom_groups: int = DEFAULT_MOM_GROUPS,
    seed: int = 13,
    segment_key: str = DEFAULT_SEGMENT_KEY,
    show_progress: bool = False,
) -> pd.DataFrame:
    """Rank target occurrences in each event period by RACE distance from baseline."""
    if top <= 0:
        raise ValueError("top must be positive")
    if context_words < 0:
        raise ValueError("context_words must be non-negative")
    if periods.empty:
        return pd.DataFrame(columns=SNIPPET_COLUMNS)

    frame = _normalize_periods(periods)
    config_id = race_config_id(
        num_rows=num_rows,
        num_bits=num_bits,
        vector_dim=vector_dim,
        seed=seed,
    )
    bucket_count = 1 << num_bits
    hyperplanes = random_hyperplanes(
        dimension=vector_dim,
        num_rows=num_rows,
        num_bits=num_bits,
        seed=seed,
    )
    rows: list[dict[str, object]] = []
    period_records = list(_dataframe_records(frame))
    for period in progress_iter(
        period_records,
        enabled=show_progress,
        total=len(period_records),
        desc="Evidence snippets",
        unit="periods",
    ):
        concept_id = str(period["concept_id"])
        baseline_start = _timestamp(period["comparison_start"])
        baseline_end = _timestamp(period["comparison_end"])
        window_start = _timestamp(period["window_start"])
        window_end = _timestamp(period["window_end"])
        period_metadata = {
            column: period[column]
            for column in PERIOD_METADATA_COLUMNS
            if column in period and not pd.isna(period[column])
        }
        baseline_n, baseline_counts = _interval_race_sketch(
            connection,
            concept_id=concept_id,
            start=baseline_start,
            end=baseline_end,
            config_id=config_id,
            segment_key=segment_key,
            num_rows=num_rows,
            num_bits=num_bits,
            bucket_count=bucket_count,
        )
        if baseline_n == 0:
            continue
        current_n, current_counts = _interval_race_sketch(
            connection,
            concept_id=concept_id,
            start=window_start,
            end=window_end,
            config_id=config_id,
            segment_key=segment_key,
            num_rows=num_rows,
            num_bits=num_bits,
            bucket_count=bucket_count,
        )
        if current_n == 0:
            continue
        current_occurrences = _period_occurrences(
            connection,
            concept_id=concept_id,
            start=window_start,
            end=window_end,
        )
        baseline_occurrences = _period_occurrences(
            connection,
            concept_id=concept_id,
            start=baseline_start,
            end=baseline_end,
        )
        current_scored = _score_occurrences(
            current_occurrences,
            reference_counts=baseline_counts,
            reference_n=baseline_n,
            hyperplanes=hyperplanes,
            num_rows=num_rows,
            bucket_count=bucket_count,
            vector_dim=vector_dim,
            mom_groups=mom_groups,
            context_words=context_words,
        )
        baseline_scored = _score_occurrences(
            baseline_occurrences,
            reference_counts=current_counts,
            reference_n=current_n,
            hyperplanes=hyperplanes,
            num_rows=num_rows,
            bucket_count=bucket_count,
            vector_dim=vector_dim,
            mom_groups=mom_groups,
            context_words=context_words,
        )
        for side, scored in [("current", current_scored), ("baseline", baseline_scored)]:
            for rank, row in enumerate(scored[:top], start=1):
                rows.append(
                    {
                        "concept_id": concept_id,
                        "window_start": window_start,
                        "window_end": window_end,
                        "comparison_start": baseline_start,
                        "comparison_end": baseline_end,
                        **period_metadata,
                        "side": side,
                        "rank": rank,
                        **row,
                    }
                )
    return pd.DataFrame.from_records(rows, columns=SNIPPET_COLUMNS)


def _interval_race_sketch(
    connection: duckdb.DuckDBPyConnection,
    *,
    concept_id: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    config_id: int,
    segment_key: str,
    num_rows: int,
    num_bits: int,
    bucket_count: int,
) -> tuple[int, np.ndarray]:
    prefix = _race_prefix_rows(
        connection,
        concept_id=concept_id,
        config_id=config_id,
        segment_key=segment_key,
        num_bits=num_bits,
    )
    if prefix.empty:
        return 0, np.zeros((num_rows, bucket_count), dtype=np.uint64)
    prefix["atom_end"] = pd.to_datetime(prefix["atom_end"])
    prefixes = _prefix_map(prefix, num_rows=num_rows, bucket_count=bucket_count)
    prefix_dates = sorted(prefixes)
    return _interval_sketch(
        prefixes,
        prefix_dates=prefix_dates,
        start=start,
        end=end,
        num_rows=num_rows,
        bucket_count=bucket_count,
    )


def _race_prefix_rows(
    connection: duckdb.DuckDBPyConnection,
    *,
    concept_id: str,
    config_id: int,
    segment_key: str,
    num_bits: int,
) -> pd.DataFrame:
    return connection.execute(
        f"""
        SELECT concept_id, atom_end, row_id, cum_n, cum_counts
        FROM {_prefix_table(num_bits)}
        WHERE config_id = ? AND segment_key = ? AND concept_id = ?
        ORDER BY atom_end, row_id
        """,
        [config_id, segment_key, concept_id],
    ).fetchdf()


def write_snippet_outputs(snippets: pd.DataFrame, out_dir: Path) -> None:
    """Write snippet evidence outputs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    snippets.to_csv(out_dir / "snippets.csv", index=False)
    snippets.to_parquet(out_dir / "snippets.parquet", index=False)


def _normalize_periods(periods: pd.DataFrame) -> pd.DataFrame:
    required = {"concept_id", "window_start", "window_end", "comparison_start", "comparison_end"}
    missing = required.difference(periods.columns)
    if missing:
        raise ValueError(f"missing period columns: {', '.join(sorted(missing))}")
    frame = periods.copy()
    for column in ["window_start", "window_end", "comparison_start", "comparison_end"]:
        frame[column] = pd.to_datetime(frame[column])
    return frame


def _period_occurrences(
    connection: duckdb.DuckDBPyConnection,
    *,
    concept_id: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    return connection.execute(
        """
        SELECT
            o.occurrence_id,
            o.document_id,
            o.timestamp,
            o.term,
            o.char_start,
            o.char_end,
            d.text,
            v.vector
        FROM occurrences o
        JOIN documents d USING (document_id)
        JOIN vectors v USING (occurrence_id)
        WHERE o.concept_id = ?
          AND o.timestamp >= ?
          AND o.timestamp < ?
        ORDER BY o.timestamp, o.occurrence_id
        """,
        [concept_id, start, end],
    ).fetchdf()


def _score_occurrences(
    occurrences: pd.DataFrame,
    *,
    reference_counts: np.ndarray,
    reference_n: int,
    hyperplanes: np.ndarray,
    num_rows: int,
    bucket_count: int,
    vector_dim: int,
    mom_groups: int,
    context_words: int,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for record in _dataframe_records(occurrences):
        vector = l2_normalize_prefix(cast(list[float], record["vector"]), vector_dim=vector_dim)
        occurrence_counts = np.zeros((num_rows, bucket_count), dtype=np.uint64)
        for row_id, bucket in enumerate(srp_buckets(vector, hyperplanes)):
            occurrence_counts[row_id, int(bucket)] = 1
        score = dense_race_score(
            reference_counts,
            occurrence_counts,
            left_n=reference_n,
            right_n=1,
            mom_groups=mom_groups,
        )
        text = str(record["text"])
        span = TextSpan(_int_cell(record["char_start"]), _int_cell(record["char_end"]))
        rows.append(
            {
                "occurrence_id": str(record["occurrence_id"]),
                "document_id": str(record["document_id"]),
                "timestamp": _timestamp(record["timestamp"]),
                "term": str(record["term"]),
                "snippet": context_window(text, span, token_radius=context_words),
                "contribution_score": score,
            }
        )
    rows.sort(key=lambda row: float(cast(Any, row["contribution_score"])), reverse=True)
    return rows


def _dataframe_records(frame: pd.DataFrame) -> list[dict[str, object]]:
    columns = [str(column) for column in frame.columns]
    return [
        dict(zip(columns, values, strict=True))
        for values in frame.itertuples(index=False, name=None)
    ]


def _timestamp(value: object) -> pd.Timestamp:
    return cast(pd.Timestamp, pd.Timestamp(cast(Any, value)))


def _int_cell(value: object) -> int:
    if isinstance(value, Real):
        return int(float(value))
    return int(str(value))
