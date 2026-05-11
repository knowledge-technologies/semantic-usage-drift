"""Representative occurrence snippets for drift-event evidence."""

from __future__ import annotations

import math
from heapq import nlargest
from numbers import Real
from pathlib import Path
from typing import Any, cast

import duckdb
import numpy as np
import pandas as pd

from tracecc.progress import progress_iter
from tracecc.sketch import (
    DEFAULT_PROTOTYPE_PRECISION,
    DEFAULT_SEGMENT_KEY,
    DEFAULT_VECTOR_DIM,
    _prototype_interval_sketch,
    _prototype_prefix_map,
    _prototype_prefix_table,
    _PrototypePrefixData,
    prototype_config_id,
    quantized_normalized_prefix,
)
from tracecc.text import TextSpan, context_window

SNIPPET_COLUMNS = [
    "concept_id",
    "window_start",
    "window_end",
    "comparison_start",
    "comparison_end",
    "scale",
    "drift_score",
    "score",
    "source_window_count",
    "source_score_max",
    "source_score_mean",
    "source_score_median",
    "source_score_prominence",
    "source_prominence_area",
    "apd_left_right",
    "apd_right_right",
    "side",
    "occurrence_id",
    "document_id",
    "timestamp",
    "title",
    "media_name",
    "language",
    "term",
    "snippet",
    "display_snippet",
    "contribution_score",
    "rank",
]

PERIOD_METADATA_COLUMNS = [
    "scale",
    "drift_score",
    "score",
    "source_window_count",
    "source_score_max",
    "source_score_mean",
    "source_score_median",
    "source_score_prominence",
    "source_prominence_area",
    "apd_left_right",
    "apd_right_right",
]

PrefixCacheValue = _PrototypePrefixData


def extract_evidence_snippets(
    connection: duckdb.DuckDBPyConnection,
    periods: pd.DataFrame,
    *,
    top: int = 5,
    context_words: int = 3,
    vector_dim: int = DEFAULT_VECTOR_DIM,
    precision: str = DEFAULT_PROTOTYPE_PRECISION,
    segment_key: str = DEFAULT_SEGMENT_KEY,
    show_progress: bool = False,
) -> pd.DataFrame:
    """Rank target occurrences in each event period by distance from the opposite period."""
    if top <= 0:
        raise ValueError("top must be positive")
    if context_words < 0:
        raise ValueError("context_words must be non-negative")
    if periods.empty:
        return pd.DataFrame(columns=SNIPPET_COLUMNS)

    frame = _normalize_periods(periods)
    config_id = prototype_config_id(vector_dim=vector_dim, precision=precision)
    rows: list[dict[str, object]] = []
    period_records = list(_dataframe_records(frame))
    prefix_cache: dict[str, PrefixCacheValue] = {}
    occurrence_cache: dict[tuple[str, pd.Timestamp, pd.Timestamp], pd.DataFrame] = {}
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
        if concept_id not in prefix_cache:
            concept_prefix = _prototype_prefix_rows(
                connection,
                concept_id=concept_id,
                config_id=config_id,
                segment_key=segment_key,
                vector_dim=vector_dim,
            )
            prefix_cache[concept_id] = _prototype_prefix_map(concept_prefix, vector_dim=vector_dim)
        prefix_data = prefix_cache[concept_id]
        baseline_n, baseline_sum = _prototype_interval_sketch(
            prefix_data.prefixes,
            prefix_dates=prefix_data.dates,
            start=baseline_start,
            end=baseline_end,
            vector_dim=vector_dim,
        )
        current_n, current_sum = _prototype_interval_sketch(
            prefix_data.prefixes,
            prefix_dates=prefix_data.dates,
            start=window_start,
            end=window_end,
            vector_dim=vector_dim,
        )
        if baseline_n == 0 or current_n == 0:
            continue
        current_occurrences = occurrence_cache.setdefault(
            (concept_id, window_start, window_end),
            _period_occurrences(
                connection,
                concept_id=concept_id,
                start=window_start,
                end=window_end,
            ),
        )
        baseline_occurrences = occurrence_cache.setdefault(
            (concept_id, baseline_start, baseline_end),
            _period_occurrences(
                connection,
                concept_id=concept_id,
                start=baseline_start,
                end=baseline_end,
            ),
        )
        current_scored = _score_prototype_occurrences(
            current_occurrences,
            reference_sum=baseline_sum,
            reference_n=baseline_n,
            vector_dim=vector_dim,
            precision=precision,
            context_words=context_words,
            top=top,
        )
        baseline_scored = _score_prototype_occurrences(
            baseline_occurrences,
            reference_sum=current_sum,
            reference_n=current_n,
            vector_dim=vector_dim,
            precision=precision,
            context_words=context_words,
            top=top,
        )
        for side, scored in [("current", current_scored), ("baseline", baseline_scored)]:
            for rank, row in enumerate(scored, start=1):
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


def _prototype_prefix_rows(
    connection: duckdb.DuckDBPyConnection,
    *,
    concept_id: str,
    config_id: int,
    segment_key: str,
    vector_dim: int,
) -> pd.DataFrame:
    frame = connection.execute(
        f"""
        SELECT concept_id, atom_end, cum_n, cum_vector_sum
        FROM {_prototype_prefix_table(vector_dim)}
        WHERE config_id = ? AND segment_key = ? AND concept_id = ?
        ORDER BY atom_end
        """,
        [config_id, segment_key, concept_id],
    ).fetchdf()
    if not frame.empty:
        frame["atom_end"] = pd.to_datetime(frame["atom_end"])
    return frame


def _score_prototype_occurrences(
    occurrences: pd.DataFrame,
    *,
    reference_sum: np.ndarray,
    reference_n: int,
    vector_dim: int,
    precision: str,
    context_words: int,
    top: int,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    reference_mean = reference_sum.astype(float) / float(reference_n)
    for record in _dataframe_records(occurrences):
        vector = quantized_normalized_prefix(
            cast(list[float], record["vector"]),
            vector_dim=vector_dim,
            precision=precision,
        )
        delta = reference_mean - vector
        score = float(0.5 * np.dot(delta, delta))
        text = str(record["text"])
        span = TextSpan(_int_cell(record["char_start"]), _int_cell(record["char_end"]))
        rows.append(
            {
                "occurrence_id": str(record["occurrence_id"]),
                "document_id": str(record["document_id"]),
                "timestamp": _timestamp(record["timestamp"]),
                "title": _optional_text(record.get("title")),
                "media_name": _optional_text(record.get("media_name")),
                "language": _optional_text(record.get("language")),
                "term": str(record["term"]),
                "snippet": context_window(
                    text,
                    span,
                    token_radius=_debug_context_words(context_words),
                ),
                "display_snippet": context_window(text, span, token_radius=context_words),
                "contribution_score": score,
            }
        )
    return nlargest(top, rows, key=lambda row: float(cast(Any, row["contribution_score"])))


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
            d.metadata->>'title' AS title,
            d.metadata->>'media_name' AS media_name,
            d.metadata->>'language' AS language,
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


def _dataframe_records(frame: pd.DataFrame) -> list[dict[str, object]]:
    columns = [str(column) for column in frame.columns]
    return [
        dict(zip(columns, values, strict=True))
        for values in frame.itertuples(index=False, name=None)
    ]


def _timestamp(value: object) -> pd.Timestamp:
    return cast(pd.Timestamp, pd.Timestamp(cast(Any, value)))


def _debug_context_words(context_words: int) -> int:
    return max(context_words, math.ceil(context_words * 2.5))


def _optional_text(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value)


def _int_cell(value: object) -> int:
    if isinstance(value, Real):
        return int(float(value))
    return int(str(value))
