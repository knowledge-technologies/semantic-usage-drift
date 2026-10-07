"""Database queries for occurrence vectors and their context examples."""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from tracecc.resolution import CONCEPT_OCCURRENCES, ensure_concept_occurrences
from tracecc.text import TextSpan, context_slice


def timeline_sample_indices(total_count: int, *, max_sample: int, seed: int) -> list[int]:
    if max_sample <= 0:
        raise ValueError("max_sample must be positive")
    if total_count <= max_sample:
        return list(range(total_count))
    rng = np.random.default_rng(seed)
    return sorted(int(value) for value in rng.choice(total_count, size=max_sample, replace=False))


def occurrence_context_examples(
    connection: duckdb.DuckDBPyConnection,
    *,
    concept_id: str,
    occurrence_ids: list[str],
    context_words: int,
) -> dict[str, dict[str, object]]:
    if not occurrence_ids:
        return {}
    occurrences = pd.DataFrame({"occurrence_id": sorted(set(occurrence_ids))})
    occurrences["occurrence_id"] = pd.to_numeric(occurrences["occurrence_id"])
    connection.register("_tracecc_context_occurrences", occurrences)
    try:
        rows = connection.execute(
            """
            SELECT
                o.occurrence_id,
                o.document_id,
                o.matched_text,
                json_extract_string(d.metadata, '$.language') AS language,
                d.body,
                o.char_start,
                o.char_end
            FROM occurrence_spans o
            JOIN documents d USING (document_id)
            JOIN _tracecc_context_occurrences w USING (occurrence_id)
            ORDER BY o.occurrence_id
            """
        ).fetchall()
    finally:
        connection.unregister("_tracecc_context_occurrences")

    examples: dict[str, dict[str, object]] = {}
    for (
        occurrence_id, document_id, matched_text,
        language, text, char_start, char_end,
    ) in rows:
        sliced = context_slice(
            str(text),
            TextSpan(int(char_start), int(char_end)),
            token_radius=context_words,
        )
        term = str(matched_text) if matched_text else concept_id
        examples[str(occurrence_id)] = {
            "document_id": str(document_id),
            "term": term,
            "language": str(language) if language is not None else "",
            "context_text": sliced.text,
            "highlight_start": sliced.target_span.start,
            "highlight_end": sliced.target_span.end,
        }
    return examples


def occurrence_vectors(
    connection: duckdb.DuckDBPyConnection,
    *,
    concept_id: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    ensure_concept_occurrences(connection)
    frame = connection.execute(
        f"""
        SELECT c.occurrence_id, c.document_id, c.timestamp,
            o.matched_text AS term, d.body AS context_text, e.vector
        FROM {CONCEPT_OCCURRENCES} c
        JOIN occurrence_spans o USING (occurrence_id)
        JOIN occurrence_embeddings e USING (occurrence_id)
        JOIN documents d ON d.document_id = c.document_id
        WHERE c.concept_id = ? AND c.representative
          AND c.timestamp >= ? AND c.timestamp < ?
        ORDER BY c.timestamp, c.occurrence_id
        """,
        [concept_id, start, end],
    ).fetchdf()
    if frame.empty:
        return frame
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    return frame
