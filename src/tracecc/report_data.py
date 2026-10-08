"""Report data layer: every query that reports read occurrences through.

Report time comes from two prepared inputs; documents store no date:

- document coordinates (``document_id -> coordinate, precision, path``), and
- observations keyed by ``(concept_id, near_duplicate_id)``: one per concept and
  near-duplicate group, carrying the embedding occurrence (the group's
  concept representative, whose vector the group contributes) and the
  document that supplies the group's coordinate.

``prepare_report_inputs`` builds both with a minimal resolver: the report
ordering (a report setting; position without one) names a scalar JSON metadata path
whose values are cast to timestamps, wall-clock, ignoring any offset. Within a
group the earliest usable member coordinate dates the observation, ties broken
by ingestion position; groups without one are left out and counted.
Representatives without a vector stop preparation, so no report silently drops
them. Position and category orderings are not supported by reports yet.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import cast

import duckdb
import numpy as np
import pandas as pd

from tracecc.db import warn_if_import_incomplete
from tracecc.ordering import POSITION_ORDERING, Ordering
from tracecc.resolution import (
    CONCEPT_MEMBERS,
    CONCEPT_OCCURRENCES,
    ensure_concept_occurrences,
)
from tracecc.text import TextSpan, context_slice, context_window

DOCUMENT_COORDINATES = "report_document_coordinates"
REPORT_OBSERVATIONS = "report_observations"


class ReportOrderingError(ValueError):
    """Raised when reports cannot use the requested ordering yet."""


class MissingVectorsError(ValueError):
    """Raised when resolved representatives have no stored vector."""

    def __init__(self, missing: dict[str, int]) -> None:
        self.missing = missing
        listed = ", ".join(f"{key} ({value:,})" for key, value in list(missing.items())[:10])
        more = f" and {len(missing) - 10} more" if len(missing) > 10 else ""
        super().__init__(
            f"{sum(missing.values()):,} representative occurrence(s) have no vector: "
            f"{listed}{more}"
        )


@dataclass(frozen=True)
class ReportInputs:
    """Prepared coordinate and observation tables on one connection."""

    ordering: Ordering
    coordinates: str = DOCUMENT_COORDINATES
    observations: str = REPORT_OBSERVATIONS
    undated_groups: int = 0


def prepare_report_inputs(
    connection: duckdb.DuckDBPyConnection,
    *,
    ordering: Ordering | None = None,
    concepts: Collection[str] | None = None,
) -> ReportInputs:
    """Resolve document coordinates and per-group observations for reports.

    ``ordering`` defaults to position. Its path is a JSON path into document
    metadata, passed as a
    query parameter, so ``$."pub.date"`` quoting works. ``concepts`` limits
    observations to those concepts. Concepts are resolved with the stored rules
    unless the caller already resolved them on this connection. Raises
    ``ReportOrderingError`` for orderings reports cannot use yet and
    ``MissingVectorsError`` when an observation's embedding occurrence has no
    vector.
    """
    if ordering is None:
        ordering = POSITION_ORDERING
    if ordering.path is None or ordering.kind == "category":
        raise ReportOrderingError(
            f"Reports cannot use the {ordering.spec!r} ordering yet; pass a date "
            "ordering such as --ordering '$.published:date'"
        )
    warn_if_import_incomplete(connection)
    ensure_concept_occurrences(connection)
    connection.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE {DOCUMENT_COORDINATES} AS
        SELECT d.document_id,
               TRY_CAST(json_extract_string(d.metadata, ?) AS TIMESTAMP) AS coordinate,
               'datetime' AS precision, ? AS path
        FROM documents d
        WHERE d.document_id IN (SELECT DISTINCT document_id FROM {CONCEPT_MEMBERS})
        """,
        [ordering.path, ordering.path],
    )
    wanted = None if concepts is None else sorted(set(concepts))
    # Members (every qualifying exact copy of every occurrence in the group) are
    # ordered as the representative is chosen; the earliest dated member
    # supplies the group's coordinate.
    connection.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE {REPORT_OBSERVATIONS} AS
        WITH occurrences AS (
            SELECT * FROM {CONCEPT_OCCURRENCES}
            WHERE ?::TEXT[] IS NULL OR list_contains(?::TEXT[], concept_id)
        ),
        members AS (
            SELECT c.concept_id, c.near_duplicate_id, c.occurrence_id, c.char_start,
                   c.char_end, m.document_id, m.position, k.coordinate
            FROM occurrences c
            JOIN {CONCEPT_MEMBERS} m USING (concept_id, occurrence_id)
            LEFT JOIN {DOCUMENT_COORDINATES} k ON k.document_id = m.document_id
        ),
        dated AS (
            SELECT concept_id, near_duplicate_id, document_id, coordinate,
                   row_number() OVER (
                       PARTITION BY concept_id, near_duplicate_id
                       ORDER BY coordinate, position, char_start, char_end, occurrence_id
                   ) AS rank
            FROM members
            WHERE coordinate IS NOT NULL
        )
        SELECT r.concept_id, r.near_duplicate_id,
               r.occurrence_id AS embedding_occurrence_id,
               r.document_id AS embedding_document_id,
               dated.document_id AS coordinate_document_id,
               dated.coordinate
        FROM occurrences r
        LEFT JOIN dated
          ON dated.concept_id = r.concept_id AND dated.near_duplicate_id = r.near_duplicate_id
         AND dated.rank = 1
        WHERE r.representative
        """,
        [wanted, wanted],
    )
    undated = int(
        connection.execute(
            f"SELECT count(*) FROM {REPORT_OBSERVATIONS} WHERE coordinate IS NULL"
        ).fetchone()[0]
    )
    missing = missing_observation_vectors(connection)
    if missing:
        raise MissingVectorsError(missing)
    connection.execute(f"DELETE FROM {REPORT_OBSERVATIONS} WHERE coordinate IS NULL")
    return ReportInputs(ordering, undated_groups=undated)


def missing_observation_vectors(connection: duckdb.DuckDBPyConnection) -> dict[str, int]:
    """Count prepared observations whose embedding occurrence has no vector, per concept.

    Groups without a usable coordinate need no vector and are not counted.
    """
    rows = connection.execute(
        f"""
        SELECT o.concept_id, count(*)
        FROM {REPORT_OBSERVATIONS} o
        ANTI JOIN occurrence_embeddings e ON e.occurrence_id = o.embedding_occurrence_id
        WHERE o.coordinate IS NOT NULL
        GROUP BY o.concept_id
        ORDER BY count(*) DESC, o.concept_id
        """
    ).fetchall()
    return {str(concept): int(count) for concept, count in rows}


def observed_concepts(connection: duckdb.DuckDBPyConnection, inputs: ReportInputs) -> list[str]:
    """Concepts with observations, most observed first."""
    rows = connection.execute(
        f"""
        SELECT concept_id FROM {inputs.observations}
        GROUP BY concept_id
        ORDER BY count(*) DESC, concept_id
        """
    ).fetchall()
    return [str(row[0]) for row in rows]


def concepts_observed_in_periods(
    connection: duckdb.DuckDBPyConnection,
    inputs: ReportInputs,
    *,
    periods: Sequence[tuple[pd.Timestamp, pd.Timestamp]],
    min_observations: int,
) -> list[str]:
    """Concepts with at least ``min_observations`` in every half-open period."""
    if not periods:
        return []
    counts = ", ".join(
        f"count(*) FILTER (WHERE coordinate >= ? AND coordinate < ?) AS period_{index}"
        for index in range(len(periods))
    )
    having = " AND ".join(f"period_{index} >= ?" for index in range(len(periods)))
    rows = connection.execute(
        f"""
        SELECT concept_id FROM (
            SELECT concept_id, {counts} FROM {inputs.observations} GROUP BY concept_id
        )
        WHERE {having}
        ORDER BY concept_id
        """,
        [
            *[value for start, end in periods for value in (start, end)],
            *[min_observations] * len(periods),
        ],
    ).fetchall()
    return [str(row[0]) for row in rows]


def observation_count(
    connection: duckdb.DuckDBPyConnection, inputs: ReportInputs, *, concept_id: str
) -> int:
    return int(
        connection.execute(
            f"SELECT count(*) FROM {inputs.observations} WHERE concept_id = ?",
            [concept_id],
        ).fetchone()[0]
    )


def sampled_observations(
    connection: duckdb.DuckDBPyConnection,
    inputs: ReportInputs,
    *,
    concept_id: str,
    sample_indices: Sequence[int],
) -> pd.DataFrame:
    """Observations at the given positions in coordinate order, with vectors.

    ``timestamp`` is the observation's coordinate; ``document_id`` is the
    embedding occurrence's document.
    """
    connection.register(
        "_tracecc_timeline_sample_indices", pd.DataFrame({"idx": list(sample_indices)})
    )
    try:
        frame = connection.execute(
            f"""
            WITH ordered AS (
                SELECT
                    row_number() OVER (
                        ORDER BY coordinate, embedding_document_id, embedding_occurrence_id
                    ) - 1 AS idx,
                    *
                FROM {inputs.observations}
                WHERE concept_id = ?
            )
            SELECT
                ordered.embedding_occurrence_id AS occurrence_id,
                ordered.embedding_document_id AS document_id,
                ordered.coordinate AS timestamp,
                ordered.coordinate_document_id,
                e.vector,
                o.matched_text AS term
            FROM ordered
            JOIN _tracecc_timeline_sample_indices s USING (idx)
            JOIN occurrence_embeddings e ON e.occurrence_id = ordered.embedding_occurrence_id
            JOIN occurrence_spans o ON o.occurrence_id = ordered.embedding_occurrence_id
            ORDER BY ordered.idx
            """,
            [concept_id],
        ).fetchdf()
    finally:
        connection.unregister("_tracecc_timeline_sample_indices")
    return frame


def occurrence_vectors(
    connection: duckdb.DuckDBPyConnection,
    inputs: ReportInputs,
    *,
    concept_id: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    """A concept's observations dated in ``[start, end)``, with vectors and text."""
    frame = connection.execute(
        f"""
        SELECT r.embedding_occurrence_id AS occurrence_id,
            r.embedding_document_id AS document_id, r.coordinate AS timestamp,
            r.coordinate_document_id, o.matched_text AS term, d.body AS context_text, e.vector
        FROM {inputs.observations} r
        JOIN occurrence_spans o ON o.occurrence_id = r.embedding_occurrence_id
        JOIN occurrence_embeddings e ON e.occurrence_id = r.embedding_occurrence_id
        JOIN documents d ON d.document_id = r.embedding_document_id
        WHERE r.concept_id = ? AND r.coordinate >= ? AND r.coordinate < ?
        ORDER BY r.coordinate, r.embedding_occurrence_id
        """,
        [concept_id, start, end],
    ).fetchdf()
    if frame.empty:
        return frame
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    return frame


def occurrence_context_examples(
    connection: duckdb.DuckDBPyConnection,
    *,
    concept_id: str,
    occurrence_ids: list[str],
    context_words: int,
    show_fields: Sequence[str] = (),
) -> dict[str, dict[str, object]]:
    """Context windows around the given occurrences, keyed by occurrence ID.

    ``fields`` holds the values at the ``show_fields`` metadata paths, skipping
    missing ones.
    """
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
                [json_extract_string(d.metadata, path) FOR path IN ?::TEXT[]] AS fields,
                d.body,
                o.char_start,
                o.char_end
            FROM occurrence_spans o
            JOIN documents d USING (document_id)
            JOIN _tracecc_context_occurrences w USING (occurrence_id)
            ORDER BY o.occurrence_id
            """,
            [list(show_fields)],
        ).fetchall()
    finally:
        connection.unregister("_tracecc_context_occurrences")

    examples: dict[str, dict[str, object]] = {}
    for (
        occurrence_id, document_id, matched_text,
        fields, text, char_start, char_end,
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
            "fields": [str(value) for value in fields if value not in (None, "")],
            "context_text": sliced.text,
            "highlight_start": sliced.target_span.start,
            "highlight_end": sliced.target_span.end,
        }
    return examples


def sample_occurrence_contexts(
    connection: duckdb.DuckDBPyConnection,
    inputs: ReportInputs,
    *,
    concept_id: str,
    start: pd.Timestamp | str,
    end: pd.Timestamp | str,
    limit: int = 20,
    context_words: int = 8,
    show_fields: Sequence[str] = (),
) -> pd.DataFrame:
    """Sample a concept's observations dated in ``[start, end)`` with their contexts.

    Each ``show_fields`` metadata path adds a column named after the path.
    """
    if limit <= 0:
        raise ValueError("limit must be positive")
    rows = connection.execute(
        f"""
        SELECT
            o.occurrence_id,
            r.concept_id,
            substring(d.body, o.char_start + 1, o.char_end - o.char_start) AS matched_text,
            o.document_id,
            r.coordinate AS timestamp,
            r.coordinate_document_id,
            o.char_start,
            o.char_end,
            d.title,
            [json_extract_string(d.metadata, path) FOR path IN ?::TEXT[]] AS fields,
            d.body AS text
        FROM {inputs.observations} r
        JOIN occurrence_spans o ON o.occurrence_id = r.embedding_occurrence_id
        JOIN documents d ON d.document_id = o.document_id
        WHERE r.concept_id = ? AND r.coordinate >= ? AND r.coordinate < ?
        ORDER BY r.coordinate, o.occurrence_id
        LIMIT ?
        """,
        [list(show_fields), concept_id, pd.Timestamp(start), pd.Timestamp(end), limit],
    ).fetchdf()
    if rows.empty:
        return pd.DataFrame(
            columns=[
                "occurrence_id",
                "concept_id",
                "matched_text",
                "document_id",
                "timestamp",
                "coordinate_document_id",
                "char_start",
                "char_end",
                "title",
                *show_fields,
                "snippet",
                "display_snippet",
            ]
        )
    spans = [
        (str(row["text"]), TextSpan(int(row["char_start"]), int(row["char_end"])))
        for _index, row in rows.iterrows()
    ]
    result = rows.drop(columns=["text", "fields"]).copy()
    for index, path in enumerate(show_fields):
        result[path] = [values[index] for values in rows["fields"]]
    result["snippet"] = [
        context_window(text, span, token_radius=_debug_context_words(context_words))
        for text, span in spans
    ]
    result["display_snippet"] = [
        context_window(text, span, token_radius=context_words) for text, span in spans
    ]
    return cast(pd.DataFrame, result)


def _debug_context_words(context_words: int) -> int:
    return max(context_words, math.ceil(context_words * 2.5))


def timeline_sample_indices(total_count: int, *, max_sample: int, seed: int) -> list[int]:
    """Sorted positions of a seeded sample of at most ``max_sample`` observations."""
    if max_sample <= 0:
        raise ValueError("max_sample must be positive")
    if total_count <= max_sample:
        return list(range(total_count))
    rng = np.random.default_rng(seed)
    return sorted(int(value) for value in rng.choice(total_count, size=max_sample, replace=False))
