"""Report data layer: every query that reports read occurrences through.

Report axis values come from two prepared layers; documents store no date:

- axis values (``tracecc.axis``): every document passing the report filters
  with its raw value, precision and bin on the report axis (corpus order
  without one);
- observations keyed by ``(concept_id, near_duplicate_id)``: one per concept and
  near-duplicate group, carrying the embedding occurrence (the group's concept
  representative, whose vector the group contributes, fixed before any report
  setting applies) and the axis source (the member that places the group on
  the axis), with provenance for both. Category axes add ``bin`` to that key,
  observing each group once per category. ``report_group_members`` exposes retained members.

A group is observed when one of its qualifying members passes the filters and
has a usable value. Its bin is the earliest bin among those members, ties
broken by ingestion position, then span offsets and occurrence ID; that member
is the axis source. For categories, choose that member separately
within each category. Concept membership comes from text rules only.
Representatives without a vector stop preparation, so no
report silently drops them.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Sequence
from dataclasses import dataclass, replace
from typing import cast

import duckdb
import numpy as np
import pandas as pd

from tracecc.axis import (
    AXIS_VALUES,
    TIMEZONE_POLICY,
    AnalysisAxis,
    Axis,
    AxisValues,
    Bins,
    ReportAxisError,
    ReportFilter,
    _filter_sql,
    resolve_axis_values,
)
from tracecc.db import warn_if_import_incomplete
from tracecc.resolution import (
    CONCEPT_MEMBERS,
    CONCEPT_OCCURRENCES,
    ensure_concept_occurrences,
)
from tracecc.text import TextSpan, context_slice, context_window

REPORT_OBSERVATIONS = "report_observations"
REPORT_GROUP_MEMBERS = "report_group_members"
NEAR_DUPLICATE_POLICY = (
    "each near-duplicate group counts once per concept; its vector comes from one fixed "
    "embedded occurrence (the earliest by position), while members passing the filters "
    "decide inclusion and the axis value, so a filtered report does not promise that "
    "the vector came from a member passing the filters"
)

# A date period is a half-open (start, end) pair of timestamps and selects the
# observations whose whole bin lies inside it; a position period is a half-open
# (start, end) pair of positions and selects by the axis source's position.
Period = tuple[pd.Timestamp, pd.Timestamp] | tuple[int, int]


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
    """Prepared axis-value and observation tables on one connection.

    ``groups`` counts concept groups considered, ``filtered_groups`` those with
    no member passing the filters and ``groups_without_value`` those whose
    members pass the filters but have no usable value; neither is observed.
    """

    axis_values: AxisValues
    groups: int = 0
    filtered_groups: int = 0
    groups_without_value: int = 0
    # Them by concept and raw value: (concept, raw, groups, up to
    # EXCLUDED_GROUP_EXAMPLES of their documents).
    unusable_groups: tuple[tuple[str, str | None, int, tuple[str, ...]], ...] = ()
    incomplete_import: bool = False
    observations: str = REPORT_OBSERVATIONS
    members: str = REPORT_GROUP_MEMBERS

    @property
    def axis(self) -> Axis | None:
        """The axis field, or None for corpus order."""
        return self.axis_values.axis

    @property
    def metadata_dtype(self) -> str | None:
        """``"date"``, ``"category"``, or None for corpus order."""
        return self.axis_values.metadata_dtype

    @property
    def analysis_axis(self) -> AnalysisAxis:
        return self.axis_values.analysis_axis

    def summary_lines(self) -> list[str]:
        """The report settings and exclusions, one plain-text statement per line."""
        return [setting.line for setting in self.settings()]

    def settings(self) -> list[ReportSetting]:
        """The report settings and exclusions, as label, value and examples."""
        values = self.axis_values
        if values.axis is None:
            settings = [ReportSetting("Axis", "none (corpus order, ingestion position)")]
        else:
            settings = [ReportSetting(
                "Axis", f"{values.axis.path}, dtype {values.metadata_dtype} "
                f"({values.dtype_reason})",
            )]
        if values.metadata_dtype is None:
            edges = ", ".join(f"{edge:,}" for edge in values.position_edges)
            settings.append(ReportSetting(
                "Bins", f"{values.bin_description} over the positions of the documents "
                f"passing the filters; edges {edges}",
            ))
            if values.source_files > 1:
                settings.append(ReportSetting(
                    "Warning", f"corpus order mixes {values.source_files} source files; "
                    "file order can be arbitrary and is not evidence of chronology. "
                    "Prefer a date axis or reorder positions by a field",
                ))
        elif values.metadata_dtype == "category":
            settings.append(ReportSetting(
                "Bins", f"{values.bin_description}; each group counts once in each "
                "category represented by members passing the filters. Category order: "
                + ", ".join(values.analysis_axis.labels),
            ))
            settings.append(ReportSetting(
                "Categories", "they can overlap; totals across categories count memberships",
            ))
        else:
            settings.append(ReportSetting(
                "Bins", f"{values.bin_description}, anchored to the calendar; a group's "
                "bin is the earliest bin among its members passing the filters, ties "
                "broken by position",
            ))
            settings.append(ReportSetting("Timezone", TIMEZONE_POLICY))
        if values.filters:
            listed = " AND ".join(item.spec for item in values.filters)
            settings.append(ReportSetting(
                "Filters", f"{listed} ({values.documents:,} documents pass); a group "
                "counts if any of its qualifying members passes",
            ))
        else:
            settings.append(ReportSetting("Filters", "none"))
        for item in values.excluded:
            settings.append(ReportSetting(
                "Excluded documents",
                f"{_EXCLUSIONS[item.reason]}: {item.count:,} of {values.documents:,} "
                "passing the filters",
                tuple(
                    document_id if raw is None else f"{document_id} ({raw!r})"
                    for document_id, raw in item.examples
                ),
            ))
        if self.groups_without_value:
            by_concept: dict[str, list[tuple[str | None, int, tuple[str, ...]]]] = {}
            for concept, raw, count, documents in self.unusable_groups:
                by_concept.setdefault(concept, []).append((raw, count, documents))
            settings.append(ReportSetting(
                "Excluded occurrences",
                f"{self.groups_without_value:,} of {self.groups:,} passages: no usable "
                "axis value in any of their documents",
                tuple(
                    f"{concept} {sum(count for _raw, count, _docs in values):,}: "
                    + ", ".join(
                        f"{'no value' if raw is None else repr(raw)} {count:,}"
                        for raw, count, _docs in values
                    )
                    for concept, values in by_concept.items()
                ),
                tuple(
                    "; ".join(
                        f"{'no value' if raw is None else repr(raw)}: {', '.join(docs)}"
                        for raw, _count, docs in values
                    )
                    for values in by_concept.values()
                ),
            ))
        if self.filtered_groups:
            settings.append(ReportSetting(
                "Concept groups with no member passing the filters",
                f"{self.filtered_groups:,} of {self.groups:,}",
            ))
        settings.append(ReportSetting("Near duplicates", NEAR_DUPLICATE_POLICY))
        if self.incomplete_import:
            settings.append(ReportSetting("Warning", "the latest import is incomplete"))
        return settings


@dataclass(frozen=True)
class ReportSetting:
    """One report setting or exclusion: its label, value and example documents."""

    label: str
    text: str
    examples: tuple[str, ...] = ()
    # Hover text for each example, such as the documents behind it.
    example_titles: tuple[str, ...] = ()
    # The other values this setting can take, and how to set them.
    options: str = ""

    @property
    def line(self) -> str:
        """The setting as one plain-text statement."""
        listed = f"; for example {', '.join(self.examples)}" if self.examples else ""
        return f"{self.label}: {self.text}{listed}."


# Documents named per excluded value in the report settings' hover.
EXCLUDED_GROUP_EXAMPLES = 10

_EXCLUSIONS = {
    "missing": "missing value",
    "unparseable": "value not parseable as a date",
    "year only": "year-only value in bins finer than a year",
    "invalid category": "value with no nonempty scalar category",
}


def prepare_report_inputs(
    connection: duckdb.DuckDBPyConnection,
    *,
    axis: Axis | None = None,
    concepts: Collection[str] | None = None,
    bins: Bins | str | None = None,
    filters: Sequence[ReportFilter] = (),
    categories: Sequence[str] = (),
) -> ReportInputs:
    """Resolve axis values and per-group observations for a report.

    ``axis`` is the axis field; None (the default) uses corpus order.
    ``bins`` is the bin size (``3M``, ``1Y``, ... for dates, default 3M; a
    count of equal-width bins for corpus order, default 20); values are
    compared at that bin. ``filters`` select eligible members. ``concepts``
    limits observations to those concepts. Concepts are resolved with the
    stored rules unless the caller already resolved them on this connection.
    Raises ``ReportAxisError`` for axes reports cannot use and
    ``MissingVectorsError`` when an observation's embedding occurrence has no
    vector.
    """
    incomplete = warn_if_import_incomplete(connection)
    ensure_concept_occurrences(connection)
    axis_values = resolve_axis_values(
        connection,
        axis,
        bins=bins,
        filters=filters,
        categories=categories,
    )
    wanted = None if concepts is None else sorted(set(concepts))
    connection.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE {REPORT_GROUP_MEMBERS} AS
        SELECT c.concept_id, c.near_duplicate_id, c.occurrence_id, c.char_start, c.char_end,
               c.representative AND m.document_id = c.document_id AS embedded,
               m.document_id, m.position,
               k.document_id IS NOT NULL AS passes_filters,
               coalesce(k.status = 'usable', false) AS usable,
               k.raw, k.precision, k.bin, k.bin_label, k.bin_start, k.bin_end
        FROM {CONCEPT_OCCURRENCES} c
        JOIN {CONCEPT_MEMBERS} m USING (concept_id, occurrence_id)
        LEFT JOIN {AXIS_VALUES} k ON k.document_id = m.document_id
        WHERE $concepts::TEXT[] IS NULL OR list_contains($concepts::TEXT[], c.concept_id)
        """,
        {"concepts": wanted},
    )
    category_partition = ", bin" if axis_values.metadata_dtype == "category" else ""
    filter_where, filter_parameters = _filter_sql(axis_values.filters)
    # The representative row (the embedded occurrence) exists for every group;
    # the earliest usable member at the report's bin is the axis source.
    connection.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE {REPORT_OBSERVATIONS} AS
        WITH axis_source AS (
            SELECT * FROM {REPORT_GROUP_MEMBERS}
            WHERE usable
            QUALIFY row_number() OVER (
                PARTITION BY concept_id, near_duplicate_id{category_partition}
                ORDER BY bin, position, char_start, char_end, occurrence_id
            ) = 1
        ),
        reach AS (
            SELECT concept_id, near_duplicate_id, bool_or(passes_filters) AS passes_filters
            FROM {REPORT_GROUP_MEMBERS}
            GROUP BY ALL
        )
        SELECT r.concept_id, r.near_duplicate_id, $dtype::TEXT AS metadata_dtype,
               k.bin, k.bin_label, k.bin_start, k.bin_end,
               r.occurrence_id AS embedding_occurrence_id,
               r.document_id AS embedding_document_id,
               d.position AS embedding_position,
               CASE WHEN $path IS NOT NULL
                    THEN json_extract_string(d.metadata, $path) END AS embedding_raw,
               e.document_id IS NOT NULL AS embedding_passes_filters,
               k.document_id AS axis_document_id,
               k.position AS axis_position,
               k.raw AS axis_raw,
               k.precision AS axis_precision,
               reach.passes_filters
        FROM {CONCEPT_OCCURRENCES} r
        JOIN documents d ON d.document_id = r.document_id
        JOIN reach USING (concept_id, near_duplicate_id)
        LEFT JOIN axis_source k USING (concept_id, near_duplicate_id)
        LEFT JOIN (
            SELECT document_id FROM documents d {filter_where}
        ) e ON e.document_id = r.document_id
        WHERE r.representative
          AND ($concepts::TEXT[] IS NULL OR list_contains($concepts::TEXT[], r.concept_id))
        """,
        {
            "concepts": wanted,
            "dtype": axis_values.metadata_dtype,
            "path": None if axis is None else axis.path,
            **filter_parameters,
        },
    )
    groups, filtered, without_value = connection.execute(
        f"""
        SELECT count(*), count(*) FILTER (WHERE NOT passes_filters),
               count(*) FILTER (WHERE passes_filters AND NOT usable)
        FROM (
            SELECT concept_id, near_duplicate_id, bool_or(passes_filters) AS passes_filters,
                   bool_or(bin IS NOT NULL) AS usable
            FROM {REPORT_OBSERVATIONS} GROUP BY ALL
        )
        """
    ).fetchone()
    # The excluded groups by concept and raw value, with a few documents each.
    unusable = connection.execute(
        f"""
        SELECT concept_id, raw, count(*) AS groups,
               list(DISTINCT document ORDER BY document)[:{EXCLUDED_GROUP_EXAMPLES}]
        FROM (
            SELECT concept_id,
                   any_value(embedding_raw ORDER BY embedding_position) AS raw,
                   any_value(embedding_document_id ORDER BY embedding_position) AS document
            FROM {REPORT_OBSERVATIONS}
            GROUP BY concept_id, near_duplicate_id
            HAVING bool_or(passes_filters) AND NOT bool_or(bin IS NOT NULL)
        )
        GROUP BY ALL ORDER BY concept_id, groups DESC, raw
        """
    ).fetchall()
    connection.execute(f"DELETE FROM {REPORT_OBSERVATIONS} WHERE bin IS NULL")
    connection.execute(f"ALTER TABLE {REPORT_OBSERVATIONS} DROP COLUMN passes_filters")
    if groups and filtered + without_value == groups:
        raise ReportAxisError(
            f"No concept group has a member passing the filters with a usable value on "
            f"the axis {axis_values.axis_spec!r}: of {groups:,} groups, {filtered:,} have no "
            f"member passing the filters and {without_value:,} no usable value"
        )
    missing = missing_observation_vectors(connection)
    if missing:
        raise MissingVectorsError(missing)
    if axis_values.metadata_dtype == "date":
        # Show only the calendar bins the included concepts reach; the bins
        # themselves stay fixed, and every concept shares the clipped axis.
        first, last = connection.execute(
            f"SELECT min(bin), max(bin) FROM {REPORT_OBSERVATIONS}"
        ).fetchone()
        if first is not None:
            axis_values = replace(
                axis_values, analysis_axis=axis_values.analysis_axis.clipped(int(first), int(last))
            )
    return ReportInputs(
        axis_values,
        groups=int(groups),
        filtered_groups=int(filtered),
        groups_without_value=int(without_value),
        unusable_groups=tuple(
            (str(concept), None if raw is None else str(raw), int(count), tuple(documents))
            for concept, raw, count, documents in unusable
        ),
        incomplete_import=incomplete,
    )


def missing_observation_vectors(connection: duckdb.DuckDBPyConnection) -> dict[str, int]:
    """Count prepared observations whose embedding occurrence has no vector, per concept.

    Groups without a usable axis value are not observations and need no vector.
    """
    rows = connection.execute(
        f"""
        SELECT o.concept_id, count(DISTINCT o.embedding_occurrence_id)
        FROM {REPORT_OBSERVATIONS} o
        ANTI JOIN occurrence_embeddings e ON e.occurrence_id = o.embedding_occurrence_id
        GROUP BY o.concept_id
        ORDER BY count(*) DESC, o.concept_id
        """
    ).fetchall()
    return {str(concept): int(count) for concept, count in rows}


def _period_clause(inputs: ReportInputs, alias: str = "") -> str:
    """SQL selecting observations in the half-open period ``[?, ?)``."""
    if inputs.metadata_dtype is None:
        return f"{alias}axis_position >= ? AND {alias}axis_position < ?"
    return f"{alias}bin_start >= ? AND {alias}bin_end <= ?"


def _period_values(inputs: ReportInputs, period: Sequence[object]) -> list[object]:
    if inputs.metadata_dtype == "category":
        raise ValueError("Category axes do not support period selections")
    start, end = period
    if inputs.metadata_dtype is None:
        if isinstance(start, pd.Timestamp) or isinstance(end, pd.Timestamp):
            raise ValueError("corpus order periods select positions, not dates")
        return [int(cast(int, start)), int(cast(int, end))]
    bounds = [pd.Timestamp(cast(str, start)), pd.Timestamp(cast(str, end))]
    bins = inputs.axis_values.bins
    months = bins.months or 1
    for bound in bounds:
        if (
            bound != bound.normalize()
            or bound.day != 1
            or (bound.year * 12 + bound.month - 1) % months
        ):
            raise ValueError(
                f"{bound} is not a boundary of {bins.spec} bins; date periods select whole bins"
            )
    return list(bounds)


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
    periods: Sequence[Period],
    min_observations: int,
) -> list[str]:
    """Concepts with at least ``min_observations`` in every half-open period."""
    if not periods:
        return []
    counts = ", ".join(
        f"count(*) FILTER (WHERE {_period_clause(inputs)}) AS period_{index}"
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
            *[value for period in periods for value in _period_values(inputs, period)],
            *[min_observations] * len(periods),
        ],
    ).fetchall()
    return [str(row[0]) for row in rows]


def observation_count(
    connection: duckdb.DuckDBPyConnection, inputs: ReportInputs, *, concept_id: str
) -> int:
    count = (
        "count(DISTINCT embedding_occurrence_id)"
        if inputs.metadata_dtype == "category"
        else "count(*)"
    )
    return int(
        connection.execute(
            f"SELECT {count} "
            f"FROM {inputs.observations} WHERE concept_id = ?",
            [concept_id],
        ).fetchone()[0]
    )


_ORDER = "bin, axis_position, embedding_occurrence_id"
# Axis-value and provenance columns every observation query returns.
_AXIS_COLUMNS = """
    {r}metadata_dtype, {r}bin, {r}bin_label,
    {r}axis_document_id, {r}axis_position, {r}axis_raw,
    {r}embedding_position, {r}embedding_raw, {r}embedding_passes_filters
"""


def sampled_observations(
    connection: duckdb.DuckDBPyConnection,
    inputs: ReportInputs,
    *,
    concept_id: str,
    sample_indices: Sequence[int],
    comparison_path: str | None = None,
    unit_path: str | None = None,
) -> pd.DataFrame:
    """Sample observations with vectors, returning category memberships together.

    Indices select observations in embedding-occurrence-ID order, and rows
    come back in that order, so that neither the sample nor the clustering
    depends on the axis or its bins. For categories, indices select unique
    representatives, and every category membership of the selected group is
    returned.

    ``document_id`` is the embedding occurrence's document; the ``axis_*``
    columns describe the group's axis value and its axis source. With
    ``comparison_path``, ``comparison_raw`` holds the axis source's value at that
    metadata path, so a group is compared where the axis places it. With
    ``unit_path``, ``unit`` holds the embedding document's value at that path
    (the unit that permutation tests and bootstraps resample), else its ID.
    """
    connection.register(
        "_tracecc_sample_indices", pd.DataFrame({"idx": list(sample_indices)})
    )
    if inputs.metadata_dtype == "category":
        ordered_sql = f"""
            SELECT row_number() OVER (ORDER BY embedding_occurrence_id) - 1 AS idx,
                   concept_id, embedding_occurrence_id
            FROM {inputs.observations} WHERE concept_id = $concept_id
            GROUP BY concept_id, embedding_occurrence_id
        """
        selection = f"""
            SELECT o.*, g.idx FROM ({ordered_sql}) g
            JOIN _tracecc_sample_indices s USING (idx)
            JOIN {inputs.observations} o USING (concept_id, embedding_occurrence_id)
        """
    else:
        selection = f"""
            SELECT * FROM (
                SELECT row_number() OVER (ORDER BY embedding_occurrence_id) - 1 AS idx, *
                FROM {inputs.observations} WHERE concept_id = $concept_id
            ) JOIN _tracecc_sample_indices s USING (idx)
        """
    try:
        frame = connection.execute(
            f"""
            WITH ordered AS ({selection})
            SELECT
                ordered.embedding_occurrence_id AS occurrence_id,
                ordered.embedding_document_id AS document_id,
                {_AXIS_COLUMNS.format(r="ordered.")},
                e.vector,
                o.matched_text AS term, o.lemma, o.hyphen_joined,
                CASE WHEN $comparison_path IS NOT NULL
                     THEN json_extract_string(a.metadata, $comparison_path) END AS comparison_raw,
                coalesce(
                    CASE WHEN $unit_path IS NOT NULL
                         THEN json_extract_string(u.metadata, $unit_path) END,
                    ordered.embedding_document_id
                ) AS unit
            FROM ordered
            JOIN occurrence_embeddings e ON e.occurrence_id = ordered.embedding_occurrence_id
            JOIN occurrence_spans o ON o.occurrence_id = ordered.embedding_occurrence_id
            LEFT JOIN documents a ON a.document_id = ordered.axis_document_id
            LEFT JOIN documents u ON u.document_id = ordered.embedding_document_id
            ORDER BY ordered.idx, ordered.bin
            """,
            {"concept_id": concept_id, "comparison_path": comparison_path,
             "unit_path": unit_path},
        ).fetchdf()
    finally:
        connection.unregister("_tracecc_sample_indices")
    return frame


def metadata_fields(connection: duckdb.DuckDBPyConnection, sample: int = 5000) -> list[str]:
    """The metadata JSON paths of the documents, from a sample, most common first."""
    rows = connection.execute(
        f"""
        SELECT key, count(*) FROM (
            SELECT unnest(json_keys(metadata)) AS key
            FROM (SELECT metadata FROM documents USING SAMPLE {int(sample)})
        ) GROUP BY key ORDER BY 2 DESC, 1
        """
    ).fetchall()
    return [f"$.{key}" for key, _count in rows]


def dataset_counts(
    connection: duckdb.DuckDBPyConnection, inputs: ReportInputs, words: int,
) -> list[tuple[str, int, str]]:
    """The dataset behind a report, as (label, count, note) rows for its overview.

    ``words`` counts the words of the report's documents (``bin_word_counts``).
    """
    documents, unique = connection.execute(
        "SELECT count(*), count(DISTINCT exact_duplicate_id) FROM documents"
    ).fetchone() or (0, 0)
    spans, groups = connection.execute(
        "SELECT count(*), count(DISTINCT near_duplicate_id) FROM occurrence_spans"
    ).fetchone() or (0, 0)
    (embedded,) = connection.execute(
        "SELECT count(*) FROM occurrence_embeddings"
    ).fetchone() or (0,)
    values = inputs.axis_values

    def share(part: int, whole: int) -> str:
        return f"{part / whole:.1%} of " if whole else ""

    rows = [
        ("Documents", documents, "the text units ingested (articles, paragraphs or "
         "sentences, as the dataset was prepared)"),
        ("Exact duplicates", documents - unique,
         f"{share(documents - unique, documents)}documents repeat another's text; each "
         "text counts once"),
    ]
    if values.filters:
        rows.append(("Passing the filters", values.documents, "documents"))
    rows += [
        ("In the report", values.usable,
         f"{share(values.usable, values.documents)}documents have a usable axis value"),
        ("Words", words, "in the report's documents, each exact duplicate once"),
        ("Matched occurrences", spans, "of all concepts' rules, in all documents"),
        ("Near-duplicate occurrences", spans - groups,
         f"{share(spans - groups, spans)}occurrences repeat a passage found elsewhere; "
         "each group counts once"),
        ("Embedded occurrences", embedded, "occurrences with a vector; a near-duplicate group "
         "uses one"),
    ]
    return rows


def bin_word_counts(connection: duckdb.DuckDBPyConnection, inputs: ReportInputs) -> dict[int, int]:
    """Words per report bin, the exposure that concept frequencies are relative to.

    A word is a run of letters, digits or underscores in the body (the scanned
    text). Each exact-duplicate group counts once, at its earliest usable member
    passing the filters, as a concept group does; on a category axis, once per
    category. Near-duplicate documents count separately, though a concept counts
    each near-duplicate group once, so rates in heavily reprinted text are low.
    """
    category_partition = ", k.bin" if inputs.metadata_dtype == "category" else ""
    rows = connection.execute(
        f"""
        WITH counted AS (
            SELECT k.document_id, k.bin FROM {inputs.axis_values.table} k
            JOIN documents d USING (document_id)
            WHERE k.status = 'usable'
            QUALIFY row_number() OVER (
                PARTITION BY d.exact_duplicate_id{category_partition}
                ORDER BY k.bin, k.position
            ) = 1
        )
        SELECT c.bin, sum(len(regexp_extract_all(d.body, '[\\pL\\pN_]+')))
        FROM counted c JOIN documents d USING (document_id)
        GROUP BY c.bin
        """
    ).fetchall()
    return {int(key): int(words) for key, words in rows}


def occurrence_vectors(
    connection: duckdb.DuckDBPyConnection,
    inputs: ReportInputs,
    *,
    concept_id: str,
    start: object,
    end: object,
) -> pd.DataFrame:
    """A concept's observations in the period ``[start, end)``, with vectors and text.

    Dates select observations whose bin lies inside the period; positions select
    by the axis source's position.
    """
    return connection.execute(
        f"""
        SELECT r.embedding_occurrence_id AS occurrence_id,
            r.embedding_document_id AS document_id,
            {_AXIS_COLUMNS.format(r="r.")},
            o.matched_text AS term, d.body AS context_text, e.vector
        FROM {inputs.observations} r
        JOIN occurrence_spans o ON o.occurrence_id = r.embedding_occurrence_id
        JOIN occurrence_embeddings e ON e.occurrence_id = r.embedding_occurrence_id
        JOIN documents d ON d.document_id = r.embedding_document_id
        WHERE r.concept_id = ? AND {_period_clause(inputs, "r.")}
        ORDER BY {", ".join(f"r.{column.strip()}" for column in _ORDER.split(","))}
        """,
        [concept_id, *_period_values(inputs, (start, end))],
    ).fetchdf()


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
    start: object,
    end: object,
    limit: int = 20,
    context_words: int = 8,
    show_fields: Sequence[str] = (),
) -> pd.DataFrame:
    """Sample a concept's observations in the period ``[start, end)`` with their contexts.

    Periods select as in ``occurrence_vectors``. Each ``show_fields`` metadata
    path adds a column named after the path.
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
            {_AXIS_COLUMNS.format(r="r.")},
            o.char_start,
            o.char_end,
            d.title,
            [json_extract_string(d.metadata, path) FOR path IN ?::TEXT[]] AS fields,
            d.body AS text
        FROM {inputs.observations} r
        JOIN occurrence_spans o ON o.occurrence_id = r.embedding_occurrence_id
        JOIN documents d ON d.document_id = o.document_id
        WHERE r.concept_id = ? AND {_period_clause(inputs, "r.")}
        ORDER BY {", ".join(f"r.{column.strip()}" for column in _ORDER.split(","))}
        LIMIT ?
        """,
        [list(show_fields), concept_id, *_period_values(inputs, (start, end)), limit],
    ).fetchdf()
    if rows.empty:
        return pd.DataFrame(
            columns=[
                *[column for column in rows.columns if column not in {"text", "fields"}],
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


def observation_sample_indices(total_count: int, *, max_sample: int, seed: int) -> list[int]:
    """Sorted positions of a seeded sample of at most ``max_sample`` observations."""
    if max_sample <= 0:
        raise ValueError("max_sample must be positive")
    if total_count <= max_sample:
        return list(range(total_count))
    rng = np.random.default_rng(seed)
    return sorted(int(value) for value in rng.choice(total_count, size=max_sample, replace=False))
