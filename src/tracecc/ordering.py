"""Report orderings: settings and per-document coordinates.

An ordering is a report setting, written ``PATH[:type]``: a DuckDB JSON path
into document metadata, optionally forcing its kind with ``:date`` or
``:category``, or ``position`` for corpus order (ingestion position), which is
what reports use without one. The type is split at the last ``:`` outside
double quotes, so ``$."a:b"`` is a path. Nothing about orderings is stored.

This module interprets corpus metadata for a report. ``resolve_document_coordinates``
is the first of the two resolution layers: it gives every document that passes
the report filters its value on the ordering (``document_id -> raw value,
precision, bin``), in bulk SQL. Observations per concept and near-duplicate group
are built from it in ``tracecc.report_data``.

Dates are parsed as date-times (with fractional seconds), dates, year-months
(``1923-05``) and years (``1923``), keeping their precision; unknown parts are
never filled in. Offsets, including ``Z``, are ignored (wall-clock). Values are
compared at the report's bin (month, quarter or year); year-only values have no
month or quarter bin. Position orderings use equal-width bins over the positions
of the documents that pass the filters.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Literal

import duckdb

OrderingKind = Literal["position", "date", "category"]
DateBin = Literal["month", "quarter", "year"]
POSITION = "position"
_TYPES: tuple[OrderingKind, ...] = ("date", "category")
DATE_BINS: tuple[DateBin, ...] = ("month", "quarter", "year")
DEFAULT_DATE_BIN: DateBin = "month"
DEFAULT_POSITION_BINS = 20
DOCUMENT_COORDINATES = "report_document_coordinates"
TIMEZONE_POLICY = "dates are read wall-clock: supplied offsets, including Z, are ignored"
EXAMPLE_LIMIT = 5


class ReportOrderingError(ValueError):
    """Raised when a report cannot use the requested ordering."""


@dataclass(frozen=True)
class Ordering:
    """A report ordering: ``position``, or a metadata path with an optional kind.

    ``kind`` is None when the kind of a path is to be detected from its values.
    """

    path: str | None
    kind: OrderingKind | None

    @property
    def is_position(self) -> bool:
        return self.kind == "position"

    @property
    def spec(self) -> str:
        if self.path is None:
            return POSITION
        return self.path if self.kind is None else f"{self.path}:{self.kind}"


POSITION_ORDERING = Ordering(None, "position")


def parse_ordering(value: str) -> Ordering:
    """Parse ``position`` or ``PATH[:date|:category]``."""
    text = value.strip()
    if text == POSITION:
        return POSITION_ORDERING
    path, kind = text, None
    split = _last_unquoted(text, ":")
    if split is not None:
        path, suffix = text[:split], text[split + 1 :]
        if suffix not in _TYPES:
            raise ValueError(
                f"Unknown ordering type {suffix!r} in {value!r}; use :date or :category, "
                "and quote keys containing ':' as in '$.\"a:b\"'"
            )
        kind = suffix
    if not path.startswith("$"):
        raise ValueError(
            f"Ordering {value!r} must be 'position' or a JSON path such as '$.published'"
        )
    return Ordering(path, kind)


@dataclass(frozen=True)
class ReportFilter:
    """An equality filter: a document passes if its value at ``path`` is one of ``values``.

    A JSON array passes if any of its elements is one of the values. Values are
    compared as text, as ``json_extract_string`` returns them.
    """

    path: str
    values: tuple[str, ...]

    @property
    def spec(self) -> str:
        return f"{self.path}={','.join(self.values)}"


def parse_filter(value: str) -> ReportFilter:
    """Parse ``PATH=V1,V2``; the path ends at the first ``=`` outside double quotes."""
    text = value.strip()
    split = _first_unquoted(text, "=")
    if split is None:
        raise ValueError(f"Filter {value!r} must look like '$.field=value1,value2'")
    path = text[:split].strip()
    if not path.startswith("$"):
        raise ValueError(f"Filter {value!r} must start with a JSON path such as '$.source'")
    values = tuple(item.strip() for item in text[split + 1 :].split(","))
    if not any(values):
        raise ValueError(f"Filter {value!r} names no values")
    return ReportFilter(path, tuple(item for item in values if item))


def _last_unquoted(text: str, character: str) -> int | None:
    quoted = False
    found = None
    for index, current in enumerate(text):
        if current == '"':
            quoted = not quoted
        elif current == character and not quoted:
            found = index
    return found


def _first_unquoted(text: str, character: str) -> int | None:
    quoted = False
    for index, current in enumerate(text):
        if current == '"':
            quoted = not quoted
        elif current == character and not quoted:
            return index
    return None


@dataclass(frozen=True)
class ExcludedValues:
    """Documents left out of a report for one reason, with a few examples.

    ``examples`` are ``(document_id, raw value)`` pairs.
    """

    reason: str
    count: int
    examples: tuple[tuple[str, str | None], ...] = ()


@dataclass(frozen=True)
class DocumentCoordinates:
    """The resolved first layer: one row per document passing the filters.

    ``kind`` is the effective ordering kind and ``kind_reason`` says how it was
    chosen. ``documents`` counts documents passing the filters and ``usable``
    those with a value at the report's bin. ``position_edges`` (position
    orderings) are the bin edges: bin ``i`` holds positions
    ``edges[i] <= p < edges[i + 1]``.
    """

    ordering: Ordering
    kind: OrderingKind
    kind_reason: str
    date_bin: DateBin | None
    position_edges: tuple[int, ...]
    documents: int
    usable: int
    filters: tuple[ReportFilter, ...] = ()
    source_files: int = 0
    excluded: tuple[ExcludedValues, ...] = field(default_factory=tuple)
    table: str = DOCUMENT_COORDINATES

    @property
    def bin_description(self) -> str:
        if self.kind == "position":
            return f"{len(self.position_edges) - 1} equal-width position bins"
        return f"{self.date_bin} bins"


def resolve_document_coordinates(
    connection: duckdb.DuckDBPyConnection,
    ordering: Ordering,
    *,
    date_bin: DateBin = DEFAULT_DATE_BIN,
    position_bins: int = DEFAULT_POSITION_BINS,
    filters: Sequence[ReportFilter] = (),
) -> DocumentCoordinates:
    """Create the temporary per-document coordinate table for a report.

    Columns: document_id, position, raw (the metadata value as text), precision
    (``datetime``, ``day``, ``month``, ``year`` or ``position``), status
    (``usable``, ``missing``, ``unparseable`` or ``year only``), bin (a sortable
    integer key), bin_label, and for dates bin_start and bin_end (the bin's
    half-open calendar range). Only documents passing every filter get a row.

    Raises ``ReportOrderingError`` for category orderings, which are not
    supported yet, and when no document has a usable value.
    """
    if date_bin not in DATE_BINS:
        raise ValueError(f"date bin must be one of {', '.join(DATE_BINS)}")
    if position_bins <= 0:
        raise ValueError("the number of position bins must be positive")
    filters = tuple(filters)
    where, parameters = _filter_sql(filters)
    filtered = f"SELECT document_id, position, source_file, metadata FROM documents d {where}"
    documents, first, last, source_files = connection.execute(
        f"""
        SELECT count(*), min(position), max(position), count(DISTINCT source_file)
        FROM ({filtered})
        """,
        parameters,
    ).fetchone()
    if not documents:
        raise ReportOrderingError("No document passes the report filters")
    if ordering.path is None:
        coordinates = _position_coordinates(
            connection, ordering, filtered, parameters, int(first), int(last), position_bins
        )
    else:
        coordinates = _date_coordinates(connection, ordering, filtered, parameters, date_bin)
    return replace(
        coordinates, filters=filters, documents=int(documents), source_files=int(source_files)
    )


def _filter_sql(filters: Sequence[ReportFilter]) -> tuple[str, dict[str, object]]:
    clauses = []
    parameters: dict[str, object] = {}
    for index, item in enumerate(filters):
        path, values = f"filter_path_{index}", f"filter_values_{index}"
        parameters[path] = item.path
        parameters[values] = list(item.values)
        clauses.append(
            f"""(CASE WHEN json_type(d.metadata, ${path}) = 'ARRAY'
                 THEN list_has_any(
                     json_extract_string(json_extract(d.metadata, ${path}), '$[*]'),
                     ${values}::TEXT[])
                 ELSE list_contains(${values}::TEXT[], json_extract_string(d.metadata, ${path}))
                 END)"""
        )
    return ("WHERE " + " AND ".join(clauses) if clauses else ""), parameters


def _position_coordinates(
    connection: duckdb.DuckDBPyConnection,
    ordering: Ordering,
    filtered: str,
    parameters: dict[str, object],
    first: int,
    last: int,
    bins: int,
) -> DocumentCoordinates:
    span = last - first + 1
    edges = tuple([first + -(-index * span // bins) for index in range(bins)] + [last + 1])
    labels = [
        f"positions {edges[index]:,}-{edges[index + 1] - 1:,}"
        if edges[index + 1] - 1 > edges[index]
        else f"position {edges[index]:,}"
        for index in range(bins)
    ]
    connection.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE {DOCUMENT_COORDINATES} AS
        SELECT document_id, position, NULL::TEXT AS raw, 'position' AS precision,
               'usable' AS status, bin, $labels[bin + 1] AS bin_label,
               NULL::TIMESTAMP AS bin_start, NULL::TIMESTAMP AS bin_end
        FROM (
            SELECT document_id, position,
                   (position - $first) * $bins // $span AS bin
            FROM ({filtered})
        )
        """,
        {**parameters, "labels": labels, "first": first, "bins": bins, "span": span},
    )
    usable = int(connection.execute(f"SELECT count(*) FROM {DOCUMENT_COORDINATES}").fetchone()[0])
    return DocumentCoordinates(
        ordering=ordering,
        kind="position",
        kind_reason="position: corpus order (ingestion position)",
        date_bin=None,
        position_edges=edges,
        documents=usable,
        usable=usable,
    )


# A value's precision, from the most to the least specific form it matches.
# Day values are recognized before date-times so a bare date keeps day precision.
_DATE_SQL = r"""
WITH raw AS (
    SELECT document_id, position, source_file,
           nullif(trim(json_extract_string(metadata, $path)), '') AS raw
    FROM ({filtered})
),
parsed AS (
    SELECT *,
        CASE
            WHEN raw IS NULL THEN NULL
            WHEN regexp_full_match(raw, '\d{{4}}') THEN 'year'
            WHEN regexp_full_match(raw, '\d{{4}}-(0?[1-9]|1[0-2])') THEN 'month'
            WHEN regexp_full_match(raw, '\d{{4}}-\d{{1,2}}-\d{{1,2}}')
                 AND try_cast(raw AS DATE) IS NOT NULL THEN 'day'
            WHEN isfinite(try_cast(raw AS TIMESTAMP)) THEN 'datetime'
        END AS precision
    FROM raw
),
parts AS (
    SELECT *,
        CASE precision
            WHEN 'year' THEN CAST(raw AS INTEGER)
            WHEN 'month' THEN CAST(split_part(raw, '-', 1) AS INTEGER)
            ELSE year(try_cast(raw AS TIMESTAMP))
        END AS year_value,
        CASE precision
            WHEN 'year' THEN NULL
            WHEN 'month' THEN CAST(split_part(raw, '-', 2) AS INTEGER)
            ELSE month(try_cast(raw AS TIMESTAMP))
        END AS month_value
    FROM parsed
),
classified AS (
    SELECT *,
        CASE
            WHEN raw IS NULL THEN 'missing'
            WHEN precision IS NULL THEN 'unparseable'
            WHEN precision = 'year' AND $date_bin <> 'year' THEN 'year only'
            ELSE 'usable'
        END AS status,
        CASE $date_bin
            WHEN 'year' THEN 1
            WHEN 'quarter' THEN (month_value - 1) // 3 * 3 + 1
            ELSE month_value
        END AS bin_month
    FROM parts
)
SELECT document_id, position, raw, precision, status,
    CASE WHEN status <> 'usable' THEN NULL
         WHEN $date_bin = 'year' THEN year_value
         WHEN $date_bin = 'quarter' THEN year_value * 4 + (bin_month - 1) // 3
         ELSE year_value * 12 + bin_month - 1
    END AS bin,
    CASE WHEN status <> 'usable' THEN NULL
         WHEN $date_bin = 'year' THEN printf('%04d', year_value)
         WHEN $date_bin = 'quarter' THEN printf('%04d-Q%d', year_value, (bin_month - 1) // 3 + 1)
         ELSE printf('%04d-%02d', year_value, bin_month)
    END AS bin_label,
    CASE WHEN status = 'usable' THEN make_timestamp(year_value, bin_month, 1, 0, 0, 0) END
        AS bin_start,
    CASE WHEN status = 'usable' THEN make_timestamp(year_value, bin_month, 1, 0, 0, 0)
        + CASE $date_bin WHEN 'year' THEN INTERVAL 1 YEAR
                         WHEN 'quarter' THEN INTERVAL 3 MONTH
                         ELSE INTERVAL 1 MONTH END
    END AS bin_end
FROM classified
"""


def _date_coordinates(
    connection: duckdb.DuckDBPyConnection,
    ordering: Ordering,
    filtered: str,
    parameters: dict[str, object],
    date_bin: DateBin,
) -> DocumentCoordinates:
    connection.execute(
        f"CREATE OR REPLACE TEMP TABLE {DOCUMENT_COORDINATES} AS "
        + _DATE_SQL.format(filtered=filtered),
        {**parameters, "path": ordering.path, "date_bin": date_bin},
    )
    counts = dict(
        connection.execute(
            f"SELECT status, count(*) FROM {DOCUMENT_COORDINATES} GROUP BY status"
        ).fetchall()
    )
    documents = sum(counts.values())
    non_empty = documents - counts.get("missing", 0)
    if not non_empty:
        raise ReportOrderingError(
            f"No document passing the report filters has a value at {ordering.path}"
        )
    parsed = non_empty - counts.get("unparseable", 0)
    share = f"{100 * parsed / non_empty:.0f}% of {non_empty:,} non-empty values parsed as dates"
    if ordering.kind == "date":
        kind: OrderingKind = "date"
        reason = f"date (forced by :date): {share}"
    elif ordering.kind is None and 2 * parsed > non_empty:
        kind, reason = "date", f"date (detected): {share}"
    else:
        how = "forced by :category" if ordering.kind == "category" else "detected"
        raise ReportOrderingError(
            f"The ordering {ordering.spec!r} is a category ordering ({how}: {share}); "
            "category orderings are not supported yet. Force a date ordering with "
            f"'{ordering.path}:date' if the values are dates."
        )
    usable = counts.get("usable", 0)
    excluded = tuple(
        ExcludedValues(reason=status, count=counts[status], examples=_examples(connection, status))
        for status in ("missing", "unparseable", "year only")
        if counts.get(status)
    )
    if not usable:
        detail = "; ".join(f"{item.count:,} {item.reason}" for item in excluded)
        raise ReportOrderingError(
            f"No document has a usable {date_bin} value at {ordering.path} ({detail})"
        )
    return DocumentCoordinates(
        ordering=ordering,
        kind=kind,
        kind_reason=reason,
        date_bin=date_bin,
        position_edges=(),
        documents=documents,
        usable=usable,
        excluded=excluded,
    )


def _examples(
    connection: duckdb.DuckDBPyConnection, status: str
) -> tuple[tuple[str, str | None], ...]:
    rows = connection.execute(
        f"""
        SELECT document_id, raw FROM {DOCUMENT_COORDINATES}
        WHERE status = ? ORDER BY position LIMIT {EXAMPLE_LIMIT}
        """,
        [status],
    ).fetchall()
    return tuple((str(document_id), raw) for document_id, raw in rows)
