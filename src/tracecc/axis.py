"""Report axes: settings and per-document coordinates.

An axis is a report setting, written ``PATH[:type]``: a DuckDB JSON path
into document metadata, optionally forcing its kind with ``:date`` or
``:category``, or ``position`` for corpus order (ingestion position), which is
what reports use without one. The type is split at the last ``:`` outside
double quotes, so ``$."a:b"`` is a path. Nothing about axes is stored.

This module interprets corpus metadata for a report. ``resolve_document_coordinates``
is the first of the two resolution layers: it gives every document that passes
the report filters its value on the axis (``document_id -> raw value,
precision, bin``), in bulk SQL. Observations per concept and near-duplicate group
are built from it in ``tracecc.report_data``.

Dates are parsed as date-times (with fractional seconds), dates, year-months
(``1923-05``) and years (``1923``), keeping their precision; unknown parts are
never filled in. Offsets, including ``Z``, are ignored (wall-clock). Values are
compared at the report's bin, set by one bin size (``parse_bins``): a number of
months or years for dates, counted from a fixed epoch so bins never shift with
the data (``3M`` are quarters, ``2Y`` are 2018-2019, 2020-2021, ...), and a
count of equal-width bins over the positions of the documents passing the
filters for position axes. A value is usable when its precision fits the
bin: year-only values only in whole-year bins.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Literal

import duckdb

AxisKind = Literal["position", "date", "category"]
POSITION = "position"
_TYPES: tuple[AxisKind, ...] = ("date", "category")
DEFAULT_DATE_BINS = "3M"
DEFAULT_POSITION_BINS = "20"
DOCUMENT_COORDINATES = "report_document_coordinates"
REPORT_BINS = "report_bins"
TIMEZONE_POLICY = "dates are read wall-clock: supplied offsets, including Z, are ignored"
EXAMPLE_LIMIT = 5


class ReportAxisError(ValueError):
    """Raised when a report cannot use the requested axis."""


@dataclass(frozen=True)
class Axis:
    """A report axis: ``position``, or a metadata path with an optional kind.

    ``kind`` is None when the kind of a path is to be detected from its values.
    """

    path: str | None
    kind: AxisKind | None

    @property
    def is_position(self) -> bool:
        return self.kind == "position"

    @property
    def spec(self) -> str:
        if self.path is None:
            return POSITION
        return self.path if self.kind is None else f"{self.path}:{self.kind}"


POSITION_AXIS = Axis(None, "position")


def parse_axis(value: str) -> Axis:
    """Parse ``position`` or ``PATH[:date|:category]``."""
    text = value.strip()
    if text == POSITION:
        return POSITION_AXIS
    path, kind = text, None
    split = _last_unquoted(text, ":")
    if split is not None:
        path, suffix = text[:split], text[split + 1 :]
        if suffix not in _TYPES:
            raise ValueError(
                f"Unknown axis type {suffix!r} in {value!r}; use :date or :category, "
                "and quote keys containing ':' as in '$.\"a:b\"'"
            )
        kind = suffix
    if not path.startswith("$"):
        raise ValueError(
            f"Axis {value!r} must be 'position' or a JSON path such as '$.published'"
        )
    return Axis(path, kind)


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
class Bins:
    """A report's bin size: ``months`` per date bin, or ``count`` position bins."""

    spec: str
    months: int | None = None
    count: int | None = None

    @property
    def is_date(self) -> bool:
        return self.months is not None


def parse_bins(value: str) -> Bins:
    """Parse ``N`` (position bins) or ``NM`` / ``NY`` (date bins of N months or years)."""
    text = value.strip().upper()
    match = re.fullmatch(r"([1-9][0-9]*)([MY]?)", text)
    if match is None:
        raise ValueError(
            f"Bins {value!r} must be a count such as 20 for position axes, or a "
            "size such as 1M, 3M, 6M, 1Y or 2Y for date axes"
        )
    number, unit = int(match.group(1)), match.group(2)
    if not unit:
        return Bins(text, count=number)
    return Bins(text, months=number * (12 if unit == "Y" else 1))


def date_bin_label(key: int, months: int) -> str:
    """A date bin's label; bin ``key`` starts ``key * months`` months after year 0."""
    first = key * months
    last = first + months - 1
    year, month = divmod(first, 12)
    if months == 1:
        return f"{year:04d}-{month + 1:02d}"
    if months == 12:
        return f"{year:04d}"
    if months % 12 == 0:
        return f"{year:04d}-{last // 12:04d}"
    if months in (3, 6):
        return f"{year:04d}-{'Q' if months == 3 else 'H'}{month // months + 1}"
    return f"{year:04d}-{month + 1:02d}..{last // 12:04d}-{last % 12 + 1:02d}"


@dataclass(frozen=True)
class AnalysisAxis:
    """The bins every analysis of one report shares, in order, with their labels.

    ``title`` names the axis ("Date" or "Corpus order (ingestion position)");
    ``description`` names the bins ("3M bins", "20 equal-width position bins").
    """

    kind: AxisKind
    keys: tuple[int, ...]
    labels: tuple[str, ...]
    description: str
    title: str

    def label(self, key: int) -> str:
        return self.labels[self.keys.index(key)]

    @property
    def is_position(self) -> bool:
        return self.kind == "position"

    @property
    def is_category(self) -> bool:
        return self.kind == "category"

    def clipped(self, first: int, last: int) -> AnalysisAxis:
        """The same bins, displayed only from key ``first`` to ``last``."""
        kept = [index for index, key in enumerate(self.keys) if first <= key <= last]
        return replace(
            self,
            keys=tuple(self.keys[index] for index in kept),
            labels=tuple(self.labels[index] for index in kept),
        )

    @classmethod
    def numbered(cls, keys: Sequence[int], *, kind: AxisKind = "position") -> AnalysisAxis:
        """An axis over consecutive integer keys labelled by number (for tests and tools)."""
        span = tuple(range(min(keys), max(keys) + 1)) if len(keys) else ()
        return cls(kind, span, tuple(str(key) for key in span), f"{len(span)} bins", "Bin")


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
    """The first layer: documents passing filters, expanded per category for category axes.

    ``kind`` is the effective axis kind and ``kind_reason`` says how it was
    chosen. ``documents`` counts documents passing the filters and ``usable``
    those with a value at the report's bin. ``analysis_axis`` lists the report's bins
    (for dates, from the first to the last usable bin). ``position_edges``
    (position axes) are the bin edges: bin ``i`` holds positions
    ``edges[i] <= p < edges[i + 1]``.
    """

    axis: Axis
    kind: AxisKind
    kind_reason: str
    bins: Bins
    analysis_axis: AnalysisAxis
    documents: int
    usable: int
    position_edges: tuple[int, ...] = ()
    filters: tuple[ReportFilter, ...] = ()
    source_files: int = 0
    excluded: tuple[ExcludedValues, ...] = field(default_factory=tuple)
    table: str = DOCUMENT_COORDINATES

    @property
    def bin_description(self) -> str:
        return self.analysis_axis.description


def resolve_document_coordinates(
    connection: duckdb.DuckDBPyConnection,
    axis: Axis,
    *,
    bins: Bins | str | None = None,
    filters: Sequence[ReportFilter] = (),
    categories: Sequence[str] = (),
) -> DocumentCoordinates:
    """Create the temporary per-document coordinate table for a report.

    Columns: document_id, position, raw (the metadata value as text), precision
    (``datetime``, ``day``, ``month``, ``year`` or ``position``), status
    (``usable``, ``missing``, ``unparseable`` or ``year only``), bin (a sortable
    integer key), bin_label, and for dates bin_start and bin_end (the bin's
    half-open calendar range). Only documents passing every filter get a row.
    ``report_bins`` lists every bin of the axis with its label and range.

    ``bins`` defaults to 3M for dates and 20 for positions.
    Category axes expand arrays into distinct memberships and use one bin per
    value; ``bins`` must be omitted. ``categories`` sets their complete display
    order; otherwise first appearance by position determines the order.
    Raises ``ReportAxisError`` for incompatible settings or no usable values.
    """
    if isinstance(bins, str):
        bins = parse_bins(bins)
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
        raise ReportAxisError("No document passes the report filters")
    if axis.path is None:
        bins = bins or parse_bins(DEFAULT_POSITION_BINS)
        if bins.count is None:
            raise ReportAxisError(
                f"Bins {bins.spec!r} are a date size; position axes take a count "
                "such as --bins 20"
            )
        coordinates = _position_coordinates(
            connection, axis, filtered, parameters, int(first), int(last), bins
        )
    else:
        coordinates = _date_coordinates(connection, axis, filtered, parameters, bins, categories)
    if categories and coordinates.kind != "category":
        raise ReportAxisError("--categories requires a category axis")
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
    axis: Axis,
    filtered: str,
    parameters: dict[str, object],
    first: int,
    last: int,
    bins: Bins,
) -> DocumentCoordinates:
    span = last - first + 1
    count = min(int(bins.count or 0), span)
    # Integer positions cannot fill more than one nonempty interval per value.
    # Keep the returned settings and labels consistent with the effective cap.
    bins = replace(bins, spec=str(count), count=count)
    edges = tuple([first + -(-index * span // count) for index in range(count)] + [last + 1])
    labels = tuple(
        f"positions {edges[index]:,}-{edges[index + 1] - 1:,}"
        if edges[index + 1] - 1 > edges[index]
        else f"position {edges[index]:,}"
        for index in range(count)
    )
    _create_bins_table(connection, list(range(count)), list(labels), None)
    connection.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE {DOCUMENT_COORDINATES} AS
        SELECT c.document_id, c.position, NULL::TEXT AS raw, 'position' AS precision,
               'usable' AS status, c.bin, b.bin_label, b.bin_start, b.bin_end
        FROM (
            SELECT document_id, position, (position - $first) * $bins // $span AS bin
            FROM ({filtered})
        ) c
        JOIN {REPORT_BINS} b USING (bin)
        """,
        {**parameters, "first": first, "bins": count, "span": span},
    )
    usable = int(connection.execute(f"SELECT count(*) FROM {DOCUMENT_COORDINATES}").fetchone()[0])
    return DocumentCoordinates(
        axis=axis,
        kind="position",
        kind_reason="position: corpus order (ingestion position)",
        bins=bins,
        analysis_axis=AnalysisAxis(
            "position",
            tuple(range(count)),
            labels,
            f"{count} equal-width position bins",
            "Corpus order (ingestion position)",
        ),
        position_edges=edges,
        documents=usable,
        usable=usable,
    )


def _create_bins_table(
    connection: duckdb.DuckDBPyConnection,
    keys: list[int],
    labels: list[str],
    months: int | None,
) -> None:
    """The report's bins: key, label and, for dates, the half-open calendar range."""
    connection.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE {REPORT_BINS} AS
        SELECT bin, bin_label,
               CASE WHEN $months IS NOT NULL THEN
                   make_timestamp(bin * $months // 12, bin * $months % 12 + 1, 1, 0, 0, 0)
               END AS bin_start,
               CASE WHEN $months IS NOT NULL THEN
                   make_timestamp((bin + 1) * $months // 12, (bin + 1) * $months % 12 + 1,
                                  1, 0, 0, 0)
               END AS bin_end
        FROM (SELECT unnest($keys::BIGINT[]) AS bin, unnest($labels::TEXT[]) AS bin_label)
        """,
        {"keys": keys, "labels": labels, "months": months},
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
            WHEN precision = 'year' AND $months % 12 <> 0 THEN 'year only'
            ELSE 'usable'
        END AS status
    FROM parts
)
SELECT document_id, position, raw, precision, status,
    CASE WHEN status = 'usable'
         THEN (year_value * 12 + coalesce(month_value, 1) - 1) // $months
    END AS bin
FROM classified
"""


def _date_coordinates(
    connection: duckdb.DuckDBPyConnection,
    axis: Axis,
    filtered: str,
    parameters: dict[str, object],
    bins: Bins | None,
    categories: Sequence[str] = (),
) -> DocumentCoordinates:
    months = bins.months if bins is not None and bins.months is not None else 3
    connection.execute(
        f"CREATE OR REPLACE TEMP TABLE {DOCUMENT_COORDINATES} AS "
        + _DATE_SQL.format(filtered=filtered),
        {**parameters, "path": axis.path, "months": months},
    )
    counts = dict(
        connection.execute(
            f"SELECT status, count(*) FROM {DOCUMENT_COORDINATES} GROUP BY status"
        ).fetchall()
    )
    documents = sum(counts.values())
    non_empty = documents - counts.get("missing", 0)
    if not non_empty:
        raise ReportAxisError(
            f"No document passing the report filters has a value at {axis.path}"
        )
    parsed = non_empty - counts.get("unparseable", 0)
    share = f"{100 * parsed / non_empty:.0f}% of {non_empty:,} non-empty values parsed as dates"
    if axis.kind == "date":
        kind: AxisKind = "date"
        reason = f"date (forced by :date): {share}"
    elif axis.kind is None and 2 * parsed > non_empty:
        kind, reason = "date", f"date (detected): {share}"
    else:
        how = "forced by :category" if axis.kind == "category" else "detected"
        return _category_coordinates(
            connection, axis, filtered, parameters, bins, categories,
            f"category ({how}): {share}",
        )
    if bins is not None and bins.months is None:
        raise ReportAxisError(
            f"Bins {bins.spec!r} are a position count; date axes take a size such "
            "as --bins 3M or --bins 1Y"
        )
    bins = bins or parse_bins(DEFAULT_DATE_BINS)
    usable = counts.get("usable", 0)
    excluded = tuple(
        ExcludedValues(reason=status, count=counts[status], examples=_examples(connection, status))
        for status in ("missing", "unparseable", "year only")
        if counts.get(status)
    )
    if not usable:
        detail = "; ".join(f"{item.count:,} {item.reason}" for item in excluded)
        raise ReportAxisError(
            f"No document has a value usable in {bins.spec} bins at {axis.path} ({detail})"
        )
    first, last = connection.execute(
        f"SELECT min(bin), max(bin) FROM {DOCUMENT_COORDINATES}"
    ).fetchone()
    keys = list(range(int(first), int(last) + 1))
    labels = [date_bin_label(key, months) for key in keys]
    _create_bins_table(connection, keys, labels, months)
    connection.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE {DOCUMENT_COORDINATES} AS
        SELECT c.*, b.bin_label, b.bin_start, b.bin_end
        FROM {DOCUMENT_COORDINATES} c LEFT JOIN {REPORT_BINS} b USING (bin)
        """
    )
    return DocumentCoordinates(
        axis=axis,
        kind=kind,
        kind_reason=reason,
        bins=bins,
        analysis_axis=AnalysisAxis("date", tuple(keys), tuple(labels), f"{bins.spec} bins", "Date"),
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


def _category_coordinates(
    connection: duckdb.DuckDBPyConnection,
    axis: Axis,
    filtered: str,
    parameters: dict[str, object],
    bins: Bins | None,
    categories: Sequence[str],
    reason: str,
) -> DocumentCoordinates:
    """Expand scalar/array metadata into distinct document/category memberships."""
    if bins is not None:
        raise ReportAxisError("Category axes use one bin per value; omit --bins")
    connection.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE {DOCUMENT_COORDINATES} AS
        WITH source AS (
            SELECT document_id, position, json_extract(metadata, $path) AS value
            FROM ({filtered})
        ), expanded AS (
            SELECT s.document_id, s.position, u.ordinality,
                   CASE WHEN json_type(u.value) IN
                        ('VARCHAR', 'BIGINT', 'UBIGINT', 'DOUBLE', 'BOOLEAN')
                        THEN nullif(trim(json_extract_string(u.value, '$')), '') END AS raw
            FROM source s, unnest(CASE WHEN json_type(s.value) = 'ARRAY'
                THEN json_extract(s.value, '$[*]') ELSE [s.value] END)
                WITH ORDINALITY u(value, ordinality)
        ), valid AS (
            SELECT document_id, position, raw, min(ordinality) AS ordinal
            FROM expanded WHERE raw IS NOT NULL GROUP BY ALL
        )
        SELECT s.document_id, s.position, v.raw, 'category' AS precision,
               CASE WHEN v.raw IS NOT NULL THEN 'usable'
                    WHEN s.value IS NULL OR json_type(s.value) = 'NULL'
                         OR s.value::TEXT IN ('[]', '""') THEN 'missing'
                    ELSE 'invalid category' END AS status,
               v.ordinal
        FROM source s LEFT JOIN valid v USING (document_id, position)
        """,
        {**parameters, "path": axis.path},
    )
    labels = [str(row[0]) for row in connection.execute(
        f"""
        SELECT raw FROM {DOCUMENT_COORDINATES} WHERE status = 'usable'
        GROUP BY raw ORDER BY min(position), arg_min(ordinal, position), raw
        """
    ).fetchall()]
    if not labels:
        raise ReportAxisError(f"No document has a usable category at {axis.path}")
    if categories:
        if len(set(categories)) != len(categories) or set(categories) != set(labels):
            raise ReportAxisError(
                "--categories must list every category passing the filters exactly once; "
                f"available: {', '.join(labels)}"
            )
        labels = list(categories)
    keys = list(range(len(labels)))
    _create_bins_table(connection, keys, labels, None)
    connection.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE {DOCUMENT_COORDINATES} AS
        SELECT c.* EXCLUDE (ordinal), b.bin, b.bin_label, b.bin_start, b.bin_end
        FROM {DOCUMENT_COORDINATES} c LEFT JOIN {REPORT_BINS} b ON b.bin_label = c.raw
        """
    )
    usable = connection.execute(
        f"SELECT count(DISTINCT document_id) FROM {DOCUMENT_COORDINATES} WHERE status = 'usable'"
    ).fetchone()[0]
    excluded = tuple(ExcludedValues(status, int(count), _examples(connection, status))
        for status, count in connection.execute(
            f"SELECT status, count(*) FROM {DOCUMENT_COORDINATES} "
            "WHERE status <> 'usable' GROUP BY status ORDER BY status"
        ).fetchall())
    return DocumentCoordinates(
        axis=axis, kind="category", kind_reason=reason, bins=Bins("categories"),
        analysis_axis=AnalysisAxis("category", tuple(keys), tuple(labels),
                                   f"{len(labels)} categories", "Category"),
        documents=0, usable=int(usable), excluded=excluded,
    )
