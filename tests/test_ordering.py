import json

import duckdb
import pytest

from tracecc.db import ensure_schema
from tracecc.ordering import (
    DOCUMENT_COORDINATES,
    POSITION_ORDERING,
    Ordering,
    ReportFilter,
    ReportOrderingError,
    parse_filter,
    parse_ordering,
    resolve_document_coordinates,
)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("position", POSITION_ORDERING),
        ("$.published", Ordering("$.published", None)),
        ("$.published:date", Ordering("$.published", "date")),
        ("$.issue:category", Ordering("$.issue", "category")),
        ('$."a:b"', Ordering('$."a:b"', None)),
        ('$."a:b":date', Ordering('$."a:b"', "date")),
        ('$."pub.date"', Ordering('$."pub.date"', None)),
    ],
)
def test_orderings_split_their_type_at_the_last_unquoted_colon(value, expected) -> None:
    assert parse_ordering(value) == expected
    assert parse_ordering(expected.spec) == expected


@pytest.mark.parametrize("value", ["$.a:b", "published", "$.a:Date", ""])
def test_invalid_orderings_are_rejected(value: str) -> None:
    with pytest.raises(ValueError):
        parse_ordering(value)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("$.source=Delo", ReportFilter("$.source", ("Delo",))),
        ("$.source=Delo, Večer ,", ReportFilter("$.source", ("Delo", "Večer"))),
        ('$."a=b"=x', ReportFilter('$."a=b"', ("x",))),
        ("$.page=1=2", ReportFilter("$.page", ("1=2",))),
    ],
)
def test_filters_split_at_the_first_unquoted_equals_sign(value, expected) -> None:
    assert parse_filter(value) == expected


@pytest.mark.parametrize("value", ["$.source", "source=Delo", "$.source=", "$.source= , "])
def test_invalid_filters_are_rejected(value: str) -> None:
    with pytest.raises(ValueError):
        parse_filter(value)


def _documents(values: list[object], **extra: list[object]) -> duckdb.DuckDBPyConnection:
    """Documents d0, d1, ... in position order with metadata {"v": value, ...}."""
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    for index, value in enumerate(values):
        metadata = {"v": value, **{key: column[index] for key, column in extra.items()}}
        connection.execute(
            """
            INSERT INTO documents (document_id, position, body, metadata, source_file)
            VALUES (?, ?, 'text', ?, 'test')
            """,
            [f"d{index}", index + 1, json.dumps(metadata)],
        )
    return connection


def _rows(connection: duckdb.DuckDBPyConnection) -> list[tuple]:
    return connection.execute(
        f"""
        SELECT document_id, precision, status, bin_label, bin_start::DATE::TEXT
        FROM {DOCUMENT_COORDINATES} ORDER BY position
        """
    ).fetchall()


def test_dates_keep_their_precision_and_are_compared_at_the_bin() -> None:
    connection = _documents(
        [
            "2020-05-31T23:59:59.999999+02:00",
            "2020-05-03",
            " 2020-6 ",
            "1923",
            1924,
            "2020-13",
            "03.05.2020",
            "",
            None,
            "2020-02-30",
        ]
    )

    month = resolve_document_coordinates(connection, parse_ordering("$.v"))

    assert _rows(connection) == [
        ("d0", "datetime", "usable", "2020-05", "2020-05-01"),
        ("d1", "day", "usable", "2020-05", "2020-05-01"),
        ("d2", "month", "usable", "2020-06", "2020-06-01"),
        ("d3", "year", "year only", None, None),
        ("d4", "year", "year only", None, None),
        ("d5", None, "unparseable", None, None),
        ("d6", None, "unparseable", None, None),
        ("d7", None, "missing", None, None),
        ("d8", None, "missing", None, None),
        ("d9", None, "unparseable", None, None),
    ]
    assert month.kind == "date"
    assert month.kind_reason == "date (detected): 62% of 8 non-empty values parsed as dates"
    assert (month.documents, month.usable) == (10, 3)
    assert [(item.reason, item.count, item.examples[0]) for item in month.excluded] == [
        ("missing", 2, ("d7", None)),
        ("unparseable", 3, ("d5", "2020-13")),
        ("year only", 2, ("d3", "1923")),
    ]

    resolve_document_coordinates(connection, parse_ordering("$.v"), date_bin="quarter")
    assert [row[3] for row in _rows(connection)[:5]] == [
        "2020-Q2", "2020-Q2", "2020-Q2", None, None
    ]
    year = resolve_document_coordinates(connection, parse_ordering("$.v"), date_bin="year")
    assert [row[3] for row in _rows(connection)[:5]] == ["2020", "2020", "2020", "1923", "1924"]
    assert year.usable == 5
    assert [item.reason for item in year.excluded] == ["missing", "unparseable"]


def test_mostly_unparseable_paths_are_category_orderings() -> None:
    connection = _documents(["2020-01-01", "Delo", "Večer"], **{"a:b": ["1923", "1924", "x"]})

    with pytest.raises(ReportOrderingError, match=r"category ordering \(detected: 33% of 3"):
        resolve_document_coordinates(connection, parse_ordering("$.v"))
    with pytest.raises(ReportOrderingError, match=r"forced by :category"):
        resolve_document_coordinates(connection, parse_ordering("$.v:category"))
    forced = resolve_document_coordinates(connection, parse_ordering("$.v:date"))
    assert forced.kind_reason == "date (forced by :date): 33% of 3 non-empty values parsed as dates"
    assert forced.usable == 1
    # Year-only values detect as dates; a quoted key may contain ':'.
    quoted = resolve_document_coordinates(
        connection, parse_ordering('$."a:b"'), date_bin="year"
    )
    assert (quoted.kind, quoted.usable) == ("date", 2)


def test_reports_without_usable_values_stop_clearly() -> None:
    connection = _documents(["1923", "1924"])

    with pytest.raises(ReportOrderingError, match="No document has a usable month value"):
        resolve_document_coordinates(connection, parse_ordering("$.v:date"))
    with pytest.raises(ReportOrderingError, match=r"has a value at \$.missing"):
        resolve_document_coordinates(connection, parse_ordering("$.missing"))
    with pytest.raises(ReportOrderingError, match="No document passes the report filters"):
        resolve_document_coordinates(
            connection, parse_ordering("$.v"), filters=[parse_filter("$.v=1999")]
        )


def test_filters_are_equalities_ored_within_and_anded_across() -> None:
    connection = _documents(
        ["2020-01-01"] * 5,
        source=["Delo", "Večer", "Delo", "Dnevnik", None],
        tags=[["a", "b"], ["b"], ["c"], [], "a"],
        page=[1, 2, 3, 4, 5],
    )

    def passing(*filters: str) -> list[str]:
        resolve_document_coordinates(
            connection, parse_ordering("$.v"), filters=[parse_filter(item) for item in filters]
        )
        return [row[0] for row in _rows(connection)]

    assert passing("$.source=Delo,Večer") == ["d0", "d1", "d2"]
    assert passing("$.source=Delo,Večer", "$.page=1,2,4") == ["d0", "d1"]
    # Array values pass when any element matches.
    assert passing("$.tags=a") == ["d0", "d4"]


def test_position_bins_span_the_documents_passing_the_filters() -> None:
    connection = _documents([None] * 10, source=["x", "y"] * 5)

    everything = resolve_document_coordinates(connection, POSITION_ORDERING, position_bins=4)
    assert everything.kind == "position"
    assert everything.position_edges == (1, 4, 6, 9, 11)
    assert [row[3] for row in _rows(connection)[:4]] == [
        "positions 1-3", "positions 1-3", "positions 1-3", "positions 4-5"
    ]
    assert everything.source_files == 1

    filtered = resolve_document_coordinates(
        connection, POSITION_ORDERING, position_bins=2, filters=[parse_filter("$.source=y")]
    )
    assert filtered.position_edges == (2, 7, 11)
    assert [row[0] for row in _rows(connection)] == ["d1", "d3", "d5", "d7", "d9"]
