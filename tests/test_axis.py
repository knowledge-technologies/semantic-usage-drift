import json

import duckdb
import pytest

from tracecc.axis import (
    DOCUMENT_COORDINATES,
    POSITION_AXIS,
    Axis,
    ReportAxisError,
    ReportFilter,
    parse_axis,
    parse_bins,
    parse_filter,
    resolve_document_coordinates,
)
from tracecc.db import ensure_schema


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("position", POSITION_AXIS),
        ("$.published", Axis("$.published", None)),
        ("$.published:date", Axis("$.published", "date")),
        ("$.issue:category", Axis("$.issue", "category")),
        ('$."a:b"', Axis('$."a:b"', None)),
        ('$."a:b":date', Axis('$."a:b"', "date")),
        ('$."pub.date"', Axis('$."pub.date"', None)),
    ],
)
def test_axes_split_their_type_at_the_last_unquoted_colon(value, expected) -> None:
    assert parse_axis(value) == expected
    assert parse_axis(expected.spec) == expected


@pytest.mark.parametrize("value", ["$.a:b", "published", "$.a:Date", ""])
def test_invalid_axes_are_rejected(value: str) -> None:
    with pytest.raises(ValueError):
        parse_axis(value)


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

    month = resolve_document_coordinates(connection, parse_axis("$.v"), bins="1M")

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

    resolve_document_coordinates(connection, parse_axis("$.v"), bins="3M")
    assert [row[3] for row in _rows(connection)[:5]] == [
        "2020-Q2", "2020-Q2", "2020-Q2", None, None
    ]
    year = resolve_document_coordinates(connection, parse_axis("$.v"), bins="1Y")
    assert [row[3] for row in _rows(connection)[:5]] == ["2020", "2020", "2020", "1923", "1924"]
    assert year.usable == 5
    assert [item.reason for item in year.excluded] == ["missing", "unparseable"]


def test_mostly_unparseable_paths_are_category_axes() -> None:
    connection = _documents(["2020-01-01", "Delo", "Večer"], **{"a:b": ["1923", "1924", "x"]})

    detected = resolve_document_coordinates(connection, parse_axis("$.v"))
    assert detected.kind_reason == "category (detected): 33% of 3 non-empty values parsed as dates"
    assert detected.analysis_axis.labels == ("2020-01-01", "Delo", "Večer")
    assert resolve_document_coordinates(
        connection, parse_axis("$.v:category")
    ).kind_reason.startswith("category (forced by :category)")
    forced = resolve_document_coordinates(connection, parse_axis("$.v:date"))
    assert forced.kind_reason == "date (forced by :date): 33% of 3 non-empty values parsed as dates"
    assert forced.usable == 1
    # Year-only values detect as dates; a quoted key may contain ':'.
    quoted = resolve_document_coordinates(
        connection, parse_axis('$."a:b"'), bins="1Y"
    )
    assert (quoted.kind, quoted.usable) == ("date", 2)


def test_reports_without_usable_values_stop_clearly() -> None:
    connection = _documents(["1923", "1924"])

    with pytest.raises(ReportAxisError, match="No document has a value usable in 3M bins"):
        resolve_document_coordinates(connection, parse_axis("$.v:date"))
    with pytest.raises(ReportAxisError, match=r"has a value at \$.missing"):
        resolve_document_coordinates(connection, parse_axis("$.missing"))
    with pytest.raises(ReportAxisError, match="No document passes the report filters"):
        resolve_document_coordinates(
            connection, parse_axis("$.v"), filters=[parse_filter("$.v=1999")]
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
            connection, parse_axis("$.v"), filters=[parse_filter(item) for item in filters]
        )
        return [row[0] for row in _rows(connection)]

    assert passing("$.source=Delo,Večer") == ["d0", "d1", "d2"]
    assert passing("$.source=Delo,Večer", "$.page=1,2,4") == ["d0", "d1"]
    # Array values pass when any element matches.
    assert passing("$.tags=a") == ["d0", "d4"]


@pytest.mark.parametrize("documents", [1, 3])
@pytest.mark.parametrize("requested", [None, "20"])
def test_position_bin_count_is_capped_to_the_integer_span(documents, requested) -> None:
    connection = _documents([None] * documents)

    coordinates = resolve_document_coordinates(connection, POSITION_AXIS, bins=requested)

    assert coordinates.bins.count == documents
    assert coordinates.bins.spec == str(documents)
    assert coordinates.position_edges == tuple(range(1, documents + 2))
    assert coordinates.analysis_axis.keys == tuple(range(documents))
    assert coordinates.analysis_axis.labels == tuple(
        f"position {position}" for position in range(1, documents + 1)
    )
    assert coordinates.analysis_axis.description == f"{documents} equal-width position bins"
    assert [row[3] for row in _rows(connection)] == list(coordinates.analysis_axis.labels)


def test_position_bins_span_the_documents_passing_the_filters() -> None:
    connection = _documents([None] * 10, source=["x", "y"] * 5)

    everything = resolve_document_coordinates(connection, POSITION_AXIS, bins="4")
    assert everything.kind == "position"
    assert everything.position_edges == (1, 4, 6, 9, 11)
    assert [row[3] for row in _rows(connection)[:4]] == [
        "positions 1-3", "positions 1-3", "positions 1-3", "positions 4-5"
    ]
    assert everything.source_files == 1

    filtered = resolve_document_coordinates(
        connection, POSITION_AXIS, bins="2", filters=[parse_filter("$.source=y")]
    )
    assert filtered.position_edges == (2, 7, 11)
    assert [row[0] for row in _rows(connection)] == ["d1", "d3", "d5", "d7", "d9"]


@pytest.mark.parametrize(
    ("spec", "keys_labels"),
    [
        ("1M", [("2019-12", "2019-12"), ("2020-01", "2020-01")]),
        ("6M", [("2019-12", "2019-H2"), ("2020-01", "2020-H1")]),
        ("1Y", [("2019-12", "2019"), ("2020-01", "2020")]),
        ("2Y", [("2017-03", "2016-2017"), ("2018-05", "2018-2019"), ("2019-12", "2018-2019")]),
        ("5M", [("1970-01", "1970-01..1970-05")]),
    ],
)
def test_date_bins_are_anchored_to_the_calendar(spec, keys_labels) -> None:
    connection = _documents([value for value, _label in keys_labels])

    coordinates = resolve_document_coordinates(connection, parse_axis("$.v"), bins=spec)

    assert [row[3] for row in _rows(connection)] == [label for _value, label in keys_labels]
    assert coordinates.analysis_axis.description == f"{spec} bins"
    assert coordinates.analysis_axis.labels[0] == keys_labels[0][1]


def test_year_only_values_need_whole_year_bins() -> None:
    connection = _documents(["1923", "1924-05"])

    two_years = resolve_document_coordinates(connection, parse_axis("$.v"), bins="2Y")
    half_years = resolve_document_coordinates(connection, parse_axis("$.v"), bins="6M")

    assert (two_years.usable, half_years.usable) == (2, 1)
    assert [item.reason for item in half_years.excluded] == ["year only"]


@pytest.mark.parametrize("value", ["0", "3m ", "2y"])
def test_bin_sizes_parse(value: str) -> None:
    if value == "0":
        with pytest.raises(ValueError):
            parse_bins(value)
    else:
        assert parse_bins(value).months in (3, 24)


def test_bins_that_do_not_fit_the_axis_are_errors() -> None:
    connection = _documents(["2020-01-01"])

    with pytest.raises(ReportAxisError, match="date axes take a size"):
        resolve_document_coordinates(connection, parse_axis("$.v"), bins="20")
    with pytest.raises(ReportAxisError, match="position axes take a count"):
        resolve_document_coordinates(connection, POSITION_AXIS, bins="3M")
    with pytest.raises(ValueError, match="must be a count"):
        parse_bins("weekly")


def test_category_arrays_are_distinct_memberships_and_share_display_order() -> None:
    connection = _documents([["B", "A", "B", None, ""], "A", 7, None, [], {"x": 1}])
    axis = parse_axis("$.v:category")
    coordinates = resolve_document_coordinates(connection, axis)
    assert coordinates.analysis_axis.labels == ("B", "A", "7")
    assert coordinates.usable == 3
    assert [(item.reason, item.count) for item in coordinates.excluded] == [
        ("invalid category", 1), ("missing", 2)
    ]
    assert connection.execute(
        "SELECT document_id, bin_label FROM report_document_coordinates "
        "WHERE status = 'usable' ORDER BY position, bin"
    ).fetchall() == [("d0", "B"), ("d0", "A"), ("d1", "A"), ("d2", "7")]
    ordered = resolve_document_coordinates(connection, axis, categories=["7", "A", "B"])
    assert ordered.analysis_axis.labels == ("7", "A", "B")
    for categories in (["B", "A"], ["B", "A", "7", "X"], ["B", "B", "7"]):
        with pytest.raises(ReportAxisError, match="every category"):
            resolve_document_coordinates(connection, axis, categories=categories)
    with pytest.raises(ReportAxisError, match="omit --bins"):
        resolve_document_coordinates(connection, axis, bins="20")
    with pytest.raises(ReportAxisError, match="requires a category axis"):
        resolve_document_coordinates(connection, POSITION_AXIS, categories=["A"])


def test_category_values_are_literal_strings_and_empty_axes_stop() -> None:
    connection = _documents(["['zda']", "zda", True, "  "])
    coordinates = resolve_document_coordinates(connection, parse_axis("$.v:category"))
    assert coordinates.analysis_axis.labels == ("['zda']", "zda", "true")
    assert coordinates.usable == 3
    with pytest.raises(ReportAxisError, match="usable category"):
        resolve_document_coordinates(_documents([[], {"a": 1}]), parse_axis("$.v:category"))
