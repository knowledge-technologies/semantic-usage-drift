import duckdb
import pytest

from tracecc.db import ensure_schema
from tracecc.ordering import (
    POSITION_ORDERING,
    Ordering,
    default_ordering,
    parse_ordering,
    store_default_ordering,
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


def test_default_ordering_is_position_until_stored() -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)

    assert default_ordering(connection) == POSITION_ORDERING
    store_default_ordering(connection, parse_ordering("$.canonical_date:date"))
    assert default_ordering(connection) == Ordering("$.canonical_date", "date")
    store_default_ordering(connection, POSITION_ORDERING)
    assert default_ordering(connection) == POSITION_ORDERING
