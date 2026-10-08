"""Report orderings and the database's stored default ordering.

An ordering is written ``PATH[:type]``: a DuckDB JSON path into document
metadata, optionally forcing its kind with ``:date`` or ``:category``, or
``position`` for corpus order (ingestion position). The type is split at the
last ``:`` outside double quotes, so ``$."a:b"`` is a path.

Without an explicit ordering a report uses the default stored per database by
``tracecc ingest --default-ordering``, or ``position`` when none was stored.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import duckdb

from tracecc.pipeline_state import load_step_state, record_step_state

OrderingKind = Literal["position", "date", "category"]
DEFAULT_ORDERING_STEP = "default-ordering"
POSITION = "position"
_TYPES: tuple[OrderingKind, ...] = ("date", "category")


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
    split = _last_unquoted_colon(text)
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


def _last_unquoted_colon(text: str) -> int | None:
    quoted = False
    found = None
    for index, character in enumerate(text):
        if character == '"':
            quoted = not quoted
        elif character == ":" and not quoted:
            found = index
    return found


def store_default_ordering(connection: duckdb.DuckDBPyConnection, ordering: Ordering) -> None:
    """Make ``ordering`` the database's default report ordering."""
    record_step_state(
        connection,
        step_name=DEFAULT_ORDERING_STEP,
        config={"ordering": ordering.spec},
    )


def default_ordering(connection: duckdb.DuckDBPyConnection) -> Ordering:
    """The stored default report ordering, ``position`` when none was stored."""
    stored = load_step_state(connection, step_name=DEFAULT_ORDERING_STEP)
    if stored is None:
        return POSITION_ORDERING
    return parse_ordering(str(stored.config["ordering"]))
