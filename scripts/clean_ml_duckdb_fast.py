"""Fast experimental multilingual keyword cleanup with DuckDB regex pushdown."""

from __future__ import annotations

import argparse
import time
from collections.abc import Sequence
from pathlib import Path

import duckdb

DEFAULT_OUTPUT = Path("data/ml-kw-match.duckdb-fast.cleaned.csv")

FULLWIDTH_ASCII = "".join(chr(codepoint) for codepoint in range(0xFF01, 0xFF5F))
ASCII_EQUIVALENTS = "".join(chr(codepoint) for codepoint in range(0x21, 0x7F))
TEXT_SPACE_REGEX = r"[\x{00a0}\x{2007}\x{2028}\x{2029}\x{202f}\x{3000}\x{feff}]"
SOFT_HYPHEN_REGEX = r"\x{00ad}"
COMMA_JOINED_LETTERS_REGEX = r"(\p{L}),(\p{L})"
SOUTH_SLAVIC_HTML_ENTITIES = {
    "&ccaron;": "č",
    "&Ccaron;": "Č",
    "&cacute;": "ć",
    "&Cacute;": "Ć",
    "&scaron;": "š",
    "&Scaron;": "Š",
    "&zcaron;": "ž",
    "&Zcaron;": "Ž",
    "&dstrok;": "đ",
    "&Dstrok;": "Đ",
}
HTML_ENTITY_REPLACEMENTS = {
    **SOUTH_SLAVIC_HTML_ENTITIES,
    **{
        f"&amp;{entity[1:]}": replacement
        for entity, replacement in SOUTH_SLAVIC_HTML_ENTITIES.items()
    },
}
OCR_REGEXES = (
    r"\S*[\^_#\|■®&]{2,}\S*",
    r"\S*[\[\]\{\}<>]{1,}\S*",
    r"\S*[-/~]\S*[-/~]\S*",
    r"(^|[[:space:]])[A-Za-z]*[A-Z]{2,}[a-z][A-Za-z]*[A-Z]{2,}[A-Za-z]{4,}([[:space:]]|$)",
    r"(^|[[:space:]])[A-Za-z0-9]*[0-9][A-Za-z0-9]{8,}([[:space:]]|$)",
    r"(^|[[:space:]])[A-Za-z0-9]{8,}[0-9][A-Za-z0-9]*([[:space:]]|$)",
)
INTERNAL_COLUMNS = {"_source_file", "_source_row"}
LEADING_BODY_ARTIFACT_REGEX = (
    r"[\^_\#\|■®&]{2,}|\S*[\[\]\{\}<>]{1,}\S*|\S*[-/~]\S*[-/~]\S*"
)
STABLE_WORD = r"[\p{L}]{4,}[,.]?"
LEADING_BODY_STABLE_RUN_REGEX = (
    rf"^[\s\S]{{120,}}?{STABLE_WORD}[[:space:]]+"
    rf"{STABLE_WORD}[[:space:]]+{STABLE_WORD}"
)
LEADING_BODY_TRIM_REGEX = (
    rf"^[\s\S]*?({STABLE_WORD}[[:space:]]+"
    rf"{STABLE_WORD}[[:space:]]+{STABLE_WORD})"
)
PUBLISHED_CREATED_GAP_FILTER_SQL = """
NOT (
    TRY_CAST(NULLIF(published, '') AS TIMESTAMP) IS NOT NULL
    AND TRY_CAST(NULLIF(created, '') AS TIMESTAMP) IS NOT NULL
    AND GREATEST(
        TRY_CAST(NULLIF(published, '') AS TIMESTAMP),
        TRY_CAST(NULLIF(created, '') AS TIMESTAMP)
    ) > LEAST(
        TRY_CAST(NULLIF(published, '') AS TIMESTAMP),
        TRY_CAST(NULLIF(created, '') AS TIMESTAMP)
    ) + INTERVAL 6 MONTH
)
"""
# The report date: published, else created. Values parse as DuckDB timestamps;
# a supplied offset (including Z) is ignored, keeping the wall-clock time.
CANONICAL_DATE_SQL = """
COALESCE(
    TRY_CAST(NULLIF(published, '') AS TIMESTAMP),
    TRY_CAST(NULLIF(created, '') AS TIMESTAMP)
)
"""
EMPTY_BODY_SQL = "regexp_full_match(COALESCE(body, ''), '\\s*')"


def default_input_paths() -> list[Path]:
    """Return sorted multilingual keyword-match CSV shards."""
    return sorted(Path("data").glob("ml-kw-match-*.csv"))


def sql_literal(value: str) -> str:
    """Return a SQL string literal."""
    return "'" + value.replace("'", "''") + "'"


def sql_identifier(value: str) -> str:
    """Return a SQL identifier."""
    return '"' + value.replace('"', '""') + '"'


def output_format(path: Path) -> str:
    """Return the DuckDB COPY format for an output path."""
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return "PARQUET"
    if suffix == ".csv":
        return "CSV"
    raise ValueError("Unsupported output suffix; expected .csv or .parquet")


def copy_options(path: Path) -> str:
    """Return DuckDB COPY options for an output path."""
    return "FORMAT PARQUET" if output_format(path) == "PARQUET" else "FORMAT CSV, HEADER"


def clean_sql(column: str) -> str:
    """Return a DuckDB SQL expression for approximate OCR cleanup."""
    expression = f"nfc_normalize(COALESCE({sql_identifier(column)}, ''))"
    expression = (
        f"translate({expression}, "
        f"{sql_literal(FULLWIDTH_ASCII)}, {sql_literal(ASCII_EQUIVALENTS)})"
    )
    expression = f"regexp_replace({expression}, {sql_literal(TEXT_SPACE_REGEX)}, ' ', 'g')"
    expression = f"regexp_replace({expression}, {sql_literal(SOFT_HYPHEN_REGEX)}, '', 'g')"
    for entity, replacement in sorted(
        HTML_ENTITY_REPLACEMENTS.items(),
        key=lambda item: len(item[0]),
        reverse=True,
    ):
        expression = (
            f"replace({expression}, {sql_literal(entity)}, {sql_literal(replacement)})"
        )
    for _ in range(3):
        expression = (
            f"regexp_replace({expression}, "
            f"{sql_literal(COMMA_JOINED_LETTERS_REGEX)}, '\\1, \\2', 'g')"
        )
    if column == "body":
        artifact_prefix = (
            f"regexp_matches(substr({expression}, 1, 400), "
            f"{sql_literal(LEADING_BODY_ARTIFACT_REGEX)})"
        )
        stable_prefix = (
            f"regexp_matches({expression}, {sql_literal(LEADING_BODY_STABLE_RUN_REGEX)})"
        )
        trimmed = (
            f"regexp_replace({expression}, "
            f"{sql_literal(LEADING_BODY_TRIM_REGEX)}, '\\1')"
        )
        expression = (
            f"CASE WHEN {artifact_prefix} AND {stable_prefix} "
            f"THEN {trimmed} ELSE {expression} END"
        )
    for pattern in OCR_REGEXES:
        expression = f"regexp_replace({expression}, {sql_literal(pattern)}, ' ', 'g')"
    expression = f"regexp_replace({expression}, '[ \\t]{{2,}}', ' ', 'g')"
    return f"regexp_replace({expression}, '^[[:space:]]+|[[:space:]]+$', '', 'g')"


def table_columns(connection: duckdb.DuckDBPyConnection, table: str) -> list[str]:
    """Return column names for a DuckDB table."""
    return [
        str(row[0])
        for row in connection.execute(f"DESCRIBE {sql_identifier(table)}").fetchall()
    ]


def cleaned_select_sql(
    connection: duckdb.DuckDBPyConnection,
    *,
    source_table: str,
    include_internal: bool,
    clean_text: bool,
) -> str:
    """Return a SELECT that applies approximate OCR cleanup."""
    select_parts: list[str] = []
    for column in table_columns(connection, source_table):
        if column in INTERNAL_COLUMNS and not include_internal:
            continue
        if clean_text and column in {"title", "body"}:
            select_parts.append(f"{clean_sql(column)} AS {sql_identifier(column)}")
        else:
            select_parts.append(sql_identifier(column))
    return f"SELECT {', '.join(select_parts)} FROM {sql_identifier(source_table)}"


def load_all_shards(
    connection: duckdb.DuckDBPyConnection,
    inputs: Sequence[Path],
) -> int:
    """Load all input CSV shards into one DuckDB temp table."""
    selects = [
        f"""
        SELECT
            *,
            {sql_literal(str(input_path))} AS _source_file,
            row_number() OVER () AS _source_row
        FROM read_csv_auto(
            {sql_literal(str(input_path))},
            all_varchar = true,
            union_by_name = true
        )
        """
        for input_path in inputs
    ]
    connection.execute(
        "CREATE OR REPLACE TEMP TABLE _ml_clean_raw AS\n" + "\nUNION ALL\n".join(selects)
    )
    return int(connection.execute("SELECT count(*) FROM _ml_clean_raw").fetchone()[0])


def clean_loaded_shards(connection: duckdb.DuckDBPyConnection) -> dict[str, int]:
    """Materialize cleaned rows for all loaded shards and return dropped counts.

    Rows are dropped when published and created are more than six months apart,
    or when the body is missing or blank after cleaning. Kept rows gain
    ``canonical_date``, the date reports order by.
    """
    cleaned = cleaned_select_sql(
        connection,
        source_table="_ml_clean_raw",
        include_internal=True,
        clean_text=True,
    )
    connection.execute(
        "CREATE OR REPLACE TEMP TABLE _ml_cleaned AS "
        f"SELECT *, {CANONICAL_DATE_SQL} AS canonical_date FROM ({cleaned})"
    )
    dropped = {}
    for reason, condition in (
        ("published/created gap over six months", f"NOT ({PUBLISHED_CREATED_GAP_FILTER_SQL})"),
        ("empty body", EMPTY_BODY_SQL),
    ):
        dropped[reason] = int(
            connection.execute(
                f"SELECT count(*) FROM _ml_cleaned WHERE {condition}"
            ).fetchone()[0]
        )
        connection.execute(f"DELETE FROM _ml_cleaned WHERE {condition}")
    return dropped


def export_cleaned(
    connection: duckdb.DuckDBPyConnection,
    output: Path,
) -> int:
    """Export the combined cleaned output."""
    output.parent.mkdir(parents=True, exist_ok=True)
    row_count = int(connection.execute("SELECT count(*) FROM _ml_cleaned").fetchone()[0])
    select_sql = cleaned_select_sql(
        connection,
        source_table="_ml_cleaned",
        include_internal=False,
        clean_text=False,
    )
    connection.execute(
        f"""
        COPY (
            {select_sql}
            ORDER BY _source_file, _source_row
        )
        TO {sql_literal(str(output))} ({copy_options(output)})
        """
    )
    return row_count


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="*", default=None)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--threads", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    """Run the DuckDB cleanup benchmark."""
    args = parse_args()
    inputs: Sequence[Path] = sorted(args.input) if args.input is not None else default_input_paths()
    if not inputs:
        raise ValueError("No input shards found")

    started = time.perf_counter()
    connection = duckdb.connect(":memory:")
    try:
        if args.threads is not None:
            connection.execute(f"PRAGMA threads={int(args.threads)}")

        load_started = time.perf_counter()
        loaded_rows = load_all_shards(connection, inputs)
        print(
            f"Loaded {loaded_rows} rows from {len(inputs)} shards "
            f"in {time.perf_counter() - load_started:.1f}s"
        )

        clean_started = time.perf_counter()
        dropped = clean_loaded_shards(connection)
        print(f"Materialized cleaned rows in {time.perf_counter() - clean_started:.1f}s")
        for reason, count in dropped.items():
            print(f"Dropped {count} rows: {reason}")

        export_started = time.perf_counter()
        exported_rows = export_cleaned(connection, args.output)
        print(
            f"Exported {exported_rows} rows to {args.output} "
            f"in {time.perf_counter() - export_started:.1f}s"
        )
    finally:
        connection.close()

    print(f"Finished in {time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()
