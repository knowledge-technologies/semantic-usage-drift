"""Fast experimental multilingual keyword cleanup with Polars regex expressions."""

from __future__ import annotations

import argparse
import time
from collections.abc import Sequence
from pathlib import Path

import polars as pl

DEFAULT_OUTPUT = Path("data/ml-kw-match.polars-fast.cleaned.csv")

FULLWIDTH_ASCII_MAP = {
    chr(codepoint): chr(codepoint - 0xFEE0) for codepoint in range(0xFF01, 0xFF5F)
}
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


def default_input_paths() -> list[Path]:
    """Return sorted multilingual keyword-match CSV shards."""
    return sorted(Path("data").glob("ml-kw-match-*.csv"))


def output_format(path: Path) -> str:
    """Return the output format for a path."""
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return "parquet"
    if suffix == ".csv":
        return "csv"
    raise ValueError("Unsupported output suffix; expected .csv or .parquet")


def clean_expression(column: str) -> pl.Expr:
    """Return a Polars expression for approximate OCR cleanup."""
    expression = (
        pl.col(column)
        .fill_null("")
        .str.normalize("NFC")
        .str.replace_many(FULLWIDTH_ASCII_MAP)
        .str.replace_all(TEXT_SPACE_REGEX, " ")
        .str.replace_all(SOFT_HYPHEN_REGEX, "")
        .str.replace_many(HTML_ENTITY_REPLACEMENTS)
    )
    for _ in range(3):
        expression = expression.str.replace_all(COMMA_JOINED_LETTERS_REGEX, "${1}, ${2}")
    if column == "body":
        expression = (
            pl.when(
                expression.str.slice(0, 400).str.contains(LEADING_BODY_ARTIFACT_REGEX)
                & expression.str.contains(LEADING_BODY_STABLE_RUN_REGEX)
            )
            .then(expression.str.replace(LEADING_BODY_TRIM_REGEX, "${1}"))
            .otherwise(expression)
        )
    for pattern in OCR_REGEXES:
        expression = expression.str.replace_all(pattern, " ")
    return expression.str.replace_all(r"[ \t]{2,}", " ").str.strip_chars().alias(column)


def load_all_shards(inputs: Sequence[Path]) -> pl.LazyFrame:
    """Build one lazy frame for all input CSV shards."""
    return pl.concat(
        [pl.scan_csv(input_path, infer_schema_length=0) for input_path in inputs],
        how="diagonal_relaxed",
    )


def write_output(frame: pl.DataFrame, output: Path) -> None:
    """Write the combined cleaned output."""
    output.parent.mkdir(parents=True, exist_ok=True)
    if output_format(output) == "parquet":
        frame.write_parquet(output)
    else:
        frame.write_csv(output)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="*", default=None)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    """Run the Polars cleanup benchmark."""
    args = parse_args()
    inputs: Sequence[Path] = sorted(args.input) if args.input is not None else default_input_paths()
    if not inputs:
        raise ValueError("No input shards found")

    started = time.perf_counter()
    frame = load_all_shards(inputs)
    cleaned = frame.with_columns(clean_expression("title"), clean_expression("body"))
    collected = cleaned.collect()
    print(
        f"Loaded and cleaned {collected.height} rows from {len(inputs)} shards "
        f"in {time.perf_counter() - started:.1f}s"
    )

    export_started = time.perf_counter()
    write_output(collected, args.output)
    print(
        f"Exported {collected.height} rows to {args.output} "
        f"in {time.perf_counter() - export_started:.1f}s"
    )
    print(f"Finished in {time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()
