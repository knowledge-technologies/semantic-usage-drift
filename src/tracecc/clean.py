"""Standalone corpus cleanup helpers."""

import re
from pathlib import Path

import pandas as pd

from tracecc.ingest import SUPPORTED_SUFFIXES, IngestError
from tracecc.progress import progress_iter
from tracecc.text import (
    normalize_for_cleanup,
    ocr_noise_ranges,
    second_pass_ocr_noise_ranges,
)

CleanStats = tuple[int, int, int]


def load_corpus_frame(path: Path) -> pd.DataFrame:
    """Load a CSV or Parquet corpus file into a pandas data frame."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    raise IngestError(f"Unsupported corpus format {suffix!r}; expected one of {SUPPORTED_SUFFIXES}")


def write_frame(frame: pd.DataFrame, path: Path) -> None:
    """Write a data frame to CSV or Parquet based on the output suffix."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        frame.to_csv(path, index=False)
        return
    if suffix == ".parquet":
        frame.to_parquet(path, index=False)
        return
    raise IngestError("Unsupported output format; expected CSV or Parquet")


def delete_ranges(text: str, ranges: list[tuple[int, int]]) -> str:
    """Delete precomputed ranges and compact repeated spaces."""
    if not ranges:
        return text

    parts: list[str] = []
    cursor = 0
    for start, end in ranges:
        parts.append(text[cursor:start])
        cursor = end
    parts.append(text[cursor:])
    return re.sub(r"[ \t]{2,}", " ", "".join(parts))


def clean_main_ocr_text(
    value: str,
    *,
    min_run_tokens: int = 3,
    clean_tolerance: int = 1,
) -> tuple[str, list[tuple[int, int]]]:
    """Clean one value with the main OCR pass and return cleaned text plus ranges."""
    value = normalize_for_cleanup(value)
    ranges = ocr_noise_ranges(
        value,
        min_run_tokens=min_run_tokens,
        clean_tolerance=clean_tolerance,
    )
    return delete_ranges(value, ranges), ranges


def clean_second_pass_text(value: str) -> tuple[str, list[tuple[int, int]]]:
    """Clean one value with the second OCR pass and return cleaned text plus ranges."""
    value = normalize_for_cleanup(value)
    ranges = second_pass_ocr_noise_ranges(value)
    return delete_ranges(value, ranges), ranges


def clean_corpus_file(
    input_path: Path,
    output_path: Path,
    *,
    text_col: str,
    min_run_tokens: int = 3,
    clean_tolerance: int = 1,
    show_progress: bool = False,
) -> tuple[int, int, int]:
    """Delete OCR image-artifact spans from a corpus text column."""
    frame = load_corpus_frame(input_path)
    if text_col not in frame.columns:
        raise IngestError(f"Missing text column: {text_col}")

    changed_rows = 0
    deleted_spans = 0
    deleted_chars = 0
    cleaned_texts: list[str] = []
    text_values = frame[text_col].fillna("").astype(str)
    for value in progress_iter(
        text_values,
        enabled=show_progress,
        total=len(text_values),
        desc="Cleaning corpus",
        unit="rows",
    ):
        cleaned, ranges = clean_main_ocr_text(
            value,
            min_run_tokens=min_run_tokens,
            clean_tolerance=clean_tolerance,
        )
        if ranges:
            changed_rows += 1
            deleted_spans += len(ranges)
            deleted_chars += sum(end - start for start, end in ranges)
        cleaned_texts.append(cleaned)

    frame[text_col] = pd.Series(cleaned_texts, index=frame.index, dtype=object)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_frame(frame, output_path)
    return changed_rows, deleted_spans, deleted_chars


def clean_corpus_file_second_pass(
    input_path: Path,
    output_path: Path,
    *,
    text_cols: list[str],
    show_progress: bool = False,
) -> tuple[int, int, int]:
    """Apply moderate second-pass OCR cleanup to one or more text columns."""
    frame = load_corpus_frame(input_path)
    missing = [column for column in text_cols if column not in frame.columns]
    if missing:
        raise IngestError(f"Missing text column(s): {', '.join(missing)}")

    changed_rows = 0
    deleted_spans = 0
    deleted_chars = 0
    changed_row_indexes: set[int] = set()
    for column in text_cols:
        cleaned_texts: list[str] = []
        text_values = frame[column].fillna("").astype(str)
        for index, value in progress_iter(
            enumerate(text_values),
            enabled=show_progress,
            total=len(text_values),
            desc=f"Second-pass cleaning {column}",
            unit="rows",
        ):
            cleaned, ranges = clean_second_pass_text(value)
            if ranges:
                changed_row_indexes.add(int(index))
                deleted_spans += len(ranges)
                deleted_chars += sum(end - start for start, end in ranges)
            cleaned_texts.append(cleaned)
        frame[column] = pd.Series(cleaned_texts, index=frame.index, dtype=object)

    changed_rows = len(changed_row_indexes)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_frame(frame, output_path)
    return changed_rows, deleted_spans, deleted_chars


def clean_corpus_file_with_second_pass(
    input_path: Path,
    output_path: Path,
    *,
    main_text_col: str,
    second_pass_text_cols: list[str],
    min_run_tokens: int = 3,
    clean_tolerance: int = 1,
    show_progress: bool = False,
) -> tuple[CleanStats, CleanStats]:
    """Apply main and second OCR passes with one frame read and one frame write."""
    frame = load_corpus_frame(input_path)
    missing = [
        column
        for column in [main_text_col, *second_pass_text_cols]
        if column not in frame.columns
    ]
    if missing:
        raise IngestError(f"Missing text column(s): {', '.join(missing)}")

    main_changed_rows = 0
    main_deleted_spans = 0
    main_deleted_chars = 0
    main_cleaned_texts: list[str] = []
    main_values = frame[main_text_col].fillna("").astype(str)
    for value in progress_iter(
        main_values,
        enabled=show_progress,
        total=len(main_values),
        desc=f"Cleaning {main_text_col}",
        unit="rows",
    ):
        cleaned, ranges = clean_main_ocr_text(
            value,
            min_run_tokens=min_run_tokens,
            clean_tolerance=clean_tolerance,
        )
        if ranges:
            main_changed_rows += 1
            main_deleted_spans += len(ranges)
            main_deleted_chars += sum(end - start for start, end in ranges)
        main_cleaned_texts.append(cleaned)
    frame[main_text_col] = pd.Series(main_cleaned_texts, index=frame.index, dtype=object)

    second_deleted_spans = 0
    second_deleted_chars = 0
    second_changed_row_indexes: set[int] = set()
    for column in second_pass_text_cols:
        cleaned_texts: list[str] = []
        text_values = frame[column].fillna("").astype(str)
        for index, value in progress_iter(
            enumerate(text_values),
            enabled=show_progress,
            total=len(text_values),
            desc=f"Second-pass cleaning {column}",
            unit="rows",
        ):
            cleaned, ranges = clean_second_pass_text(value)
            if ranges:
                second_changed_row_indexes.add(int(index))
                second_deleted_spans += len(ranges)
                second_deleted_chars += sum(end - start for start, end in ranges)
            cleaned_texts.append(cleaned)
        frame[column] = pd.Series(cleaned_texts, index=frame.index, dtype=object)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_frame(frame, output_path)
    return (
        (main_changed_rows, main_deleted_spans, main_deleted_chars),
        (len(second_changed_row_indexes), second_deleted_spans, second_deleted_chars),
    )
