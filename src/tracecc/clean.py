"""Standalone corpus cleanup helpers."""

from pathlib import Path

import pandas as pd

from tracecc.ingest import IngestError, load_corpus_frame
from tracecc.progress import progress_iter
from tracecc.text import delete_ocr_noise, ocr_noise_ranges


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
        ranges = ocr_noise_ranges(
            value,
            min_run_tokens=min_run_tokens,
            clean_tolerance=clean_tolerance,
        )
        if ranges:
            changed_rows += 1
            deleted_spans += len(ranges)
            deleted_chars += sum(end - start for start, end in ranges)
        cleaned_texts.append(
            delete_ocr_noise(
                value,
                min_run_tokens=min_run_tokens,
                clean_tolerance=clean_tolerance,
            )
        )

    frame[text_col] = pd.Series(cleaned_texts, dtype=object)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_frame(frame, output_path)
    return changed_rows, deleted_spans, deleted_chars
