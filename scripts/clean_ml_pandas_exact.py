"""Exact multilingual keyword cleanup with pandas, writing one combined output."""

from __future__ import annotations

import argparse
import time
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from tracecc.clean import clean_main_ocr_text, clean_second_pass_text, write_frame
from tracecc.ingest import load_corpus_frame
from tracecc.progress import progress_iter

DEFAULT_OUTPUT = Path("data/ml-kw-match.pandas-exact.cleaned.csv")


def default_input_paths() -> list[Path]:
    """Return sorted multilingual keyword-match CSV shards."""
    return sorted(Path("data").glob("ml-kw-match-*.csv"))


def _clean_main_value(value: str) -> str:
    """Apply main exact cleanup to one value."""
    return clean_main_ocr_text(value)[0]


def _clean_second_value(value: str) -> str:
    """Apply second-pass exact cleanup to one value."""
    return clean_second_pass_text(value)[0]


def clean_series_sequential(
    values: pd.Series,
    *,
    cleaner: str,
    show_progress: bool,
    desc: str,
) -> pd.Series:
    """Clean one text series sequentially."""
    function = _clean_main_value if cleaner == "main" else _clean_second_value
    return pd.Series(
        [
            function(value)
            for value in progress_iter(
                values,
                enabled=show_progress,
                total=len(values),
                desc=desc,
                unit="rows",
            )
        ],
        index=values.index,
        dtype=object,
    )


def clean_series_parallel(values: pd.Series, *, cleaner: str) -> pd.Series:
    """Clean one text series with pandarallel."""
    function = _clean_main_value if cleaner == "main" else _clean_second_value
    return values.parallel_apply(function).astype(object)


def clean_text_series(
    values: pd.Series,
    *,
    cleaner: str,
    show_progress: bool,
    desc: str,
    use_pandarallel: bool,
) -> pd.Series:
    """Clean one text series using the requested execution strategy."""
    text_values = values.fillna("").astype(str)
    if use_pandarallel:
        return clean_series_parallel(text_values, cleaner=cleaner)
    return clean_series_sequential(
        text_values,
        cleaner=cleaner,
        show_progress=show_progress,
        desc=desc,
    )


def clean_frame(
    frame: pd.DataFrame,
    *,
    show_progress: bool,
    use_pandarallel: bool,
) -> pd.DataFrame:
    """Apply the exact Python OCR cleanup to one data frame."""
    cleaned = frame.copy()

    cleaned["body"] = clean_text_series(
        cleaned["body"],
        cleaner="main",
        show_progress=show_progress,
        desc="Cleaning body",
        use_pandarallel=use_pandarallel,
    )

    for column in ["title", "body"]:
        cleaned[column] = clean_text_series(
            cleaned[column],
            cleaner="second",
            show_progress=show_progress,
            desc=f"Second-pass cleaning {column}",
            use_pandarallel=use_pandarallel,
        )
    return cleaned


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="*", default=None)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--show-clean-progress", action="store_true")
    parser.add_argument(
        "--pandarallel-workers",
        type=int,
        default=0,
        help="Use pandarallel with this many workers for exact text cleanup.",
    )
    return parser.parse_args()


def main() -> None:
    """Run the exact pandas cleanup benchmark."""
    args = parse_args()
    inputs: Sequence[Path] = sorted(args.input) if args.input is not None else default_input_paths()
    if not inputs:
        raise ValueError("No input shards found")
    use_pandarallel = args.pandarallel_workers > 0
    if use_pandarallel:
        from pandarallel import pandarallel

        pandarallel.initialize(
            nb_workers=args.pandarallel_workers,
            progress_bar=args.show_clean_progress,
            verbose=1,
        )

    started = time.perf_counter()
    frames: list[pd.DataFrame] = []
    for index, input_path in enumerate(inputs, start=1):
        shard_started = time.perf_counter()
        cleaned = clean_frame(
            load_corpus_frame(input_path),
            show_progress=args.show_clean_progress,
            use_pandarallel=use_pandarallel,
        )
        frames.append(cleaned)
        print(
            f"[{index}/{len(inputs)}] cleaned {input_path}: "
            f"{len(cleaned)} rows in {time.perf_counter() - shard_started:.1f}s"
        )

    combined = pd.concat(frames, ignore_index=True)
    export_started = time.perf_counter()
    write_frame(combined, args.output)
    print(
        f"Exported {len(combined)} rows to {args.output} "
        f"in {time.perf_counter() - export_started:.1f}s"
    )
    print(f"Finished in {time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()
