"""Compare two cleaned multilingual keyword outputs by document id and text column."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import pandas as pd


def read_frame(path: Path, *, columns: Sequence[str]) -> pd.DataFrame:
    """Read selected columns from CSV or Parquet."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path, usecols=list(columns), dtype=str).fillna("")
    if suffix == ".parquet":
        return pd.read_parquet(path, columns=list(columns)).fillna("").astype(str)
    raise ValueError(f"Unsupported file format: {path}")


def read_raw_dir(raw_dir: Path, *, columns: Sequence[str]) -> pd.DataFrame:
    """Read all raw multilingual CSV shards from a directory."""
    paths = sorted(raw_dir.glob("ml-kw-match-*.csv"))
    if not paths:
        raise ValueError(f"No raw ml-kw-match CSV files found in {raw_dir}")
    return pd.concat(
        [pd.read_csv(path, usecols=list(columns), dtype=str).fillna("") for path in paths],
        ignore_index=True,
    )


def cleaned_files(path: Path) -> list[Path]:
    """Return cleaned files under a path, or the path itself if it is a file."""
    if path.is_file():
        return [path]
    files = sorted([*path.glob("*.cleaned.csv"), *path.glob("*.cleaned.parquet")])
    if not files:
        raise ValueError(f"No cleaned files found in {path}")
    return files


def raw_path_for(cleaned_path: Path, raw_dir: Path) -> Path:
    """Return the expected raw CSV path for one cleaned shard."""
    stem = cleaned_path.stem
    if stem.endswith(".cleaned"):
        stem = stem.removesuffix(".cleaned")
    raw_path = raw_dir / f"{stem}.csv"
    if not raw_path.exists():
        raise ValueError(f"Raw file not found for {cleaned_path}: {raw_path}")
    return raw_path


def matching_right_path(left_path: Path, left_root: Path, right_root: Path) -> Path:
    """Return the matching right-side path for one left-side cleaned file."""
    if right_root.is_file():
        return right_root
    relative = left_path.relative_to(left_root) if left_root.is_dir() else Path(left_path.name)
    candidate = right_root / relative
    if candidate.exists():
        return candidate
    same_stem = sorted(right_root.glob(f"{left_path.stem}.*"))
    if same_stem:
        return same_stem[0]
    raise ValueError(f"Matching right-side file not found for {left_path}")


def text_changed(left: pd.Series, right: pd.Series) -> pd.Series:
    """Return a boolean mask for unequal text values."""
    return left.fillna("").astype(str) != right.fillna("").astype(str)


def print_examples(
    frame: pd.DataFrame,
    *,
    label: str,
    columns: Sequence[str],
    sample_size: int,
) -> None:
    """Print example rows for one difference category."""
    if frame.empty or sample_size <= 0:
        return
    print(f"\n{label} examples:")
    for row in frame.head(sample_size).itertuples(index=False):
        values = dict(zip(columns, row, strict=True))
        print(f"- uuid={values['uuid']} column={values['column']}")
        for name in ("raw", "left", "right"):
            if name in values:
                print(f"  {name}: {values[name][:300]}")


def compare_frames(
    *,
    label: str,
    left_frame: pd.DataFrame,
    right_frame: pd.DataFrame,
    raw_frame: pd.DataFrame | None,
    id_col: str,
    text_cols: Sequence[str],
    sample_size: int,
) -> None:
    """Compare two cleaned frames."""
    left = left_frame.set_index(id_col)
    right = right_frame.set_index(id_col)
    joined = left.join(right, how="outer", lsuffix="_left", rsuffix="_right")
    print(f"\n== {label} ==")
    print(f"left rows={len(left)} right rows={len(right)} joined rows={len(joined)}")

    raw: pd.DataFrame | None = None
    if raw_frame is not None:
        raw = raw_frame.set_index(id_col)
        joined = joined.join(raw.add_suffix("_raw"), how="left")

    for column in text_cols:
        left_col = f"{column}_left"
        right_col = f"{column}_right"
        diff_mask = text_changed(joined[left_col], joined[right_col])
        print(f"{column}: left/right differing rows={int(diff_mask.sum())}")

        rows: list[dict[str, str]] = []
        only_left: list[dict[str, str]] = []
        only_right: list[dict[str, str]] = []
        both_different: list[dict[str, str]] = []
        for uuid, item in joined.loc[diff_mask].head(sample_size).iterrows():
            rows.append(
                {
                    "uuid": str(uuid),
                    "column": column,
                    "left": str(item[left_col]),
                    "right": str(item[right_col]),
                }
            )
        print_examples(
            pd.DataFrame(rows),
            label=f"{column} left/right diff",
            columns=["uuid", "column", "left", "right"],
            sample_size=sample_size,
        )

        if raw is None:
            continue

        raw_col = f"{column}_raw"
        left_changed = text_changed(joined[left_col], joined[raw_col])
        right_changed = text_changed(joined[right_col], joined[raw_col])
        only_left_mask = left_changed & ~right_changed
        only_right_mask = right_changed & ~left_changed
        both_diff_mask = left_changed & right_changed & diff_mask
        print(
            f"{column}: only-left-changed={int(only_left_mask.sum())} "
            f"only-right-changed={int(only_right_mask.sum())} "
            f"both-changed-differently={int(both_diff_mask.sum())}"
        )

        for uuid, item in joined.loc[only_left_mask].head(sample_size).iterrows():
            only_left.append(_example_row(uuid, column, item, raw_col, left_col, right_col))
        for uuid, item in joined.loc[only_right_mask].head(sample_size).iterrows():
            only_right.append(_example_row(uuid, column, item, raw_col, left_col, right_col))
        for uuid, item in joined.loc[both_diff_mask].head(sample_size).iterrows():
            both_different.append(_example_row(uuid, column, item, raw_col, left_col, right_col))

        example_columns = ["uuid", "column", "raw", "left", "right"]
        print_examples(
            pd.DataFrame(only_left),
            label=f"{column} only left changed",
            columns=example_columns,
            sample_size=sample_size,
        )
        print_examples(
            pd.DataFrame(only_right),
            label=f"{column} only right changed",
            columns=example_columns,
            sample_size=sample_size,
        )
        print_examples(
            pd.DataFrame(both_different),
            label=f"{column} both changed differently",
            columns=example_columns,
            sample_size=sample_size,
        )


def compare_one_file(
    *,
    left_path: Path,
    right_path: Path,
    raw_path: Path | None,
    id_col: str,
    text_cols: Sequence[str],
    sample_size: int,
) -> None:
    """Compare one pair of cleaned files."""
    columns = [id_col, *text_cols]
    raw_frame = read_frame(raw_path, columns=columns) if raw_path is not None else None
    compare_frames(
        label=left_path.name,
        left_frame=read_frame(left_path, columns=columns),
        right_frame=read_frame(right_path, columns=columns),
        raw_frame=raw_frame,
        id_col=id_col,
        text_cols=text_cols,
        sample_size=sample_size,
    )


def _example_row(
    uuid: object,
    column: str,
    item: pd.Series,
    raw_col: str,
    left_col: str,
    right_col: str,
) -> dict[str, str]:
    return {
        "uuid": str(uuid),
        "column": column,
        "raw": str(item[raw_col]),
        "left": str(item[left_col]),
        "right": str(item[right_col]),
    }


def compare_all(
    *,
    left: Path,
    right: Path,
    raw_dir: Path | None,
    id_col: str,
    text_cols: Sequence[str],
    sample_size: int,
) -> None:
    """Compare matching files from two paths."""
    columns = [id_col, *text_cols]
    if left.is_file() and right.is_file():
        compare_frames(
            label=f"{left.name} vs {right.name}",
            left_frame=read_frame(left, columns=columns),
            right_frame=read_frame(right, columns=columns),
            raw_frame=read_raw_dir(raw_dir, columns=columns) if raw_dir is not None else None,
            id_col=id_col,
            text_cols=text_cols,
            sample_size=sample_size,
        )
        return

    for left_file in cleaned_files(left):
        right_file = matching_right_path(left_file, left, right)
        raw_file = raw_path_for(left_file, raw_dir) if raw_dir is not None else None
        compare_one_file(
            left_path=left_file,
            right_path=right_file,
            raw_path=raw_file,
            id_col=id_col,
            text_cols=text_cols,
            sample_size=sample_size,
        )


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left", type=Path, required=True)
    parser.add_argument("--right", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, default=None)
    parser.add_argument("--id-col", default="uuid")
    parser.add_argument("--columns", nargs="+", default=["title", "body"])
    parser.add_argument("--sample", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    """Run output comparison."""
    args = parse_args()
    compare_all(
        left=args.left,
        right=args.right,
        raw_dir=args.raw_dir,
        id_col=args.id_col,
        text_cols=args.columns,
        sample_size=args.sample,
    )


if __name__ == "__main__":
    main()
