"""Audit one cleaned multilingual keyword output against raw CSV shards."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from tracecc.matcher import resolve_text_occurrences
from tracecc.progress import progress_iter
from tracecc.rules import load_target_rules

DEFAULT_COLUMNS = ("title", "body")


def read_text_frame(path: Path, *, columns: Sequence[str]) -> pd.DataFrame:
    """Read selected columns from one CSV or Parquet file."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path, usecols=list(columns), dtype=str).fillna("")
    if suffix == ".parquet":
        return pd.read_parquet(path, columns=list(columns)).fillna("").astype(str)
    raise ValueError(f"Unsupported file format: {path}")


def read_raw_shards(raw_dir: Path, *, columns: Sequence[str]) -> pd.DataFrame:
    """Read all raw multilingual keyword shards from a directory."""
    paths = sorted(raw_dir.glob("ml-kw-match-*.csv"))
    if not paths:
        raise ValueError(f"No raw ml-kw-match CSV shards found in {raw_dir}")
    return pd.concat(
        [pd.read_csv(path, usecols=list(columns), dtype=str).fillna("") for path in paths],
        ignore_index=True,
    )


def text_len(series: pd.Series) -> pd.Series:
    """Return string lengths for a series."""
    return series.fillna("").astype(str).str.len()


def print_change_examples(
    frame: pd.DataFrame,
    *,
    label: str,
    column: str,
    sample_size: int,
) -> None:
    """Print sample raw/cleaned rows."""
    if frame.empty or sample_size <= 0:
        return
    print(f"\n{column} {label} examples:")
    for row in frame.head(sample_size).itertuples():
        raw = str(getattr(row, f"{column}_raw"))
        cleaned = str(getattr(row, f"{column}_cleaned"))
        print(
            f"- uuid={row.Index} raw_len={len(raw)} cleaned_len={len(cleaned)} "
            f"deleted={len(raw) - len(cleaned)}"
        )
        print(f"  raw: {raw[:300]}")
        print(f"  cleaned: {cleaned[:300]}")


def audit_column(
    joined: pd.DataFrame,
    *,
    column: str,
    sample_size: int,
    loss_threshold: float,
) -> None:
    """Print audit stats and examples for one text column."""
    raw_col = f"{column}_raw"
    cleaned_col = f"{column}_cleaned"
    raw_len = text_len(joined[raw_col])
    cleaned_len = text_len(joined[cleaned_col])
    changed = joined[raw_col].fillna("").astype(str) != joined[cleaned_col].fillna("").astype(str)
    deleted_chars = (raw_len - cleaned_len).clip(lower=0)
    added_chars = (cleaned_len - raw_len).clip(lower=0)
    loss_ratio = deleted_chars / raw_len.where(raw_len > 0, 1)
    emptied = (raw_len > 0) & (cleaned_len == 0)
    large_loss = (raw_len >= 50) & (loss_ratio >= loss_threshold)

    print(f"\n== {column} ==")
    print(f"rows={len(joined)}")
    print(f"changed_rows={int(changed.sum())}")
    print(f"emptied_rows={int(emptied.sum())}")
    print(f"large_loss_rows={int(large_loss.sum())} threshold={loss_threshold:.0%}")
    print(f"raw_chars={int(raw_len.sum())}")
    print(f"cleaned_chars={int(cleaned_len.sum())}")
    print(f"deleted_chars={int(deleted_chars.sum())}")
    print(f"added_chars={int(added_chars.sum())}")
    if int(raw_len.sum()) > 0:
        print(f"deleted_share={deleted_chars.sum() / raw_len.sum():.2%}")

    work = joined.copy()
    work["_deleted_chars"] = deleted_chars
    work["_loss_ratio"] = loss_ratio

    print_change_examples(
        work.loc[changed].sort_values("_deleted_chars", ascending=False),
        label="largest deletion",
        column=column,
        sample_size=sample_size,
    )
    print_change_examples(
        work.loc[large_loss].sort_values("_loss_ratio", ascending=False),
        label="largest relative loss",
        column=column,
        sample_size=sample_size,
    )
    print_change_examples(
        work.loc[emptied].sort_values("_deleted_chars", ascending=False),
        label="emptied",
        column=column,
        sample_size=sample_size,
    )


def joined_text(row: pd.Series, *, columns: Sequence[str], suffix: str) -> str:
    """Return the same title/body text shape used by multilingual ingestion."""
    values = [str(row[f"{column}_{suffix}"]) for column in columns]
    if columns == ["title", "body"]:
        return f"{values[0]}\n\n{values[1]}"
    return "\n\n".join(values)


def print_target_examples(examples: list[dict[str, object]], *, sample_size: int) -> None:
    """Print rows where cleaning removed target-rule occurrences."""
    if not examples or sample_size <= 0:
        return
    print("\ntarget-loss examples:")
    for example in examples[:sample_size]:
        lost = ", ".join(
            f"{concept}={count}"
            for concept, count in sorted(
                example["lost"].items(), key=lambda item: (-item[1], item[0])
            )
        )
        print(f"- uuid={example['uuid']} lost: {lost}")
        print(f"  raw: {str(example['raw'])[:300]}")
        print(f"  cleaned: {str(example['cleaned'])[:300]}")


def audit_target_loss(
    joined: pd.DataFrame,
    *,
    columns: Sequence[str],
    targets_path: Path,
    sample_size: int,
) -> None:
    """Print target-rule occurrence loss caused by cleaning."""
    rule_set = load_target_rules(targets_path)
    changed_mask = False
    for column in columns:
        changed_mask = changed_mask | (
            joined[f"{column}_raw"].fillna("").astype(str)
            != joined[f"{column}_cleaned"].fillna("").astype(str)
        )

    raw_total: Counter[str] = Counter()
    cleaned_total: Counter[str] = Counter()
    lost_total: Counter[str] = Counter()
    gained_total: Counter[str] = Counter()
    rows_with_target_loss = 0
    rows_with_all_targets_removed = 0
    examples: list[dict[str, object]] = []

    changed = joined.loc[changed_mask]
    for uuid, row in progress_iter(
        changed.iterrows(),
        enabled=True,
        total=len(changed),
        desc="Auditing target loss",
        unit="row",
    ):
        raw_text = joined_text(row, columns=columns, suffix="raw")
        cleaned_text = joined_text(row, columns=columns, suffix="cleaned")
        raw_counts = Counter(
            occurrence.concept_id
            for occurrence in resolve_text_occurrences(raw_text, rule_set)
        )
        cleaned_counts = Counter(
            occurrence.concept_id
            for occurrence in resolve_text_occurrences(cleaned_text, rule_set)
        )
        if not raw_counts and not cleaned_counts:
            continue

        raw_total.update(raw_counts)
        cleaned_total.update(cleaned_counts)
        lost = raw_counts - cleaned_counts
        gained = cleaned_counts - raw_counts
        if lost:
            rows_with_target_loss += 1
            lost_total.update(lost)
            if raw_counts and not cleaned_counts:
                rows_with_all_targets_removed += 1
            if len(examples) < sample_size:
                examples.append(
                    {
                        "uuid": uuid,
                        "lost": lost,
                        "raw": raw_text,
                        "cleaned": cleaned_text,
                    }
                )
        if gained:
            gained_total.update(gained)

    print("\n== target occurrences on changed rows ==")
    print(f"changed_rows={len(changed)}")
    print(f"rows_with_target_loss={rows_with_target_loss}")
    print(f"rows_with_all_targets_removed={rows_with_all_targets_removed}")
    print(f"raw_target_occurrences={sum(raw_total.values())}")
    print(f"cleaned_target_occurrences={sum(cleaned_total.values())}")
    print(f"lost_target_occurrences={sum(lost_total.values())}")
    print(f"gained_target_occurrences={sum(gained_total.values())}")
    if raw_total:
        print(
            "lost_share_on_changed_target_occurrences="
            f"{sum(lost_total.values()) / sum(raw_total.values()):.2%}"
        )

    if lost_total:
        print("\nlost targets by concept:")
        for concept, count in lost_total.most_common():
            print(f"- {concept}: {count}")
    if gained_total:
        print("\ngained targets by concept:")
        for concept, count in gained_total.most_common():
            print(f"- {concept}: {count}")
    print_target_examples(examples, sample_size=sample_size)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cleaned", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, default=Path("data"))
    parser.add_argument("--id-col", default="uuid")
    parser.add_argument("--columns", nargs="+", default=list(DEFAULT_COLUMNS))
    parser.add_argument("--sample", type=int, default=10)
    parser.add_argument("--loss-threshold", type=float, default=0.5)
    parser.add_argument(
        "--targets",
        type=Path,
        default=None,
        help="Optional targets file for auditing target occurrence loss.",
    )
    return parser.parse_args()


def main() -> None:
    """Run raw-vs-cleaned audit."""
    args = parse_args()
    columns = [args.id_col, *args.columns]
    raw = read_raw_shards(args.raw_dir, columns=columns).set_index(args.id_col)
    cleaned = read_text_frame(args.cleaned, columns=columns).set_index(args.id_col)
    joined = raw.join(cleaned, how="outer", lsuffix="_raw", rsuffix="_cleaned")

    print(f"raw_rows={len(raw)} cleaned_rows={len(cleaned)} joined_rows={len(joined)}")
    print(f"raw_only_rows={int(joined[[f'{args.columns[0]}_cleaned']].isna().any(axis=1).sum())}")
    print(f"cleaned_only_rows={int(joined[[f'{args.columns[0]}_raw']].isna().any(axis=1).sum())}")

    joined = joined.fillna("")
    for column in args.columns:
        audit_column(
            joined,
            column=column,
            sample_size=args.sample,
            loss_threshold=args.loss_threshold,
        )
    if args.targets is not None:
        audit_target_loss(
            joined,
            columns=args.columns,
            targets_path=args.targets,
            sample_size=args.sample,
        )


if __name__ == "__main__":
    main()
