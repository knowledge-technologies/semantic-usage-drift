"""Compute and export social-services prefix AUCs for configured drift periods."""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb

from tracecc.db import ensure_schema
from tracecc.prefix_pipeline import DEFAULT_PREFIX_DIM, export_prefix_auc_frame

DEFAULT_DB = Path("data/social_services_prefix.duckdb")
DEFAULT_OUTPUT = Path("data/social_services_val_auc.csv")
DEFAULT_EMBEDDING_RUN_ID = "xlmr-large-val-v1"
DEFAULT_WINDOWS = ("30D", "6M", "2Y")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--embedding-run-id", default=DEFAULT_EMBEDDING_RUN_ID)
    parser.add_argument("--windows", default=",".join(DEFAULT_WINDOWS))
    parser.add_argument("--prefix-dim", type=int, default=DEFAULT_PREFIX_DIM)
    parser.add_argument("--min-support", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    windows = [window.strip() for window in str(args.windows).split(",") if window.strip()]
    if not windows:
        raise ValueError("--windows must contain at least one period")

    connection = duckdb.connect(str(args.db))
    try:
        ensure_schema(connection)
        output = export_prefix_auc_frame(
            connection,
            embedding_run_id=args.embedding_run_id,
            windows=windows,
            dimension=args.prefix_dim,
            min_support=args.min_support,
        )
    finally:
        connection.close()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)
    print(f"Wrote {len(output)} lemma rows to {args.output}")


if __name__ == "__main__":
    main()
