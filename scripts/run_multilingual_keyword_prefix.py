"""Run the multilingual keyword-match prefix pipeline at category level."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import duckdb

import tracecc.multilingual_keyword_prefix as ml_keyword_prefix
from tracecc.clean import clean_corpus_file_with_second_pass
from tracecc.db import ensure_schema
from tracecc.embeddings import TransformerSpanEmbedder
from tracecc.pipeline_state import record_step_state, step_state_status
from tracecc.prefix_pipeline import (
    DEFAULT_PREFIX_DIM,
    embed_word_occurrences_to_prefix,
    embed_word_occurrences_to_prefix_multi_gpu,
)
from tracecc.progress import progress_iter
from tracecc.target_rules import load_target_rules, materialize_target_rule_occurrences

DEFAULT_TARGETS = Path("data/ml_kw_targets.txt")
DEFAULT_CLEANED_DIR = Path("data/cleaned")
DEFAULT_DB = Path("data/ml_keyword_prefix.duckdb")
DEFAULT_MODEL = Path("model/focus-v3-pyramid-06-08-s16-nopsl")
DEFAULT_RUN_ID = "xlmr-large-ml-keywords-v1"


def default_input_paths() -> list[Path]:
    """Return sorted multilingual keyword-match CSV shards."""
    return sorted(Path("data").glob("ml-kw-match-*.csv"))


def default_cleaned_paths(inputs: Sequence[Path], cleaned_dir: Path) -> list[Path]:
    """Return default cleaned shard paths for input CSV shards."""
    return [cleaned_dir / f"{path.stem}.cleaned{path.suffix}" for path in inputs]


def clean_multilingual_shards(
    inputs: Sequence[Path],
    outputs: Sequence[Path],
    *,
    keep_cleaned: bool = False,
    show_progress: bool = False,
) -> list[Path]:
    """Clean raw shards with the main body pass and second title/body pass."""
    if len(inputs) != len(outputs):
        raise ValueError("inputs and outputs must have the same length")
    cleaned_paths: list[Path] = []
    for input_path, output_path in progress_iter(
        zip(inputs, outputs, strict=True),
        enabled=True,
        total=len(inputs),
        desc="Cleaning shards",
        unit="shard",
    ):
        if keep_cleaned and output_path.exists():
            cleaned_paths.append(output_path)
            continue
        output_path.parent.mkdir(parents=True, exist_ok=True)
        clean_corpus_file_with_second_pass(
            input_path,
            output_path,
            main_text_col="body",
            second_pass_text_cols=["title", "body"],
            show_progress=show_progress,
        )
        cleaned_paths.append(output_path)
    return cleaned_paths


def should_skip_cleaning(
    inputs: Sequence[Path],
    outputs: Sequence[Path],
    *,
    keep_cleaned: bool,
) -> bool:
    """Return whether cleaning is already represented by existing output paths."""
    return (
        keep_cleaned
        and len(inputs) == len(outputs)
        and all(
            input_path == output_path and output_path.exists()
            for input_path, output_path in zip(inputs, outputs, strict=True)
        )
    )


def ingest_multilingual_keyword_shards(
    connection: duckdb.DuckDBPyConnection,
    paths: Sequence[Path],
) -> int:
    """Ingest cleaned multilingual keyword-match shards into documents."""
    total = 0
    for path in progress_iter(
        paths,
        enabled=True,
        total=len(paths),
        desc="Ingesting shards",
        unit="shard",
    ):
        total += ml_keyword_prefix.ingest_multilingual_csv_native(connection, path)
    return total


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="*", default=None)
    parser.add_argument("--cleaned-output", type=Path, nargs="*", default=None)
    parser.add_argument("--cleaned-dir", type=Path, default=DEFAULT_CLEANED_DIR)
    parser.add_argument("--targets", type=Path, default=DEFAULT_TARGETS)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--embedding-run-id", default=DEFAULT_RUN_ID)
    parser.add_argument("--prefix-dim", type=int, default=DEFAULT_PREFIX_DIM)
    parser.add_argument("--context-radius", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--embedding-devices",
        default="",
        help=(
            "Comma-separated CUDA device ordinals for multi-GPU prefix embedding. "
            "Use visible ordinals after CUDA_VISIBLE_DEVICES remapping, e.g. 0,1,2,3,4."
        ),
    )
    parser.add_argument("--index-workers", type=int, default=1)
    parser.add_argument(
        "--embedding-dtype",
        choices=["float32", "float16", "bfloat16"],
        default="float32",
    )
    parser.add_argument("--check-config", action="store_true")
    parser.add_argument("--keep-db", action="store_true")
    parser.add_argument("--keep-cleaned", action="store_true")
    parser.add_argument("--no-embedding", action="store_true")
    parser.add_argument("--embedding-only", action="store_true")
    parser.add_argument("--show-clean-progress", action="store_true")
    return parser.parse_args()


def embedding_devices(value: str) -> list[str]:
    """Parse the optional comma-separated embedding device list."""
    return [device.strip() for device in value.split(",") if device.strip()]


def main() -> None:
    args = parse_args()
    inputs = sorted(args.input) if args.input is not None else default_input_paths()
    if not inputs:
        raise ValueError("No input shards found")
    cleaned_outputs = (
        list(args.cleaned_output)
        if args.cleaned_output is not None
        else default_cleaned_paths(inputs, args.cleaned_dir)
    )
    if len(cleaned_outputs) != len(inputs):
        raise ValueError("--cleaned-output must have one path per --input shard")

    rule_set = load_target_rules(args.targets)
    index_config = ml_keyword_prefix.word_index_config(
        inputs=inputs,
        cleaned_outputs=cleaned_outputs,
        keep_cleaned=args.keep_cleaned,
        rule_set=rule_set,
    )
    embedding_config = {
        "embedding_run_id": args.embedding_run_id,
        "model": str(args.model),
        "prefix_dim": args.prefix_dim,
        "context_radius": args.context_radius,
        "embedding_dtype": args.embedding_dtype,
        "embedding_devices": embedding_devices(args.embedding_devices),
    }

    if args.check_config:
        connection = duckdb.connect(str(args.db))
        try:
            ensure_schema(connection)
            print(
                "word-index config: "
                f"{step_state_status(connection, step_name='word-index', config=index_config)}"
            )
            print(
                "embedding-prefix config: "
                f"{step_state_status(
                    connection,
                    step_name='embedding-prefix',
                    config=embedding_config,
                )}"
            )
        finally:
            connection.close()
        return

    if args.embedding_only:
        connection = duckdb.connect(str(args.db))
        try:
            ensure_schema(connection)
            occurrence_count = connection.execute(
                "SELECT count(*) FROM word_occurrences"
            ).fetchone()[0]
            if int(occurrence_count) == 0:
                raise ValueError("Cannot run --embedding-only: word_occurrences is empty")
            devices = embedding_devices(args.embedding_devices)
            if len(devices) > 1:
                connection.close()
                embedded_count = embed_word_occurrences_to_prefix_multi_gpu(
                    str(args.db),
                    model_name=str(args.model),
                    devices=devices,
                    embedding_run_id=args.embedding_run_id,
                    dtype=args.embedding_dtype,
                    dimension=args.prefix_dim,
                    context_tokens=args.context_radius,
                    batch_size=args.batch_size,
                    show_progress=True,
                )
                connection = duckdb.connect(str(args.db))
                ensure_schema(connection)
            else:
                embedder = TransformerSpanEmbedder(
                    str(args.model),
                    device=devices[0] if devices else None,
                    local_files_only=True,
                    dtype=args.embedding_dtype,
                )
                embedded_count = embed_word_occurrences_to_prefix(
                    connection,
                    embedder,
                    embedding_run_id=args.embedding_run_id,
                    model_name=str(args.model),
                    dimension=args.prefix_dim,
                    context_tokens=args.context_radius,
                    batch_size=args.batch_size,
                    show_progress=True,
                )
            record_step_state(connection, step_name="embedding-prefix", config=embedding_config)
            print(f"Embedded {embedded_count} occurrences into lemma_day_prefix")
        finally:
            connection.close()
        return

    if should_skip_cleaning(inputs, cleaned_outputs, keep_cleaned=args.keep_cleaned):
        cleaned_paths = cleaned_outputs
    else:
        cleaned_paths = clean_multilingual_shards(
            inputs,
            cleaned_outputs,
            keep_cleaned=args.keep_cleaned,
            show_progress=args.show_clean_progress,
        )

    if args.db.exists() and not args.keep_db:
        args.db.unlink()
    args.db.parent.mkdir(parents=True, exist_ok=True)
    connection = duckdb.connect(str(args.db))
    try:
        ensure_schema(connection)
        if args.keep_db:
            index_status = step_state_status(
                connection,
                step_name="word-index",
                config=index_config,
            )
            embedding_status = step_state_status(
                connection,
                step_name="embedding-prefix",
                config=embedding_config,
            )
            if index_status == "changed" or (
                not args.no_embedding and embedding_status == "changed"
            ):
                raise ValueError(
                    "Existing DB was built with different pipeline settings; "
                    "rerun without --keep-db to avoid stale occurrences/prefix rows."
                )

        document_count = ingest_multilingual_keyword_shards(connection, cleaned_paths)
        print(f"Ingested {document_count} documents")

        occurrence_count = materialize_target_rule_occurrences(
            connection,
            show_progress=True,
            rule_set=rule_set,
            index_workers=args.index_workers,
        )
        record_step_state(connection, step_name="word-index", config=index_config)
        print(f"Indexed {occurrence_count} category-level keyword occurrences")

        if args.no_embedding:
            print("Skipped embedding because --no-embedding was set")
            return

        devices = embedding_devices(args.embedding_devices)
        if len(devices) > 1:
            connection.close()
            embedded_count = embed_word_occurrences_to_prefix_multi_gpu(
                str(args.db),
                model_name=str(args.model),
                devices=devices,
                embedding_run_id=args.embedding_run_id,
                dtype=args.embedding_dtype,
                dimension=args.prefix_dim,
                context_tokens=args.context_radius,
                batch_size=args.batch_size,
                show_progress=True,
            )
            connection = duckdb.connect(str(args.db))
            ensure_schema(connection)
        else:
            embedder = TransformerSpanEmbedder(
                str(args.model),
                device=devices[0] if devices else None,
                local_files_only=True,
                dtype=args.embedding_dtype,
            )
            embedded_count = embed_word_occurrences_to_prefix(
                connection,
                embedder,
                embedding_run_id=args.embedding_run_id,
                model_name=str(args.model),
                dimension=args.prefix_dim,
                context_tokens=args.context_radius,
                batch_size=args.batch_size,
                show_progress=True,
            )
        record_step_state(connection, step_name="embedding-prefix", config=embedding_config)
        print(f"Embedded {embedded_count} occurrences into lemma_day_prefix")

        max_cum_n = connection.execute(
            """
            SELECT COALESCE(max(cum_n), 0)
            FROM lemma_day_prefix
            WHERE embedding_run_id = ?
            """,
            [args.embedding_run_id],
        ).fetchone()[0]
        print(f"Max prefix cum_n for {args.embedding_run_id}: {max_cum_n}")
    finally:
        connection.close()


if __name__ == "__main__":
    main()
