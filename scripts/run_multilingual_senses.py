"""Build multilingual keyword occurrences and contextual embeddings."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import duckdb

import tracecc.multilingual_corpus as multilingual_corpus
from tracecc.db import ensure_schema
from tracecc.embeddings import DEFAULT_MAX_LENGTH, TransformerSpanEmbedder
from tracecc.indexing import run_occurrence_indexing_pipeline
from tracecc.occurrence_pipeline import (
    DEFAULT_EMBEDDING_DIM,
    TITLE_PREFIX_MAX_TOKENS,
    embed_word_occurrences,
    embed_word_occurrences_multi_gpu,
)
from tracecc.pipeline_state import record_step_state, step_state_status
from tracecc.target_rules import load_target_rules

DEFAULT_TARGETS = Path("data/ml_kw_targets.txt")
DEFAULT_INPUT = Path("data/ml-kw-match.duckdb-fast.cleaned.parquet")
DEFAULT_DB = Path("data/ml_keyword_senses.duckdb")
DEFAULT_MODEL = Path("model/focus-v3-pyramid-06-08-s16-nopsl")


def default_input_paths() -> list[Path]:
    """Return the default cleaned multilingual keyword-match input."""
    return [DEFAULT_INPUT]


def ingest_multilingual_keyword_shards(
    connection: duckdb.DuckDBPyConnection,
    paths: Sequence[Path],
    *,
    restart: bool = False,
) -> int:
    """Ingest cleaned multilingual keyword-match shards as one resumable import."""
    result = multilingual_corpus.ingest_multilingual_files(
        connection, paths, restart=restart, show_progress=True
    )
    if result.already_complete:
        print(f"Import {result.import_id} of these inputs is already complete")
    elif result.resumed:
        print(f"Resumed import {result.import_id}")
    return result.documents


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="*", default=None)
    parser.add_argument("--targets", type=Path, default=DEFAULT_TARGETS)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--embedding-dim", type=int, default=DEFAULT_EMBEDDING_DIM)
    parser.add_argument("--context-radius", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--embedding-devices",
        default="",
        help=(
            "Comma-separated CUDA device ordinals for multi-GPU occurrence embedding. "
            "Use visible ordinals after CUDA_VISIBLE_DEVICES remapping, e.g. 0,1,2,3,4."
        ),
    )
    parser.add_argument(
        "--index-workers",
        type=int,
        default=1,
        help="Indexing workers; 1 runs in the main process and avoids copying document bodies.",
    )
    parser.add_argument(
        "--restrict-to-categories",
        action="store_true",
        help="Only index concepts whose IDs exactly match labels in the document categories list.",
    )
    parser.add_argument(
        "--embedding-dtype",
        choices=["float32", "float16", "bfloat16"],
        default="float32",
    )
    parser.add_argument("--check-config", action="store_true")
    parser.add_argument(
        "--rebuild-db",
        action="store_true",
        help="Explicitly delete and rebuild the database before ingesting.",
    )
    parser.add_argument(
        "--restart-import",
        action="store_true",
        help="Abandon an unfinished import of other inputs and start a new one.",
    )
    parser.add_argument("--no-embedding", action="store_true")
    parser.add_argument("--embedding-only", action="store_true")
    parser.add_argument(
        "--rebuild-embeddings",
        action="store_true",
        help="Re-encode all canonical occurrences even when embedding settings are unchanged.",
    )
    return parser.parse_args()


def embedding_devices(value: str) -> list[str]:
    """Parse the optional comma-separated embedding device list."""
    return [_embedding_device_name(device.strip()) for device in value.split(",") if device.strip()]


def _embedding_device_name(device: str) -> str:
    if device.startswith("cuda") or device == "cpu":
        return device
    return f"cuda:{device}"


def main() -> None:
    args = parse_args()
    inputs = sorted(args.input) if args.input is not None else default_input_paths()
    if not inputs:
        raise ValueError("No input shards found")

    rule_set = load_target_rules(args.targets)
    index_config = multilingual_corpus.word_index_config(
        inputs=inputs,
        cleaned_outputs=inputs,
        keep_cleaned=True,
        rule_set=rule_set,
        restrict_to_categories=args.restrict_to_categories,
    )
    embedding_config = {
        "model": str(args.model),
        "embedding_dim": args.embedding_dim,
        "window_max_tokens": DEFAULT_MAX_LENGTH,
        "window_stride_tokens": args.context_radius,
        "boundary_title_tokens": TITLE_PREFIX_MAX_TOKENS,
        "window_boundaries": "single-regex-whitespace-aligned",
        "window_assignment": "nearest_target_center",
        "embedding_dtype": args.embedding_dtype,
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
                "occurrence-embedding config: "
                f"{
                    step_state_status(
                        connection,
                        step_name='occurrence-embedding',
                        config=embedding_config,
                        ignored_keys=('embedding_devices',),
                    )
                }"
            )
        finally:
            connection.close()
        return

    if args.embedding_only:
        connection = duckdb.connect(str(args.db))
        try:
            ensure_schema(connection)
            occurrence_count = connection.execute(
                "SELECT count(*) FROM occurrence_spans"
            ).fetchone()[0]
            if int(occurrence_count) == 0:
                raise ValueError("Cannot run --embedding-only: no occurrences are indexed")
            devices = embedding_devices(args.embedding_devices)
            if len(devices) > 1:
                connection.close()
                embedded_count = embed_word_occurrences_multi_gpu(
                    str(args.db),
                    model_name=str(args.model),
                    devices=devices,
                    dtype=args.embedding_dtype,
                    dimension=args.embedding_dim,
                    context_tokens=args.context_radius,
                    batch_size=args.batch_size,
                    show_progress=True,
                    embedding_config=embedding_config,
                    force=args.rebuild_embeddings,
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
                embedded_count = embed_word_occurrences(
                    connection,
                    embedder,
                    model_name=str(args.model),
                    dimension=args.embedding_dim,
                    context_tokens=args.context_radius,
                    batch_size=args.batch_size,
                    show_progress=True,
                    embedding_config=embedding_config,
                    force=args.rebuild_embeddings,
                )
            record_step_state(connection, step_name="occurrence-embedding", config=embedding_config)
            print(f"Embedded {embedded_count} occurrences")
        finally:
            connection.close()
        return

    cleaned_paths = inputs

    if args.db.exists() and args.rebuild_db:
        args.db.unlink()
    args.db.parent.mkdir(parents=True, exist_ok=True)
    connection = duckdb.connect(str(args.db))
    try:
        ensure_schema(connection)
        document_count = ingest_multilingual_keyword_shards(
            connection, cleaned_paths, restart=args.restart_import
        )
        print(f"Ingested {document_count} documents")
        indexed = run_occurrence_indexing_pipeline(
            connection,
            show_progress=True,
            rule_set=rule_set,
            index_workers=args.index_workers,
            restrict_to_categories=args.restrict_to_categories,
        )
        record_step_state(connection, step_name="word-index", config=index_config)
        print(f"Removed {indexed.removed_documents} exact duplicate documents")
        print(f"Indexed {indexed.indexed_occurrences} keyword occurrences")

        if args.no_embedding:
            print("Skipped embedding because --no-embedding was set")
            return

        devices = embedding_devices(args.embedding_devices)
        if len(devices) > 1:
            connection.close()
            embedded_count = embed_word_occurrences_multi_gpu(
                str(args.db),
                model_name=str(args.model),
                devices=devices,
                dtype=args.embedding_dtype,
                dimension=args.embedding_dim,
                context_tokens=args.context_radius,
                batch_size=args.batch_size,
                show_progress=True,
                embedding_config=embedding_config,
                force=args.rebuild_embeddings,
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
            embedded_count = embed_word_occurrences(
                connection,
                embedder,
                model_name=str(args.model),
                dimension=args.embedding_dim,
                context_tokens=args.context_radius,
                batch_size=args.batch_size,
                show_progress=True,
                embedding_config=embedding_config,
                force=args.rebuild_embeddings,
            )
        record_step_state(connection, step_name="occurrence-embedding", config=embedding_config)
        print(f"Embedded {embedded_count} occurrences")

    finally:
        connection.close()


if __name__ == "__main__":
    main()
