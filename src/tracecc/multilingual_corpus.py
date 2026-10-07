"""Multilingual keyword corpus ingestion and occurrence-pipeline helpers."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import duckdb

from tracecc.embeddings import TransformerSpanEmbedder
from tracecc.indexing import run_occurrence_indexing_pipeline
from tracecc.ingest import (
    DEFAULT_BATCH_ROWS,
    KEEP_COLUMN,
    Batch,
    ImportResult,
    ImportSpec,
    IngestError,
    file_batches,
    file_digest,
    ingest_batches,
    source_columns,
    sql_literal,
)
from tracecc.occurrence_pipeline import (
    DEFAULT_EMBEDDING_DIM,
    embed_word_occurrences,
)
from tracecc.pipeline_state import record_step_state
from tracecc.progress import progress_iter
from tracecc.target_rules import (
    TargetRuleSet,
    target_rules_config,
)

METADATA_COLS = [
    "created",
    "categories",
    "country",
    "language",
    "media_name",
    "media_type",
    "section_name",
    "url",
]
DOCUMENT_COLS = ["uuid", "published", "title", "body", *METADATA_COLS]
MULTILINGUAL_LOADER_VERSION = 1


def word_index_config(
    *,
    inputs: Sequence[Path],
    cleaned_outputs: Sequence[Path],
    keep_cleaned: bool,
    rule_set: TargetRuleSet,
    restrict_to_categories: bool = False,
) -> dict[str, Any]:
    """Build the word-index state config for rerun checks."""
    return {
        "input_files": file_config(inputs),
        "cleaned_files": [str(path) for path in cleaned_outputs],
        "keep_cleaned": keep_cleaned,
        "target_rules": target_rules_config(rule_set),
        "language": "multilingual",
        "restrict_to_categories": restrict_to_categories,
    }


def file_config(paths: Sequence[Path]) -> list[dict[str, Any]]:
    """Return content-addressed file config entries."""
    return [
        {
            "path": str(path),
            "sha256": file_digest(path),
            "size": path.stat().st_size,
        }
        for path in paths
    ]


def ingest_multilingual_files(
    connection: duckdb.DuckDBPyConnection,
    paths: Sequence[Path],
    *,
    restart: bool = False,
    rows_per_batch: int = DEFAULT_BATCH_ROWS,
    show_progress: bool = False,
) -> ImportResult:
    """Import cleaned multilingual keyword CSV or Parquet shards as one import.

    The document time is ``published``, falling back to ``created``. Rows whose
    complete published and created times differ by more than six calendar
    months are skipped.
    """
    for path in paths:
        columns = source_columns(connection, _read_source_sql(path))
        missing = [column for column in DOCUMENT_COLS if column not in columns]
        if missing:
            raise IngestError(f"{path}: missing required columns: {', '.join(missing)}")
    spec = ImportSpec.from_files(
        paths, {"loader": "multilingual-keyword", "version": MULTILINGUAL_LOADER_VERSION}
    )
    batches = file_batches(
        connection, paths, _multilingual_staging_sql, rows_per_batch=rows_per_batch
    )

    def progress_batches(start_source: int, start_row: int) -> Iterator[Batch]:
        return progress_iter(
            batches(start_source, start_row),
            enabled=show_progress,
            desc="Ingesting documents",
            unit="batch",
        )

    return ingest_batches(connection, spec, progress_batches, restart=restart)


def _multilingual_staging_sql(path: Path) -> str:
    published = "TRY_CAST(NULLIF(published, '') AS TIMESTAMP)"
    created = "TRY_CAST(NULLIF(created, '') AS TIMESTAMP)"
    return f"""
        SELECT
            uuid AS document_id,
            COALESCE(title, '') AS title,
            COALESCE(body, '') AS body,
            json_object(
                'created', created,
                'categories', categories,
                'country', country,
                'language', language,
                'media_name', media_name,
                'media_type', media_type,
                'section_name', section_name,
                'url', url
            ) AS metadata,
            {sql_literal(str(path))} AS source_file,
            COALESCE({published}, {created}) AS timestamp,
            NOT (
                {published} IS NOT NULL
                AND {created} IS NOT NULL
                AND GREATEST({published}, {created})
                    > LEAST({published}, {created}) + INTERVAL 6 MONTH
            ) AS {KEEP_COLUMN}
        FROM {_read_source_sql(path)}
    """


def _read_source_sql(path: Path) -> str:
    if path.suffix.lower() == ".parquet":
        return f"read_parquet({sql_literal(str(path))})"
    # Read every field as text, exactly as written.
    return (
        f"read_csv({sql_literal(str(path))}, all_varchar=true, header=true, "
        "strict_mode=false, sample_size=-1, max_line_size=100000000)"
    )


def run_multilingual_occurrence_pipeline(
    connection: duckdb.DuckDBPyConnection,
    *,
    rule_set: TargetRuleSet,
    index_config: Mapping[str, Any],
    embedding_config: Mapping[str, Any],
    model_name: str,
    embedder: Any | None = None,
    embedding_dim: int = DEFAULT_EMBEDDING_DIM,
    context_radius: int = 64,
    batch_size: int = 16,
    index_workers: int = 1,
    restrict_to_categories: bool = False,
    embedding_dtype: str = "float32",
    show_progress: bool = False,
) -> tuple[int, int]:
    """Index category-level keyword occurrences and build occurrence embeddings."""
    indexed = run_occurrence_indexing_pipeline(
        connection,
        rule_set,
        index_workers=index_workers,
        restrict_to_categories=restrict_to_categories,
        show_progress=show_progress,
    )
    record_step_state(connection, step_name="word-index", config=index_config)

    if embedder is None:
        embedder = TransformerSpanEmbedder(
            model_name,
            local_files_only=True,
            dtype=embedding_dtype,
        )
    embedded_count = embed_word_occurrences(
        connection,
        embedder,
        model_name=model_name,
        dimension=embedding_dim,
        context_tokens=context_radius,
        batch_size=batch_size,
        show_progress=show_progress,
        embedding_config=embedding_config,
    )
    record_step_state(connection, step_name="occurrence-embedding", config=embedding_config)
    return indexed.indexed_occurrences, embedded_count
