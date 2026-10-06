"""Multilingual keyword corpus ingestion and occurrence-pipeline helpers."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import duckdb

from tracecc.db import forget_document_occurrences
from tracecc.embeddings import TransformerSpanEmbedder
from tracecc.indexing import run_occurrence_indexing_pipeline
from tracecc.occurrence_pipeline import (
    DEFAULT_EMBEDDING_DIM,
    embed_word_occurrences,
)
from tracecc.pipeline_state import record_step_state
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


def file_digest(path: Path) -> str:
    """Return a SHA-256 digest for one file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def ingest_multilingual_csv_native(
    connection: duckdb.DuckDBPyConnection,
    path: Path,
    *,
    update_existing: bool = True,
) -> int:
    """Ingest one cleaned multilingual keyword CSV through DuckDB."""
    source = _read_csv_source_sql(path)
    columns = {
        str(row[0])
        for row in connection.execute(f"DESCRIBE SELECT * FROM {source}").fetchall()
    }
    missing = [column for column in DOCUMENT_COLS if column not in columns]
    if missing:
        raise ValueError(f"{path}: missing required columns: {', '.join(missing)}")

    bad_rows = connection.execute(
        f"""
        SELECT uuid, published, created
        FROM {source}
        WHERE COALESCE(
            TRY_CAST(NULLIF(published, '') AS TIMESTAMP),
            TRY_CAST(NULLIF(created, '') AS TIMESTAMP)
        ) IS NULL
        LIMIT 5
        """
    ).fetchall()
    if bad_rows:
        examples = [
            {"uuid": row[0], "published": row[1], "created": row[2]} for row in bad_rows
        ]
        raise ValueError(
            f"{path}: published/created contain unparseable timestamps; "
            f"examples: {examples}"
        )

    conflict_clause = (
        """
        ON CONFLICT (document_id) DO UPDATE SET
            timestamp = excluded.timestamp,
            title = excluded.title,
            body = excluded.body,
            metadata = excluded.metadata,
            source_file = excluded.source_file
        """
        if update_existing
        else ""
    )
    source_file_sql = _sql_literal(str(path))
    document_select = f"""
        SELECT
            uuid AS document_id,
            COALESCE(
                TRY_CAST(NULLIF(published, '') AS TIMESTAMP),
                TRY_CAST(NULLIF(created, '') AS TIMESTAMP)
            ) AS timestamp,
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
            )::JSON AS metadata,
            {source_file_sql} AS source_file
        FROM {source}
        WHERE NOT (
            TRY_CAST(NULLIF(published, '') AS TIMESTAMP) IS NOT NULL
            AND TRY_CAST(NULLIF(created, '') AS TIMESTAMP) IS NOT NULL
            AND GREATEST(
                TRY_CAST(NULLIF(published, '') AS TIMESTAMP),
                TRY_CAST(NULLIF(created, '') AS TIMESTAMP)
            ) > LEAST(
                TRY_CAST(NULLIF(published, '') AS TIMESTAMP),
                TRY_CAST(NULLIF(created, '') AS TIMESTAMP)
            ) + INTERVAL 6 MONTH
        )
    """
    staging_table = "_tracecc_multilingual_documents_staging"
    connection.execute(f"DROP TABLE IF EXISTS {staging_table}")
    connection.execute("BEGIN")
    try:
        connection.execute(f"CREATE TEMP TABLE {staging_table} AS {document_select}")
        if update_existing:
            connection.execute(
                f"""
                UPDATE documents SET occurrences_indexed = false
                WHERE document_id IN (
                    SELECT current.document_id
                    FROM documents current
                    JOIN {staging_table} incoming USING (document_id)
                    WHERE current.title IS DISTINCT FROM incoming.title
                       OR current.body IS DISTINCT FROM incoming.body
                       OR current.timestamp IS DISTINCT FROM incoming.timestamp
                       OR current.metadata IS DISTINCT FROM incoming.metadata
                )
                """
            )
            connection.execute(
                f"""
                DELETE FROM lemma_occurrence_embeddings
                WHERE document_id IN (
                    SELECT current.document_id
                    FROM documents current
                    JOIN {staging_table} incoming USING (document_id)
                    WHERE current.title IS DISTINCT FROM incoming.title
                       OR current.body IS DISTINCT FROM incoming.body
                       OR current.timestamp IS DISTINCT FROM incoming.timestamp
                       OR current.metadata IS DISTINCT FROM incoming.metadata
                )
                """
            )
            connection.execute(
                f"""
                DELETE FROM word_occurrences
                WHERE document_id IN (
                    SELECT current.document_id
                    FROM documents current
                    JOIN {staging_table} incoming USING (document_id)
                    WHERE current.title IS DISTINCT FROM incoming.title
                       OR current.body IS DISTINCT FROM incoming.body
                       OR current.timestamp IS DISTINCT FROM incoming.timestamp
                       OR current.metadata IS DISTINCT FROM incoming.metadata
                )
                """
            )
            forget_document_occurrences(
                connection,
                f"""
                SELECT current.document_id
                FROM documents current
                JOIN {staging_table} incoming USING (document_id)
                WHERE current.title IS DISTINCT FROM incoming.title
                   OR current.body IS DISTINCT FROM incoming.body
                   OR current.timestamp IS DISTINCT FROM incoming.timestamp
                   OR current.metadata IS DISTINCT FROM incoming.metadata
                """,
            )
        connection.execute(
            f"""
            INSERT INTO documents (
                document_id, timestamp, title, body, metadata, source_file
            )
            SELECT document_id, timestamp, title, body, metadata, source_file
            FROM {staging_table}
            {conflict_clause}
            """
        )
        connection.execute("COMMIT")
    except Exception:
        connection.execute("ROLLBACK")
        raise
    finally:
        connection.execute(f"DROP TABLE IF EXISTS {staging_table}")
    return int(
        connection.execute(
            f"SELECT count(*) FROM documents WHERE source_file = {source_file_sql}"
        ).fetchone()[0]
    )


def _read_csv_source_sql(path: Path) -> str:
    if path.suffix.lower() == ".parquet":
        return f"read_parquet({_sql_literal(str(path))})"
    return (
        f"read_csv_auto({_sql_literal(str(path))}, "
        "all_varchar=true, "
        "header=true, "
        "null_padding=true, "
        "strict_mode=false, "
        "sample_size=-1, "
        "max_line_size=100000000)"
    )


def _sql_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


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
