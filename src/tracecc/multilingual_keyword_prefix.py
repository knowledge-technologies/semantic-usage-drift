"""Multilingual keyword-match prefix pipeline helpers."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import duckdb
import pandas as pd

from tracecc.embeddings import TransformerSpanEmbedder
from tracecc.pipeline_state import record_step_state
from tracecc.prefix_pipeline import (
    DEFAULT_PREFIX_DIM,
    embed_word_occurrences_to_prefix,
)
from tracecc.target_rules import (
    TargetRuleSet,
    materialize_target_rule_occurrences,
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
) -> dict[str, Any]:
    """Build the word-index state config for rerun checks."""
    return {
        "input_files": file_config(inputs),
        "cleaned_files": [str(path) for path in cleaned_outputs],
        "keep_cleaned": keep_cleaned,
        "target_rules": target_rules_config(rule_set),
        "language": "multilingual",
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


def documents_from_multilingual_frame(frame: pd.DataFrame, *, source_file: Path) -> pd.DataFrame:
    """Validate and normalize one multilingual keyword-match frame."""
    missing = [column for column in DOCUMENT_COLS if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    title = frame["title"].fillna("").astype(str)
    body = frame["body"].fillna("").astype(str)
    metadata_frame = (
        frame.loc[:, METADATA_COLS].astype(object).where(pd.notna(frame[METADATA_COLS]), None)
    )
    published_timestamp = pd.to_datetime(frame["published"], utc=False, errors="coerce")
    created_timestamp = pd.to_datetime(frame["created"], utc=False, errors="coerce")
    timestamp = published_timestamp.fillna(created_timestamp)
    documents = pd.DataFrame(
        {
            "document_id": frame["uuid"].astype(str).astype(object),
            "timestamp": timestamp,
            "text": (title + "\n\n" + body).astype(object),
            "metadata": pd.Series(
                [
                    json.dumps(record, default=str, ensure_ascii=False)
                    for record in metadata_frame.to_dict("records")
                ],
                dtype=object,
            ),
            "source_file": pd.Series([str(source_file)] * len(frame), dtype=object),
        }
    )
    if documents["timestamp"].isna().any():
        bad = frame.loc[documents["timestamp"].isna(), ["uuid", "published", "created"]].head(5)
        raise ValueError(
            f"{source_file}: published/created contain unparseable timestamps; "
            f"examples: {bad.to_dict('records')}"
        )
    if documents["document_id"].duplicated().any():
        raise ValueError("uuid contains duplicate document ids")
    return cast(pd.DataFrame, documents)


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
            text = excluded.text,
            metadata = excluded.metadata,
            source_file = excluded.source_file
        """
        if update_existing
        else ""
    )
    source_file_sql = _sql_literal(str(path))
    connection.execute(
        f"""
        INSERT INTO documents (document_id, timestamp, text, metadata, source_file)
        SELECT
            uuid AS document_id,
            COALESCE(
                TRY_CAST(NULLIF(published, '') AS TIMESTAMP),
                TRY_CAST(NULLIF(created, '') AS TIMESTAMP)
            ) AS timestamp,
            COALESCE(title, '') || '\n\n' || COALESCE(body, '') AS text,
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
        {conflict_clause}
        """
    )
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


def run_multilingual_keyword_prefix(
    connection: duckdb.DuckDBPyConnection,
    *,
    rule_set: TargetRuleSet,
    index_config: Mapping[str, Any],
    embedding_config: Mapping[str, Any],
    model_name: str,
    embedding_run_id: str,
    embedder: Any | None = None,
    prefix_dim: int = DEFAULT_PREFIX_DIM,
    context_radius: int = 64,
    batch_size: int = 16,
    index_workers: int = 1,
    embedding_dtype: str = "float32",
    show_progress: bool = False,
) -> tuple[int, int]:
    """Index category-level keyword occurrences and build the prefix table."""
    occurrence_count = materialize_target_rule_occurrences(
        connection,
        rule_set,
        index_workers=index_workers,
        show_progress=show_progress,
    )
    record_step_state(connection, step_name="word-index", config=index_config)

    if embedder is None:
        embedder = TransformerSpanEmbedder(
            model_name,
            local_files_only=True,
            dtype=embedding_dtype,
        )
    embedded_count = embed_word_occurrences_to_prefix(
        connection,
        embedder,
        embedding_run_id=embedding_run_id,
        model_name=model_name,
        dimension=prefix_dim,
        context_tokens=context_radius,
        batch_size=batch_size,
        show_progress=show_progress,
    )
    record_step_state(connection, step_name="embedding-prefix", config=embedding_config)
    return occurrence_count, embedded_count
