"""Corpus ingestion for tabular diachronic corpora."""

import json
from pathlib import Path
from typing import cast

import duckdb
import pandas as pd

from tracecc.db import forget_document_occurrences

SUPPORTED_SUFFIXES = {".csv", ".parquet"}


class IngestError(ValueError):
    """Raised when a corpus file cannot be ingested."""


def load_corpus_frame(path: Path) -> pd.DataFrame:
    """Load a CSV or Parquet corpus file into a pandas data frame."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    raise IngestError(f"Unsupported corpus format {suffix!r}; expected one of {SUPPORTED_SUFFIXES}")


def normalize_documents(
    frame: pd.DataFrame,
    *,
    id_col: str,
    text_col: str,
    timestamp_col: str,
    metadata_cols: list[str] | None = None,
    source_file: Path | str,
) -> pd.DataFrame:
    """Validate and normalize corpus columns into the documents table shape."""
    metadata_cols = metadata_cols or []
    required_cols = [id_col, text_col, timestamp_col, *metadata_cols]
    missing = [column for column in required_cols if column not in frame.columns]
    if missing:
        raise IngestError(f"Missing required corpus columns: {', '.join(missing)}")

    normalized = pd.DataFrame(
        {
            "document_id": frame[id_col].astype(str).astype(object),
            "timestamp": pd.to_datetime(frame[timestamp_col], utc=False, errors="coerce"),
            "title": pd.Series([None] * len(frame), dtype=object),
            "body": frame[text_col].astype(str).astype(object),
            "source_file": pd.Series([str(source_file)] * len(frame), dtype=object),
        }
    )
    if normalized["document_id"].isna().any():
        raise IngestError("Document ids must not be null")
    if normalized["body"].isna().any():
        raise IngestError("Document text must not be null")
    if normalized["timestamp"].isna().any():
        raise IngestError("Timestamps must be parseable")

    if metadata_cols:
        raw_metadata = frame.loc[:, metadata_cols]
        metadata_frame = cast(
            pd.DataFrame,
            raw_metadata.astype(object).where(pd.notna(raw_metadata), None),
        )
        metadata_values = [
            json.dumps(record, default=str, ensure_ascii=False)
            for record in metadata_frame.to_dict("records")
        ]
    else:
        metadata_values = ["{}"] * len(frame)
    normalized["metadata"] = pd.Series(metadata_values, dtype=object)

    duplicate_mask = normalized["document_id"].duplicated()
    duplicates = list(normalized.loc[duplicate_mask, "document_id"].drop_duplicates().astype(str))
    if duplicates:
        duplicate_text = ", ".join(str(value) for value in duplicates[:5])
        raise IngestError(f"Duplicate document ids in input: {duplicate_text}")

    return cast(
        pd.DataFrame,
        normalized.loc[
            :, [
                "document_id",
                "timestamp",
                "title",
                "body",
                "metadata",
                "source_file",
            ]
        ].copy(),
    )


def ingest_corpus(
    connection: duckdb.DuckDBPyConnection,
    path: Path,
    *,
    id_col: str,
    text_col: str,
    timestamp_col: str,
    metadata_cols: list[str] | None = None,
) -> int:
    """Load documents from a tabular file into DuckDB."""
    frame = load_corpus_frame(path)
    documents = normalize_documents(
        frame,
        id_col=id_col,
        text_col=text_col,
        timestamp_col=timestamp_col,
        metadata_cols=metadata_cols,
        source_file=path,
    )
    connection.register("_tracecc_documents", documents)
    connection.execute("BEGIN TRANSACTION")
    try:
        connection.execute(
            """
            CREATE OR REPLACE TEMP TABLE _tracecc_changed_documents AS
            SELECT d.document_id
            FROM documents d
            JOIN _tracecc_documents incoming USING (document_id)
            WHERE d.title IS DISTINCT FROM incoming.title
               OR d.body IS DISTINCT FROM incoming.body
               OR d.timestamp IS DISTINCT FROM incoming.timestamp
               OR d.metadata IS DISTINCT FROM incoming.metadata::JSON
            """
        )
        connection.execute(
            """
            UPDATE documents SET occurrences_indexed = false
            WHERE document_id IN (SELECT document_id FROM _tracecc_changed_documents)
            """
        )
        connection.execute(
            """
            DELETE FROM lemma_occurrence_embeddings
            WHERE document_id IN (SELECT document_id FROM _tracecc_changed_documents)
            """
        )
        connection.execute(
            """
            DELETE FROM word_occurrences
            WHERE document_id IN (SELECT document_id FROM _tracecc_changed_documents)
            """
        )
        forget_document_occurrences(
            connection, "SELECT document_id FROM _tracecc_changed_documents"
        )
        connection.execute(
            """
            INSERT INTO documents (
                document_id, timestamp, title, body, metadata, source_file
            )
            SELECT document_id, timestamp, title, body, metadata::JSON, source_file
            FROM _tracecc_documents
            ON CONFLICT (document_id) DO UPDATE SET
                timestamp = excluded.timestamp,
                title = excluded.title,
                body = excluded.body,
                metadata = excluded.metadata,
                source_file = excluded.source_file
            """
        )
        connection.execute("DROP TABLE _tracecc_changed_documents")
    except Exception:
        connection.execute("ROLLBACK")
        raise
    else:
        connection.execute("COMMIT")
    finally:
        connection.unregister("_tracecc_documents")
    return len(documents)
