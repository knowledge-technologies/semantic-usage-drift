"""DuckDB connection and schema helpers."""

from pathlib import Path

import duckdb

SCHEMA_VERSION = 1


def connect(db_path: Path | str) -> duckdb.DuckDBPyConnection:
    """Open a DuckDB connection and ensure the phase-one schema exists."""
    connection = duckdb.connect(str(db_path))
    ensure_schema(connection)
    return connection


def deduplicate_documents(connection: duckdb.DuckDBPyConnection) -> int:
    """Delete exact duplicate article texts, keeping the earliest stable row."""
    connection.execute("BEGIN TRANSACTION")
    try:
        connection.execute(
            """
            CREATE OR REPLACE TEMP TABLE _tracecc_duplicate_documents AS
        SELECT document_id
        FROM (
            SELECT
                document_id,
                row_number() OVER (
                    PARTITION BY text
                    ORDER BY timestamp, document_id
                ) AS duplicate_rank
            FROM documents
        )
        WHERE duplicate_rank > 1
            """
        )
        row = connection.execute(
            "SELECT count(*) FROM _tracecc_duplicate_documents"
        ).fetchone()
        duplicate_count = int(row[0]) if row is not None else 0
        if duplicate_count:
            connection.execute(
                """
                DELETE FROM lemma_occurrence_embeddings
                WHERE document_id IN (SELECT document_id FROM _tracecc_duplicate_documents)
                """
            )
            connection.execute(
                """
                DELETE FROM word_occurrences
                WHERE document_id IN (SELECT document_id FROM _tracecc_duplicate_documents)
                """
            )
            connection.execute(
                """
                DELETE FROM documents
                WHERE document_id IN (SELECT document_id FROM _tracecc_duplicate_documents)
                """
            )
        connection.execute("DROP TABLE IF EXISTS _tracecc_duplicate_documents")
    except Exception:
        connection.execute("ROLLBACK")
        raise
    connection.execute("COMMIT")
    return duplicate_count


def ensure_schema(connection: duckdb.DuckDBPyConnection) -> None:
    """Apply additive schema migrations required by the occurrence pipeline."""
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version INTEGER PRIMARY KEY,
            applied_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    applied = {
        int(row[0])
        for row in connection.execute("SELECT version FROM schema_migrations").fetchall()
    }
    if 1 in applied:
        return

    connection.execute("BEGIN TRANSACTION")
    try:
        _apply_schema_v1(connection)
        connection.execute("INSERT INTO schema_migrations (version) VALUES (1)")
    except Exception:
        connection.execute("ROLLBACK")
        raise
    connection.execute("COMMIT")


def _apply_schema_v1(connection: duckdb.DuckDBPyConnection) -> None:
    """Create the occurrence-embedding schema without removing unrelated tables."""
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS documents (
            document_id TEXT PRIMARY KEY,
            timestamp TIMESTAMP NOT NULL,
            text TEXT NOT NULL,
            metadata JSON,
            source_file TEXT NOT NULL,
            ingested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS lemmas (
            lemma_id BIGINT PRIMARY KEY,
            lemma TEXT NOT NULL UNIQUE,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS word_occurrences (
            occurrence_id TEXT PRIMARY KEY,
            lemma_id BIGINT NOT NULL,
            document_id TEXT NOT NULL,
            char_start INTEGER NOT NULL,
            char_end INTEGER NOT NULL,
            timestamp TIMESTAMP NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS lemma_occurrence_embeddings (
            occurrence_id TEXT PRIMARY KEY,
            lemma_id BIGINT NOT NULL,
            document_id TEXT NOT NULL,
            timestamp TIMESTAMP NOT NULL,
            model_name TEXT NOT NULL,
            dimension INTEGER NOT NULL,
            suppressed BOOLEAN NOT NULL DEFAULT false,
            vector FLOAT[] NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    connection.execute(
        """
        CREATE INDEX IF NOT EXISTS lemma_occurrence_embeddings_lemma_time_idx
        ON lemma_occurrence_embeddings (lemma_id, timestamp)
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS pipeline_step_state (
            step_name TEXT PRIMARY KEY,
            config_hash TEXT NOT NULL,
            config_json JSON NOT NULL,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
