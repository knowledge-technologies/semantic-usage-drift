"""DuckDB connection and schema helpers."""

from pathlib import Path

import duckdb


def connect(db_path: Path | str) -> duckdb.DuckDBPyConnection:
    """Open a DuckDB connection and ensure the phase-one schema exists."""
    connection = duckdb.connect(str(db_path))
    ensure_schema(connection)
    return connection


def deduplicate_documents(connection: duckdb.DuckDBPyConnection) -> int:
    """Delete exact duplicate article texts, keeping the earliest stable row."""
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
    duplicate_count = int(
        connection.execute("SELECT count(*) FROM _tracecc_duplicate_documents").fetchone()[0]
    )
    if duplicate_count == 0:
        connection.execute("DROP TABLE IF EXISTS _tracecc_duplicate_documents")
        return 0
    connection.execute(
        """
        DELETE FROM word_occurrences
        WHERE document_id IN (
            SELECT document_id FROM _tracecc_duplicate_documents
        )
        """
    )
    connection.execute(
        """
        DELETE FROM documents
        WHERE document_id IN (
            SELECT document_id FROM _tracecc_duplicate_documents
        )
        """
    )
    connection.execute("DROP TABLE IF EXISTS _tracecc_duplicate_documents")
    return duplicate_count


def _drop_legacy_prefix_tables(connection: duckdb.DuckDBPyConnection) -> None:
    """Remove obsolete prefix/drift tables from pre-document-vector databases."""
    for table_name in [
        "lemma_day_prefix",
        "lemma_document_prefix",
        "analysis_runs",
        "drift_scores",
        "semantic_shift_auc",
    ]:
        connection.execute(f"DROP TABLE IF EXISTS {table_name}")
    prototype_tables = connection.execute(
        """
        SELECT table_name
        FROM duckdb_tables()
        WHERE table_name LIKE 'prototype_atom_d%'
           OR table_name LIKE 'prototype_prefix_d%'
        """
    ).fetchall()
    for (table_name,) in prototype_tables:
        connection.execute(f"DROP TABLE IF EXISTS {table_name}")


def ensure_schema(connection: duckdb.DuckDBPyConnection) -> None:
    """Create all durable tables used by the phase-one pipeline."""
    _drop_legacy_prefix_tables(connection)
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
        CREATE TABLE IF NOT EXISTS lemma_document_embeddings (
            embedding_run_id TEXT NOT NULL,
            lemma_id BIGINT NOT NULL,
            document_id TEXT NOT NULL,
            timestamp TIMESTAMP NOT NULL,
            model_name TEXT NOT NULL,
            dimension INTEGER NOT NULL,
            occurrence_count UBIGINT NOT NULL,
            vector FLOAT[] NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (embedding_run_id, lemma_id, document_id)
        )
        """
    )
    connection.execute(
        """
        CREATE INDEX IF NOT EXISTS lemma_document_embeddings_lemma_time_idx
        ON lemma_document_embeddings (embedding_run_id, lemma_id, timestamp)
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


def ensure_prototype_schema(connection: duckdb.DuckDBPyConnection, *, vector_dim: int) -> None:
    """Create additive prototype sketch tables for one embedding prefix width."""
    if vector_dim <= 0:
        raise ValueError("vector_dim must be positive")

    atom_table = f"prototype_atom_d{vector_dim}"
    prefix_table = f"prototype_prefix_d{vector_dim}"
    connection.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {atom_table} (
            config_id USMALLINT NOT NULL,
            concept_id TEXT NOT NULL,
            segment_key TEXT NOT NULL,
            atom_start TIMESTAMP NOT NULL,
            atom_end TIMESTAMP NOT NULL,
            n UINTEGER NOT NULL,
            vector_sum FLOAT[{vector_dim}] NOT NULL,
            vector_dim USMALLINT NOT NULL,
            precision TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (
                config_id,
                concept_id,
                segment_key,
                atom_end
            )
        )
        """
    )
    connection.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {prefix_table} (
            config_id USMALLINT NOT NULL,
            concept_id TEXT NOT NULL,
            segment_key TEXT NOT NULL,
            atom_end TIMESTAMP NOT NULL,
            cum_n UBIGINT NOT NULL,
            cum_vector_sum FLOAT[{vector_dim}] NOT NULL,
            vector_dim USMALLINT NOT NULL,
            precision TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (
                config_id,
                concept_id,
                segment_key,
                atom_end
            )
        )
        """
    )
