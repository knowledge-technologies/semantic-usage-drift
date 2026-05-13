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


def _drop_legacy_lemma_prefix_table(connection: duckdb.DuckDBPyConnection) -> None:
    """Drop incompatible day-aggregate prefix tables.

    Existing rows cannot be migrated because the old schema had already folded
    all documents on the same day together.
    """
    legacy_exists = connection.execute(
        """
        SELECT count(*)
        FROM duckdb_tables()
        WHERE table_name = 'lemma_day_prefix'
        """
    ).fetchone()[0]
    if legacy_exists:
        connection.execute("DROP TABLE lemma_day_prefix")

    exists = connection.execute(
        """
        SELECT count(*)
        FROM duckdb_tables()
        WHERE table_name = 'lemma_document_prefix'
        """
    ).fetchone()[0]
    if not exists:
        return
    columns = {
        str(row[0])
        for row in connection.execute(
            """
            SELECT column_name
            FROM duckdb_columns()
            WHERE table_name = 'lemma_document_prefix'
            """
        ).fetchall()
    }
    if {"prefix_order", "document_id"}.issubset(columns):
        return
    connection.execute("DROP TABLE lemma_document_prefix")


def ensure_schema(connection: duckdb.DuckDBPyConnection) -> None:
    """Create all durable tables used by the phase-one pipeline."""
    _drop_legacy_lemma_prefix_table(connection)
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
        CREATE TABLE IF NOT EXISTS lemma_document_prefix (
            embedding_run_id TEXT NOT NULL,
            lemma_id BIGINT NOT NULL,
            day DATE NOT NULL,
            prefix_order UBIGINT NOT NULL,
            document_id TEXT NOT NULL,
            cum_n UBIGINT NOT NULL,
            cum_vector_sum FLOAT[] NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (embedding_run_id, lemma_id, prefix_order)
        )
        """
    )
    connection.execute(
        """
        CREATE INDEX IF NOT EXISTS lemma_document_prefix_day_idx
        ON lemma_document_prefix (embedding_run_id, lemma_id, day, prefix_order)
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS drift_scores (
            concept_id TEXT NOT NULL,
            window_start TIMESTAMP NOT NULL,
            window_end TIMESTAMP NOT NULL,
            comparison_start TIMESTAMP NOT NULL,
            comparison_end TIMESTAMP NOT NULL,
            score DOUBLE NOT NULL,
            weighted_score DOUBLE,
            left_impurity DOUBLE,
            right_impurity DOUBLE,
            left_count INTEGER NOT NULL,
            right_count INTEGER NOT NULL,
            min_support INTEGER NOT NULL DEFAULT 0,
            scale TEXT DEFAULT '',
            method TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS analysis_runs (
            analysis_run_id TEXT PRIMARY KEY,
            embedding_run_id TEXT NOT NULL,
            window_size TEXT NOT NULL,
            window_step TEXT NOT NULL,
            baseline TEXT NOT NULL,
            min_support INTEGER NOT NULL,
            scale TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS semantic_shift_auc (
            analysis_run_id TEXT NOT NULL,
            lemma_id BIGINT NOT NULL,
            auc DOUBLE NOT NULL,
            max_score DOUBLE NOT NULL,
            support INTEGER NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (analysis_run_id, lemma_id)
        )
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
    connection.execute(
        "ALTER TABLE drift_scores ADD COLUMN IF NOT EXISTS min_support INTEGER DEFAULT 0"
    )
    connection.execute(
        "ALTER TABLE drift_scores ADD COLUMN IF NOT EXISTS weighted_score DOUBLE"
    )
    connection.execute(
        "ALTER TABLE drift_scores ADD COLUMN IF NOT EXISTS left_impurity DOUBLE"
    )
    connection.execute(
        "ALTER TABLE drift_scores ADD COLUMN IF NOT EXISTS right_impurity DOUBLE"
    )
    connection.execute("ALTER TABLE drift_scores ADD COLUMN IF NOT EXISTS scale TEXT DEFAULT ''")
    connection.execute("ALTER TABLE drift_scores ADD COLUMN IF NOT EXISTS analysis_run_id TEXT")
    connection.execute("ALTER TABLE drift_scores ADD COLUMN IF NOT EXISTS lemma_id BIGINT")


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
