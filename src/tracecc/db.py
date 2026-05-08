"""DuckDB connection and schema helpers."""

from pathlib import Path

import duckdb


def connect(db_path: Path | str) -> duckdb.DuckDBPyConnection:
    """Open a DuckDB connection and ensure the phase-one schema exists."""
    connection = duckdb.connect(str(db_path))
    ensure_schema(connection)
    return connection


def ensure_schema(connection: duckdb.DuckDBPyConnection) -> None:
    """Create all durable tables used by the phase-one pipeline."""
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
        CREATE TABLE IF NOT EXISTS lemma_day_prefix (
            embedding_run_id TEXT NOT NULL,
            lemma_id BIGINT NOT NULL,
            day DATE NOT NULL,
            cum_n UBIGINT NOT NULL,
            cum_vector_sum FLOAT[] NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (embedding_run_id, lemma_id, day)
        )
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
