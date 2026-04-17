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
        CREATE TABLE IF NOT EXISTS targets (
            concept_id TEXT NOT NULL,
            term TEXT NOT NULL,
            normalized_term TEXT NOT NULL,
            loaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (concept_id, term)
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS occurrences (
            occurrence_id TEXT PRIMARY KEY,
            document_id TEXT NOT NULL,
            concept_id TEXT NOT NULL,
            term TEXT NOT NULL,
            char_start INTEGER NOT NULL,
            char_end INTEGER NOT NULL,
            context_text TEXT NOT NULL,
            timestamp TIMESTAMP NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS vectors (
            occurrence_id TEXT PRIMARY KEY,
            concept_id TEXT NOT NULL,
            document_id TEXT NOT NULL,
            timestamp TIMESTAMP NOT NULL,
            model_name TEXT NOT NULL,
            dimension INTEGER NOT NULL,
            vector DOUBLE[] NOT NULL,
            embedded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS embedding_failures (
            occurrence_id TEXT PRIMARY KEY,
            reason TEXT NOT NULL,
            model_name TEXT NOT NULL,
            failed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS sketches (
            concept_id TEXT NOT NULL,
            temporal_unit DATE NOT NULL,
            table_index INTEGER NOT NULL,
            signature TEXT NOT NULL,
            count INTEGER NOT NULL,
            num_tables INTEGER NOT NULL,
            num_bits INTEGER NOT NULL,
            seed INTEGER NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (
                concept_id,
                temporal_unit,
                table_index,
                signature,
                num_tables,
                num_bits,
                seed
            )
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
            left_count INTEGER NOT NULL,
            right_count INTEGER NOT NULL,
            method TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
