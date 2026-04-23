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
    ensure_race_schema(connection, num_bits=4)
    ensure_prototype_schema(connection, vector_dim=32)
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
            min_support INTEGER NOT NULL DEFAULT 0,
            method TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    connection.execute(
        "ALTER TABLE drift_scores ADD COLUMN IF NOT EXISTS min_support INTEGER DEFAULT 0"
    )


def ensure_race_schema(connection: duckdb.DuckDBPyConnection, *, num_bits: int) -> None:
    """Create dense RACE tables for one SRP concatenation width."""
    if num_bits <= 0 or num_bits > 16:
        raise ValueError("num_bits must be between 1 and 16")

    bucket_count = 1 << num_bits
    atom_table = f"race_atom_k{num_bits}"
    prefix_table = f"race_prefix_k{num_bits}"
    connection.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {atom_table} (
            config_id USMALLINT NOT NULL,
            concept_id TEXT NOT NULL,
            segment_key TEXT NOT NULL,
            atom_start TIMESTAMP NOT NULL,
            atom_end TIMESTAMP NOT NULL,
            row_id USMALLINT NOT NULL,
            n UINTEGER NOT NULL,
            counts UINTEGER[{bucket_count}] NOT NULL,
            num_rows USMALLINT NOT NULL,
            num_bits USMALLINT NOT NULL,
            vector_dim USMALLINT NOT NULL,
            seed INTEGER NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (
                config_id,
                concept_id,
                segment_key,
                atom_end,
                row_id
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
            row_id USMALLINT NOT NULL,
            cum_n UBIGINT NOT NULL,
            cum_counts UBIGINT[{bucket_count}] NOT NULL,
            num_rows USMALLINT NOT NULL,
            num_bits USMALLINT NOT NULL,
            vector_dim USMALLINT NOT NULL,
            seed INTEGER NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (
                config_id,
                concept_id,
                segment_key,
                atom_end,
                row_id
            )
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
