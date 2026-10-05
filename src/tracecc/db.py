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
                    PARTITION BY title, body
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
    """Create the current pre-release schema, rejecting obsolete layouts."""
    document_columns = {
        str(row[0])
        for row in connection.execute(
            """
            SELECT column_name FROM duckdb_columns()
            WHERE table_name = 'documents'
            """
        ).fetchall()
    }
    if document_columns and not {"title", "body"}.issubset(document_columns):
        raise RuntimeError("Obsolete TRACE database schema; rebuild the database")
    columns = {
        str(row[0])
        for row in connection.execute(
            """
            SELECT column_name FROM duckdb_columns()
            WHERE table_name = 'word_occurrences'
            """
        ).fetchall()
    }
    if columns and "occurrence_row_id" not in columns:
        raise RuntimeError("Obsolete TRACE database schema; rebuild the database")
    connection.execute("BEGIN TRANSACTION")
    try:
        next_occurrence_id = 1
        if columns:
            next_occurrence_id = int(connection.execute(
                "SELECT coalesce(max(occurrence_row_id), 0) + 1 FROM word_occurrences"
            ).fetchone()[0])
        connection.execute(
            "CREATE SEQUENCE IF NOT EXISTS occurrence_row_id_sequence "
            f"START {next_occurrence_id}"
        )
        _create_schema(connection)
    except Exception:
        connection.execute("ROLLBACK")
        raise
    connection.execute("COMMIT")


def _create_schema(connection: duckdb.DuckDBPyConnection) -> None:
    """Create the transactional occurrence-deduplication schema."""
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS documents (
            document_id TEXT PRIMARY KEY,
            timestamp TIMESTAMP NOT NULL,
            title TEXT,
            body TEXT NOT NULL,
            metadata JSON,
            source_file TEXT NOT NULL,
            occurrences_indexed BOOLEAN NOT NULL DEFAULT false,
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
            occurrence_row_id BIGINT PRIMARY KEY
                DEFAULT nextval('occurrence_row_id_sequence'),
            lemma_id BIGINT NOT NULL,
            document_id TEXT NOT NULL,
            char_start INTEGER NOT NULL,
            char_end INTEGER NOT NULL,
            timestamp TIMESTAMP NOT NULL,
            left_minhash BLOB,
            right_minhash BLOB,
            duplicate_of BIGINT,
            CHECK (char_start >= 0 AND char_end > char_start),
            CHECK (
                (duplicate_of IS NULL
                    AND left_minhash IS NOT NULL
                    AND right_minhash IS NOT NULL
                    AND octet_length(left_minhash) = 24
                    AND octet_length(right_minhash) = 24)
                OR
                (duplicate_of IS NOT NULL
                    AND duplicate_of <> occurrence_row_id
                    AND left_minhash IS NULL
                    AND right_minhash IS NULL)
            ),
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS lemma_occurrence_embeddings (
            occurrence_row_id BIGINT PRIMARY KEY,
            lemma_id BIGINT NOT NULL,
            document_id TEXT NOT NULL,
            timestamp TIMESTAMP NOT NULL,
            model_name TEXT NOT NULL,
            dimension INTEGER NOT NULL,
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
