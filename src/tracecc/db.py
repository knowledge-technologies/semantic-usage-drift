"""DuckDB connection and schema helpers."""

from pathlib import Path

import duckdb


def connect(db_path: Path | str) -> duckdb.DuckDBPyConnection:
    """Open a DuckDB connection and ensure the phase-one schema exists."""
    connection = duckdb.connect(str(db_path))
    ensure_schema(connection)
    return connection


def forget_document_occurrences(
    connection: duckdb.DuckDBPyConnection, document_ids_query: str
) -> None:
    """Drop concept-free occurrences, vectors and scan state for some documents.

    ``document_ids_query`` is a SELECT returning one ``document_id`` column. The
    documents are rescanned for every pattern on the next indexing run.
    """
    connection.execute(
        f"""
        DELETE FROM occurrence_embeddings
        WHERE occurrence_id IN (
            SELECT occurrence_id FROM occurrence_spans
            WHERE document_id IN ({document_ids_query})
        )
        """
    )
    for table in ("occurrence_spans", "context_matches", "scanned_documents"):
        connection.execute(
            f"DELETE FROM {table} WHERE document_id IN ({document_ids_query})"
        )
    invalidate_concept_occurrences(connection)


def invalidate_concept_occurrences(connection: duckdb.DuckDBPyConnection) -> None:
    """Drop this connection's resolved concepts after occurrences or rules change."""
    connection.execute("DROP TABLE IF EXISTS temp.concept_occurrences")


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
            forget_document_occurrences(
                connection, "SELECT document_id FROM _tracecc_duplicate_documents"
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
    obsolete_tables = {
        str(row[0])
        for row in connection.execute(
            """
            SELECT table_name FROM duckdb_tables()
            WHERE table_name IN ('word_occurrences', 'lemma_occurrence_embeddings')
            """
        ).fetchall()
    }
    if obsolete_tables:
        # Concept-bound occurrence tables predate report-time concept resolution.
        raise RuntimeError("Obsolete TRACE database schema; rebuild the database")
    connection.execute("BEGIN TRANSACTION")
    try:
        next_span_id = 1
        if connection.execute(
            "SELECT count(*) FROM duckdb_tables() WHERE table_name = 'occurrence_spans'"
        ).fetchone()[0]:
            next_span_id = int(connection.execute(
                "SELECT coalesce(max(occurrence_id), 0) + 1 FROM occurrence_spans"
            ).fetchone()[0])
        connection.execute(
            f"CREATE SEQUENCE IF NOT EXISTS occurrence_id_sequence START {next_span_id}"
        )
        _create_schema(connection)
    except Exception:
        connection.execute("ROLLBACK")
        raise
    connection.execute("COMMIT")


def _create_schema(connection: duckdb.DuckDBPyConnection) -> None:
    """Create documents, concept-free occurrences, vectors and pipeline state."""
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS documents (
            document_id TEXT PRIMARY KEY,
            timestamp TIMESTAMP NOT NULL,
            title TEXT,
            body TEXT NOT NULL,
            metadata JSON,
            source_file TEXT NOT NULL,
            ingested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    # Concept-free occurrence store: spans found by any allow pattern, grouped
    # by near-duplicate context. Concepts are resolved from rules at report time.
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS occurrence_spans (
            occurrence_id BIGINT PRIMARY KEY DEFAULT nextval('occurrence_id_sequence'),
            document_id TEXT NOT NULL,
            char_start INTEGER NOT NULL,
            char_end INTEGER NOT NULL,
            timestamp TIMESTAMP NOT NULL,
            matched_text TEXT NOT NULL,
            hyphen_joined BOOLEAN NOT NULL,
            lemma TEXT,
            group_id BIGINT,
            left_minhash BLOB,
            right_minhash BLOB,
            UNIQUE (document_id, char_start, char_end),
            CHECK (char_start >= 0 AND char_end > char_start)
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS context_matches (
            pattern TEXT NOT NULL,
            document_id TEXT NOT NULL,
            char_start INTEGER NOT NULL,
            char_end INTEGER NOT NULL,
            PRIMARY KEY (pattern, document_id, char_start, char_end)
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS scanned_documents (
            document_id TEXT PRIMARY KEY
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS occurrence_embeddings (
            occurrence_id BIGINT PRIMARY KEY,
            model_name TEXT NOT NULL,
            dimension INTEGER NOT NULL,
            vector FLOAT[] NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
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
