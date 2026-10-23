"""DuckDB connection and schema helpers."""

import warnings
from pathlib import Path

import duckdb


def one_row(result: duckdb.DuckDBPyConnection) -> tuple | None:
    """The first row of a single-row query, or None, reading the result to the end.

    DuckDB refuses to register a table while an earlier result is unfinished.
    """
    rows = result.fetchall()
    return rows[0] if rows else None


def connect(db_path: Path | str, *, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    """Open a DuckDB connection and ensure the phase-one schema exists.

    A read-only connection leaves the schema alone; temporary tables still work.
    """
    if read_only:
        return duckdb.connect(str(db_path), read_only=True)
    connection = duckdb.connect(str(db_path))
    ensure_schema(connection)
    return connection


# The exact-duplicate key: the model input (title and body, a missing title
# equal to an empty one), length-prefixed so title and body cannot run together.
EXACT_KEY_SQL = (
    "md5_number(length(coalesce(title, ''))::TEXT || ':' || coalesce(title, '') || body)"
)


def forget_document_occurrences(
    connection: duckdb.DuckDBPyConnection, document_ids_query: str
) -> int:
    """Drop concept-free occurrences, vectors and scan state for some documents.

    ``document_ids_query`` is a SELECT returning one ``document_id`` column.
    Representatives among them are rescanned for every pattern on the next
    indexing run. Other members of the forgotten spans' near-duplicate groups
    become ungrouped, so they are regrouped before next use. Returns how many
    of the documents had been scanned.
    """
    scanned = int(
        one_row(connection.execute(
            f"""
            SELECT count(*) FROM scanned_documents
            WHERE document_id IN ({document_ids_query})
            """
        ))[0]
    )
    connection.execute(
        f"""
        UPDATE occurrence_spans SET near_duplicate_id = NULL
        WHERE near_duplicate_id IN (
            SELECT near_duplicate_id FROM occurrence_spans
            WHERE document_id IN ({document_ids_query})
        )
        AND document_id NOT IN ({document_ids_query})
        """
    )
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
    return scanned


def update_exact_membership(
    connection: duckdb.DuckDBPyConnection, affected_keys_query: str | None = None
) -> int:
    """Set ``exact_duplicate_id`` for the exact-duplicate groups that may have changed.

    Documents with the same model input form a group labelled with its
    earliest member by position; every member, the representative included,
    stores that label. Only representatives own scan rows, so a document that
    stops being its group's representative forgets its rows, and the new
    representative is scanned as new input. Nothing moves between documents.

    ``affected_keys_query`` is a SELECT of ``exact_key`` values to recompute;
    by default, the groups of documents without a label. Missing keys are
    computed first. The caller owns the transaction. Returns the number of
    scanned documents whose rows were forgotten.
    """
    connection.execute(
        f"UPDATE documents SET exact_key = {EXACT_KEY_SQL} WHERE exact_key IS NULL"
    )
    if affected_keys_query is None:
        affected_keys_query = (
            "SELECT exact_key FROM documents WHERE exact_duplicate_id IS NULL"
        )
    connection.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _tracecc_exact_labels AS
        SELECT document_id, exact_duplicate_id AS old_label,
               first_value(document_id) OVER (
                   PARTITION BY exact_key ORDER BY position
               ) AS label
        FROM documents
        WHERE exact_key IN ({affected_keys_query})
        """
    )
    forgotten = forget_document_occurrences(
        connection,
        """
        SELECT document_id FROM _tracecc_exact_labels
        WHERE old_label = document_id AND label <> document_id
        """,
    )
    connection.execute(
        """
        UPDATE documents d SET exact_duplicate_id = l.label
        FROM _tracecc_exact_labels l
        WHERE d.document_id = l.document_id AND l.old_label IS DISTINCT FROM l.label
        """
    )
    connection.execute("DROP TABLE _tracecc_exact_labels")
    return forgotten


def invalidate_concept_occurrences(connection: duckdb.DuckDBPyConnection) -> None:
    """Drop this connection's resolved concepts after occurrences or rules change."""
    connection.execute("DROP TABLE IF EXISTS temp.concept_occurrences")
    connection.execute("DROP TABLE IF EXISTS temp.concept_members")


def import_status(connection: duckdb.DuckDBPyConnection) -> tuple[int, str] | None:
    """The latest import's id and status, if any import was recorded."""
    if not one_row(connection.execute(
        "SELECT count(*) FROM duckdb_tables() WHERE table_name = 'imports'"
    ))[0]:
        return None
    row = one_row(connection.execute(
        "SELECT import_id, status FROM imports ORDER BY import_id DESC LIMIT 1"
    ))
    return None if row is None else (int(row[0]), str(row[1]))


def warn_if_import_incomplete(connection: duckdb.DuckDBPyConnection) -> bool:
    """Warn when the latest import did not finish; downstream steps still run."""
    status = import_status(connection)
    if status is None or status[1] == "complete":
        return False
    warnings.warn(
        f"Import {status[0]} is {status[1]}; results cover only the documents "
        "committed so far",
        stacklevel=2,
    )
    return True


_REQUIRED_COLUMNS = {
    "documents": {"title", "body", "position", "exact_key", "exact_duplicate_id"},
    "occurrence_spans": {"near_duplicate_id", "context_hash"},
}
_OBSOLETE_COLUMNS = {"documents": {"timestamp"}, "occurrence_spans": {"group_id", "timestamp"}}


def ensure_schema(connection: duckdb.DuckDBPyConnection) -> None:
    """Create the current pre-release schema, rejecting obsolete layouts."""
    columns: dict[str, set[str]] = {}
    for table, column in connection.execute(
        """
        SELECT table_name, column_name FROM duckdb_columns()
        WHERE table_name IN ('documents', 'occurrence_spans') AND NOT internal
        """
    ).fetchall():
        columns.setdefault(str(table), set()).add(str(column))
    document_columns = columns.get("documents", set())
    for table, required in _REQUIRED_COLUMNS.items():
        present = columns.get(table)
        if present and (not required <= present or present & _OBSOLETE_COLUMNS[table]):
            # No schema conversion: older databases are rebuilt from their sources.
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
        if one_row(connection.execute(
            "SELECT count(*) FROM duckdb_tables() WHERE table_name = 'occurrence_spans'"
        ))[0]:
            next_span_id = int(one_row(connection.execute(
                "SELECT coalesce(max(occurrence_id), 0) + 1 FROM occurrence_spans"
            ))[0])
        connection.execute(
            f"CREATE SEQUENCE IF NOT EXISTS occurrence_id_sequence START {next_span_id}"
        )
        next_import_id = 1
        if one_row(connection.execute(
            "SELECT count(*) FROM duckdb_tables() WHERE table_name = 'imports'"
        ))[0]:
            next_import_id = int(one_row(connection.execute(
                "SELECT coalesce(max(import_id), 0) + 1 FROM imports"
            ))[0])
        # Import IDs are never reused, even after a restart deletes an import.
        connection.execute(
            f"CREATE SEQUENCE IF NOT EXISTS import_id_sequence START {next_import_id}"
        )
        next_position = 1
        if document_columns:
            next_position = int(one_row(connection.execute(
                "SELECT coalesce(max(position), 0) + 1 FROM documents"
            ))[0])
        connection.execute(
            f"CREATE SEQUENCE IF NOT EXISTS document_position_sequence START {next_position}"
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
            -- Ingestion order: assigned once from document_position_sequence
            -- when an ID is first imported and kept when it is updated.
            -- Ingestion assigns it explicitly in input order.
            position BIGINT NOT NULL UNIQUE DEFAULT nextval('document_position_sequence'),
            title TEXT,
            body TEXT NOT NULL,
            metadata JSON,
            source_file TEXT NOT NULL,
            ingested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            import_id BIGINT,
            -- Exact duplicates: documents with the same model input (EXACT_KEY_SQL)
            -- share the ID of their earliest member by position, which is the
            -- group's representative (exact_duplicate_id = document_id) and the
            -- only member owning scan rows. Set by ingestion and indexing.
            exact_key UHUGEINT,
            exact_duplicate_id TEXT
        )
        """
    )
    # One row per import: its ordered sources with fingerprints, loader settings,
    # status (running, complete or failed) and the last committed input row, so
    # an interrupted import can resume.
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS imports (
            import_id BIGINT PRIMARY KEY,
            sources JSON NOT NULL,
            config JSON NOT NULL,
            status TEXT NOT NULL,
            checkpoint_source INTEGER,
            checkpoint_row BIGINT,
            started_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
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
            matched_text TEXT NOT NULL,
            hyphen_joined BOOLEAN NOT NULL,
            lemma TEXT,
            -- Near-duplicate group label: the group's earliest span. NULL means
            -- the span still needs grouping.
            near_duplicate_id BIGINT,
            -- Grouping signatures, stored at scan time: six 32-bit band words
            -- per side and a hash of the normalized context.
            left_minhash UINTEGER[],
            right_minhash UINTEGER[],
            context_hash BLOB,
            -- (document_id, char_start, char_end) is unique by construction;
            -- a uniqueness index would make label updates very slow.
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
