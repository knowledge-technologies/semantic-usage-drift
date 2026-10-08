"""Resumable, DuckDB-native document ingestion.

Adapters are plain generators. They read their sources in the same order on
every run and yield batches ``(source_index, first_input_row, data)``, where
``data`` is anything DuckDB can query (a relation, a pyarrow Table or
RecordBatch, or a Polars frame) with the staged columns ``document_id, title,
body, metadata, source_file, input_row`` and optionally ``exclusion_reason``.
Input rows count the data rows of each source from 1. Dates and other source
fields stay in ``metadata`` as written; reports interpret them. A non-empty
``exclusion_reason`` makes a document ineligible for processing: it is stored
with its metadata but never scanned, grouped, embedded or used in reports.

``ingest_batches`` validates and upserts each batch in SQL and advances the
import's checkpoint in the same transaction, so an interrupted import loses at
most the batch in progress and resumes after its last committed row.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa

from tracecc.db import forget_document_occurrences, invalidate_concept_occurrences
from tracecc.ordering import Ordering, parse_ordering, store_default_ordering
from tracecc.pipeline_state import record_step_state

SUPPORTED_SUFFIXES = {".csv", ".parquet", ".json", ".jsonl", ".ndjson"}
DEFAULT_BATCH_ROWS = 50_000
TABULAR_LOADER_VERSION = 5
# Version of the processing-eligibility policy: a non-empty value in the
# configured exclusion column is the reason a document is not processed.
ELIGIBILITY_POLICY_VERSION = 1
PROCESSING_POLICY_STEP = "processing-policy"
STAGING_TABLE = "_tracecc_ingest_staging"

Batch = tuple[int, int, Any]
# Called with the position to resume from: a source index and its next input row.
BatchSource = Callable[[int, int], Iterable[Batch]]


class IngestError(ValueError):
    """Raised when a corpus file cannot be ingested."""


@dataclass(frozen=True)
class ImportSource:
    path: str
    sha256: str
    size: int

    def as_config(self) -> dict[str, Any]:
        return {"path": self.path, "sha256": self.sha256, "size": self.size}


@dataclass(frozen=True)
class ImportSpec:
    """The ordered sources and loader configuration that identify an import."""

    sources: tuple[ImportSource, ...]
    config: Mapping[str, Any]

    @classmethod
    def from_files(cls, paths: Sequence[Path], config: Mapping[str, Any]) -> ImportSpec:
        return cls(
            tuple(
                ImportSource(str(path), file_digest(path), path.stat().st_size)
                for path in paths
            ),
            dict(config),
        )


@dataclass(frozen=True)
class ImportResult:
    import_id: int
    documents: int
    resumed: bool = False
    already_complete: bool = False
    # Updated documents whose spans, scan state and vectors were forgotten
    # because their text changed or they became ineligible.
    forgotten: int = 0


def file_digest(path: Path) -> str:
    """Return a SHA-256 digest for one file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ingest_batches(
    connection: duckdb.DuckDBPyConnection,
    import_spec: ImportSpec,
    batches: BatchSource,
    *,
    restart: bool = False,
) -> ImportResult:
    """Upsert batches as one resumable import of ``import_spec``.

    Sources are matched by content (SHA-256 and size), not by path. An
    incomplete import of the same contents and configuration resumes from its
    checkpoint; one of other inputs is refused unless ``restart`` deletes it.
    Documents it wrote stay, with their import cleared. Replaying the latest
    complete import is a no-op. Document IDs must be unique across the whole
    import; later imports may update them.
    """
    import_id, (start_source, start_row), resumed, complete = _open_import(
        connection, import_spec, restart=restart
    )
    if complete:
        return ImportResult(import_id, 0, already_complete=True)
    written = forgotten = 0
    previous: tuple[int, int] | None = None
    try:
        for source_index, first_row, data in batches(start_source, start_row):
            if not 0 <= source_index < len(import_spec.sources):
                raise IngestError(f"Batch names unknown source index {source_index}")
            if previous is not None and (source_index, first_row) <= previous:
                raise IngestError("Batches must follow the source and input-row order")
            previous = (source_index, first_row)
            if source_index < start_source:
                continue
            # Rows up to the checkpoint were committed by an earlier run.
            rows, forgot = _ingest_batch(
                connection,
                import_id,
                source_index,
                data,
                skip_through=start_row - 1 if source_index == start_source else 0,
            )
            written += rows
            forgotten += forgot
    except BaseException:
        _set_import_status(connection, import_id, "failed")
        raise
    _set_import_status(connection, import_id, "complete")
    return ImportResult(import_id, written, resumed=resumed, forgotten=forgotten)


def _open_import(
    connection: duckdb.DuckDBPyConnection, spec: ImportSpec, *, restart: bool
) -> tuple[int, tuple[int, int], bool, bool]:
    """Return (import id, resume position, resumed, already complete)."""
    sources = [source.as_config() for source in spec.sources]
    config = json.loads(json.dumps(spec.config))
    connection.execute("BEGIN TRANSACTION")
    try:
        latest = connection.execute(
            """
            SELECT import_id, sources, config, status, checkpoint_source, checkpoint_row
            FROM imports ORDER BY import_id DESC LIMIT 1
            """
        ).fetchone()
        if latest is not None:
            import_id, stored_sources, stored_config, status = latest[:4]
            same = (
                _fingerprints(json.loads(stored_sources)) == _fingerprints(sources)
                and json.loads(stored_config) == config
            )
            if status in ("running", "failed"):
                if restart:
                    connection.execute(
                        "UPDATE documents SET import_id = NULL WHERE import_id = ?", [import_id]
                    )
                    connection.execute("DELETE FROM imports WHERE import_id = ?", [import_id])
                elif same:
                    _set_import_status(connection, import_id, "running")
                    connection.execute("COMMIT")
                    if latest[4] is None:
                        return int(import_id), (0, 1), True, False
                    return int(import_id), (int(latest[4]), int(latest[5]) + 1), True, False
                else:
                    raise IngestError(
                        f"Import {import_id} of other sources or settings is {status}; rerun "
                        "it with the same inputs to resume, or restart to discard it"
                    )
            elif same:
                connection.execute("COMMIT")
                return int(import_id), (len(sources), 1), False, True
        import_id = int(connection.execute("SELECT nextval('import_id_sequence')").fetchone()[0])
        connection.execute(
            """
            INSERT INTO imports (import_id, sources, config, status)
            VALUES (?, ?::JSON, ?::JSON, 'running')
            """,
            [import_id, json.dumps(sources), json.dumps(config, sort_keys=True)],
        )
    except BaseException:
        connection.execute("ROLLBACK")
        raise
    connection.execute("COMMIT")
    return import_id, (0, 1), False, False


def _fingerprints(sources: Sequence[Mapping[str, Any]]) -> list[tuple[str, int]]:
    return [(str(source["sha256"]), int(source["size"])) for source in sources]


def _set_import_status(
    connection: duckdb.DuckDBPyConnection, import_id: int, status: str
) -> None:
    connection.execute(
        "UPDATE imports SET status = ?, updated_at = now() WHERE import_id = ?",
        [status, import_id],
    )


def _ingest_batch(
    connection: duckdb.DuckDBPyConnection,
    import_id: int,
    source_index: int,
    data: Any,
    *,
    skip_through: int,
) -> tuple[int, int]:
    """Validate, upsert and checkpoint one batch in a single transaction.

    Returns the batch's row count and the number of forgotten documents.
    """
    connection.execute("BEGIN TRANSACTION")
    try:
        connection.register("_tracecc_ingest_batch", data)
        try:
            columns = {
                str(column[0])
                for column in connection.execute(
                    "SELECT * FROM _tracecc_ingest_batch LIMIT 0"
                ).description
            }
            exclusion = (
                "NULLIF(CAST(exclusion_reason AS TEXT), '')"
                if "exclusion_reason" in columns
                else "NULL::TEXT"
            )
            connection.execute(
                f"""
                CREATE OR REPLACE TEMP TABLE {STAGING_TABLE} AS
                SELECT
                    CAST(document_id AS TEXT) AS document_id,
                    CAST(title AS TEXT) AS title,
                    CAST(body AS TEXT) AS body,
                    CAST(metadata AS JSON) AS metadata,
                    CAST(source_file AS TEXT) AS source_file,
                    CAST(input_row AS BIGINT) AS input_row,
                    {exclusion} AS exclusion_reason
                FROM _tracecc_ingest_batch
                WHERE input_row > ?
                """,
                [skip_through],
            )
        finally:
            connection.unregister("_tracecc_ingest_batch")
        _validate_staged(connection, import_id)
        forgotten = _apply_changes(connection)
        _upsert_staged(connection, import_id)
        source_rows = connection.execute(
            f"SELECT count(*), max(input_row) FROM {STAGING_TABLE}"
        ).fetchone()
        count = int(source_rows[0])
        if count:
            connection.execute(
                """
                UPDATE imports
                SET checkpoint_source = ?, checkpoint_row = ?, updated_at = now()
                WHERE import_id = ?
                """,
                [source_index, source_rows[1], import_id],
            )
        connection.execute(f"DROP TABLE {STAGING_TABLE}")
    except BaseException:
        connection.execute("ROLLBACK")
        raise
    connection.execute("COMMIT")
    return count, forgotten


def _upsert_staged(connection: duckdb.DuckDBPyConnection, import_id: int) -> None:
    """Update known IDs in place and insert new ones with fresh positions.

    Updates keep a document's position. New IDs get positions in input order:
    the reserved sequence values are sorted and matched to the rows by input
    row, so the order never depends on how ``nextval`` is evaluated.
    """
    connection.execute(
        f"""
        UPDATE documents d
        SET title = s.title, body = s.body,
            metadata = s.metadata, source_file = s.source_file, import_id = ?,
            processing_eligible = s.exclusion_reason IS NULL,
            exclusion_reason = s.exclusion_reason
        FROM {STAGING_TABLE} s
        WHERE d.document_id = s.document_id
        """,
        [import_id],
    )
    connection.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _tracecc_new_documents AS
        SELECT s.*, row_number() OVER (ORDER BY s.input_row) AS rank
        FROM {STAGING_TABLE} s ANTI JOIN documents d USING (document_id)
        """
    )
    new_rows = int(
        connection.execute("SELECT count(*) FROM _tracecc_new_documents").fetchone()[0]
    )
    if new_rows:
        connection.execute(
            """
            CREATE OR REPLACE TEMP TABLE _tracecc_new_positions AS
            SELECT row_number() OVER (ORDER BY position) AS rank, position
            FROM (SELECT nextval('document_position_sequence') AS position FROM range(?))
            """,
            [new_rows],
        )
        connection.execute(
            """
            INSERT INTO documents (
                document_id, position, title, body, metadata, source_file, import_id,
                processing_eligible, exclusion_reason
            )
            SELECT n.document_id, p.position, n.title, n.body, n.metadata, n.source_file, ?,
                   n.exclusion_reason IS NULL, n.exclusion_reason
            FROM _tracecc_new_documents n JOIN _tracecc_new_positions p USING (rank)
            ORDER BY n.input_row
            """,
            [import_id],
        )
        connection.execute("DROP TABLE _tracecc_new_positions")
    connection.execute("DROP TABLE _tracecc_new_documents")


def _apply_changes(connection: duckdb.DuckDBPyConnection) -> int:
    """Invalidate what staged updates of existing documents make stale.

    Forget-and-rescan: a changed body or title (the model input; a missing
    title equals an empty one), or a document becoming ineligible, forgets its
    spans, context matches, scan state and vectors. An eligible document is then
    scanned as new input by the next indexing run. Metadata changes leave
    derived rows intact. Resolved concepts are always dropped, since metadata
    can change category restrictions. Returns the number of forgotten documents.
    """
    connection.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _tracecc_changed_documents AS
        SELECT current.document_id
        FROM documents current
        JOIN {STAGING_TABLE} incoming USING (document_id)
        WHERE current.processing_eligible AND (
            coalesce(current.title, '') IS DISTINCT FROM coalesce(incoming.title, '')
            OR current.body IS DISTINCT FROM incoming.body
            OR incoming.exclusion_reason IS NOT NULL
        )
        """
    )
    forgotten = int(
        connection.execute("SELECT count(*) FROM _tracecc_changed_documents").fetchone()[0]
    )
    if forgotten:
        forget_document_occurrences(
            connection, "SELECT document_id FROM _tracecc_changed_documents"
        )
    connection.execute("DROP TABLE _tracecc_changed_documents")
    invalidate_concept_occurrences(connection)
    return forgotten


def _validate_staged(connection: duckdb.DuckDBPyConnection, import_id: int) -> None:
    """Reject the batch before any write if its IDs or text are invalid."""
    checks = [
        ("document_id IS NULL", "document ids must not be null"),
        ("body IS NULL", "document text must not be null"),
    ]
    for condition, message in checks:
        rows = connection.execute(
            f"""
            SELECT source_file, list(input_row ORDER BY input_row)[:5]
            FROM {STAGING_TABLE} WHERE {condition}
            GROUP BY source_file
            """
        ).fetchall()
        if rows:
            source, input_rows = rows[0]
            raise IngestError(f"{source}: {message} (input rows {_rows(input_rows)})")
    duplicates = connection.execute(
        f"""
        SELECT document_id, source_file, list(input_row ORDER BY input_row)
        FROM {STAGING_TABLE}
        GROUP BY document_id, source_file
        HAVING count(*) > 1
        ORDER BY min(input_row)
        LIMIT 5
        """
    ).fetchall()
    if duplicates:
        listed = ", ".join(
            f"{document_id!r} (input rows {_rows(input_rows)})"
            for document_id, _source, input_rows in duplicates
        )
        raise IngestError(f"{duplicates[0][1]}: duplicate document ids: {listed}")
    repeated = connection.execute(
        f"""
        SELECT incoming.document_id, incoming.source_file, incoming.input_row,
               current.source_file
        FROM {STAGING_TABLE} incoming
        JOIN documents current USING (document_id)
        WHERE current.import_id = ?
        ORDER BY incoming.input_row
        LIMIT 5
        """,
        [import_id],
    ).fetchall()
    if repeated:
        document_id, source, input_row, previous = repeated[0]
        raise IngestError(
            f"{source}: document id {document_id!r} (input row {input_row}) was already "
            f"imported from {previous} in this import; ids must be unique across an import"
        )


def _rows(input_rows: Sequence[int]) -> str:
    return ", ".join(str(row) for row in input_rows)


def query_batches(
    reader: duckdb.DuckDBPyConnection,
    source_index: int,
    query: str,
    *,
    first_row: int,
    rows_per_batch: int,
) -> Iterator[Batch]:
    """Stream one source's staged rows from ``query`` in input order.

    ``reader`` must be a cursor of its own, since writes happen on the main
    connection while the result streams. Rows before ``first_row`` are read and
    dropped.
    """
    stream = reader.execute(query).to_arrow_reader(rows_per_batch)
    row = 1
    for batch in stream:
        start = row
        row += batch.num_rows
        if row <= first_row:
            continue
        table = pa.Table.from_batches([batch])
        if start < first_row:
            table = table.slice(first_row - start)
            start = first_row
        table = table.append_column(
            "input_row", pa.array(range(start, start + table.num_rows), type=pa.int64())
        )
        yield source_index, start, table


def source_reader_sql(path: Path) -> str:
    """A DuckDB table function reading one source file.

    CSV files are standard comma-separated files whose values are read as
    written, as text.
    """
    suffix = path.suffix.lower()
    literal = sql_literal(str(path))
    if suffix == ".csv":
        return (
            f"read_csv({literal}, delim=',', quote='\"', escape='\"', header=true, "
            "all_varchar=true, strict_mode=false, max_line_size=100000000)"
        )
    if suffix == ".parquet":
        return f"read_parquet({literal})"
    if suffix == ".json":
        return f"read_json({literal})"
    if suffix in {".jsonl", ".ndjson"}:
        return f"read_json({literal}, format='newline_delimited')"
    raise IngestError(
        f"Unsupported corpus format {suffix!r}; expected one of {sorted(SUPPORTED_SUFFIXES)}"
    )


def source_columns(connection: duckdb.DuckDBPyConnection, reader_sql: str) -> list[str]:
    """Column names of a table function such as ``source_reader_sql`` returns."""
    return [
        str(row[0])
        for row in connection.execute(f"DESCRIBE SELECT * FROM {reader_sql}").fetchall()
    ]


def file_batches(
    connection: duckdb.DuckDBPyConnection,
    paths: Sequence[Path],
    staging_sql: Callable[[Path], str],
    *,
    rows_per_batch: int = DEFAULT_BATCH_ROWS,
) -> BatchSource:
    """Batches of files staged by ``staging_sql``, a SELECT over one file."""
    if rows_per_batch <= 0:
        raise ValueError("rows_per_batch must be positive")

    def generate(start_source: int, start_row: int) -> Iterator[Batch]:
        reader = connection.cursor()
        try:
            for source_index in range(start_source, len(paths)):
                yield from query_batches(
                    reader,
                    source_index,
                    staging_sql(paths[source_index]),
                    first_row=start_row if source_index == start_source else 1,
                    rows_per_batch=rows_per_batch,
                )
        finally:
            reader.close()

    return generate


def ingest_corpus(
    connection: duckdb.DuckDBPyConnection,
    paths: Path | Sequence[Path],
    *,
    id_col: str,
    text_col: str,
    title_col: str | None = None,
    metadata_cols: list[str] | None = None,
    exclusion_col: str | None = None,
    default_ordering: Ordering | str | None = None,
    restart: bool = False,
    rows_per_batch: int = DEFAULT_BATCH_ROWS,
) -> ImportResult:
    """Import documents from CSV, Parquet or JSON files as one resumable import.

    Without ``metadata_cols`` every column except the ID, title and text is kept
    as metadata under its original name, dates included. CSV values are kept as
    written, as text; Parquet and JSON values keep their native types. A missing
    text is stored as empty and a missing or empty title as none.

    ``exclusion_col`` names a column whose non-empty values exclude documents
    from processing, the value being the recorded reason. The column also stays
    in metadata. Excluded documents are kept and listed by the
    ``excluded_documents`` view.

    ``default_ordering`` (``position`` or ``PATH[:type]``), when given, becomes
    the database's default report ordering once the import is complete; it is
    not part of the import's identity.
    """
    paths = [paths] if isinstance(paths, Path) else list(paths)
    if isinstance(default_ordering, str):
        try:
            default_ordering = parse_ordering(default_ordering)
        except ValueError as error:
            raise IngestError(str(error)) from error
    model_cols = {id_col, text_col, *([title_col] if title_col else [])}
    metadata_by_path: dict[Path, list[str]] = {}
    for path in paths:
        columns = source_columns(connection, source_reader_sql(path))
        missing = [
            column
            for column in [
                *model_cols, *([exclusion_col] if exclusion_col else []), *(metadata_cols or [])
            ]
            if column not in columns
        ]
        if missing:
            raise IngestError(f"{path}: missing required corpus columns: {', '.join(missing)}")
        # Raw source fields, including dates, stay in metadata; the ID, title
        # and text are already document columns.
        metadata_by_path[path] = (
            [column for column in columns if column not in model_cols]
            if metadata_cols is None
            else metadata_cols
        )

    title = f"NULLIF(CAST({quote(title_col)} AS TEXT), '')" if title_col else "NULL::TEXT"
    exclusion = (
        f"NULLIF(trim(CAST({quote(exclusion_col)} AS TEXT)), '')"
        if exclusion_col
        else "NULL::TEXT"
    )

    def staging_sql(path: Path) -> str:
        return f"""
            SELECT
                CAST({quote(id_col)} AS TEXT) AS document_id,
                {title} AS title,
                COALESCE(CAST({quote(text_col)} AS TEXT), '') AS body,
                {json_object_sql(metadata_by_path[path])} AS metadata,
                {sql_literal(str(path))} AS source_file,
                {exclusion} AS exclusion_reason
            FROM {source_reader_sql(path)}
        """

    policy = {"exclusion_col": exclusion_col, "version": ELIGIBILITY_POLICY_VERSION}
    spec = ImportSpec.from_files(
        paths,
        {
            "loader": "tabular",
            "version": TABULAR_LOADER_VERSION,
            "id_col": id_col,
            "text_col": text_col,
            "title_col": title_col,
            "metadata_cols": metadata_cols,
            "eligibility": policy,
        },
    )
    result = ingest_batches(
        connection,
        spec,
        file_batches(connection, paths, staging_sql, rows_per_batch=rows_per_batch),
        restart=restart,
    )
    record_step_state(connection, step_name=PROCESSING_POLICY_STEP, config=policy)
    if default_ordering is not None:
        store_default_ordering(connection, default_ordering)
    return result


def json_object_sql(columns: Sequence[str]) -> str:
    """A JSON object of columns under their original names and native types."""
    if not columns:
        return "'{}'::JSON"
    return (
        "json_object("
        + ", ".join(f"{sql_literal(column)}, {quote(column)}" for column in columns)
        + ")"
    )


def quote(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def sql_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"
