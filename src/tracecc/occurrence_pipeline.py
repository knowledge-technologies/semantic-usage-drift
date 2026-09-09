"""Occurrence indexing and embedding for target-rule corpora."""

from __future__ import annotations

import hashlib
import math
import multiprocessing as mp
import os
import queue
import re
import tempfile
import traceback
from collections.abc import Iterable, Sequence
from functools import lru_cache
from typing import Protocol, cast

import duckdb
import numpy as np
import pandas as pd

from tracecc.embeddings import OccurrenceContext, l2_normalize
from tracecc.progress import progress_iter, progress_message
from tracecc.text import (
    TextSpan,
    context_slice,
    context_window,
    normalize_for_match,
)

WORD_TOKEN_PATTERN = re.compile(r"\b[\w]+\b", re.UNICODE)
DEFAULT_EMBEDDING_DIM = 32
_EMBEDDING_CANDIDATE_TABLE_PREFIX = "_tracecc_embedding_candidates"
_EMBEDDING_STAGING_TABLE = "_tracecc_occurrence_embeddings_staging"


class OccurrenceEmbedder(Protocol):
    """Embed occurrence contexts without requiring a concrete model class."""

    def encode(
        self,
        contexts: list[OccurrenceContext],
    ) -> tuple[list[list[float]], list[str | None]]: ...


def simple_lemma(token: str) -> str:
    """Return a stable, lightweight lemma surrogate for all-word indexing."""
    return normalize_for_match(token).strip()


def normalize_term_rule(rule: str) -> str:
    """Normalize a single allow/block rule with the matching normalizer."""
    return normalize_for_match(rule).strip()


@lru_cache(maxsize=1)
def slovene_lemmatizer() -> object:
    """Load the Slovene lemmatizer lazily."""
    from lemmagen3 import Lemmatizer

    return Lemmatizer("sl")


def slovene_lemma(token: str) -> str:
    """Return a Slovene lemma for an alphabetic token."""
    normalized = token.casefold()
    if not normalized.isalpha():
        return ""
    lemmatizer = slovene_lemmatizer()
    return str(lemmatizer.lemmatize(normalized)).strip()


def iter_word_spans(
    text: str,
    *,
    language: str | None = None,
) -> Iterable[tuple[str, TextSpan]]:
    """Yield normalized word tokens and source character spans."""
    for match in WORD_TOKEN_PATTERN.finditer(text):
        lemma = slovene_lemma(match.group()) if language == "sl" else simple_lemma(match.group())
        if not lemma:
            continue
        yield lemma, TextSpan(match.start(), match.end())


def word_occurrence_id(*, document_id: str, lemma_id: int, span: TextSpan) -> str:
    """Build a stable id for one indexed word occurrence."""
    raw = f"{document_id}\0{lemma_id}\0{span.start}\0{span.end}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def index_word_occurrences(
    connection: duckdb.DuckDBPyConnection,
    *,
    chunk_size: int = 1000,
    language: str | None = None,
) -> int:
    """Tokenize documents and write one context-free row per word occurrence."""
    from tracecc.target_rules import materialize_target_rule_occurrences, rules_from_lines

    return materialize_target_rule_occurrences(
        connection,
        rules_from_lines(["+*:match=lemma"]),
        language=language,
        chunk_size=chunk_size,
    )


def index_mwe_occurrences(
    connection: duckdb.DuckDBPyConnection,
    *,
    terms: Sequence[str],
    chunk_size: int = 1000,
) -> int:
    """Materialize exact multiword expression occurrences as phrase lemmas."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    normalized_terms = sorted(
        {
            normalize_for_match(term).strip()
            for term in terms
            if len(normalize_for_match(term).strip().split()) > 1
        }
    )
    if not normalized_terms:
        return 0
    from tracecc.target_rules import materialize_target_rule_occurrences, rules_from_lines

    return materialize_target_rule_occurrences(
        connection,
        rules_from_lines([f"+{term}:concept={term}" for term in normalized_terms]),
        chunk_size=chunk_size,
    )


def embed_word_occurrences(
    connection: duckdb.DuckDBPyConnection,
    embedder: OccurrenceEmbedder,
    *,
    model_name: str,
    dimension: int = DEFAULT_EMBEDDING_DIM,
    context_tokens: int = 64,
    batch_size: int = 256,
    show_progress: bool = False,
) -> int:
    """Embed occurrence contexts and store one normalized vector per occurrence."""
    if dimension <= 0:
        raise ValueError("dimension must be positive")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    candidate_table = _embedding_candidate_table_name("single")
    _create_embedding_staging_table(connection)
    total_occurrences = _materialize_embedding_candidates(
        connection,
        table_name=candidate_table,
        context_tokens=context_tokens,
        chunk_size=max(batch_size * 4, 1000),
        temporary=True,
        show_progress=show_progress,
    )
    if total_occurrences == 0:
        connection.execute(f"DROP TABLE IF EXISTS {candidate_table}")
        _replace_occurrence_embeddings(
            connection,
            expected_count=0,
            model_name=model_name,
            dimension=dimension,
        )
        return 0
    total_batches = (total_occurrences + batch_size - 1) // batch_size

    try:
        embedded_count = 0
        for batch_index in progress_iter(
            range(total_batches),
            enabled=show_progress,
            total=total_batches,
            desc="Embedding occurrences",
            unit="batch",
        ):
            rows = connection.execute(
                f"""
                SELECT
                    occurrence_id,
                    document_id,
                    lemma_id,
                    timestamp,
                    context_text,
                    target_start,
                    target_end
                FROM {candidate_table}
                ORDER BY occurrence_id
                LIMIT ? OFFSET ?
                """,
                [batch_size, batch_index * batch_size],
            ).fetchall()
            if not rows:
                break
            batch = _candidate_contexts_from_rows(rows)
            vectors, failures = embedder.encode(batch)
            records: list[dict[str, object]] = []
            for context, vector, failure in zip(batch, vectors, failures, strict=True):
                if failure is not None:
                    continue
                normalized = _normalized_embedding(vector, dimension=dimension)
                records.append(
                    {
                        "occurrence_id": str(context.occurrence_id),
                        "lemma_id": int(context.concept_id),
                        "document_id": str(context.document_id),
                        "timestamp": pd.Timestamp(context.timestamp),
                        "model_name": model_name,
                        "dimension": dimension,
                        "vector": normalized.astype(float).tolist(),
                    }
                )
                embedded_count += 1
            _insert_occurrence_embeddings(
                connection,
                records,
                table_name=_EMBEDDING_STAGING_TABLE,
            )
        _replace_occurrence_embeddings(
            connection,
            expected_count=embedded_count,
            model_name=model_name,
            dimension=dimension,
        )
        return embedded_count
    finally:
        connection.execute(f"DROP TABLE IF EXISTS {candidate_table}")
        connection.execute(f"DROP TABLE IF EXISTS {_EMBEDDING_STAGING_TABLE}")


def embed_word_occurrences_multi_gpu(
    db_path: str,
    *,
    model_name: str,
    devices: Sequence[str],
    dtype: str = "float32",
    dimension: int = DEFAULT_EMBEDDING_DIM,
    context_tokens: int = 64,
    batch_size: int = 256,
    show_progress: bool = False,
) -> int:
    """Embed word occurrences across devices and store occurrence-level vectors."""
    if dimension <= 0:
        raise ValueError("dimension must be positive")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    normalized_devices = [device.strip() for device in devices if device.strip()]
    if not normalized_devices:
        raise ValueError("devices must not be empty")

    candidate_table = _embedding_candidate_table_name("single")
    connection = duckdb.connect(db_path)
    try:
        _create_embedding_staging_table(connection)
        total_occurrences = _materialize_embedding_candidates(
            connection,
            table_name=candidate_table,
            context_tokens=context_tokens,
            chunk_size=max(batch_size * 4, 1000),
            temporary=False,
            show_progress=show_progress,
        )
    finally:
        connection.close()
    if total_occurrences == 0:
        cleanup_connection = duckdb.connect(db_path)
        try:
            cleanup_connection.execute(f"DROP TABLE IF EXISTS {candidate_table}")
            _replace_occurrence_embeddings(
                cleanup_connection,
                expected_count=0,
                model_name=model_name,
                dimension=dimension,
            )
        finally:
            cleanup_connection.close()
        return 0

    parquet_paths: list[str] = []
    embedded_count = 0
    with tempfile.TemporaryDirectory(prefix="tracecc-occurrence-embeddings-") as output_dir:
        context = mp.get_context("spawn")
        progress_queue: mp.Queue = context.Queue()
        result_queue: mp.Queue = context.Queue()
        processes = [
            context.Process(
                target=_embed_word_occurrence_gpu_worker,
                kwargs={
                    "db_path": db_path,
                    "model_name": model_name,
                    "device": _cuda_device_name(device),
                    "dtype": dtype,
                    "dimension": dimension,
                    "context_tokens": context_tokens,
                    "batch_size": batch_size,
                    "candidate_table": candidate_table,
                    "worker_index": worker_index,
                    "worker_count": len(normalized_devices),
                    "output_dir": output_dir,
                    "progress_queue": progress_queue,
                    "result_queue": result_queue,
                },
            )
            for worker_index, device in enumerate(normalized_devices)
        ]
        for process in processes:
            process.start()

        completed = 0
        progress = progress_iter(
            range(total_occurrences),
            enabled=show_progress,
            total=total_occurrences,
            desc=f"Embedding occurrences ({len(processes)} GPUs)",
            unit="occurrence",
        )
        progress_iterator = iter(progress)
        try:
            while completed < len(processes):
                try:
                    message = result_queue.get(timeout=0.2)
                except queue.Empty as error:
                    _drain_embedding_progress(progress_queue, progress_iterator)
                    if any(process.exitcode not in (None, 0) for process in processes):
                        failed = [process.exitcode for process in processes if process.exitcode]
                        raise RuntimeError(
                            f"Embedding worker exited unexpectedly: {failed}"
                        ) from error
                    continue

                _drain_embedding_progress(progress_queue, progress_iterator)
                kind = message[0]
                if kind == "error":
                    _kind, worker_index, formatted_traceback = message
                    raise RuntimeError(
                        f"Embedding worker {worker_index} failed:\n{formatted_traceback}"
                    )
                if kind == "file":
                    _kind, worker_embedded, parquet_path = message
                    embedded_count += int(worker_embedded)
                    parquet_paths.append(str(parquet_path))
                    continue
                if kind != "done":
                    raise RuntimeError(f"Unknown embedding worker message: {kind}")
                completed += 1
            _drain_embedding_progress(progress_queue, progress_iterator)
        finally:
            for process in processes:
                process.join(timeout=1)
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=5)

        connection = duckdb.connect(db_path)
        try:
            _insert_occurrence_embedding_parquets(
                connection,
                parquet_paths,
                table_name=_EMBEDDING_STAGING_TABLE,
            )
            _replace_occurrence_embeddings(
                connection,
                expected_count=embedded_count,
                model_name=model_name,
                dimension=dimension,
            )
            connection.execute(f"DROP TABLE IF EXISTS {candidate_table}")
        finally:
            connection.close()
    return embedded_count


def sample_occurrence_contexts(
    connection: duckdb.DuckDBPyConnection,
    *,
    lemma_id: int,
    start: pd.Timestamp | str,
    end: pd.Timestamp | str,
    limit: int = 20,
    context_words: int = 8,
) -> pd.DataFrame:
    """Sample contexts by slicing documents; no stored context_text is required."""
    if limit <= 0:
        raise ValueError("limit must be positive")
    rows = connection.execute(
        """
        SELECT
            o.occurrence_id,
            o.lemma_id,
            l.lemma,
            substring(d.text, o.char_start + 1, o.char_end - o.char_start) AS matched_text,
            o.document_id,
            o.timestamp,
            o.char_start,
            o.char_end,
            d.metadata->>'title' AS title,
            d.metadata->>'media_name' AS media_name,
            d.metadata->>'language' AS language,
            d.text
        FROM word_occurrences o
        JOIN lemmas l USING (lemma_id)
        JOIN documents d USING (document_id)
        WHERE o.lemma_id = ?
          AND o.timestamp >= ?
          AND o.timestamp < ?
        ORDER BY o.timestamp, o.occurrence_id
        LIMIT ?
        """,
        [lemma_id, pd.Timestamp(start), pd.Timestamp(end), limit],
    ).fetchdf()
    if rows.empty:
        return pd.DataFrame(
            columns=[
                "occurrence_id",
                "lemma_id",
                "lemma",
                "matched_text",
                "document_id",
                "timestamp",
                "char_start",
                "char_end",
                "title",
                "media_name",
                "language",
                "snippet",
                "display_snippet",
            ]
        )
    display_snippets = [
        context_window(
            str(row["text"]),
            TextSpan(int(row["char_start"]), int(row["char_end"])),
            token_radius=context_words,
        )
        for _index, row in rows.iterrows()
    ]
    debug_snippets = [
        context_window(
            str(row["text"]),
            TextSpan(int(row["char_start"]), int(row["char_end"])),
            token_radius=_debug_context_words(context_words),
        )
        for _index, row in rows.iterrows()
    ]
    result = rows.drop(columns=["text"]).copy()
    result["snippet"] = debug_snippets
    result["display_snippet"] = display_snippets
    return cast(pd.DataFrame, result)


def _debug_context_words(context_words: int) -> int:
    return max(context_words, math.ceil(context_words * 2.5))


def ensure_lemmas(connection: duckdb.DuckDBPyConnection, lemmas: Sequence[str]) -> dict[str, int]:
    if not lemmas:
        return {}
    existing = connection.execute(
        "SELECT lemma_id, lemma FROM lemmas WHERE lemma IN (SELECT UNNEST(?))",
        [list(lemmas)],
    ).fetchall()
    mapping = {str(lemma): int(lemma_id) for lemma_id, lemma in existing}
    missing = [lemma for lemma in lemmas if lemma not in mapping]
    if missing:
        max_id = connection.execute("SELECT COALESCE(MAX(lemma_id), 0) FROM lemmas").fetchone()[0]
        records = [
            {"lemma_id": int(max_id) + index + 1, "lemma": lemma}
            for index, lemma in enumerate(missing)
        ]
        frame = pd.DataFrame.from_records(records)
        frame["lemma"] = frame["lemma"].astype(str).astype(object)
        connection.register("_tracecc_lemmas", frame)
        try:
            connection.execute(
                """
                INSERT INTO lemmas (lemma_id, lemma)
                SELECT lemma_id, lemma FROM _tracecc_lemmas
                ON CONFLICT (lemma) DO NOTHING
                """
            )
        finally:
            connection.unregister("_tracecc_lemmas")
        existing = connection.execute(
            "SELECT lemma_id, lemma FROM lemmas WHERE lemma IN (SELECT UNNEST(?))",
            [list(lemmas)],
        ).fetchall()
        mapping = {str(lemma): int(lemma_id) for lemma_id, lemma in existing}
    return mapping


def store_word_occurrences(
    connection: duckdb.DuckDBPyConnection,
    records: list[dict[str, object]],
    *,
    seen_table: str | None = None,
) -> int:
    frame = pd.DataFrame.from_records(records)
    for column in ["occurrence_id", "document_id"]:
        frame[column] = frame[column].astype(str).astype(object)
    connection.register("_tracecc_word_occurrences", frame)
    try:
        connection.execute(
            """
            INSERT INTO word_occurrences (
                occurrence_id,
                lemma_id,
                document_id,
                char_start,
                char_end,
                timestamp
            )
            SELECT
                occurrence_id,
                lemma_id,
                document_id,
                char_start,
                char_end,
                timestamp
            FROM _tracecc_word_occurrences
            ON CONFLICT (occurrence_id) DO UPDATE SET
                lemma_id = excluded.lemma_id,
                document_id = excluded.document_id,
                char_start = excluded.char_start,
                char_end = excluded.char_end,
                timestamp = excluded.timestamp
            """
        )
        if seen_table is not None:
            connection.execute(
                f"""
                INSERT INTO {seen_table}
                SELECT occurrence_id FROM _tracecc_word_occurrences
                ON CONFLICT DO NOTHING
                """
            )
    finally:
        connection.unregister("_tracecc_word_occurrences")
    return len(records)


def _embedding_candidate_table_name(run_id: str) -> str:
    digest = hashlib.sha1(run_id.encode("utf-8")).hexdigest()[:16]
    return f"{_EMBEDDING_CANDIDATE_TABLE_PREFIX}_{digest}"


def _configure_duckdb_threads(connection: duckdb.DuckDBPyConnection) -> None:
    raw_value = os.environ.get("TRACECC_DUCKDB_THREADS")
    if not raw_value:
        return
    try:
        thread_count = int(raw_value)
    except ValueError as error:
        raise ValueError("TRACECC_DUCKDB_THREADS must be an integer") from error
    if thread_count <= 0:
        raise ValueError("TRACECC_DUCKDB_THREADS must be positive")
    connection.execute(f"SET threads = {thread_count}")


def _materialize_embedding_candidates(
    connection: duckdb.DuckDBPyConnection,
    *,
    table_name: str,
    context_tokens: int,
    chunk_size: int,
    temporary: bool,
    show_progress: bool,
) -> int:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    _configure_duckdb_threads(connection)
    table_kind = "TEMP TABLE" if temporary else "TABLE"
    connection.execute(f"DROP TABLE IF EXISTS {table_name}")
    progress_message("Materializing embedding context windows", enabled=show_progress)
    connection.execute(
        f"""
        CREATE {table_kind} {table_name} AS
        WITH tokenized AS (
            SELECT
                o.occurrence_id,
                o.document_id,
                o.lemma_id,
                o.timestamp,
                substring(d.text, 1, o.char_start) AS left_text,
                substring(d.text, o.char_start + 1, o.char_end - o.char_start)
                    AS target_text,
                substring(d.text, o.char_end + 1) AS right_text
            FROM word_occurrences o
            JOIN documents d USING (document_id)
        ),
        context_parts AS (
            SELECT
                occurrence_id,
                document_id,
                lemma_id,
                timestamp,
                array_to_string(
                    list_slice(
                        regexp_extract_all(left_text, '\\S+'),
                        greatest(
                            list_count(regexp_extract_all(left_text, '\\S+'))
                                - {context_tokens} + 1,
                            1
                        ),
                        list_count(regexp_extract_all(left_text, '\\S+'))
                    ),
                    ' '
                ) AS left_context,
                target_text,
                array_to_string(
                    list_slice(
                        regexp_extract_all(right_text, '\\S+'),
                        1,
                        {context_tokens}
                    ),
                    ' '
                ) AS right_context
            FROM tokenized
        ),
        contexts AS (
            SELECT
                occurrence_id,
                document_id,
                lemma_id,
                timestamp,
                array_to_string(
                    list_filter(
                        [left_context, target_text, right_context],
                        part -> part IS NOT NULL AND part <> ''
                    ),
                    ' '
                ) AS context_text,
                CASE
                    WHEN left_context IS NULL OR left_context = '' THEN 0
                    ELSE length(left_context) + 1
                END AS target_start,
                target_text
            FROM context_parts
        )
        SELECT
            occurrence_id,
            document_id,
            lemma_id,
            timestamp,
            context_text,
            target_start,
            target_start + length(target_text) AS target_end
        FROM contexts
        """
    )
    return int(connection.execute(f"SELECT count(*) FROM {table_name}").fetchone()[0])


def _load_word_contexts(
    connection: duckdb.DuckDBPyConnection,
    *,
    context_tokens: int,
    batch_size: int,
    offset: int,
) -> list[OccurrenceContext]:
    rows = connection.execute(
        """
        SELECT
            o.occurrence_id,
            o.document_id,
            o.lemma_id,
            o.timestamp,
            d.text,
            o.char_start,
            o.char_end
        FROM word_occurrences o
        JOIN documents d USING (document_id)
        ORDER BY o.occurrence_id
        LIMIT ?
        OFFSET ?
        """,
        [batch_size, offset],
    ).fetchall()
    contexts: list[OccurrenceContext] = []
    for occurrence_id, document_id, lemma_id, timestamp, text, char_start, char_end in rows:
        span = TextSpan(int(char_start), int(char_end))
        sliced = context_slice(str(text), span, token_radius=context_tokens)
        contexts.append(
            OccurrenceContext(
                occurrence_id=str(occurrence_id),
                document_id=str(document_id),
                concept_id=str(int(lemma_id)),
                timestamp=timestamp,
                text=sliced.text,
                target_span=sliced.target_span,
            )
        )
    return contexts


def _word_contexts_from_rows(
    rows: Sequence[tuple[object, object, object, object, object, object, object]],
    *,
    context_tokens: int,
) -> list[OccurrenceContext]:
    contexts: list[OccurrenceContext] = []
    for occurrence_id, document_id, lemma_id, timestamp, text, char_start, char_end in rows:
        span = TextSpan(int(char_start), int(char_end))
        sliced = context_slice(str(text), span, token_radius=context_tokens)
        contexts.append(
            OccurrenceContext(
                occurrence_id=str(occurrence_id),
                document_id=str(document_id),
                concept_id=str(int(lemma_id)),
                timestamp=timestamp,
                text=sliced.text,
                target_span=sliced.target_span,
            )
        )
    return contexts


def _candidate_contexts_from_rows(
    rows: Sequence[tuple[object, object, object, object, object, object, object]],
) -> list[OccurrenceContext]:
    contexts: list[OccurrenceContext] = []
    for occurrence_id, document_id, lemma_id, timestamp, text, target_start, target_end in rows:
        contexts.append(
            OccurrenceContext(
                occurrence_id=str(occurrence_id),
                document_id=str(document_id),
                concept_id=str(int(lemma_id)),
                timestamp=timestamp,
                text=str(text),
                target_span=TextSpan(int(target_start), int(target_end)),
            )
        )
    return contexts


def _cuda_device_name(device: str) -> str:
    if device.startswith("cuda") or device == "cpu":
        return device
    return f"cuda:{device}"


def _drain_embedding_progress(
    progress_queue: mp.Queue,
    progress_iterator: Iterable[object],
) -> None:
    while True:
        try:
            increment = int(progress_queue.get_nowait())
        except queue.Empty:
            return
        for _ in range(increment):
            next(progress_iterator, None)


def _embed_word_occurrence_gpu_worker(
    *,
    db_path: str,
    model_name: str,
    device: str,
    dtype: str,
    dimension: int,
    context_tokens: int,
    batch_size: int,
    candidate_table: str,
    worker_index: int,
    worker_count: int,
    output_dir: str,
    progress_queue: mp.Queue,
    result_queue: mp.Queue,
) -> None:
    try:
        from tracecc.embeddings import TransformerSpanEmbedder

        connection = duckdb.connect(db_path, read_only=True)
        try:
            _ = context_tokens
            embedder = TransformerSpanEmbedder(
                model_name,
                device=device,
                local_files_only=True,
                dtype=dtype,
            )
            cursor = connection.execute(
                f"""
                SELECT
                    occurrence_id,
                    document_id,
                    lemma_id,
                    timestamp,
                    context_text,
                    target_start,
                    target_end
                FROM {candidate_table}
                WHERE hash(occurrence_id) % ? = ?
                """,
                [worker_count, worker_index],
            )
            embedded_count = 0
            batch_index = 0
            while True:
                rows = cursor.fetchmany(batch_size)
                if not rows:
                    break
                batch = _candidate_contexts_from_rows(rows)
                vectors, failures = embedder.encode(batch)
                records: list[dict[str, object]] = []
                for context, vector, failure in zip(batch, vectors, failures, strict=True):
                    if failure is not None:
                        continue
                    normalized = _normalized_embedding(vector, dimension=dimension)
                    records.append(
                        {
                            "occurrence_id": str(context.occurrence_id),
                            "lemma_id": int(context.concept_id),
                            "document_id": str(context.document_id),
                            "timestamp": pd.Timestamp(context.timestamp),
                            "model_name": model_name,
                            "dimension": dimension,
                            "vector": normalized.astype(float).tolist(),
                        }
                    )
                    embedded_count += 1
                if records:
                    output_path = os.path.join(
                        output_dir,
                        f"worker-{worker_index:03d}-batch-{batch_index:08d}.parquet",
                    )
                    pd.DataFrame.from_records(records).to_parquet(output_path, index=False)
                    result_queue.put(("file", len(records), output_path))
                    batch_index += 1
                progress_queue.put(len(rows))
            result_queue.put(("done", worker_index, embedded_count))
        finally:
            connection.close()
    except Exception:
        result_queue.put(("error", worker_index, traceback.format_exc()))


def _normalized_embedding(vector: Iterable[float], *, dimension: int) -> np.ndarray:
    array = np.asarray(list(vector), dtype=float)
    if len(array) < dimension:
        raise ValueError(f"vector has dimension {len(array)}, expected at least {dimension}")
    return l2_normalize(array[:dimension]).astype(np.float32)


def _insert_occurrence_embeddings(
    connection: duckdb.DuckDBPyConnection,
    records: list[dict[str, object]],
    *,
    table_name: str = "lemma_occurrence_embeddings",
) -> None:
    if not records:
        return
    frame = pd.DataFrame.from_records(records)
    for column in ["occurrence_id", "document_id", "model_name"]:
        frame[column] = frame[column].astype(str).astype(object)
    connection.register("_tracecc_lemma_occurrence_embeddings", frame)
    try:
        connection.execute(
            f"""
            INSERT INTO {table_name} (
                occurrence_id,
                lemma_id,
                document_id,
                timestamp,
                model_name,
                dimension,
                vector
            )
            SELECT
                occurrence_id,
                lemma_id,
                document_id,
                timestamp,
                model_name,
                dimension,
                vector
            FROM _tracecc_lemma_occurrence_embeddings
            ON CONFLICT (occurrence_id) DO UPDATE SET
                lemma_id = excluded.lemma_id,
                document_id = excluded.document_id,
                timestamp = excluded.timestamp,
                model_name = excluded.model_name,
                dimension = excluded.dimension,
                suppressed = false,
                vector = excluded.vector
            """
        )
    finally:
        connection.unregister("_tracecc_lemma_occurrence_embeddings")


def _insert_occurrence_embedding_parquets(
    connection: duckdb.DuckDBPyConnection,
    parquet_paths: Sequence[str],
    *,
    table_name: str = "lemma_occurrence_embeddings",
) -> None:
    for parquet_path in parquet_paths:
        connection.execute(
            f"""
            INSERT INTO {table_name} (
                occurrence_id,
                lemma_id,
                document_id,
                timestamp,
                model_name,
                dimension,
                vector
            )
            SELECT
                occurrence_id,
                lemma_id,
                document_id,
                timestamp,
                model_name,
                dimension,
                vector
            FROM read_parquet(?)
            ON CONFLICT (occurrence_id) DO UPDATE SET
                lemma_id = excluded.lemma_id,
                document_id = excluded.document_id,
                timestamp = excluded.timestamp,
                model_name = excluded.model_name,
                dimension = excluded.dimension,
                suppressed = false,
                vector = excluded.vector
            """,
            [parquet_path],
        )


def _create_embedding_staging_table(connection: duckdb.DuckDBPyConnection) -> None:
    connection.execute(f"DROP TABLE IF EXISTS {_EMBEDDING_STAGING_TABLE}")
    connection.execute(
        f"""
        CREATE TABLE {_EMBEDDING_STAGING_TABLE} (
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


def _replace_occurrence_embeddings(
    connection: duckdb.DuckDBPyConnection,
    *,
    expected_count: int,
    model_name: str,
    dimension: int,
) -> None:
    row = connection.execute(
        f"""
        SELECT count(*), count(DISTINCT model_name), count(DISTINCT dimension)
        FROM {_EMBEDDING_STAGING_TABLE}
        """
    ).fetchone()
    if row is None or tuple(int(value) for value in row) != (
        expected_count,
        int(expected_count > 0),
        int(expected_count > 0),
    ):
        raise RuntimeError("occurrence embedding staging validation failed")
    if expected_count:
        metadata = connection.execute(
            f"""
            SELECT min(model_name), min(dimension)
            FROM {_EMBEDDING_STAGING_TABLE}
            """
        ).fetchone()
        if metadata != (model_name, dimension):
            raise RuntimeError("occurrence embedding staging metadata does not match the run")

    connection.execute("BEGIN TRANSACTION")
    try:
        connection.execute("DELETE FROM lemma_occurrence_embeddings")
        connection.execute(
            f"""
            INSERT INTO lemma_occurrence_embeddings
            SELECT * FROM {_EMBEDDING_STAGING_TABLE}
            """
        )
    except Exception:
        connection.execute("ROLLBACK")
        raise
    connection.execute("COMMIT")
