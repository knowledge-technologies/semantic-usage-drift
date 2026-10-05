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
from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from heapq import heappop, heappush
from typing import Any, Protocol, cast

import duckdb
import numpy as np
import pandas as pd

from tracecc.db import deduplicate_documents
from tracecc.embeddings import (
    DEFAULT_MAX_LENGTH,
    OccurrenceContext,
    TokenWindowContext,
    l2_normalize,
)
from tracecc.indexing import materialize_target_rule_occurrences
from tracecc.lexical import simple_lemma, slovene_lemma
from tracecc.pipeline_state import load_step_state, record_step_state
from tracecc.progress import progress_iter, progress_message
from tracecc.rules import TargetRuleSet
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
TITLE_PREFIX_MAX_TOKENS = 32


class OccurrenceEmbedder(Protocol):
    """Embed occurrence contexts without requiring a concrete model class."""

    def encode(
        self,
        contexts: list[OccurrenceContext],
    ) -> tuple[list[list[float]], list[str | None]]: ...


@dataclass(frozen=True)
class OccurrenceIndexingResult:
    removed_documents: int
    indexed_occurrences: int


def run_occurrence_indexing_pipeline(
    connection: duckdb.DuckDBPyConnection,
    rule_set: TargetRuleSet,
    *,
    language: str | None = None,
    chunk_size: int = 10000,
    index_workers: int = 1,
    restrict_to_categories: bool = False,
    show_progress: bool = False,
) -> OccurrenceIndexingResult:
    """Delete exact duplicate documents, then index the remaining corpus.

    Each step commits independently. Use materialize_target_rule_occurrences
    directly when duplicate documents should be retained.
    """
    if chunk_size <= 0 or index_workers <= 0:
        raise ValueError("chunk_size and index_workers must be positive")
    removed = deduplicate_documents(connection)
    indexed = materialize_target_rule_occurrences(
        connection,
        rule_set,
        language=language,
        chunk_size=chunk_size,
        index_workers=index_workers,
        restrict_to_categories=restrict_to_categories,
        show_progress=show_progress,
    )
    return OccurrenceIndexingResult(removed, indexed)


def normalize_term_rule(rule: str) -> str:
    """Normalize a single allow/block rule with the matching normalizer."""
    return normalize_for_match(rule).strip()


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
    embedding_config: Mapping[str, Any] | None = None,
    force: bool = False,
) -> int:
    """Embed occurrence contexts and store one normalized vector per occurrence."""
    if dimension <= 0:
        raise ValueError("dimension must be positive")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    candidate_table = _embedding_candidate_table_name("single")
    cache_config = {
        "model": model_name,
        "dimension": dimension,
        "context_tokens": context_tokens,
        "max_length": int(getattr(embedder, "max_length", DEFAULT_MAX_LENGTH)),
        "dtype": str(getattr(embedder, "dtype", "float32")),
        "prepared_windows": hasattr(embedder, "encode_token_windows"),
        "pipeline_config": _embedding_recipe_config(embedding_config or {}),
    }
    retain_existing = _prepare_embedding_selection(
        connection, cache_config, model_name, dimension, force=force
    )
    _create_embedding_staging_table(connection)
    tokenizer = getattr(embedder, "tokenizer", None)
    if tokenizer is not None and hasattr(embedder, "encode_token_windows"):
        try:
            total_occurrences, total_windows = _materialize_token_window_candidates(
                connection,
                table_name=candidate_table,
                tokenizer=tokenizer,
                max_length=int(getattr(embedder, "max_length", DEFAULT_MAX_LENGTH)),
                stride=context_tokens,
                chunk_size=max(batch_size * 4, 1000),
                temporary=True,
                show_progress=show_progress,
                selection_table="_tracecc_embedding_selection",
            )
            embedded_count = 0
            for first_window in progress_iter(
                range(1, total_windows + 1, batch_size),
                enabled=show_progress,
                total=(total_windows + batch_size - 1) // batch_size,
                desc="Embedding shared token windows",
                unit="batch",
            ):
                rows = connection.execute(
                    f"""
                    SELECT window_id, occurrence_id, document_id, lemma_id, timestamp,
                           input_ids, attention_mask, token_type_ids, target_token_ids
                    FROM {candidate_table}
                    WHERE window_id >= ? AND window_id < ?
                    ORDER BY window_id, occurrence_id
                    """,
                    [first_window, first_window + batch_size],
                ).fetchall()
                contexts = _token_window_contexts_from_rows(rows)
                vectors, failures = _encode_token_window_batch(embedder, contexts)
                records = _embedding_records(
                    contexts,
                    vectors,
                    failures,
                    model_name=model_name,
                    dimension=dimension,
                )
                _insert_occurrence_embeddings(
                    connection,
                    records,
                    table_name=_EMBEDDING_STAGING_TABLE,
                )
                embedded_count += len(records)
            if embedded_count != total_occurrences:
                raise RuntimeError(f"embedded {embedded_count} of {total_occurrences} occurrences")
            _replace_occurrence_embeddings(
                connection,
                retain_existing=retain_existing,
                cache_config=cache_config,
                expected_count=embedded_count,
                model_name=model_name,
                dimension=dimension,
            )
            return embedded_count
        finally:
            connection.execute(f"DROP TABLE IF EXISTS {candidate_table}")
            connection.execute(f"DROP TABLE IF EXISTS {_EMBEDDING_STAGING_TABLE}")
    total_occurrences = _materialize_embedding_candidates(
        connection,
        table_name=candidate_table,
        context_tokens=context_tokens,
        chunk_size=max(batch_size * 4, 1000),
        temporary=True,
        show_progress=show_progress,
        selection_table="_tracecc_embedding_selection",
    )
    if total_occurrences == 0:
        connection.execute(f"DROP TABLE IF EXISTS {candidate_table}")
        _replace_occurrence_embeddings(
            connection,
            retain_existing=retain_existing,
            cache_config=cache_config,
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
                    raise RuntimeError(
                        f"embedding failed for occurrence {context.occurrence_id}: {failure}"
                    )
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
            retain_existing=retain_existing,
            cache_config=cache_config,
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
    embedding_config: Mapping[str, Any] | None = None,
    force: bool = False,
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
        from transformers import AutoTokenizer

        cache_config = {
            "model": model_name,
            "dimension": dimension,
            "context_tokens": context_tokens,
            "max_length": DEFAULT_MAX_LENGTH,
            "dtype": dtype,
            "prepared_windows": True,
            "pipeline_config": _embedding_recipe_config(embedding_config or {}),
        }
        retain_existing = _prepare_embedding_selection(
            connection, cache_config, model_name, dimension, force=force
        )
        _create_embedding_staging_table(connection)
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            use_fast=True,
            local_files_only=True,
        )
        total_occurrences, total_windows = _materialize_token_window_candidates(
            connection,
            table_name=candidate_table,
            tokenizer=tokenizer,
            max_length=DEFAULT_MAX_LENGTH,
            stride=context_tokens,
            chunk_size=max(batch_size * 4, 1000),
            temporary=False,
            show_progress=show_progress,
            selection_table="_tracecc_embedding_selection",
        )
    finally:
        connection.close()
    if total_occurrences == 0:
        cleanup_connection = duckdb.connect(db_path)
        try:
            cleanup_connection.execute(f"DROP TABLE IF EXISTS {candidate_table}")
            _replace_occurrence_embeddings(
                cleanup_connection,
                retain_existing=retain_existing,
                cache_config=cache_config,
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
            range(total_windows),
            enabled=show_progress,
            total=total_windows,
            desc=f"Embedding shared token windows ({len(processes)} GPUs)",
            unit="window",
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
                retain_existing=retain_existing,
                cache_config=cache_config,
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
            o.occurrence_row_id AS occurrence_id,
            o.lemma_id,
            l.lemma,
            substring(d.body, o.char_start + 1, o.char_end - o.char_start) AS matched_text,
            o.document_id,
            o.timestamp,
            o.char_start,
            o.char_end,
            coalesce(d.title, d.metadata->>'title') AS title,
            d.metadata->>'media_name' AS media_name,
            d.metadata->>'language' AS language,
            d.body AS text
        FROM word_occurrences o
        JOIN lemmas l USING (lemma_id)
        JOIN documents d USING (document_id)
        WHERE o.lemma_id = ?
          AND o.duplicate_of IS NULL
          AND o.timestamp >= ?
          AND o.timestamp < ?
        ORDER BY o.timestamp, o.occurrence_row_id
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


def _materialize_token_window_candidates(
    connection: duckdb.DuckDBPyConnection,
    *,
    table_name: str,
    tokenizer: Any,
    max_length: int,
    stride: int,
    chunk_size: int,
    temporary: bool,
    show_progress: bool,
    selection_table: str | None = None,
) -> tuple[int, int]:
    """Assign canonical occurrences to occupied overlapping model-token windows."""
    selection_filter = (
        f" AND occurrence_row_id IN (SELECT occurrence_row_id FROM {selection_table})"
        if selection_table
        else ""
    )
    if max_length <= 4:
        raise ValueError("max_length must leave room for model content tokens")
    if stride <= 0:
        raise ValueError("window stride must be positive")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    table_kind = "TEMP TABLE" if temporary else "TABLE"
    connection.execute(f"DROP TABLE IF EXISTS {table_name}")
    connection.execute(
        f"""
        CREATE {table_kind} {table_name} (
            window_id BIGINT NOT NULL,
            occurrence_id BIGINT NOT NULL,
            document_id TEXT NOT NULL,
            lemma_id BIGINT NOT NULL,
            timestamp TIMESTAMP NOT NULL,
            input_ids INTEGER[] NOT NULL,
            attention_mask INTEGER[] NOT NULL,
            token_type_ids INTEGER[] NOT NULL,
            target_token_ids INTEGER[] NOT NULL
        )
        """
    )
    total_occurrences = int(
        connection.execute(
            f"SELECT count(*) FROM word_occurrences WHERE duplicate_of IS NULL{selection_filter}"
        ).fetchone()[0]
    )
    if total_occurrences == 0:
        return 0, 0

    progress_message("Assigning occurrences to shared token windows", enabled=show_progress)
    connection.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _tracecc_embedding_document_ids AS
        SELECT row_number() OVER (ORDER BY document_id) AS rn, document_id
        FROM (
            SELECT DISTINCT document_id
            FROM word_occurrences
            WHERE duplicate_of IS NULL{selection_filter}
        )
        """
    )
    document_count = int(
        connection.execute("SELECT count(*) FROM _tracecc_embedding_document_ids").fetchone()[0]
    )
    pending_rows: list[tuple[object, ...]] = []
    current_document: str | None = None
    document_rows: list[tuple[object, ...]] = []
    next_window_id = 1
    window_count = 0

    def flush_document() -> None:
        nonlocal next_window_id, window_count
        if not document_rows:
            return
        records, used_windows = _token_window_records_for_document(
            document_rows,
            tokenizer=tokenizer,
            max_length=max_length,
            stride=stride,
            first_window_id=next_window_id,
        )
        pending_rows.extend(records)
        next_window_id += used_windows
        window_count += used_windows

    def flush_records() -> None:
        if not pending_rows:
            return
        frame = pd.DataFrame.from_records(
            pending_rows,
            columns=[
                "window_id",
                "occurrence_id",
                "document_id",
                "lemma_id",
                "timestamp",
                "input_ids",
                "attention_mask",
                "token_type_ids",
                "target_token_ids",
            ],
        )
        connection.register("_tracecc_token_window_batch", frame)
        try:
            connection.execute(
                f"INSERT INTO {table_name} SELECT * FROM _tracecc_token_window_batch"
            )
        finally:
            connection.unregister("_tracecc_token_window_batch")
            pending_rows.clear()

    document_chunk_size = max(1, min(chunk_size, 1000))
    for start in range(0, document_count, document_chunk_size):
        rows = connection.execute(
            f"""
            SELECT o.occurrence_row_id, o.document_id, o.lemma_id, o.timestamp,
                   o.char_start, o.char_end, d.title, d.body
            FROM _tracecc_embedding_document_ids i
            JOIN documents d USING (document_id)
            JOIN word_occurrences o USING (document_id)
            WHERE i.rn > ? AND i.rn <= ?
              AND o.duplicate_of IS NULL{selection_filter}
            ORDER BY o.document_id, o.char_start, o.char_end, o.occurrence_row_id
            """,
            [start, start + document_chunk_size],
        ).fetchall()
        for row in rows:
            document_id = str(row[1])
            if current_document is not None and document_id != current_document:
                flush_document()
                document_rows.clear()
                if len(pending_rows) >= chunk_size:
                    flush_records()
            current_document = document_id
            document_rows.append(row)
    flush_document()
    flush_records()
    connection.execute("DROP TABLE _tracecc_embedding_document_ids")
    return total_occurrences, window_count


def _token_window_records_for_document(
    rows: Sequence[tuple[object, ...]],
    *,
    tokenizer: Any,
    max_length: int,
    stride: int,
    first_window_id: int,
) -> tuple[list[tuple[object, ...]], int]:
    """Build target-bearing, whitespace-aligned windows for one document."""
    document_id = str(rows[0][1])
    title = "" if rows[0][6] is None else str(rows[0][6])
    body = str(rows[0][7])
    source_word_matches = re.finditer(r"\S+", body)
    encoded = tokenizer(
        body,
        add_special_tokens=False,
        padding=False,
        truncation=False,
        verbose=False,  # Model length limits are enforced on the windows below.
        return_offsets_mapping=True,
    )
    body_ids = [int(value) for value in encoded["input_ids"]]
    offsets = [(int(start), int(end)) for start, end in encoded["offset_mapping"]]
    offset_starts = [start for start, _end in offsets]
    offset_ends = [end for _start, end in offsets]
    title_ids = [
        int(value)
        for value in tokenizer(
            title,
            add_special_tokens=False,
            padding=False,
            truncation=False,
            verbose=False,
        )["input_ids"]
    ][-TITLE_PREFIX_MAX_TOKENS:]
    pair_specials = int(tokenizer.num_special_tokens_to_add(pair=True))
    single_specials = int(tokenizer.num_special_tokens_to_add(pair=False))
    regular_capacity = max_length - single_specials
    first_body_capacity = max_length - pair_specials - len(title_ids)
    if regular_capacity <= 0 or (title_ids and first_body_capacity <= 0):
        raise ValueError("max_length does not leave room for body tokens")

    word_matches: list[re.Match[str]] = []
    word_token_ranges: list[tuple[int, int]] = []
    token_cursor = 0
    for word in source_word_matches:
        while token_cursor < len(offsets) and offsets[token_cursor][1] <= word.start():
            token_cursor += 1
        word_token_start = token_cursor
        while token_cursor < len(offsets) and offsets[token_cursor][0] < word.end():
            if offsets[token_cursor][1] > word.start():
                token_cursor += 1
            else:
                break
        if word_token_start == token_cursor:
            # Fast tokenizers can discard standalone OCR/control characters.
            # They occupy no model-window capacity and cannot form a boundary.
            continue
        word_matches.append(word)
        word_token_ranges.append((word_token_start, token_cursor))

    # (char_start, char_end, token_start, token_end, placement)
    window_specs: list[tuple[int, int, int, int, str]] = []

    def body_window_specs(capacity: int) -> list[tuple[int, int, int, int, str]]:
        specs: list[tuple[int, int, int, int, str]] = []
        word_start = 0
        while word_start < len(word_matches):
            token_start = word_token_ranges[word_start][0]
            word_end = word_start
            while (
                word_end < len(word_matches)
                and word_token_ranges[word_end][1] - token_start <= capacity
            ):
                word_end += 1
            if word_end == word_start:
                # An OCR fragment longer than the complete model window cannot be
                # included without violating the whitespace-boundary invariant.
                word_start += 1
                continue
            specs.append(
                (
                    word_matches[word_start].start(),
                    word_matches[word_end - 1].end(),
                    token_start,
                    word_token_ranges[word_end - 1][1],
                    "body",
                )
            )
            if word_end == len(word_matches):
                break
            desired_token_start = token_start + stride
            next_word_start = word_start + 1
            while (
                next_word_start < word_end
                and word_token_ranges[next_word_start][0] < desired_token_start
            ):
                next_word_start += 1
            if next_word_start > word_start + 1:
                next_word_start -= 1
            word_start = next_word_start
        return specs

    regular_specs = body_window_specs(regular_capacity)
    window_specs.extend(regular_specs)
    if title_ids and word_matches:
        first_specs = body_window_specs(first_body_capacity)
        if first_specs:
            window_specs.append((*first_specs[0][:4], "title_first"))
        suffix_body_capacity = max_length - pair_specials - 1
        if suffix_body_capacity > 0:
            suffix_specs = body_window_specs(suffix_body_capacity)
            if suffix_specs:
                window_specs.append((*suffix_specs[-1][:4], "title_last"))

    target_rows: list[tuple[tuple[object, ...], list[int]]] = []
    for row in rows:
        char_start, char_end = int(row[4]), int(row[5])
        token_start = bisect_right(offset_ends, char_start)
        token_end = bisect_left(offset_starts, char_end)
        token_ids = [
            index
            for index in range(token_start, token_end)
            if offsets[index][0] < char_end and offsets[index][1] > char_start
        ]
        if not token_ids:
            raise RuntimeError(f"occurrence {row[0]} did not map to tokenizer subtokens")
        target_rows.append((row, token_ids))

    sorted_specs = sorted(set(window_specs))
    active_specs: set[tuple[int, int, int, int, str]] = set()
    expiring_specs: list[tuple[int, tuple[int, int, int, int, str]]] = []
    candidate_specs: list[list[tuple[int, int, int, int, str]]] = [
        [] for _ in target_rows
    ]
    next_spec = 0
    for row_index in sorted(
        range(len(target_rows)),
        key=lambda index: (int(target_rows[index][0][4]), int(target_rows[index][0][5])),
    ):
        row, _token_ids = target_rows[row_index]
        char_start, char_end = int(row[4]), int(row[5])
        while next_spec < len(sorted_specs) and sorted_specs[next_spec][0] <= char_start:
            spec = sorted_specs[next_spec]
            active_specs.add(spec)
            heappush(expiring_specs, (spec[1], spec))
            next_spec += 1
        while expiring_specs and expiring_specs[0][0] <= char_start:
            _end, expired = heappop(expiring_specs)
            active_specs.remove(expired)
        candidate_specs[row_index] = [
            spec for spec in active_specs if spec[1] >= char_end
        ]

    occupied_specs = {spec for candidates in candidate_specs for spec in candidates}
    prepared: dict[
        tuple[int, int, int, int, str],
        tuple[list[int], list[int], list[int], list[int]],
    ] = {}
    for spec in sorted(occupied_specs):
        _char_start, _char_end, start, end, placement = spec
        content_ids = body_ids[start:end]
        if placement == "title_first":
            first_ids = title_ids
            second_ids = content_ids
            body_content_offset = len(title_ids)
        elif placement == "title_last":
            suffix_room = max_length - pair_specials - len(content_ids)
            suffix_title_ids = title_ids[-suffix_room:]
            first_ids = content_ids
            second_ids = suffix_title_ids
            body_content_offset = 0
        else:
            first_ids = content_ids
            second_ids = None
            body_content_offset = 0
        input_ids = [
            int(value)
            for value in tokenizer.build_inputs_with_special_tokens(first_ids, second_ids)
        ]
        special_mask = [
            int(value)
            for value in tokenizer.get_special_tokens_mask(
                input_ids,
                already_has_special_tokens=True,
            )
        ]
        token_type_ids = [
            int(value)
            for value in tokenizer.create_token_type_ids_from_sequences(first_ids, second_ids)
        ]
        content_positions = [index for index, special in enumerate(special_mask) if not special]
        body_positions = content_positions[
            body_content_offset : body_content_offset + len(content_ids)
        ]
        attention_mask = [1] * len(input_ids)
        pad_length = max_length - len(input_ids)
        if pad_length < 0:
            raise RuntimeError(f"prepared window exceeds max length for document {document_id}")
        pad_token_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
        input_ids.extend([pad_token_id] * pad_length)
        attention_mask.extend([0] * pad_length)
        token_type_ids.extend([0] * pad_length)
        prepared[spec] = (input_ids, attention_mask, token_type_ids, body_positions)

    assignments: list[
        tuple[tuple[object, ...], tuple[int, int, int, int, str], list[int]]
    ] = []
    selected_windows: set[tuple[int, int, int, int, str]] = set()
    for (row, occurrence_token_ids), row_specs in zip(
        target_rows, candidate_specs, strict=True
    ):
        candidates: list[
            tuple[float, int, tuple[int, int, int, int, str]]
        ] = []
        for spec in row_specs:
            _char_start, _char_end, token_start, _token_end, placement = spec
            body_positions = prepared[spec][3]
            local_target_ids = [
                body_positions[index - token_start] for index in occurrence_token_ids
            ]
            target_center = float(np.mean(local_target_ids))
            title_priority = 0 if placement != "body" else 1
            candidates.append(
                (abs(target_center - (max_length / 2.0)), title_priority, spec)
            )
        if not candidates:
            raise RuntimeError(
                f"occurrence {row[0]} does not fit a whitespace-aligned token window"
            )
        _distance, _title_priority, selected = min(candidates)
        selected_windows.add(selected)
        assignments.append((row, selected, occurrence_token_ids))

    window_ids = {
        key: first_window_id + index for index, key in enumerate(sorted(selected_windows))
    }

    records: list[tuple[object, ...]] = []
    for row, key, occurrence_token_ids in assignments:
        start = key[2]
        input_ids, attention_mask, token_type_ids, body_positions = prepared[key]
        local_target_ids = [body_positions[index - start] for index in occurrence_token_ids]
        records.append(
            (
                window_ids[key],
                int(row[0]),
                document_id,
                int(row[2]),
                row[3],
                input_ids,
                attention_mask,
                token_type_ids,
                local_target_ids,
            )
        )
    return records, len(selected_windows)


def _materialize_embedding_candidates(
    connection: duckdb.DuckDBPyConnection,
    *,
    table_name: str,
    context_tokens: int,
    chunk_size: int,
    temporary: bool,
    show_progress: bool,
    selection_table: str | None = None,
) -> int:
    selection_filter = (
        f" AND occurrence_row_id IN (SELECT occurrence_row_id FROM {selection_table})"
        if selection_table
        else ""
    )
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
                o.occurrence_row_id AS occurrence_id,
                o.document_id,
                o.lemma_id,
                o.timestamp,
                substring(d.body, 1, o.char_start) AS left_text,
                substring(d.body, o.char_start + 1, o.char_end - o.char_start)
                    AS target_text,
                substring(d.body, o.char_end + 1) AS right_text
            FROM word_occurrences o
            JOIN documents d USING (document_id)
            WHERE o.duplicate_of IS NULL{selection_filter}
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
            o.occurrence_row_id AS occurrence_id,
            o.document_id,
            o.lemma_id,
            o.timestamp,
            d.body,
            o.char_start,
            o.char_end
        FROM word_occurrences o
        JOIN documents d USING (document_id)
        WHERE o.duplicate_of IS NULL
        ORDER BY o.occurrence_row_id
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


def _token_window_contexts_from_rows(
    rows: Sequence[tuple[object, ...]],
) -> list[TokenWindowContext]:
    contexts: list[TokenWindowContext] = []
    for (
        window_id,
        occurrence_id,
        document_id,
        lemma_id,
        timestamp,
        input_ids,
        attention_mask,
        token_type_ids,
        target_token_ids,
    ) in rows:
        contexts.append(
            TokenWindowContext(
                occurrence_id=str(occurrence_id),
                document_id=str(document_id),
                concept_id=str(int(lemma_id)),
                timestamp=timestamp,
                window_id=int(window_id),
                input_ids=[int(value) for value in input_ids],
                attention_mask=[int(value) for value in attention_mask],
                token_type_ids=[int(value) for value in token_type_ids],
                target_token_ids=[int(value) for value in target_token_ids],
            )
        )
    return contexts


def _token_window_batches(
    rows: Iterable[tuple[object, ...]],
    *,
    batch_windows: int,
) -> Iterable[list[tuple[object, ...]]]:
    """Yield assignment rows without splitting a shared window across batches."""
    batch: list[tuple[object, ...]] = []
    window_ids: set[int] = set()
    for row in rows:
        window_id = int(row[0])
        if batch and window_id not in window_ids and len(window_ids) >= batch_windows:
            yield batch
            batch = []
            window_ids = set()
        batch.append(row)
        window_ids.add(window_id)
    if batch:
        yield batch


def _encode_token_window_batch(
    embedder: Any,
    contexts: list[TokenWindowContext],
) -> tuple[list[list[float]], list[str | None]]:
    method = getattr(embedder, "encode_token_windows", None)
    if method is None:
        raise TypeError("embedder does not support prepared token windows")
    return method(contexts)


def _embedding_records(
    contexts: Sequence[TokenWindowContext],
    vectors: Sequence[Sequence[float]],
    failures: Sequence[str | None],
    *,
    model_name: str,
    dimension: int,
) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for context, vector, failure in zip(contexts, vectors, failures, strict=True):
        if failure is not None:
            raise RuntimeError(
                f"embedding failed for occurrence {context.occurrence_id}: {failure}"
            )
        normalized = _normalized_embedding(vector, dimension=dimension)
        records.append(
            {
                "occurrence_id": context.occurrence_id,
                "lemma_id": int(context.concept_id),
                "document_id": context.document_id,
                "timestamp": pd.Timestamp(context.timestamp),
                "model_name": model_name,
                "dimension": dimension,
                "vector": normalized.astype(float).tolist(),
            }
        )
    return records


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
            embedder = TransformerSpanEmbedder(
                model_name,
                device=device,
                local_files_only=True,
                dtype=dtype,
            )
            cursor = connection.execute(
                f"""
                SELECT
                    window_id,
                    occurrence_id,
                    document_id,
                    lemma_id,
                    timestamp,
                    input_ids,
                    attention_mask,
                    token_type_ids,
                    target_token_ids
                FROM {candidate_table}
                WHERE hash(window_id) % ? = ?
                ORDER BY window_id, occurrence_id
                """,
                [worker_count, worker_index],
            )
            embedded_count = 0
            batch_index = 0
            def cursor_rows() -> Iterable[tuple[object, ...]]:
                while True:
                    fetched = cursor.fetchmany(max(batch_size * 4, 1000))
                    if not fetched:
                        return
                    yield from fetched

            for rows in _token_window_batches(cursor_rows(), batch_windows=batch_size):
                batch = _token_window_contexts_from_rows(rows)
                vectors, failures = embedder.encode_token_windows(batch)
                records = _embedding_records(
                    batch,
                    vectors,
                    failures,
                    model_name=model_name,
                    dimension=dimension,
                )
                embedded_count += len(records)
                if records:
                    output_path = os.path.join(
                        output_dir,
                        f"worker-{worker_index:03d}-batch-{batch_index:08d}.parquet",
                    )
                    pd.DataFrame.from_records(records).to_parquet(output_path, index=False)
                    result_queue.put(("file", len(records), output_path))
                    batch_index += 1
                progress_queue.put(len({context.window_id for context in batch}))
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
                occurrence_row_id,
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
            ON CONFLICT (occurrence_row_id) DO UPDATE SET
                lemma_id = excluded.lemma_id,
                document_id = excluded.document_id,
                timestamp = excluded.timestamp,
                model_name = excluded.model_name,
                dimension = excluded.dimension,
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
                occurrence_row_id,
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
            ON CONFLICT (occurrence_row_id) DO UPDATE SET
                lemma_id = excluded.lemma_id,
                document_id = excluded.document_id,
                timestamp = excluded.timestamp,
                model_name = excluded.model_name,
                dimension = excluded.dimension,
                vector = excluded.vector
            """,
            [parquet_path],
        )


def _create_embedding_staging_table(connection: duckdb.DuckDBPyConnection) -> None:
    connection.execute(f"DROP TABLE IF EXISTS {_EMBEDDING_STAGING_TABLE}")
    connection.execute(
        f"""
        CREATE TABLE {_EMBEDDING_STAGING_TABLE} (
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


def _replace_occurrence_embeddings(
    connection: duckdb.DuckDBPyConnection,
    *,
    expected_count: int,
    model_name: str,
    dimension: int,
    retain_existing: bool = False,
    cache_config: Mapping[str, Any] | None = None,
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
        if retain_existing:
            connection.execute(f"""
                DELETE FROM lemma_occurrence_embeddings
                WHERE occurrence_row_id IN (
                    SELECT occurrence_row_id FROM {_EMBEDDING_STAGING_TABLE}
                )
                   OR occurrence_row_id NOT IN (
                       SELECT occurrence_row_id FROM word_occurrences WHERE duplicate_of IS NULL
                   )
            """)
        else:
            connection.execute("DELETE FROM lemma_occurrence_embeddings")
        connection.execute(
            f"""
            INSERT INTO lemma_occurrence_embeddings
            SELECT * FROM {_EMBEDDING_STAGING_TABLE}
            """
        )
        if cache_config is not None:
            record_step_state(
                connection, step_name="occurrence-embedding-cache", config=cache_config
            )
    except Exception:
        connection.execute("ROLLBACK")
        raise
    connection.execute("COMMIT")


def _embedding_recipe_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Exclude device scheduling from settings that determine vector reuse."""
    return {key: value for key, value in config.items() if key != "embedding_devices"}


def _prepare_embedding_selection(
    connection: duckdb.DuckDBPyConnection,
    config: Mapping[str, Any],
    model_name: str,
    dimension: int,
    *,
    force: bool = False,
) -> bool:
    """Select only missing vectors when the full embedding recipe is unchanged."""
    previous = load_step_state(connection, step_name="occurrence-embedding-cache")
    previous_config = dict(previous.config) if previous is not None else None
    if previous_config is not None:
        # Older cache states included the GPU list. Ignore it during migration
        # too, so changing devices does not require a one-time full rebuild.
        previous_config["pipeline_config"] = _embedding_recipe_config(
            previous_config.get("pipeline_config", {})
        )
    retain = not force and previous_config is not None and previous_config == dict(config)
    connection.execute(
        """
        CREATE OR REPLACE TEMP TABLE _tracecc_embedding_selection AS
        SELECT o.occurrence_row_id FROM word_occurrences o
        LEFT JOIN lemma_occurrence_embeddings e USING (occurrence_row_id)
        WHERE o.duplicate_of IS NULL
          AND (NOT ? OR e.occurrence_row_id IS NULL OR e.model_name <> ? OR e.dimension <> ?)
    """,
        [retain, model_name, dimension],
    )
    return retain
