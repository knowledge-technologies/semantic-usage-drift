"""Transactional, incremental occurrence indexing and worker orchestration."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass

import duckdb

from tracecc.db import deduplicate_documents
from tracecc.dedup import (
    create_occurrence_staging_table,
    reconcile_staged_occurrences,
    stage_occurrences,
)
from tracecc.matcher import CompiledMatcher, compile_matcher
from tracecc.pipeline_state import load_step_state, record_step_state
from tracecc.progress import progress_iter
from tracecc.rules import TargetRuleSet, concept_rule_hashes, target_rules_config
from tracecc.vocabulary import ensure_concepts

_WORKER_MATCHER: CompiledMatcher | None = None


def _init_matcher_worker(matcher: CompiledMatcher) -> None:
    global _WORKER_MATCHER
    _WORKER_MATCHER = matcher


def _resolve_chunk(
    matcher: CompiledMatcher,
    chunk: Sequence[tuple[object, ...]],
    changed: set[str],
    restrict_to_categories: bool,
) -> list[tuple[str, object, str, int, int]]:
    records = []
    for document_id, timestamp, body, categories, dirty in chunk:
        for item in matcher.resolve(
            str(body),
            categories=categories,
            restrict_to_categories=restrict_to_categories,
            concepts=None if dirty else changed,
        ):
            records.append(
                (str(document_id), timestamp, item.concept_id, item.span.start, item.span.end)
            )
    return records


def _resolve_worker_chunk(chunk, changed, restrict_to_categories):
    if _WORKER_MATCHER is None:
        raise RuntimeError("matcher worker was not initialized")
    return _resolve_chunk(_WORKER_MATCHER, chunk, changed, restrict_to_categories)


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


def materialize_target_rule_occurrences(
    connection: duckdb.DuckDBPyConnection,
    rule_set: TargetRuleSet,
    *,
    language: str | None = None,
    chunk_size: int = 10000,
    index_workers: int = 1,
    restrict_to_categories: bool = False,
    show_progress: bool = False,
) -> int:
    """Reconcile changed concepts and new documents atomically.

    Indexing never deletes documents. Exact article deduplication is an explicit
    pipeline step. Occurrence context deduplication remains part of reconciliation.
    """
    if chunk_size <= 0 or index_workers <= 0:
        raise ValueError("chunk_size and index_workers must be positive")
    settings = {
        "language": language,
        "document_sections": "body_only",
        "restrict_to_categories": restrict_to_categories,
    }
    hashes = concept_rule_hashes(rule_set)
    config = {
        "target_rules": target_rules_config(rule_set),
        "settings": settings,
        "concept_hashes": hashes,
    }
    stored = load_step_state(connection, step_name="target-occurrences")
    previous = stored.config if stored else {}
    previous_hashes = previous.get("concept_hashes")
    full_rebuild = (
        previous.get("settings") != settings
        or not isinstance(previous_hashes, dict)
        or hashes is None
    ) and previous != config
    changed = (
        set(hashes or {}) | set(previous_hashes or {})
        if full_rebuild
        else {
            name
            for name in set(hashes or {}) | set(previous_hashes or {})
            if (hashes or {}).get(name) != (previous_hashes or {}).get(name)
        }
    )
    matcher = compile_matcher(rule_set, language=language)
    connection.execute("BEGIN TRANSACTION")
    try:
        if full_rebuild:
            connection.execute("UPDATE documents SET occurrences_indexed = false")
        concept_ids = ensure_concepts(connection, sorted(changed))
        replace_ids = [concept_ids[name] for name in sorted(changed)]
        create_occurrence_staging_table(connection)
        connection.execute(
            """
            CREATE OR REPLACE TEMP TABLE _tracecc_index_ids AS
            SELECT row_number() OVER (ORDER BY document_id) AS rn, document_id
            FROM documents WHERE occurrences_indexed = false OR ?
        """,
            [bool(changed)],
        )
        count = int(connection.execute("SELECT count(*) FROM _tracecc_index_ids").fetchone()[0])
        total = 0

        def consume(records) -> None:
            nonlocal total
            missing = sorted({row[2] for row in records} - concept_ids.keys())
            concept_ids.update(ensure_concepts(connection, missing))
            total += stage_occurrences(
                connection,
                [
                    {
                        "document_id": doc,
                        "timestamp": timestamp,
                        "lemma_id": concept_ids[concept],
                        "char_start": start,
                        "char_end": end,
                    }
                    for doc, timestamp, concept, start, end in records
                ],
            )

        def chunks():
            for start in progress_iter(
                range(0, count, chunk_size),
                enabled=show_progress,
                desc="Indexing target rules",
                unit="batch",
            ):
                yield connection.execute(
                    """
                    SELECT d.document_id, d.timestamp, d.body, d.metadata->>'categories',
                           NOT d.occurrences_indexed AS dirty
                    FROM _tracecc_index_ids i JOIN documents d USING (document_id)
                    WHERE i.rn > ? AND i.rn <= ? ORDER BY i.rn
                """,
                    [start, start + chunk_size],
                ).fetchall()

        if index_workers == 1:
            for chunk in chunks():
                consume(_resolve_chunk(matcher, chunk, changed, restrict_to_categories))
        else:
            pending = set()
            with ProcessPoolExecutor(
                max_workers=index_workers, initializer=_init_matcher_worker, initargs=(matcher,)
            ) as executor:
                for chunk in chunks():
                    pending.add(
                        executor.submit(
                            _resolve_worker_chunk, chunk, changed, restrict_to_categories
                        )
                    )
                    if len(pending) >= index_workers:
                        done, pending = wait(pending, return_when=FIRST_COMPLETED)
                        for future in done:
                            consume(future.result())
                while pending:
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        consume(future.result())
        reconcile_staged_occurrences(connection, replace_concept_ids=replace_ids)
        record_step_state(connection, step_name="target-occurrences", config=config)
        connection.execute("DROP TABLE _tracecc_index_ids")
    except Exception:
        connection.execute("ROLLBACK")
        raise
    connection.execute("COMMIT")
    return total
