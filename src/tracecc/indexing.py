"""Occurrence indexing workflow shared by the pipelines."""

from __future__ import annotations

from dataclasses import dataclass

import duckdb

from tracecc.db import deduplicate_documents
from tracecc.occurrences import index_occurrences
from tracecc.resolution import store_concept_rules
from tracecc.rules import TargetRuleSet


@dataclass(frozen=True)
class OccurrenceIndexingResult:
    removed_documents: int
    indexed_occurrences: int


def run_occurrence_indexing_pipeline(
    connection: duckdb.DuckDBPyConnection,
    rule_set: TargetRuleSet,
    *,
    language: str | None = None,
    chunk_size: int = 2000,
    index_workers: int = 1,
    restrict_to_categories: bool = False,
    show_progress: bool = False,
) -> OccurrenceIndexingResult:
    """Delete exact duplicate documents, index occurrences and store the rules.

    Each step commits independently. The stored rules and category setting are
    what reports and embedding resolve concepts with unless told otherwise.
    """
    if chunk_size <= 0 or index_workers <= 0:
        raise ValueError("chunk_size and index_workers must be positive")
    removed = deduplicate_documents(connection)
    result = index_occurrences(
        connection,
        rule_set,
        language=language,
        chunk_size=chunk_size,
        index_workers=index_workers,
        show_progress=show_progress,
    )
    store_concept_rules(
        connection,
        rule_set,
        language=language,
        restrict_to_categories=restrict_to_categories,
    )
    return OccurrenceIndexingResult(removed, result.new_occurrences)
