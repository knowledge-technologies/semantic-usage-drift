"""Ordered target rules for mapping text spans to concept ids."""

from __future__ import annotations

import ast
import hashlib
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import dataclass
from fnmatch import fnmatchcase
from itertools import chain
from pathlib import Path
from typing import Literal, cast

import duckdb
from tqdm.auto import tqdm

from tracecc.db import deduplicate_documents
from tracecc.dedup import (
    create_occurrence_staging_table,
    reconcile_staged_occurrences,
    stage_occurrences,
)
from tracecc.occurrence_pipeline import ensure_lemmas
from tracecc.pipeline_state import record_step_state, step_state_status
from tracecc.progress import progress_iter
from tracecc.text import (
    TextSpan,
    normalize_for_match,
    normalize_for_match_with_offsets,
    normalized_span_to_source_span,
)

WORD_TOKEN_PATTERN = re.compile(r"\b[\w]+\b", re.UNICODE)
_WORKER_CONCEPT_REGEXES: dict[str, list[tuple[re.Pattern[str], bool]]] = {}
_WORKER_DENY_REGEXES: dict[str, list[tuple[re.Pattern[str], bool]]] = {}
_WORKER_DOCUMENT_DENY_REGEXES: dict[str, list[tuple[re.Pattern[str], bool]]] = {}
_WORKER_CONCEPT_IDS: dict[str, int] = {}
_WORKER_RESTRICT_TO_CATEGORIES = False

RuleAction = Literal["allow", "deny"]
MatchMode = Literal["surface", "lemma"]
DenyScope = Literal["span", "document"]


class TargetRuleError(ValueError):
    """Raised when target rules are invalid."""


@dataclass(frozen=True)
class TargetRule:
    """One ordered rule from a target rules file."""

    action: RuleAction
    raw_target: str
    normalized_target: str
    match_mode: MatchMode
    concept_id: str | None
    case_sensitive: bool
    deny_scope: DenyScope
    order: int
    source: str
    line_number: int

    @property
    def match_target(self) -> str:
        return self.raw_target if self.case_sensitive else self.normalized_target

    @property
    def is_glob(self) -> bool:
        return "*" in self.match_target

    @property
    def is_phrase(self) -> bool:
        target = self.match_target
        return len(target.split()) > 1 or not target.isalnum()

    def emitted_concept(self, *, surface: str, lemma: str) -> str:
        if self.concept_id is not None:
            return self.concept_id
        if self.match_mode == "lemma":
            return lemma
        return surface

    def as_config(self) -> dict[str, object]:
        return {
            "action": self.action,
            "raw_target": self.raw_target,
            "target": self.normalized_target,
            "match_mode": self.match_mode,
            "concept_id": self.concept_id,
            "case_sensitive": self.case_sensitive,
            "deny_scope": self.deny_scope,
            "order": self.order,
        }


@dataclass(frozen=True)
class TargetRuleSet:
    """Expanded target rules and content hashes for config tracking."""

    rules: tuple[TargetRule, ...]
    file_hashes: Mapping[str, str]

    def as_config(self) -> dict[str, object]:
        return {
            "rules": [rule.as_config() for rule in self.rules],
            "file_hashes": dict(sorted(self.file_hashes.items())),
        }


@dataclass(frozen=True)
class ResolvedOccurrence:
    """A span resolved to one canonical concept."""

    concept_id: str
    matched_term: str
    span: TextSpan
    match_mode: MatchMode
    order: int


def load_target_rules(path: Path) -> TargetRuleSet:
    """Load and expand target rules from a file."""
    builder = _RuleBuilder()
    builder.load(path.resolve())
    return TargetRuleSet(tuple(builder.rules), dict(builder.file_hashes))


def parse_rule_line(
    line: str,
    *,
    order: int,
    source: Path,
    line_number: int,
) -> TargetRule:
    """Parse one signed target rule line."""
    stripped = _strip_rule_comment(line)
    if not stripped:
        raise TargetRuleError("target rule must not be empty")
    sign = stripped[0]
    if sign not in {"+", "-"}:
        raise TargetRuleError(f"{source}:{line_number}: rule must start with + or -")
    body = stripped[1:].strip()
    if not body:
        raise TargetRuleError(f"{source}:{line_number}: target must not be empty")

    raw_target, options_text = _split_rule_options(body)
    if not raw_target:
        raise TargetRuleError(f"{source}:{line_number}: target must not be empty")
    match_mode: MatchMode = "surface"
    concept_id: str | None = None
    case_sensitive = False
    deny_scope: DenyScope = "span"
    for key, value in _parse_rule_options(
        options_text,
        source=source,
        line_number=line_number,
    ).items():
        if key == "match":
            if value not in {"surface", "lemma"}:
                raise TargetRuleError(
                    f"{source}:{line_number}: match must be surface or lemma"
                )
            match_mode = cast(MatchMode, value)
            continue
        if key == "case":
            if value not in {"sensitive", "insensitive"}:
                raise TargetRuleError(
                    f"{source}:{line_number}: case must be sensitive or insensitive"
                )
            case_sensitive = value == "sensitive"
            continue
        if key == "scope":
            if value not in {"span", "document"}:
                raise TargetRuleError(
                    f"{source}:{line_number}: scope must be span or document"
                )
            deny_scope = cast(DenyScope, value)
            continue
        if key == "concept":
            if not value:
                raise TargetRuleError(f"{source}:{line_number}: concept must not be empty")
            concept_id = value
            continue
        raise TargetRuleError(f"{source}:{line_number}: unknown option {key!r}")
    if case_sensitive and match_mode == "lemma":
        raise TargetRuleError(
            f"{source}:{line_number}: case=sensitive is only supported for surface rules"
        )
    if deny_scope == "document" and sign == "+":
        raise TargetRuleError(
            f"{source}:{line_number}: scope=document is only supported for deny rules"
        )
    if deny_scope == "document" and concept_id is None:
        raise TargetRuleError(
            f"{source}:{line_number}: scope=document requires concept=<id>"
        )

    normalized = normalize_for_match(raw_target).strip()
    if not normalized:
        raise TargetRuleError(f"{source}:{line_number}: target must not be empty")
    return TargetRule(
        action="allow" if sign == "+" else "deny",
        raw_target=raw_target,
        normalized_target=normalized,
        match_mode=match_mode,
        concept_id=concept_id,
        case_sensitive=case_sensitive,
        deny_scope=deny_scope,
        order=order,
        source=str(source),
        line_number=line_number,
    )


def _split_rule_options(body: str) -> tuple[str, str]:
    if ":" not in body:
        return body.strip(), ""
    target, options = body.split(":", 1)
    return target.strip(), options.strip()


def _parse_rule_options(
    options_text: str,
    *,
    source: Path,
    line_number: int,
) -> dict[str, str]:
    if not options_text:
        return {}
    options: dict[str, str] = {}
    for raw_option in options_text.split(","):
        option = raw_option.strip()
        if not option:
            continue
        if "=" not in option:
            raise TargetRuleError(
                f"{source}:{line_number}: rule options must use key=value syntax"
            )
        key, value = option.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key or not value:
            raise TargetRuleError(
                f"{source}:{line_number}: rule options must use key=value syntax"
            )
        if key in options:
            raise TargetRuleError(f"{source}:{line_number}: duplicate option {key!r}")
        options[key] = value
    return options


def _strip_rule_comment(line: str) -> str:
    return line.split("#", 1)[0].strip()


def target_rules_config(rule_set: TargetRuleSet) -> dict[str, object]:
    """Return stable target-rule config data."""
    return {
        **rule_set.as_config(),
        "occurrence_matching": "longest_variant_per_concept_v1",
    }


def resolve_text_occurrences(
    text: str,
    rule_set: TargetRuleSet,
    *,
    language: str | None = None,
) -> list[ResolvedOccurrence]:
    """Apply ordered target rules to one document text."""
    decisions: dict[tuple[str, int, int], ResolvedOccurrence] = {}
    tokens = _token_infos(text, language=language)
    for rule in rule_set.rules:
        if rule.match_mode == "lemma":
            _apply_token_rule(decisions, rule=rule, tokens=tokens, key_name="lemma")
            continue
        if rule.is_phrase and not rule.is_glob:
            _apply_phrase_rule(decisions, rule=rule, text=text)
            continue
        _apply_token_rule(decisions, rule=rule, tokens=tokens, key_name="surface")
    # Keep one occurrence when several variants of a concept cover the same
    # passage. Different concepts may still refer to overlapping source spans.
    retained: list[ResolvedOccurrence] = []
    furthest_end: dict[str, int] = {}
    for occurrence in sorted(
        decisions.values(),
        key=lambda item: (item.concept_id, item.span.start, -item.span.end),
    ):
        if occurrence.span.end <= furthest_end.get(occurrence.concept_id, -1):
            continue
        furthest_end[occurrence.concept_id] = occurrence.span.end
        retained.append(occurrence)
    return sorted(
        retained,
        key=lambda item: (item.span.start, item.span.end, item.concept_id),
    )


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
    """Reconcile indexed occurrences with a target rule set atomically."""
    deduplicate_documents(connection)
    connection.execute("BEGIN TRANSACTION")
    try:
        index_config = {
            "target_rules": target_rules_config(rule_set),
            "language": language,
            "document_sections": "body_only",
            "restrict_to_categories": restrict_to_categories,
        }
        if step_state_status(
            connection, step_name="target-occurrences", config=index_config
        ) != "current":
            connection.execute("UPDATE documents SET occurrences_indexed = false")
        create_occurrence_staging_table(connection)
        count = _materialize_target_rule_occurrences(
            connection,
            rule_set,
            language=language,
            chunk_size=chunk_size,
            index_workers=index_workers,
            restrict_to_categories=restrict_to_categories,
            show_progress=show_progress,
        )
        reconcile_staged_occurrences(connection)
        record_step_state(
            connection, step_name="target-occurrences", config=index_config
        )
    except Exception:
        connection.execute("ROLLBACK")
        raise
    connection.execute("COMMIT")
    return count


def _materialize_target_rule_occurrences(
    connection: duckdb.DuckDBPyConnection,
    rule_set: TargetRuleSet,
    *,
    language: str | None,
    chunk_size: int,
    index_workers: int,
    restrict_to_categories: bool,
    show_progress: bool,
) -> int:
    fast_index = _build_fast_surface_index(rule_set, language=language)
    if fast_index is not None:
        return _materialize_fast_surface_occurrences(
            connection,
            fast_index,
            chunk_size=chunk_size,
            index_workers=index_workers,
            restrict_to_categories=restrict_to_categories,
            show_progress=show_progress,
        )

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    total_documents = int(connection.execute(
        "SELECT count(*) FROM documents WHERE occurrences_indexed = false"
    ).fetchone()[0])
    if total_documents == 0:
        return 0

    connection.execute(
        """
        CREATE OR REPLACE TEMP TABLE _tracecc_index_ids AS
        SELECT row_number() OVER () AS rn, document_id
        FROM documents
        WHERE occurrences_indexed = false
        """
    )
    total = 0
    for start in progress_iter(
        range(0, total_documents, chunk_size),
        enabled=show_progress,
        total=(total_documents + chunk_size - 1) // chunk_size,
        desc="Indexing target rules",
        unit="batch",
    ):
        chunk = connection.execute(
            """
            SELECT d.document_id, d.timestamp, d.body, d.metadata->>'categories'
            FROM _tracecc_index_ids i
            JOIN documents d USING (document_id)
            WHERE i.rn > ? AND i.rn <= ?
            """,
            [start, start + chunk_size],
        ).fetchall()
        if not chunk:
            break
        resolved_chunk: list[tuple[str, object, list[ResolvedOccurrence]]] = []
        for document_id_value, timestamp, text_value, categories in chunk:
            selected = _parse_categories(categories) if restrict_to_categories else None
            occurrences = (
                resolve_text_occurrences(str(text_value), rule_set, language=language)
                if selected is None or selected
                else []
            )
            if selected is not None:
                occurrences = [item for item in occurrences if item.concept_id in selected]
            resolved_chunk.append((str(document_id_value), timestamp, occurrences))
        concepts = sorted({
            occurrence.concept_id
            for _, _, occurrences in resolved_chunk
            for occurrence in occurrences
        })
        concept_ids = ensure_lemmas(connection, concepts)
        records: list[dict[str, object]] = []
        for document_id, timestamp, occurrences in resolved_chunk:
            for occurrence in occurrences:
                lemma_id = concept_ids[occurrence.concept_id]
                records.append(
                    {
                        "lemma_id": lemma_id,
                        "document_id": document_id,
                        "char_start": occurrence.span.start,
                        "char_end": occurrence.span.end,
                        "timestamp": timestamp,
                    }
                )
        if records:
            total += stage_occurrences(connection, records)
    return total


@dataclass(frozen=True)
class _FastSurfacePattern:
    concept_regexes: Mapping[str, tuple[tuple[re.Pattern[str], bool], ...]]
    deny_regexes: Mapping[str, tuple[tuple[re.Pattern[str], bool], ...]]
    document_deny_regexes: Mapping[str, tuple[tuple[re.Pattern[str], bool], ...]]


def _build_fast_surface_index(
    rule_set: TargetRuleSet,
    *,
    language: str | None,
) -> _FastSurfacePattern | None:
    """Return a combined regex matcher for simple surface concept rules."""
    if language is not None:
        return None

    allow_rules: list[TargetRule] = []
    deny_rules: list[TargetRule] = []
    document_deny_rules: list[TargetRule] = []
    for index, rule in enumerate(rule_set.rules):
        if rule.action == "deny":
            if not (
                index == 0
                and rule.normalized_target == "*"
                and rule.match_mode == "surface"
                and rule.concept_id is None
            ):
                if (
                    rule.match_mode == "surface"
                    and rule.concept_id is not None
                    and not rule.is_glob
                ):
                    if rule.deny_scope == "document":
                        document_deny_rules.append(rule)
                    else:
                        deny_rules.append(rule)
                    continue
                return None
            continue
        if rule.match_mode != "surface" or rule.is_glob or rule.concept_id is None:
            return None
        allow_rules.append(rule)

    if not allow_rules:
        return None

    concept_parts: dict[str, dict[bool, list[str]]] = {}
    unique_rules = sorted(
        {
            (rule.match_target, rule.concept_id, rule.case_sensitive): rule
            for rule in allow_rules
        }.values(),
        key=lambda rule: (-len(rule.match_target), rule.match_target),
    )
    for rule in unique_rules:
        concept = rule.concept_id or rule.normalized_target
        concept_parts.setdefault(concept, {}).setdefault(rule.case_sensitive, []).append(
            _surface_target_regex(rule.match_target)
        )
    deny_parts: dict[str, list[tuple[str, bool]]] = {}
    for rule in deny_rules:
        concept = rule.concept_id
        if concept is None:
            continue
        deny_parts.setdefault(concept, []).append(
            (_surface_target_regex(rule.match_target), rule.case_sensitive)
        )
    document_deny_parts: dict[str, list[tuple[str, bool]]] = {}
    for rule in document_deny_rules:
        concept = rule.concept_id
        if concept is None:
            continue
        document_deny_parts.setdefault(concept, []).append(
            (_surface_target_regex(rule.match_target), rule.case_sensitive)
        )

    return _FastSurfacePattern(
        concept_regexes={
            concept: tuple(
                (re.compile("(?:" + "|".join(parts) + ")", re.UNICODE), case_sensitive)
                for case_sensitive, parts in groups.items()
            )
            for concept, groups in concept_parts.items()
        },
        deny_regexes={
            concept: tuple(
                (re.compile(pattern, re.UNICODE), case_sensitive)
                for pattern, case_sensitive in parts
            )
            for concept, parts in deny_parts.items()
        },
        document_deny_regexes={
            concept: tuple(
                (re.compile(pattern, re.UNICODE), case_sensitive)
                for pattern, case_sensitive in parts
            )
            for concept, parts in document_deny_parts.items()
        },
    )


def _surface_target_regex(normalized_target: str) -> str:
    if normalized_target.isalnum() or normalized_target == "_":
        # Consume the first literal before checking the preceding character so
        # Python's regex search can skip ahead to candidate starting letters.
        return (
            re.escape(normalized_target[0])
            + r"(?<![\w-].)"
            + re.escape(normalized_target[1:])
            + r"(?![\w-])"
        )
    if len(normalized_target.split()) > 1:
        escaped = r"\s+".join(re.escape(part) for part in normalized_target.split())
    else:
        escaped = re.escape(normalized_target)
    if normalized_target[0].isalnum() or normalized_target[0] == "_":
        escaped = escaped[0] + r"(?<!\w.)" + escaped[1:]
    return escaped + r"(?!\w)"


def _materialize_fast_surface_occurrences(
    connection: duckdb.DuckDBPyConnection,
    fast_index: _FastSurfacePattern,
    *,
    chunk_size: int,
    index_workers: int,
    restrict_to_categories: bool,
    show_progress: bool,
) -> int:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if index_workers <= 0:
        raise ValueError("index_workers must be positive")

    total_documents = int(connection.execute(
        "SELECT count(*) FROM documents WHERE occurrences_indexed = false"
    ).fetchone()[0])
    if total_documents == 0:
        return 0

    concept_ids = ensure_lemmas(connection, sorted(fast_index.concept_regexes))
    records: list[dict[str, object]] = []
    total_batches = (total_documents + chunk_size - 1) // chunk_size
    cursor = connection.execute(
        """
        SELECT document_id, timestamp, body, metadata->>'categories' AS categories
        FROM documents
        WHERE occurrences_indexed = false
        """
    )
    progress = (
        tqdm(
            total=total_batches,
            desc=f"Indexing target rules ({index_workers} processes)",
            unit="batch",
        )
        if show_progress
        else None
    )
    try:
        if index_workers == 1:
            for _batch_index in range(total_batches):
                chunk = cursor.fetchmany(chunk_size)
                if not chunk:
                    break
                records.extend(
                    _fast_surface_records_for_chunk(
                        chunk,
                        concept_regexes=fast_index.concept_regexes,
                        deny_regexes=fast_index.deny_regexes,
                        document_deny_regexes=fast_index.document_deny_regexes,
                        concept_ids=concept_ids,
                        restrict_to_categories=restrict_to_categories,
                    )
                )
                if progress is not None:
                    progress.update()
        else:
            pending: set[Future[list[dict[str, object]]]] = set()

            def consume(done: set[Future[list[dict[str, object]]]]) -> None:
                for future in done:
                    records.extend(future.result())
                    if progress is not None:
                        progress.update()

            with ProcessPoolExecutor(
                max_workers=index_workers,
                initializer=_init_fast_surface_worker,
                initargs=(
                    {
                        concept: tuple(
                            (regex.pattern, case_sensitive)
                            for regex, case_sensitive in patterns
                        )
                        for concept, patterns in fast_index.concept_regexes.items()
                    },
                    {
                        concept: tuple(
                            (regex.pattern, case_sensitive)
                            for regex, case_sensitive in patterns
                        )
                        for concept, patterns in fast_index.deny_regexes.items()
                    },
                    {
                        concept: tuple(
                            (regex.pattern, case_sensitive)
                            for regex, case_sensitive in patterns
                        )
                        for concept, patterns in fast_index.document_deny_regexes.items()
                    },
                    dict(concept_ids),
                    restrict_to_categories,
                ),
            ) as executor:
                for _batch_index in range(total_batches):
                    chunk = cursor.fetchmany(chunk_size)
                    if not chunk:
                        break
                    pending.add(executor.submit(_fast_surface_records_for_worker_chunk, chunk))
                    if len(pending) >= index_workers:
                        done, pending = wait(pending, return_when=FIRST_COMPLETED)
                        consume(done)
                while pending:
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    consume(done)
    finally:
        if progress is not None:
            progress.close()
    if not records:
        return 0
    return stage_occurrences(connection, records)


def _init_fast_surface_worker(
    concept_patterns: Mapping[str, Sequence[tuple[str, bool]]],
    deny_patterns: Mapping[str, Sequence[tuple[str, bool]]],
    document_deny_patterns: Mapping[str, Sequence[tuple[str, bool]]],
    concept_ids: Mapping[str, int],
    restrict_to_categories: bool,
) -> None:
    global _WORKER_CONCEPT_REGEXES
    global _WORKER_DENY_REGEXES
    global _WORKER_DOCUMENT_DENY_REGEXES
    global _WORKER_CONCEPT_IDS
    global _WORKER_RESTRICT_TO_CATEGORIES
    _WORKER_CONCEPT_REGEXES = {
        concept: [
            (re.compile(pattern, re.UNICODE), case_sensitive)
            for pattern, case_sensitive in patterns
        ]
        for concept, patterns in concept_patterns.items()
    }
    _WORKER_DENY_REGEXES = {
        concept: [
            (re.compile(pattern, re.UNICODE), case_sensitive)
            for pattern, case_sensitive in patterns
        ]
        for concept, patterns in deny_patterns.items()
    }
    _WORKER_DOCUMENT_DENY_REGEXES = {
        concept: [
            (re.compile(pattern, re.UNICODE), case_sensitive)
            for pattern, case_sensitive in patterns
        ]
        for concept, patterns in document_deny_patterns.items()
    }
    _WORKER_CONCEPT_IDS = dict(concept_ids)
    _WORKER_RESTRICT_TO_CATEGORIES = restrict_to_categories


def _fast_surface_records_for_worker_chunk(
    chunk: Sequence[tuple[object, object, object, object]],
) -> list[dict[str, object]]:
    return _fast_surface_records_for_chunk(
        chunk,
        concept_regexes=_WORKER_CONCEPT_REGEXES,
        deny_regexes=_WORKER_DENY_REGEXES,
        document_deny_regexes=_WORKER_DOCUMENT_DENY_REGEXES,
        concept_ids=_WORKER_CONCEPT_IDS,
        restrict_to_categories=_WORKER_RESTRICT_TO_CATEGORIES,
    )


def _fast_surface_records_for_chunk(
    chunk: Sequence[tuple[object, object, object, object]],
    *,
    concept_regexes: Mapping[str, Sequence[tuple[re.Pattern[str], bool]]],
    deny_regexes: Mapping[str, Sequence[tuple[re.Pattern[str], bool]]],
    document_deny_regexes: Mapping[str, Sequence[tuple[re.Pattern[str], bool]]],
    concept_ids: Mapping[str, int],
    restrict_to_categories: bool = False,
) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for document_id_value, timestamp, text_value, categories_value in chunk:
        document_id = str(document_id_value)
        source_text = str(text_value)
        normalized_text: str | None = None
        source_offsets: Sequence[int] = range(len(source_text))

        def matching_text(case_sensitive: bool, source: str = source_text) -> str:
            nonlocal normalized_text, source_offsets
            if case_sensitive:
                return source
            if normalized_text is None:
                normalized_text, source_offsets = normalize_for_match_with_offsets(source)
            return normalized_text

        seen_spans: set[tuple[str, int, int]] = set()
        concepts = (
            _concepts_for_categories(categories_value, concepts=concept_regexes.keys())
            if restrict_to_categories
            else concept_regexes.keys()
        )
        for concept_id in concepts:
            matches = (
                (match, case_sensitive)
                for regex, case_sensitive in concept_regexes[concept_id]
                for match in regex.finditer(matching_text(case_sensitive))
            )
            first_match = next(matches, None)
            if first_match is None:
                continue

            document_denies = document_deny_regexes.get(concept_id, ())
            if document_denies:
                deny_text = matching_text(all(sensitive for _, sensitive in document_denies))
                if _fast_surface_document_denied(source_text, deny_text, document_denies):
                    continue
            span_denies = deny_regexes.get(concept_id, ())
            denied_spans: list[TextSpan] = []
            if span_denies:
                deny_text = matching_text(all(sensitive for _, sensitive in span_denies))
                denied_spans = _fast_surface_denied_spans(
                    source_text, deny_text, source_offsets, span_denies
                )

            spans: list[TextSpan] = []
            for match, case_sensitive in chain((first_match,), matches):
                span = (
                    TextSpan(match.start(), match.end())
                    if case_sensitive
                    else normalized_span_to_source_span(
                        source_offsets,
                        match.start(),
                        match.end(),
                    )
                )
                if _span_inside_any(span, denied_spans):
                    continue
                key = (concept_id, span.start, span.end)
                if key in seen_spans:
                    continue
                seen_spans.add(key)
                spans.append(span)

            if len(concept_regexes[concept_id]) > 1:
                # Case-sensitive and normalized alternatives search different
                # strings. Remove contained spans across those two searches.
                furthest_end = -1
                retained_spans: list[TextSpan] = []
                for span in sorted(spans, key=lambda span: (span.start, -span.end)):
                    if span.end > furthest_end:
                        retained_spans.append(span)
                        furthest_end = span.end
                spans = retained_spans
            for span in spans:
                lemma_id = concept_ids[concept_id]
                records.append(
                    {
                        "lemma_id": lemma_id,
                        "document_id": document_id,
                        "char_start": span.start,
                        "char_end": span.end,
                        "timestamp": timestamp,
                    }
                )
    return records


def _fast_surface_denied_spans(
    source_text: str,
    normalized_text: str,
    source_offsets: Sequence[int],
    patterns: Sequence[tuple[re.Pattern[str], bool]],
) -> list[TextSpan]:
    spans: list[TextSpan] = []
    for regex, case_sensitive in patterns:
        match_text = source_text if case_sensitive else normalized_text
        for match in regex.finditer(match_text):
            spans.append(
                TextSpan(match.start(), match.end())
                if case_sensitive
                else normalized_span_to_source_span(
                    source_offsets,
                    match.start(),
                    match.end(),
                )
            )
    return spans


def _fast_surface_document_denied(
    source_text: str,
    normalized_text: str,
    patterns: Sequence[tuple[re.Pattern[str], bool]],
) -> bool:
    for regex, case_sensitive in patterns:
        match_text = source_text if case_sensitive else normalized_text
        if regex.search(match_text) is not None:
            return True
    return False


def _span_inside_any(span: TextSpan, containers: Sequence[TextSpan]) -> bool:
    return any(
        container.start <= span.start and span.end <= container.end
        for container in containers
    )


def _concepts_for_categories(
    categories: object,
    *,
    concepts: Iterable[str],
) -> list[str]:
    selected = _parse_categories(categories)
    return [concept for concept in concepts if concept in selected]


def _parse_categories(categories: object) -> set[str]:
    """Read native, JSON, or Python-literal lists of exact category labels."""
    if categories is None:
        return set()
    if isinstance(categories, str):
        if not categories.strip():
            return set()
        try:
            categories = json.loads(categories)
        except json.JSONDecodeError:
            try:
                categories = ast.literal_eval(categories)
            except (ValueError, SyntaxError) as exc:
                raise TargetRuleError("categories must be a list of strings") from exc
    if not isinstance(categories, list) or any(not isinstance(item, str) for item in categories):
        raise TargetRuleError("categories must be a list of strings")
    return set(categories)


def rules_from_lines(lines: Sequence[str]) -> TargetRuleSet:
    """Build target rules from in-memory lines for tests and generated rules."""
    builder = _RuleBuilder()
    source = Path("<memory>")
    for line_number, line in enumerate(lines, start=1):
        stripped = _strip_rule_comment(line)
        if not stripped:
            continue
        if stripped[1:].lstrip().startswith("@"):
            raise TargetRuleError("in-memory rules do not support includes")
        builder.rules.append(
            parse_rule_line(
                stripped,
                order=len(builder.rules),
                source=source,
                line_number=line_number,
            )
        )
    return TargetRuleSet(tuple(builder.rules), {})


class _RuleBuilder:
    def __init__(self) -> None:
        self.rules: list[TargetRule] = []
        self.file_hashes: dict[str, str] = {}
        self._loading: set[Path] = set()

    def load(self, path: Path) -> None:
        if path in self._loading:
            raise TargetRuleError(f"Include cycle detected for {path}")
        if not path.exists():
            raise TargetRuleError(f"Target rules file does not exist: {path}")
        self._loading.add(path)
        self.file_hashes[str(path)] = _file_digest(path)
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
            for line_number, raw_line in enumerate(lines, start=1):
                stripped = _strip_rule_comment(raw_line)
                if not stripped:
                    continue
                if (
                    len(stripped) >= 2
                    and stripped[0] in {"+", "-"}
                    and stripped[1:].lstrip().startswith("@")
                ):
                    self._expand_include(stripped, source=path, line_number=line_number)
                    continue
                self.rules.append(
                    parse_rule_line(
                        stripped,
                        order=len(self.rules),
                        source=path,
                        line_number=line_number,
                    )
                )
        finally:
            self._loading.remove(path)

    def _expand_include(self, line: str, *, source: Path, line_number: int) -> None:
        sign = line[0]
        body = line[1:].strip()
        include_body = body[1:]
        parts = include_body.split(":")
        include_path = (source.parent / parts[0].strip()).resolve()
        if not include_path.exists():
            raise TargetRuleError(
                f"{source}:{line_number}: include file does not exist: {include_path}"
            )
        if include_path in self._loading:
            raise TargetRuleError(f"Include cycle detected for {include_path}")
        suffix = "".join(f":{part}" for part in parts[1:])
        self._loading.add(include_path)
        self.file_hashes[str(include_path)] = _file_digest(include_path)
        try:
            for child_line_number, raw_child in enumerate(
                include_path.read_text(encoding="utf-8").splitlines(),
                start=1,
            ):
                child = _strip_rule_comment(raw_child)
                if not child:
                    continue
                if child[0] in {"+", "-"}:
                    raise TargetRuleError(
                        f"{include_path}:{child_line_number}: "
                        "included files must contain plain targets"
                    )
                if child.startswith("@"):
                    raise TargetRuleError(
                        f"{include_path}:{child_line_number}: "
                        "nested includes are not supported in plain target files"
                    )
                self.rules.append(
                    parse_rule_line(
                        f"{sign}{child}{suffix}",
                        order=len(self.rules),
                        source=include_path,
                        line_number=child_line_number,
                    )
                )
        finally:
            self._loading.remove(include_path)


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _token_infos(text: str, *, language: str | None) -> list[dict[str, object]]:
    return [
        {
            "surface": normalize_for_match(match.group()).strip(),
            "lemma": _lemma(match.group(), language=language),
            "span": TextSpan(match.start(), match.end()),
            "matched_term": match.group(),
            "hyphen_joined": (
                (match.start() > 0 and text[match.start() - 1] == "-")
                or (match.end() < len(text) and text[match.end()] == "-")
            ),
        }
        for match in WORD_TOKEN_PATTERN.finditer(text)
    ]


def _lemma(token: str, *, language: str | None) -> str:
    if language == "sl":
        from tracecc.occurrence_pipeline import slovene_lemma

        return slovene_lemma(token)
    return normalize_for_match(token).strip()


def _apply_token_rule(
    decisions: dict[tuple[str, int, int], ResolvedOccurrence],
    *,
    rule: TargetRule,
    tokens: Sequence[Mapping[str, object]],
    key_name: Literal["surface", "lemma"],
) -> None:
    for token in tokens:
        key_value = (
            str(token["matched_term"])
            if rule.case_sensitive and key_name == "surface"
            else str(token[key_name])
        )
        if not key_value:
            continue
        if (
            key_name == "surface"
            and not rule.is_glob
            and (rule.match_target.isalnum() or rule.match_target == "_")
            and bool(token.get("hyphen_joined"))
        ):
            continue
        if not _matches(rule.match_target, key_value):
            continue
        span = cast(TextSpan, token["span"])
        concept = rule.emitted_concept(
            surface=str(token["surface"]),
            lemma=str(token["lemma"]),
        )
        if rule.action == "allow":
            decisions[(concept, span.start, span.end)] = ResolvedOccurrence(
                concept_id=concept,
                matched_term=str(token["matched_term"]),
                span=span,
                match_mode=rule.match_mode,
                order=rule.order,
            )
        else:
            if rule.deny_scope == "document":
                _deny_concept_decisions(decisions, concept_id=rule.concept_id)
            else:
                _deny_matching_decisions(
                    decisions,
                    rule=rule,
                    span=span,
                    concept_id=rule.concept_id,
                )


def _apply_phrase_rule(
    decisions: dict[tuple[str, int, int], ResolvedOccurrence],
    *,
    rule: TargetRule,
    text: str,
) -> None:
    for span in _iter_phrase_spans(
        text,
        rule.match_target,
        case_sensitive=rule.case_sensitive,
    ):
        concept = rule.concept_id or rule.normalized_target
        if rule.action == "allow":
            decisions[(concept, span.start, span.end)] = ResolvedOccurrence(
                concept_id=concept,
                matched_term=text[span.start : span.end],
                span=span,
                match_mode=rule.match_mode,
                order=rule.order,
            )
        else:
            if rule.deny_scope == "document":
                _deny_concept_decisions(decisions, concept_id=rule.concept_id)
            else:
                _deny_matching_decisions(
                    decisions,
                    rule=rule,
                    span=span,
                    concept_id=rule.concept_id,
                )


def _deny_concept_decisions(
    decisions: dict[tuple[str, int, int], ResolvedOccurrence],
    *,
    concept_id: str | None,
) -> None:
    if concept_id is None:
        return
    for key, occurrence in list(decisions.items()):
        if occurrence.concept_id == concept_id:
            del decisions[key]


def _deny_matching_decisions(
    decisions: dict[tuple[str, int, int], ResolvedOccurrence],
    *,
    rule: TargetRule,
    span: TextSpan,
    concept_id: str | None,
) -> None:
    for key, occurrence in list(decisions.items()):
        if concept_id is not None and occurrence.concept_id != concept_id:
            continue
        if occurrence.span.start < span.start or occurrence.span.end > span.end:
            continue
        if concept_id is None and rule.match_mode == "surface":
            value = (
                occurrence.matched_term
                if rule.case_sensitive
                else normalize_for_match(occurrence.matched_term).strip()
            )
            if not _matches(rule.match_target, value):
                continue
        if (
            concept_id is None
            and rule.match_mode == "lemma"
            and not _matches(rule.normalized_target, occurrence.concept_id)
        ):
            continue
        del decisions[key]


def _matches(pattern: str, value: str) -> bool:
    return fnmatchcase(value, pattern) if "*" in pattern else value == pattern


def _iter_phrase_spans(
    text: str,
    target: str,
    *,
    case_sensitive: bool = False,
) -> Iterable[TextSpan]:
    escaped_parts = [re.escape(part) for part in target.split()]
    if not escaped_parts:
        return []
    escaped = r"\s+".join(escaped_parts)
    if target[0].isalnum() or target[0] == "_":
        escaped = escaped[0] + r"(?<!\w.)" + escaped[1:]
    pattern = re.compile(escaped + r"(?!\w)")
    if case_sensitive:
        return [TextSpan(match.start(), match.end()) for match in pattern.finditer(text)]
    normalized_text, source_offsets = normalize_for_match_with_offsets(text)
    return [
        normalized_span_to_source_span(source_offsets, match.start(), match.end())
        for match in pattern.finditer(normalized_text)
    ]
