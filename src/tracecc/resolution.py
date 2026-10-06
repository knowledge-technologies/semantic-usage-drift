"""Report-time resolution of concepts over concept-free occurrences.

Word-form rules (single words, wildcards, multi-word allows and concept-less
denies) are evaluated top to bottom, last matching rule winning, once per
distinct matched form. Context rules (concept-scoped multi-word and document
denies) always exclude, wherever they appear in the file. Each concept is then
represented in every near-duplicate group by its earliest included member.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Sequence
from dataclasses import dataclass

import duckdb
import pandas as pd

from tracecc.db import invalidate_concept_occurrences
from tracecc.matcher import WORD_TOKEN_PATTERN, _matches, _parse_categories, _surface_target_regex
from tracecc.occurrences import (
    INDEX_STEP,
    INDEX_VERSION,
    _lemma,
    context_pattern,
    is_context_rule,
    scan_patterns,
)
from tracecc.pipeline_state import load_step_state, record_step_state
from tracecc.rules import TargetRule, TargetRuleSet, target_words
from tracecc.text import normalize_for_match_with_offsets

CONCEPT_OCCURRENCES = "concept_occurrences"
CONCEPT_RULES_STEP = "concept-rules"


class ResolutionError(ValueError):
    """Raised when rules need patterns that the index does not contain."""


@dataclass(frozen=True)
class _FormRule:
    rule: TargetRule
    regex: re.Pattern[str] | None
    word_like: bool


def _word_like(target: str) -> bool:
    words = target_words(target)
    return len(words) == 1 and (
        all(kind != "literal" or value.isalnum() for kind, value in words[0])
        or words[0] == [("literal", "_")]
    )


class FormEvaluator:
    """Map one matched form to the concepts its word-form rules select."""

    def __init__(self, rules: Sequence[TargetRule], *, language: str | None = None) -> None:
        self.language = language
        self._lemmas: dict[str, str] = {}
        self.rules = tuple(
            _FormRule(
                rule,
                re.compile(_surface_target_regex(rule.match_target))
                if rule.match_mode == "surface" and not (rule.concept_id is None and rule.is_glob)
                else None,
                _word_like(rule.match_target),
            )
            for rule in rules
            if not is_context_rule(rule)
        )

    def _lemma(self, text: str) -> str:
        lemma = self._lemmas.get(text)
        if lemma is None:
            lemma = self._lemmas[text] = _lemma(text, self.language)
        return lemma

    def concepts(self, text: str, hyphen_joined: bool) -> set[str]:
        normalized = normalize_for_match_with_offsets(text)[0].strip()
        is_token = WORD_TOKEN_PATTERN.fullmatch(text) is not None
        selected: set[str] = set()
        for item in self.rules:
            rule = item.rule
            if rule.match_mode == "lemma":
                # Lemma rules apply to every single-word span, whichever pattern found it.
                lemma = self._lemma(text) if is_token else None
                if not lemma or not _matches(rule.normalized_target, lemma):
                    continue
                emitted = rule.concept_id or lemma
            elif item.regex is None:
                # Concept-less wildcard: an open vocabulary over single tokens.
                value = text if rule.case_sensitive else normalized
                if not is_token or not value or not _matches(rule.match_target, value):
                    continue
                emitted = normalized
            else:
                if item.word_like and hyphen_joined:
                    continue
                value = text if rule.case_sensitive else normalized
                if item.regex.fullmatch(value) is None:
                    continue
                emitted = rule.concept_id or rule.literal_target
            if rule.action == "allow":
                selected.add(emitted)
            elif rule.concept_id is not None:
                selected.discard(rule.concept_id)
            elif rule.match_mode == "lemma":
                selected = {c for c in selected if not _matches(rule.normalized_target, c)}
            else:
                selected.clear()
        return selected


def indexed_pattern_keys(
    connection: duckdb.DuckDBPyConnection, *, language: str | None
) -> set[str]:
    stored = load_step_state(connection, step_name=INDEX_STEP)
    if stored is None:
        return set()
    if stored.config.get("settings") != {"language": language, "version": INDEX_VERSION}:
        return set()
    return set(stored.config.get("patterns", []))


def resolve_concepts(
    connection: duckdb.DuckDBPyConnection,
    rule_set: TargetRuleSet,
    *,
    language: str | None = None,
    restrict_to_categories: bool = False,
    concepts: Collection[str] | None = None,
    table: str = CONCEPT_OCCURRENCES,
) -> int:
    """Create a temporary table of (concept, occurrence) rows for the rules.

    Columns: concept_id, occurrence_id, document_id, timestamp, char_start,
    char_end, group_id and representative, which is true for the earliest
    included member of each (concept, near-duplicate group). Returns the row count.
    """
    needed = {pattern.key for pattern in scan_patterns(rule_set, language=language)}
    missing = needed - indexed_pattern_keys(connection, language=language)
    if missing:
        raise ResolutionError(
            f"{len(missing)} rule pattern(s) are not indexed; run occurrence indexing "
            "with these rules first"
        )

    evaluator = FormEvaluator(rule_set.rules, language=language)
    wanted = None if concepts is None else set(concepts)
    mapping: list[dict[str, object]] = []
    for text, lemma, hyphen_joined in connection.execute(
        "SELECT DISTINCT matched_text, lemma, hyphen_joined FROM occurrence_spans"
    ).fetchall():
        for concept in evaluator.concepts(str(text), bool(hyphen_joined)):
            if wanted is None or concept in wanted:
                mapping.append({
                    "matched_text": text,
                    "lemma": lemma,
                    "hyphen_joined": bool(hyphen_joined),
                    "concept_id": concept,
                })
    forms = pd.DataFrame.from_records(
        mapping, columns=["matched_text", "lemma", "hyphen_joined", "concept_id"]
    ).astype({"matched_text": object, "lemma": object, "concept_id": object})
    context_rules = pd.DataFrame.from_records(
        [
            {
                "pattern": context_pattern(rule, language=language).key,
                "concept_id": rule.concept_id,
                "whole_document": rule.deny_scope == "document",
            }
            for rule in rule_set.rules
            if is_context_rule(rule)
        ],
        columns=["pattern", "concept_id", "whole_document"],
    ).astype({"pattern": object, "concept_id": object})

    connection.register("_tracecc_form_concepts", forms)
    connection.register("_tracecc_context_rules", context_rules)
    try:
        connection.execute(
            """
            CREATE OR REPLACE TEMP TABLE _tracecc_candidates AS
            SELECT f.concept_id, o.occurrence_id, o.document_id, o.timestamp,
                   o.char_start, o.char_end, coalesce(o.group_id, o.occurrence_id) AS group_id
            FROM occurrence_spans o
            JOIN _tracecc_form_concepts f
              ON f.matched_text = o.matched_text
             AND f.lemma IS NOT DISTINCT FROM o.lemma
             AND f.hyphen_joined = o.hyphen_joined
            WHERE NOT EXISTS (
                SELECT 1
                FROM _tracecc_context_rules r
                JOIN context_matches m ON m.pattern = r.pattern
                WHERE r.concept_id = f.concept_id
                  AND m.document_id = o.document_id
                  AND (r.whole_document
                       OR (m.char_start <= o.char_start AND o.char_end <= m.char_end))
            )
            """
        )
    finally:
        connection.unregister("_tracecc_form_concepts")
        connection.unregister("_tracecc_context_rules")

    # A shorter variant inside a longer match of the same concept counts once.
    connection.execute(
        """
        CREATE OR REPLACE TEMP TABLE _tracecc_candidates AS
        SELECT c.* FROM _tracecc_candidates c
        WHERE NOT EXISTS (
            SELECT 1 FROM _tracecc_candidates outer_match
            WHERE outer_match.concept_id = c.concept_id
              AND outer_match.document_id = c.document_id
              AND outer_match.char_start <= c.char_start
              AND c.char_end <= outer_match.char_end
              AND (outer_match.char_start, outer_match.char_end)
                  <> (c.char_start, c.char_end)
        )
        """
    )

    if restrict_to_categories:
        labels = [
            {"document_id": str(document_id), "concept_id": label}
            for document_id, categories in connection.execute(
                """
                SELECT d.document_id, d.metadata->>'categories'
                FROM documents d
                WHERE d.document_id IN (SELECT DISTINCT document_id FROM _tracecc_candidates)
                """
            ).fetchall()
            for label in _parse_categories(categories)
        ]
        allowed = pd.DataFrame.from_records(labels, columns=["document_id", "concept_id"])
        allowed = allowed.astype(object)
        connection.register("_tracecc_category_labels", allowed)
        try:
            connection.execute(
                """
                CREATE OR REPLACE TEMP TABLE _tracecc_candidates AS
                SELECT c.* FROM _tracecc_candidates c
                SEMI JOIN _tracecc_category_labels l
                  ON l.document_id = c.document_id AND l.concept_id = c.concept_id
                """
            )
        finally:
            connection.unregister("_tracecc_category_labels")

    connection.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE {table} AS
        SELECT *,
               row_number() OVER (
                   PARTITION BY concept_id, group_id
                   ORDER BY timestamp, document_id, char_start, char_end, occurrence_id
               ) = 1 AS representative
        FROM _tracecc_candidates
        """
    )
    connection.execute("DROP TABLE _tracecc_candidates")
    return int(connection.execute(f"SELECT count(*) FROM {table}").fetchone()[0])


def store_concept_rules(
    connection: duckdb.DuckDBPyConnection,
    rule_set: TargetRuleSet,
    *,
    language: str | None = None,
    restrict_to_categories: bool = False,
) -> None:
    """Remember the rules reports and embedding use when none are given."""
    invalidate_concept_occurrences(connection)
    record_step_state(
        connection,
        step_name=CONCEPT_RULES_STEP,
        config={
            "rules": rule_set.as_config(),
            "language": language,
            "restrict_to_categories": restrict_to_categories,
        },
    )


def load_concept_rules(
    connection: duckdb.DuckDBPyConnection,
) -> tuple[TargetRuleSet, str | None, bool]:
    stored = load_step_state(connection, step_name=CONCEPT_RULES_STEP)
    if stored is None:
        raise ResolutionError("no concept rules are stored; run occurrence indexing first")
    config = stored.config
    return (
        TargetRuleSet.from_config(config["rules"]),
        config.get("language"),
        bool(config.get("restrict_to_categories", False)),
    )


def ensure_concept_occurrences(
    connection: duckdb.DuckDBPyConnection,
    *,
    rule_set: TargetRuleSet | None = None,
    restrict_to_categories: bool | None = None,
) -> int:
    """Resolve concepts once per connection, by default with the stored rules.

    Passing ``rule_set`` or ``restrict_to_categories`` always re-resolves.
    """
    exists = connection.execute(
        "SELECT count(*) FROM duckdb_tables() WHERE table_name = ? AND temporary",
        [CONCEPT_OCCURRENCES],
    ).fetchone()[0]
    if exists and rule_set is None and restrict_to_categories is None:
        return int(
            connection.execute(f"SELECT count(*) FROM {CONCEPT_OCCURRENCES}").fetchone()[0]
        )
    stored_rules, language, stored_restrict = load_concept_rules(connection)
    return resolve_concepts(
        connection,
        rule_set if rule_set is not None else stored_rules,
        language=language,
        restrict_to_categories=(
            stored_restrict if restrict_to_categories is None else restrict_to_categories
        ),
    )


def missing_representative_vectors(connection: duckdb.DuckDBPyConnection) -> dict[str, int]:
    """Count resolved representatives without a vector, per concept.

    Reports read representatives joined to their vectors, so a representative
    that was never embedded (for example after resolving with other rules than
    the embedding run used) would silently drop out of them.
    """
    rows = connection.execute(
        f"""
        SELECT c.concept_id, count(DISTINCT c.occurrence_id)
        FROM {CONCEPT_OCCURRENCES} c
        ANTI JOIN occurrence_embeddings e USING (occurrence_id)
        WHERE c.representative
        GROUP BY c.concept_id
        ORDER BY count(DISTINCT c.occurrence_id) DESC, c.concept_id
        """
    ).fetchall()
    return {str(concept): int(count) for concept, count in rows}
