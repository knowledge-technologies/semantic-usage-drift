"""Report-time resolution of concepts over concept-free occurrences.

Word-form rules (single words, wildcards, multi-word allows and concept-less
denies) are evaluated top to bottom, last matching rule winning, once per
distinct matched form. A word-form rule with ``context=`` applies only to
occurrences with one of its context words within ``window`` words, in the same
sentence, so forms it matches are evaluated per occurrence. Context rules
(concept-scoped multi-word and document denies) always exclude, wherever they
appear in the file. Each concept is then represented in every near-duplicate
group by its earliest included member.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Sequence
from dataclasses import dataclass

import duckdb
import pandas as pd

from tracecc.db import invalidate_concept_occurrences, one_row
from tracecc.dedup import ensure_grouped
from tracecc.matcher import WORD_TOKEN_PATTERN, _matches, _surface_target_regex
from tracecc.occurrences import (
    INDEX_STEP,
    INDEX_VERSION,
    _lemma,
    context_pattern,
    context_word_patterns,
    is_context_rule,
    scan_patterns,
)
from tracecc.pipeline_state import load_step_state, record_step_state
from tracecc.rules import TargetRule, TargetRuleSet, target_words
from tracecc.text import has_sentence_break, normalize_for_match_with_offsets

CONCEPT_OCCURRENCES = "concept_occurrences"
CONCEPT_MEMBERS = "concept_members"
CONCEPT_RULES_STEP = "concept-rules"
# Characters per word allowed between an occurrence and a context word before
# the words are counted; it only bounds the work.
_CONTEXT_CHARS_PER_WORD = 100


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
    """Map one matched form to the concepts its word-form rules select.

    Rules with ``context=`` apply only where their context holds: ``active``
    lists the indexes (into ``rules``) of those whose context holds for one
    occurrence, and ``conditional`` lists the ones that match a form at all.
    """

    def __init__(self, rules: Sequence[TargetRule], *, language: str | None = None) -> None:
        self.language = language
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

    def _emitted(
        self, item: _FormRule, text: str, normalized: str, lemma: str | None,
        is_token: bool, hyphen_joined: bool,
    ) -> str | None:
        """The concept a rule emits for a form, or None when it does not match."""
        rule = item.rule
        if rule.match_mode == "lemma":
            # Lemma rules apply to every single-word span, whichever pattern
            # found it; only lemma patterns store the lemma while indexing.
            if not lemma or not _matches(rule.normalized_target, lemma):
                return None
            return rule.concept_id or lemma
        if item.regex is None:
            # Concept-less wildcard: an open vocabulary over single tokens.
            value = text if rule.case_sensitive else normalized
            if not is_token or not value or not _matches(rule.match_target, value):
                return None
            return normalized
        if item.word_like and hyphen_joined:
            return None
        value = text if rule.case_sensitive else normalized
        if item.regex.fullmatch(value) is None:
            return None
        return rule.concept_id or rule.literal_target

    def _form(self, text: str, lemma: str | None) -> tuple[str, str | None, bool]:
        normalized = normalize_for_match_with_offsets(text)[0].strip()
        is_token = WORD_TOKEN_PATTERN.fullmatch(text) is not None
        if lemma is None and is_token and any(
            item.rule.match_mode == "lemma" for item in self.rules
        ):
            lemma = _lemma(text, self.language)
        return normalized, lemma, is_token

    def conditional(self, text: str, lemma: str | None, hyphen_joined: bool) -> tuple[int, ...]:
        """Indexes of the ``context=`` rules that match this form."""
        normalized, lemma, is_token = self._form(text, lemma)
        return tuple(
            index for index, item in enumerate(self.rules)
            if item.rule.context
            and self._emitted(item, text, normalized, lemma, is_token, hyphen_joined) is not None
        )

    def concepts(
        self, text: str, lemma: str | None, hyphen_joined: bool,
        active: Collection[int] = (),
    ) -> set[str]:
        normalized, lemma, is_token = self._form(text, lemma)
        selected: set[str] = set()
        for index, item in enumerate(self.rules):
            rule = item.rule
            if rule.context and index not in active:
                continue
            emitted = self._emitted(item, text, normalized, lemma, is_token, hyphen_joined)
            if emitted is None:
                continue
            if rule.action == "allow":
                selected.add(emitted)
            elif rule.concept_id is not None:
                selected.discard(rule.concept_id)
            elif rule.match_mode == "lemma":
                selected = {c for c in selected if not _matches(rule.normalized_target, c)}
            else:
                selected.clear()
        return selected

    def admitting_rule(
        self, text: str, lemma: str | None, hyphen_joined: bool, concept: str,
    ) -> TargetRule | None:
        """The last allow rule that puts this form in ``concept``.

        Rules with ``context=`` count only when no other allow rule matches,
        since whether their context held is known per occurrence.
        """
        normalized, lemma, is_token = self._form(text, lemma)
        plain = conditional = None
        for item in self.rules:
            if item.rule.action != "allow":
                continue
            emitted = self._emitted(item, text, normalized, lemma, is_token, hyphen_joined)
            if emitted != concept:
                continue
            if item.rule.context:
                conditional = item.rule
            else:
                plain = item.rule
        return plain or conditional


def _within_window(stretch: str, earlier: int, window: int) -> bool:
    """Whether the later of two spans is within ``window`` words of the earlier, in one sentence.

    ``stretch`` runs from the start of the earlier span to the first character
    of the later one, so that a sentence end before the later span is seen;
    ``earlier`` is the earlier span's length. Only punctuation between the
    spans can end a sentence.
    """
    gap = stretch[earlier:-1]
    # Punctuation inside either span is part of a matched word ("Rus."), not a
    # sentence end; the spans still show the word before a dot and the letter after.
    return (
        len(WORD_TOKEN_PATTERN.findall(gap)) < window
        and not has_sentence_break(stretch, earlier, len(stretch) - 1)
    )


def _conditional_concepts(
    connection: duckdb.DuckDBPyConnection,
    evaluator: FormEvaluator,
    forms: dict[tuple[str, str | None, bool], tuple[int, ...]],
    *,
    language: str | None,
    wanted: set[str] | None,
) -> pd.DataFrame:
    """(occurrence_id, concept_id) rows for forms that ``context=`` rules match."""
    columns = ["occurrence_id", "concept_id"]
    if not forms:
        return pd.DataFrame(columns=columns).astype(object)
    keys = list(forms)
    form_frame = pd.DataFrame.from_records(
        [
            {"form_id": index, "matched_text": text, "lemma": lemma, "hyphen_joined": hyphen}
            for index, (text, lemma, hyphen) in enumerate(keys)
        ],
        columns=["form_id", "matched_text", "lemma", "hyphen_joined"],
    ).astype({"matched_text": object, "lemma": object})
    checks = pd.DataFrame.from_records(
        [
            {
                "form_id": form_id,
                "rule_index": index,
                "pattern": pattern.key,
                "max_chars": evaluator.rules[index].rule.window * _CONTEXT_CHARS_PER_WORD,
            }
            for form_id, key in enumerate(keys)
            for index in forms[key]
            for pattern in context_word_patterns(evaluator.rules[index].rule, language=language)
        ],
        columns=["form_id", "rule_index", "pattern", "max_chars"],
    ).astype({"pattern": object})
    connection.register("_tracecc_conditional_forms", form_frame)
    connection.register("_tracecc_context_checks", checks)
    try:
        occurrences = connection.execute(
            """
            SELECT o.occurrence_id, f.form_id
            FROM occurrence_spans o
            JOIN _tracecc_conditional_forms f
              ON f.matched_text = o.matched_text
             AND f.lemma IS NOT DISTINCT FROM o.lemma
             AND f.hyphen_joined = o.hyphen_joined
            """
        ).fetchall()
        # From the earlier to the start of the later of each occurrence and each
        # nearby context word outside it.
        gaps = connection.execute(
            """
            SELECT o.occurrence_id, c.rule_index,
                   substring(d.body, least(o.char_start, m.char_start) + 1,
                             greatest(o.char_start, m.char_start)
                             - least(o.char_start, m.char_start) + 1) AS stretch,
                   least(o.char_end, m.char_end) - least(o.char_start, m.char_start)
                       AS earlier
            FROM occurrence_spans o
            JOIN _tracecc_conditional_forms f
              ON f.matched_text = o.matched_text
             AND f.lemma IS NOT DISTINCT FROM o.lemma
             AND f.hyphen_joined = o.hyphen_joined
            JOIN _tracecc_context_checks c ON c.form_id = f.form_id
            JOIN context_matches m
              ON m.pattern = c.pattern AND m.document_id = o.document_id
            JOIN documents d ON d.document_id = o.document_id
            WHERE (m.char_end <= o.char_start OR o.char_end <= m.char_start)
              AND greatest(o.char_start, m.char_start) - least(o.char_end, m.char_end)
                  <= c.max_chars
            """
        ).fetchall()
    finally:
        connection.unregister("_tracecc_conditional_forms")
        connection.unregister("_tracecc_context_checks")

    active: dict[str, set[int]] = {}
    for occurrence_id, rule_index, stretch, earlier in gaps:
        window = evaluator.rules[int(rule_index)].rule.window
        if _within_window(str(stretch), int(earlier), window):
            active.setdefault(str(occurrence_id), set()).add(int(rule_index))
    cache: dict[tuple[int, frozenset[int]], set[str]] = {}
    rows = []
    for occurrence_id, form_id in occurrences:
        holding = frozenset(active.get(str(occurrence_id), ()))
        key = (int(form_id), holding)
        if key not in cache:
            text, lemma, hyphen = keys[int(form_id)]
            cache[key] = evaluator.concepts(text, lemma, hyphen, holding)
        rows += [
            {"occurrence_id": occurrence_id, "concept_id": concept}
            for concept in cache[key]
            if wanted is None or concept in wanted
        ]
    return pd.DataFrame.from_records(rows, columns=columns).astype(object)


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
    concepts: Collection[str] | None = None,
    table: str = CONCEPT_OCCURRENCES,
) -> int:
    """Create a temporary table of (concept, occurrence) rows for the rules.

    Occurrences are the physical spans of exact-duplicate representatives. A
    second table, ``concept_members`` (``{table}_members`` for other tables), expands
    each (concept, occurrence) to every retained document of its exact group,
    regardless of metadata: columns concept_id, occurrence_id, document_id and
    position. These rows are views of the physical span, not new spans.

    Columns: concept_id, occurrence_id, document_id, position,
    char_start, char_end, near_duplicate_id and representative, which is true for the
    earliest included member of each (concept, near-duplicate group) by document
    position, span offsets and occurrence ID. Returns the row count.
    """
    ensure_grouped(connection)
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
    conditional: dict[tuple[str, str | None, bool], tuple[int, ...]] = {}
    for text, lemma, hyphen_joined in connection.execute(
        "SELECT DISTINCT matched_text, lemma, hyphen_joined FROM occurrence_spans"
    ).fetchall():
        pending = evaluator.conditional(str(text), lemma, bool(hyphen_joined))
        if pending:
            conditional[(text, lemma, bool(hyphen_joined))] = pending
            continue
        for concept in evaluator.concepts(str(text), lemma, bool(hyphen_joined)):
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
    occurrence_concepts = _conditional_concepts(
        connection, evaluator, conditional, language=language, wanted=wanted
    )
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
    connection.register("_tracecc_occurrence_concepts", occurrence_concepts)
    connection.register("_tracecc_context_rules", context_rules)
    try:
        connection.execute(
            """
            CREATE OR REPLACE TEMP TABLE _tracecc_candidates AS
            WITH selected AS (
                SELECT f.concept_id, o.occurrence_id, o.document_id, o.char_start,
                       o.char_end, o.near_duplicate_id
                FROM occurrence_spans o
                JOIN _tracecc_form_concepts f
                  ON f.matched_text = o.matched_text
                 AND f.lemma IS NOT DISTINCT FROM o.lemma
                 AND f.hyphen_joined = o.hyphen_joined
                UNION ALL
                SELECT c.concept_id, o.occurrence_id, o.document_id, o.char_start,
                       o.char_end, o.near_duplicate_id
                FROM occurrence_spans o
                JOIN _tracecc_occurrence_concepts c USING (occurrence_id)
            )
            SELECT s.concept_id, s.occurrence_id, s.document_id, d.position,
                   s.char_start, s.char_end,
                   coalesce(s.near_duplicate_id, s.occurrence_id) AS near_duplicate_id
            FROM selected s
            JOIN documents d USING (document_id)
            WHERE NOT EXISTS (
                SELECT 1
                FROM _tracecc_context_rules r
                JOIN context_matches m ON m.pattern = r.pattern
                WHERE r.concept_id = s.concept_id
                  AND m.document_id = s.document_id
                  AND (r.whole_document
                       OR (m.char_start <= s.char_start AND s.char_end <= m.char_end))
            )
            """
        )
    finally:
        connection.unregister("_tracecc_form_concepts")
        connection.unregister("_tracecc_occurrence_concepts")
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

    members = CONCEPT_MEMBERS if table == CONCEPT_OCCURRENCES else f"{table}_members"
    connection.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE {members} AS
        SELECT c.concept_id, c.occurrence_id, d.document_id, d.position
        FROM _tracecc_candidates c
        JOIN documents d ON d.exact_duplicate_id = c.document_id
        """
    )
    connection.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE {table} AS
        SELECT *,
               row_number() OVER (
                   PARTITION BY concept_id, near_duplicate_id
                   ORDER BY position, char_start, char_end, occurrence_id
               ) = 1 AS representative
        FROM _tracecc_candidates
        """
    )
    connection.execute("DROP TABLE _tracecc_candidates")
    return int(one_row(connection.execute(f"SELECT count(*) FROM {table}"))[0])


def store_concept_rules(
    connection: duckdb.DuckDBPyConnection,
    rule_set: TargetRuleSet,
    *,
    language: str | None = None,
) -> None:
    """Remember the text rules reports and embedding use by default."""
    invalidate_concept_occurrences(connection)
    record_step_state(
        connection,
        step_name=CONCEPT_RULES_STEP,
        config={
            "rules": rule_set.as_config(),
            "language": language,
        },
    )


def load_concept_rules(
    connection: duckdb.DuckDBPyConnection,
) -> tuple[TargetRuleSet, str | None]:
    """The stored text rules and language."""
    stored = load_step_state(connection, step_name=CONCEPT_RULES_STEP)
    if stored is None:
        raise ResolutionError("no concept rules are stored; run occurrence indexing first")
    config = stored.config
    return (
        TargetRuleSet.from_config(config["rules"]),
        config.get("language"),
    )


def ensure_concept_occurrences(
    connection: duckdb.DuckDBPyConnection,
    *,
    rule_set: TargetRuleSet | None = None,
) -> int:
    """Resolve concepts once per connection, by default with the stored rules.

    Passing ``rule_set`` always re-resolves, with the stored language.
    """
    exists = one_row(connection.execute(
        "SELECT count(*) FROM duckdb_tables() WHERE table_name = ? AND temporary",
        [CONCEPT_OCCURRENCES],
    ))[0]
    if exists and rule_set is None:
        return int(
            one_row(connection.execute(f"SELECT count(*) FROM {CONCEPT_OCCURRENCES}"))[0]
        )
    stored_rules, language = load_concept_rules(connection)
    return resolve_concepts(
        connection,
        rule_set if rule_set is not None else stored_rules,
        language=language,
    )
