"""Concept-free occurrence indexing.

Rules are split into scan patterns. Every span matched by an allow pattern is
stored once as an occurrence, whatever concept or deny rule may later apply to
it. Spans matched by context denies (multi-word or document-scope denies) and by
the context words of ``context=`` rules are stored separately, so that reports
can exclude or require occurrences by their surroundings without rescanning.
Concepts are resolved from rules at report time; see ``tracecc.resolution``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
from typing import Literal

import duckdb
import pandas as pd
import pyarrow as pa

from tracecc.db import (
    invalidate_concept_occurrences,
    one_row,
    update_exact_membership,
    warn_if_import_incomplete,
)
from tracecc.dedup import DEDUP_CONFIG, SIGNATURES_STEP, span_signature
from tracecc.lexical import slovene_lemma
from tracecc.matcher import _matches, _surface_target_regex
from tracecc.pipeline_state import load_step_state, record_step_state
from tracecc.progress import progress_iter
from tracecc.rules import TargetRule, TargetRuleSet, target_words
from tracecc.text import normalize_for_match, normalize_for_match_with_offsets

_SCANNED_SPAN_SCHEMA = pa.schema(
    [
        ("document_id", pa.string()),
        ("char_start", pa.int32()),
        ("char_end", pa.int32()),
        ("matched_text", pa.string()),
        ("hyphen_joined", pa.bool_()),
        ("lemma", pa.string()),
        ("left_minhash", pa.list_(pa.uint32())),
        ("right_minhash", pa.list_(pa.uint32())),
        ("context_hash", pa.binary()),
    ]
)
ScanKind = Literal["occurrence", "context"]
ScanMode = Literal["regex", "token_surface", "token_lemma"]
INDEX_STEP = "occurrence-patterns"
INDEX_VERSION = "occurrence-scan-v1"


@dataclass(frozen=True)
class ScanPattern:
    """One searchable target; the key identifies it across indexing runs."""

    kind: ScanKind
    mode: ScanMode
    case_sensitive: bool
    target: str
    language: str | None = None

    @property
    def key(self) -> str:
        case = "case" if self.case_sensitive else "fold"
        language = self.language or "-"
        return f"{self.kind}|{self.mode}|{case}|{language}|{self.target}"


@dataclass(frozen=True)
class OccurrenceIndexResult:
    scanned_documents: int
    new_patterns: int
    new_occurrences: int


def is_context_rule(rule: TargetRule) -> bool:
    """Context rules exclude occurrences by their surroundings and always win.

    They are concept-scoped denies that cover a whole document or a multi-word
    phrase containing other matches (``-NOVI SAD:concept=zda``). All other rules
    describe word forms and are evaluated top to bottom per matched form,
    including rules with ``context=``, which apply only near their context word.
    """
    if rule.action != "deny" or rule.concept_id is None or rule.context:
        return False
    if rule.deny_scope == "document":
        return True
    return rule.match_mode == "surface" and len(target_words(rule.match_target)) > 1


def context_pattern(rule: TargetRule, *, language: str | None = None) -> ScanPattern:
    """The pattern whose matches exclude occurrences for a context rule."""
    if rule.match_mode == "lemma":
        return ScanPattern("context", "token_lemma", False, rule.normalized_target, language)
    return ScanPattern("context", "regex", rule.case_sensitive, rule.match_target)


def context_word_patterns(rule: TargetRule, *, language: str | None = None) -> list[ScanPattern]:
    """The patterns whose matches show where a ``context=`` rule applies."""
    if rule.match_mode == "lemma":
        return [
            ScanPattern("context", "token_lemma", False, normalize_for_match(target).strip(),
                        language)
            for target in rule.context
        ]
    return [
        ScanPattern("context", "regex", rule.case_sensitive, target)
        for target in rule.context_targets
    ]


def scan_patterns(rule_set: TargetRuleSet, *, language: str | None = None) -> list[ScanPattern]:
    """Return the patterns needed to resolve every rule in the set."""
    patterns: dict[str, ScanPattern] = {}
    for rule in rule_set.rules:
        pattern: ScanPattern | None = None
        if rule.action == "allow":
            if rule.match_mode == "lemma":
                pattern = ScanPattern(
                    "occurrence", "token_lemma", False, rule.normalized_target, language
                )
            elif rule.concept_id is None and rule.is_glob:
                # Open vocabulary: every matching token becomes its own concept.
                pattern = ScanPattern(
                    "occurrence", "token_surface", rule.case_sensitive, rule.match_target
                )
            else:
                pattern = ScanPattern(
                    "occurrence", "regex", rule.case_sensitive, rule.match_target
                )
        elif is_context_rule(rule):
            pattern = context_pattern(rule, language=language)
        if pattern is not None:
            patterns.setdefault(pattern.key, pattern)
        for context in context_word_patterns(rule, language=language):
            patterns.setdefault(context.key, context)
    return list(patterns.values())


@dataclass(frozen=True)
class _CompiledPattern:
    pattern: ScanPattern
    regex: re.Pattern[str] | None


def _compile(patterns: Sequence[ScanPattern]) -> tuple[_CompiledPattern, ...]:
    return tuple(
        _CompiledPattern(
            pattern,
            re.compile(_surface_target_regex(pattern.target))
            if pattern.mode == "regex"
            else None,
        )
        for pattern in patterns
    )


_CACHE_LIMIT = 500_000
_LEMMAS: dict[tuple[str, str | None], str] = {}


def _lemma(token: str, language: str | None) -> str:
    """Lemmatize a token, remembering each form for the life of the process."""
    # Slovene lemmas depend only on the casefolded form.
    key = (token.casefold() if language == "sl" else token, language)
    lemma = _LEMMAS.get(key)
    if lemma is None:
        if len(_LEMMAS) >= _CACHE_LIMIT:
            _LEMMAS.clear()
        lemma = _LEMMAS[key] = (
            slovene_lemma(token) if language == "sl" else normalize_for_match(token).strip()
        )
    return lemma


PREFIX_LENGTH = 4
# The same tokens as WORD_TOKEN_PATTERN: a maximal run of word characters is
# already bounded by \b on both sides, and the plain form is faster to search.
_WORD = re.compile(r"\w+")


@dataclass(frozen=True)
class _ScanPlan:
    """How to find every match of a set of patterns with few passes over a text.

    Patterns starting with literal text are located through their first few
    literal characters, searched together as one prefix trie per case mode.
    At each hit, every pattern sharing a prefix found there is matched exactly,
    so shorter, nested and overlapping matches are all found.
    """

    prefixes: dict[bool, re.Pattern[str]]
    buckets: dict[bool, dict[str, tuple[_CompiledPattern, ...]]]
    prefix_lengths: dict[bool, tuple[int, ...]]
    standalone: tuple[_CompiledPattern, ...]
    tokens: tuple[_CompiledPattern, ...]
    # Word forms already evaluated against the token patterns, and for the
    # matching ones, each pattern they match with the matched lemma.
    token_forms: set[str]
    token_hits: dict[str, tuple[tuple[_CompiledPattern, str | None], ...]]


_PLANS: dict[tuple[str, ...], _ScanPlan] = {}


def _literal_prefix(target: str) -> str:
    prefix: list[str] = []
    for kind, value in target_words(target)[0]:
        if kind != "literal" or len(prefix) == PREFIX_LENGTH:
            break
        prefix.append(value)
    return "".join(prefix)


def _trie_regex(words: Sequence[str]) -> str:
    """Compile literal words into a regex trie so branches share prefixes."""
    trie: dict[str, dict] = {}
    for word in words:
        node = trie
        for character in word:
            node = node.setdefault(character, {})
        node[""] = {}

    def render(node: dict[str, dict]) -> str:
        optional = "" in node
        branches = [re.escape(char) + render(child) for char, child in node.items() if char]
        if not branches:
            return ""
        body = branches[0] if len(branches) == 1 else "(?:" + "|".join(branches) + ")"
        return f"(?:{body})?" if optional else body

    return render(trie)


def _scan_plan(patterns: Sequence[_CompiledPattern]) -> _ScanPlan:
    key = tuple(item.pattern.key for item in patterns)
    plan = _PLANS.get(key)
    if plan is not None:
        return plan
    buckets: dict[bool, dict[str, list[_CompiledPattern]]] = {False: {}, True: {}}
    standalone: list[_CompiledPattern] = []
    tokens: list[_CompiledPattern] = []
    for item in patterns:
        if item.regex is None:
            tokens.append(item)
            continue
        prefix = _literal_prefix(item.pattern.target)
        if prefix and (prefix[0].isalnum() or prefix[0] == "_"):
            buckets[item.pattern.case_sensitive].setdefault(prefix, []).append(item)
        else:
            # A leading wildcard or punctuation has no prefix to search for.
            standalone.append(item)
    plan = _ScanPlan(
        {
            case: re.compile(_trie_regex(sorted(groups)))
            for case, groups in buckets.items()
            if groups
        },
        {
            case: {prefix: tuple(items) for prefix, items in groups.items()}
            for case, groups in buckets.items()
        },
        {
            case: tuple(sorted({len(prefix) for prefix in groups}))
            for case, groups in buckets.items()
        },
        tuple(standalone),
        tuple(tokens),
        set(),
        {},
    )
    _PLANS[key] = plan
    return plan


def _regex_matches(
    text: str, plan: _ScanPlan, case_sensitive: bool
) -> list[tuple[_CompiledPattern, int, int]]:
    found: list[tuple[_CompiledPattern, int, int]] = []
    prefixes = plan.prefixes.get(case_sensitive)
    if prefixes is not None:
        buckets = plan.buckets[case_sensitive]
        lengths = plan.prefix_lengths[case_sensitive]
        checked: set[int] = set()
        for hit in prefixes.finditer(text):
            # Another prefix may start inside this hit, so check every position.
            for position in range(hit.start(), hit.end()):
                if position in checked:
                    continue
                checked.add(position)
                for length in lengths:
                    for item in buckets.get(text[position:position + length], ()):
                        match = item.regex.match(text, position)
                        if match is not None:
                            found.append((item, position, match.end()))
    for item in plan.standalone:
        if item.pattern.case_sensitive == case_sensitive:
            found.extend((item, m.start(), m.end()) for m in item.regex.finditer(text))
    return found


def _token_hits(
    surface: str, patterns: Sequence[_CompiledPattern]
) -> tuple[tuple[_CompiledPattern, str | None], ...]:
    hits = []
    for item in patterns:
        pattern = item.pattern
        if pattern.mode == "token_lemma":
            value = _lemma(surface, pattern.language)
        elif pattern.case_sensitive:
            value = surface
        else:
            value = normalize_for_match(surface).strip()
        if value and _matches(pattern.target, value):
            hits.append((item, value if pattern.mode == "token_lemma" else None))
    return tuple(hits)


def scan_document(
    body: str,
    patterns: Sequence[_CompiledPattern],
) -> tuple[list[tuple[int, int, str | None]], list[tuple[str, int, int]]]:
    """Return (occurrences, context matches) for one document body.

    Occurrences are (start, end, lemma); a span found by several patterns is
    returned once, keeping a lemma when any lemma pattern found it.
    """
    plan = _scan_plan(patterns)
    occurrences: dict[tuple[int, int], str | None] = {}
    contexts: list[tuple[str, int, int]] = []

    def record(item: _CompiledPattern, span: tuple[int, int]) -> None:
        if item.pattern.kind == "context":
            contexts.append((item.pattern.key, *span))
        else:
            occurrences.setdefault(span, None)

    for item, start, end in _regex_matches(body, plan, True):
        record(item, (start, end))
    if plan.prefixes.get(False) is not None or any(
        not item.pattern.case_sensitive for item in plan.standalone
    ):
        text, offsets = normalize_for_match_with_offsets(body)
        for item, start, end in _regex_matches(text, plan, False):
            record(item, (offsets[start], offsets[end - 1] + 1))

    if plan.tokens:
        # Each distinct word form is evaluated once per process; documents
        # without a matching form are not walked token by token.
        forms = set(_WORD.findall(body))
        new_forms = forms - plan.token_forms
        if new_forms:
            if len(plan.token_forms) >= _CACHE_LIMIT:
                plan.token_forms.clear()
                plan.token_hits.clear()
                new_forms = forms
            for surface in new_forms:
                matched = _token_hits(surface, plan.tokens)
                if matched:
                    plan.token_hits[surface] = matched
            plan.token_forms.update(new_forms)
        hits = {surface: plan.token_hits[surface] for surface in forms & plan.token_hits.keys()}
        if hits:
            for token in _WORD.finditer(body):
                matched = hits.get(token.group())
                if matched is None:
                    continue
                span = (token.start(), token.end())
                for item, lemma in matched:
                    if item.pattern.kind == "context":
                        contexts.append((item.pattern.key, *span))
                    elif occurrences.get(span) is None:
                        occurrences[span] = lemma
    return [(start, end, lemma) for (start, end), lemma in occurrences.items()], contexts


_WORKER_PATTERNS: dict[str, tuple[_CompiledPattern, ...]] = {}


def _init_worker(all_patterns: tuple[_CompiledPattern, ...]) -> None:
    _WORKER_PATTERNS["all"] = all_patterns


def _scan_chunk(
    chunk: Sequence[tuple[object, ...]],
    all_patterns: tuple[_CompiledPattern, ...],
    new_keys: frozenset[str],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    new_patterns = tuple(item for item in all_patterns if item.pattern.key in new_keys)
    occurrences: list[dict[str, object]] = []
    contexts: list[dict[str, object]] = []
    for document_id, body, dirty in chunk:
        text = str(body)
        found, context_found = scan_document(text, all_patterns if dirty else new_patterns)
        for start, end, lemma in found:
            # Grouping signatures are computed here, in parallel and with the
            # text in memory, and stored with the span.
            signature = span_signature(text, start, end)
            occurrences.append({
                "document_id": str(document_id),
                "char_start": start,
                "char_end": end,
                "matched_text": text[start:end],
                # Single-word rules never match a word joined by a hyphen.
                "hyphen_joined": (start > 0 and text[start - 1] == "-")
                or (end < len(text) and text[end] == "-"),
                "lemma": lemma,
                "left_minhash": signature.left,
                "right_minhash": signature.right,
                "context_hash": signature.context_hash,
            })
        for key, start, end in context_found:
            contexts.append({
                "pattern": key,
                "document_id": str(document_id),
                "char_start": start,
                "char_end": end,
            })
    return occurrences, contexts


def _scan_worker_chunk(chunk, new_keys):
    return _scan_chunk(chunk, _WORKER_PATTERNS["all"], new_keys)


def index_occurrences(
    connection: duckdb.DuckDBPyConnection,
    rule_set: TargetRuleSet,
    *,
    language: str | None = None,
    chunk_size: int = 2000,
    index_workers: int = 1,
    show_progress: bool = False,
) -> OccurrenceIndexResult:
    """Index occurrences for every pattern of the rule set.

    Only exact-duplicate representatives are scanned. New spans are stored
    ungrouped; near-duplicate grouping runs lazily before concepts are resolved
    (``tracecc.dedup.ensure_grouped``).

    New and changed documents are scanned for all patterns; already scanned
    documents only for patterns added since the last run. Concept names, deny
    rules and rule order do not affect what is stored here.
    """
    if chunk_size <= 0 or index_workers <= 0:
        raise ValueError("chunk_size and index_workers must be positive")
    warn_if_import_incomplete(connection)
    patterns = scan_patterns(rule_set, language=language)
    keys = {pattern.key for pattern in patterns}
    settings = {"language": language, "version": INDEX_VERSION}
    stored = load_step_state(connection, step_name=INDEX_STEP)
    previous = stored.config if stored is not None else {}
    full_rebuild = previous.get("settings") != settings
    indexed_keys = set() if full_rebuild else set(previous.get("patterns", []))
    new_keys = frozenset(keys - indexed_keys)
    compiled = _compile(patterns)

    connection.execute("BEGIN TRANSACTION")
    try:
        # Documents written without ingestion get their exact-duplicate labels.
        update_exact_membership(connection)
        if full_rebuild:
            for table in ("occurrence_embeddings", "occurrence_spans", "context_matches"):
                connection.execute(f"DELETE FROM {table}")
            connection.execute("DELETE FROM scanned_documents")
        # Context matches of patterns no longer in use are never consulted.
        connection.execute(
            "DELETE FROM context_matches WHERE pattern NOT IN (SELECT unnest(?::TEXT[]))",
            [sorted(keys)],
        )
        connection.execute(
            """
            CREATE OR REPLACE TEMP TABLE _tracecc_scan_ids AS
            SELECT row_number() OVER (ORDER BY d.document_id) AS rn, d.document_id,
                   s.document_id IS NULL AS dirty
            FROM documents d LEFT JOIN scanned_documents s USING (document_id)
            WHERE d.exact_duplicate_id = d.document_id AND (s.document_id IS NULL OR ?)
            """,
            [bool(new_keys)],
        )
        count = int(one_row(connection.execute("SELECT count(*) FROM _tracecc_scan_ids"))[0])
        before = int(one_row(connection.execute("SELECT count(*) FROM occurrence_spans"))[0])
        connection.execute(
            """
            CREATE OR REPLACE TEMP TABLE _tracecc_scanned_spans AS
            SELECT document_id, char_start, char_end, matched_text, hyphen_joined, lemma,
                   left_minhash, right_minhash, context_hash
            FROM occurrence_spans LIMIT 0
            """
        )

        def chunks() -> Iterable[list[tuple[object, ...]]]:
            for start in progress_iter(
                range(0, count, chunk_size),
                enabled=show_progress,
                desc="Indexing occurrences",
                unit="batch",
            ):
                yield connection.execute(
                    """
                    SELECT d.document_id, d.body, i.dirty
                    FROM _tracecc_scan_ids i JOIN documents d USING (document_id)
                    WHERE i.rn > ? AND i.rn <= ? ORDER BY i.rn
                    """,
                    [start, start + chunk_size],
                ).fetchall()

        def store(result: tuple[list[dict[str, object]], list[dict[str, object]]]) -> None:
            _store_scan(connection, *result)

        if index_workers == 1:
            for chunk in chunks():
                store(_scan_chunk(chunk, compiled, new_keys))
        else:
            pending: set = set()
            with ProcessPoolExecutor(
                max_workers=index_workers, initializer=_init_worker, initargs=(compiled,)
            ) as executor:
                for chunk in chunks():
                    pending.add(executor.submit(_scan_worker_chunk, chunk, new_keys))
                    if len(pending) >= index_workers:
                        done, pending = wait(pending, return_when=FIRST_COMPLETED)
                        for future in done:
                            store(future.result())
                while pending:
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        store(future.result())

        connection.execute(
            """
            INSERT INTO scanned_documents
            SELECT document_id FROM _tracecc_scan_ids WHERE dirty
            """
        )
        _merge_scanned_spans(connection)
        after = int(one_row(connection.execute("SELECT count(*) FROM occurrence_spans"))[0])
        record_step_state(
            connection,
            step_name=INDEX_STEP,
            config={"settings": settings, "patterns": sorted(keys)},
        )
        if load_step_state(connection, step_name=SIGNATURES_STEP) is None:
            # New spans carry signatures of the current recipe. If older ones
            # exist under another recipe, grouping recomputes all of them.
            record_step_state(connection, step_name=SIGNATURES_STEP, config=DEDUP_CONFIG)
        connection.execute("DROP TABLE _tracecc_scan_ids")
        invalidate_concept_occurrences(connection)
    except Exception:
        connection.execute("ROLLBACK")
        raise
    connection.execute("COMMIT")
    return OccurrenceIndexResult(count, len(new_keys), after - before)


def _merge_scanned_spans(connection: duckdb.DuckDBPyConnection) -> None:
    """Add the run's new spans; spans found again by a new pattern only gain a lemma.

    One anti-join per indexing run instead of a uniqueness index on the span
    table, which would make every later label update slow.
    """
    connection.execute(
        """
        INSERT INTO occurrence_spans (
            document_id, char_start, char_end, matched_text,
            hyphen_joined, lemma, left_minhash, right_minhash, context_hash
        )
        SELECT n.* FROM _tracecc_scanned_spans n
        ANTI JOIN occurrence_spans o USING (document_id, char_start, char_end)
        ORDER BY n.document_id, n.char_start, n.char_end
        """
    )
    connection.execute(
        """
        UPDATE occurrence_spans o SET lemma = n.lemma
        FROM _tracecc_scanned_spans n
        WHERE o.document_id = n.document_id AND o.char_start = n.char_start
          AND o.char_end = n.char_end AND o.lemma IS NULL AND n.lemma IS NOT NULL
        """
    )
    connection.execute("DROP TABLE _tracecc_scanned_spans")


def _store_scan(
    connection: duckdb.DuckDBPyConnection,
    occurrences: list[dict[str, object]],
    contexts: list[dict[str, object]],
) -> None:
    if occurrences:
        table = pa.Table.from_pylist(occurrences, schema=_SCANNED_SPAN_SCHEMA)
        connection.register("_tracecc_scanned_occurrences", table)
        try:
            connection.execute(
                "INSERT INTO _tracecc_scanned_spans SELECT * FROM _tracecc_scanned_occurrences"
            )
        finally:
            connection.unregister("_tracecc_scanned_occurrences")
    if contexts:
        frame = pd.DataFrame.from_records(contexts)
        connection.register("_tracecc_scanned_contexts", frame)
        try:
            connection.execute(
                """
                INSERT INTO context_matches
                SELECT pattern, document_id, char_start, char_end
                FROM _tracecc_scanned_contexts
                ON CONFLICT DO NOTHING
                """
            )
        finally:
            connection.unregister("_tracecc_scanned_contexts")
