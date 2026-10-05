"""One compiled, ordered matcher for surface, lemma and glob target rules."""

from __future__ import annotations

import ast
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import Literal, cast

from tracecc.lexical import slovene_lemma
from tracecc.rules import MatchMode, TargetRule, TargetRuleError, TargetRuleSet
from tracecc.text import (
    TextSpan,
    normalize_for_match,
    normalize_for_match_with_offsets,
    normalized_span_to_source_span,
)

WORD_TOKEN_PATTERN = re.compile(r"\b[\w]+\b", re.UNICODE)


@dataclass(frozen=True)
class ResolvedOccurrence:
    """A span resolved to one canonical concept."""

    concept_id: str
    matched_term: str
    span: TextSpan
    match_mode: MatchMode
    order: int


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


def _token_infos(
    text: str, *, language: str | None, needs_lemma: bool = True
) -> list[dict[str, object]]:
    return [
        {
            "surface": normalize_for_match(match.group()).strip(),
            "lemma": _lemma(match.group(), language=language) if needs_lemma else "",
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
        return slovene_lemma(token)
    return normalize_for_match(token).strip()


def _apply_token_rule(
    decisions: dict[tuple[str, int, int], ResolvedOccurrence],
    *,
    rule: TargetRule,
    tokens: Sequence[Mapping[str, object]],
    key_name: Literal["surface", "lemma"],
    selected: set[str] | None = None,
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
        if selected is not None and concept not in selected and rule.action == "allow":
            continue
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


@dataclass(frozen=True)
class SurfaceAllow:
    concept_id: str
    case_sensitive: bool
    regex: re.Pattern[str]
    rules: tuple[TargetRule, ...]
    rules_by_text: Mapping[str, TargetRule]

    def matched_rule(self, match: re.Match[str]) -> TargetRule:
        if len(self.rules) == 1:
            return self.rules[0]
        # Identify the winning branch only at an actual hit. Capturing each
        # branch during the document search disables regex prefix skipping.
        matched_text = match.group()
        rule = self.rules_by_text.get(matched_text)
        if rule is not None:
            return rule
        return self.rules_by_text[" ".join(matched_text.split())]


@dataclass(frozen=True)
class CompiledMatcher:
    """A reusable match plan; token rules never disable surface regex searches.

    Instructions retain rule order within each concept. Surface allows between
    interacting token/deny rules form longest-first alternations per case mode.
    """

    instructions: tuple[SurfaceAllow | TargetRule, ...]
    surface_denies: Mapping[int, re.Pattern[str]]
    language: str | None = None

    def resolve(
        self,
        text: str,
        *,
        categories: object = None,
        restrict_to_categories: bool = False,
        concepts: set[str] | None = None,
    ) -> list[ResolvedOccurrence]:
        selected = concepts
        if restrict_to_categories:
            labels = _parse_categories(categories)
            selected = labels if selected is None else selected & labels
        if selected == set():
            return []
        decisions: dict[tuple[str, int, int], ResolvedOccurrence] = {}
        normalized: tuple[str, Sequence[int]] | None = None
        tokens: list[dict[str, object]] | None = None

        def matches(
            regex: re.Pattern[str],
            case_sensitive: bool,
        ) -> Iterable[tuple[TextSpan, re.Match[str]]]:
            nonlocal normalized
            if case_sensitive:
                return ((TextSpan(m.start(), m.end()), m) for m in regex.finditer(text))
            if normalized is None:
                normalized = normalize_for_match_with_offsets(text)
            matching_text, offsets = normalized
            return (
                (normalized_span_to_source_span(offsets, m.start(), m.end()), m)
                for m in regex.finditer(matching_text)
            )

        for instruction in self.instructions:
            if isinstance(instruction, SurfaceAllow):
                concept = instruction.concept_id
                if selected is not None and concept not in selected:
                    continue
                for span, match in matches(instruction.regex, instruction.case_sensitive):
                    rule = instruction.matched_rule(match)
                    decisions[(concept, span.start, span.end)] = ResolvedOccurrence(
                        concept,
                        text[span.start : span.end],
                        span,
                        "surface",
                        rule.order,
                    )
                continue
            rule = instruction
            concept_hint = rule.concept_id
            if concept_hint is None and rule.action == "allow" and not rule.is_glob:
                concept_hint = rule.normalized_target
            if selected is not None and concept_hint is not None and concept_hint not in selected:
                continue
            if rule.action == "deny" and not decisions:
                continue
            if rule.order in self.surface_denies:
                if rule.concept_id is not None and not any(
                    item.concept_id == rule.concept_id for item in decisions.values()
                ):
                    continue
                for span, _ in matches(self.surface_denies[rule.order], rule.case_sensitive):
                    if rule.deny_scope == "document":
                        _deny_concept_decisions(decisions, concept_id=rule.concept_id)
                        break
                    _deny_matching_decisions(
                        decisions,
                        rule=rule,
                        span=span,
                        concept_id=rule.concept_id,
                    )
            else:
                if tokens is None:
                    tokens = _token_infos(
                        text,
                        language=self.language,
                        needs_lemma=any(
                            isinstance(item, TargetRule) and item.match_mode == "lemma"
                            for item in self.instructions
                        ),
                    )
                _apply_token_rule(
                    decisions,
                    rule=rule,
                    tokens=tokens,
                    key_name="lemma" if rule.match_mode == "lemma" else "surface",
                    selected=selected,
                )
        retained: list[ResolvedOccurrence] = []
        furthest_end: dict[str, int] = {}
        for item in sorted(
            decisions.values(), key=lambda x: (x.concept_id, x.span.start, -x.span.end)
        ):
            if selected is not None and item.concept_id not in selected:
                continue
            if item.span.end <= furthest_end.get(item.concept_id, -1):
                continue
            furthest_end[item.concept_id] = item.span.end
            retained.append(item)
        return sorted(retained, key=lambda x: (x.span.start, x.span.end, x.concept_id))


def compile_matcher(rule_set: TargetRuleSet, *, language: str | None = None) -> CompiledMatcher:
    instructions: list[SurfaceAllow | TargetRule] = []
    denies: dict[int, re.Pattern[str]] = {}
    pending: list[TargetRule] = []

    def flush(concept_id: str | None = None) -> None:
        groups: dict[tuple[str, bool], list[TargetRule]] = {}
        retained = []
        for rule in pending:
            if concept_id is not None and (rule.concept_id or rule.normalized_target) != concept_id:
                retained.append(rule)
                continue
            groups.setdefault(
                (rule.concept_id or rule.normalized_target, rule.case_sensitive), []
            ).append(rule)
        for (concept, sensitive), rules in groups.items():
            # Equal variants keep the metadata of the last allow rule.
            unique = {rule.match_target: rule for rule in rules}
            ordered = sorted(
                unique.values(), key=lambda rule: (-len(rule.match_target), rule.match_target)
            )
            parts = [_surface_target_regex(rule.match_target) for rule in ordered]
            rules_by_text: dict[str, TargetRule] = {}
            for rule in ordered:
                # Flexible whitespace can make distinct targets equivalent.
                # Preserve the first branch of the longest-first alternation.
                rules_by_text.setdefault(" ".join(rule.match_target.split()), rule)
            instructions.append(
                SurfaceAllow(
                    concept,
                    sensitive,
                    re.compile("(?:" + "|".join(parts) + ")"),
                    tuple(ordered),
                    rules_by_text,
                )
            )
        pending[:] = retained

    for rule in rule_set.rules:
        if rule.match_mode == "surface" and not rule.is_glob and rule.action == "allow":
            pending.append(rule)
            continue
        # Rules for another explicit concept commute. Keep its token rules
        # from splitting an unrelated concept's longest-first alternation.
        concept_hint = rule.concept_id
        if concept_hint is None and rule.action == "allow" and not rule.is_glob:
            concept_hint = rule.normalized_target
        flush(concept_hint)
        instructions.append(rule)
        if rule.match_mode == "surface" and not rule.is_glob:
            denies[rule.order] = re.compile(_surface_target_regex(rule.match_target))
    flush()
    return CompiledMatcher(tuple(instructions), denies, language)


def resolve_text_occurrences(
    text: str,
    rule_set: TargetRuleSet,
    *,
    language: str | None = None,
    categories: object = None,
    restrict_to_categories: bool = False,
) -> list[ResolvedOccurrence]:
    """Resolve a single document using the same matcher as corpus indexing."""
    return compile_matcher(rule_set, language=language).resolve(
        text,
        categories=categories,
        restrict_to_categories=restrict_to_categories,
    )
