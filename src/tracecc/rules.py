"""Target-rule grammar, includes and semantic configuration hashes."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

from tracecc.pipeline_state import stable_config_hash
from tracecc.text import normalize_for_match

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
        }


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
                raise TargetRuleError(f"{source}:{line_number}: match must be surface or lemma")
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
                raise TargetRuleError(f"{source}:{line_number}: scope must be span or document")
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
        raise TargetRuleError(f"{source}:{line_number}: scope=document requires concept=<id>")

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
            raise TargetRuleError(f"{source}:{line_number}: rule options must use key=value syntax")
        key, value = option.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key or not value:
            raise TargetRuleError(f"{source}:{line_number}: rule options must use key=value syntax")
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
        "occurrence_matching": "ordered_compiled_v2",
    }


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


def concept_rule_configs(rule_set: TargetRuleSet) -> dict[str, dict[str, object]] | None:
    """Return independent semantic configs, or None for open vocabulary rules.

    Global denies affect every concept. Glob allows without an
    explicit concept can emit an unbounded vocabulary and use a full rebuild.
    Absolute rule positions are omitted; relative ordering is preserved.
    """
    concepts: set[str] = set()
    for rule in rule_set.rules:
        if rule.action != "allow":
            continue
        if rule.concept_id is None and rule.is_glob:
            return None
        concepts.add(rule.concept_id or rule.normalized_target)
    configs = {}
    for concept in sorted(concepts):
        relevant = []
        for rule in rule_set.rules:
            affects = (
                rule.concept_id == concept
                or (rule.action == "deny" and rule.concept_id is None)
                or (
                    rule.action == "allow"
                    and rule.concept_id is None
                    and rule.normalized_target == concept
                )
            )
            if affects:
                config = rule.as_config()
                config.pop("order")
                relevant.append(config)
        configs[concept] = {"rules": relevant, "occurrence_matching": "ordered_compiled_v2"}
    return configs


def concept_rule_hashes(rule_set: TargetRuleSet) -> dict[str, str] | None:
    configs = concept_rule_configs(rule_set)
    return (
        None
        if configs is None
        else {name: stable_config_hash(config) for name, config in configs.items()}
    )
