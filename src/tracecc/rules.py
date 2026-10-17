"""Target-rule grammar, includes and semantic configuration hashes."""

from __future__ import annotations

import hashlib
import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path
from typing import Literal, cast

from tracecc.text import normalize_for_match

RuleAction = Literal["allow", "deny"]
MatchMode = Literal["surface", "lemma"]
DenyScope = Literal["span", "document"]

# Words on either side within which a rule's context= word must occur.
DEFAULT_CONTEXT_WINDOW = 5
# One line expanding past these sizes is probably an unintended cartesian product.
EXPANSION_WARNING_THRESHOLD = 100
EXPANSION_LIMIT = 10_000
_ESCAPABLE_TARGET_CHARACTERS = frozenset("\\{},?[]*")
# Characters that remain meaningful after expansion and so stay escaped.
_WILDCARD_ESCAPES = frozenset("\\*?")


class TargetRuleError(ValueError):
    """Raised when target rules are invalid."""


class TargetRuleWarning(UserWarning):
    """Raised for valid target rules that are likely to be mistakes."""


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
    # Alternative single-word targets, one of which must occur within ``window``
    # words of the match (see ``tracecc.resolution``); empty for most rules.
    context: tuple[str, ...] = ()
    window: int = 0
    # The target as written, before ending lists expand it, and the ``word=``
    # option; reports label words with them (see ``word_label``). Neither is
    # stored with the rules, so changing them needs no reindexing, and stored
    # rules label with raw_target.
    written: str = ""
    word: str = ""

    @property
    def match_target(self) -> str:
        return self.raw_target if self.case_sensitive else self.normalized_target

    @property
    def word_label(self) -> str:
        """The word a report's word mix counts this rule's occurrences under."""
        return self.word or self.written or self.raw_target

    @property
    def context_targets(self) -> tuple[str, ...]:
        """The context alternatives as matched: raw when case-sensitive, else normalized."""
        if self.case_sensitive:
            return self.context
        return tuple(normalize_for_match(target).strip() for target in self.context)

    @property
    def is_glob(self) -> bool:
        """Whether the target contains an unescaped `*` or `?` wildcard."""
        return any(
            kind != "literal" for word in target_words(self.match_target) for kind, _ in word
        )

    @property
    def literal_target(self) -> str:
        """The normalized target with escapes removed, used as a concept name."""
        return unescape_target(self.normalized_target)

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
        config: dict[str, object] = {
            "action": self.action,
            "raw_target": self.raw_target,
            "target": self.normalized_target,
            "match_mode": self.match_mode,
            "concept_id": self.concept_id,
            "case_sensitive": self.case_sensitive,
            "deny_scope": self.deny_scope,
            "order": self.order,
        }
        # Wildcards now match whole words by regex. The bare `*` keeps its meaning,
        # so only other wildcard rules are re-indexed after this change.
        if self.is_glob and self.match_target != "*":
            config["wildcards"] = "word-regex-v1"
        if self.context:
            config["context"] = list(self.context)
            config["window"] = self.window
        return config


@dataclass(frozen=True)
class TargetRuleSet:
    """Expanded target rules and content hashes for config tracking."""

    rules: tuple[TargetRule, ...]
    file_hashes: Mapping[str, str]

    def as_config(self) -> dict[str, object]:
        return {
            "rules": [rule.as_config() for rule in self.rules],
        }

    @classmethod
    def from_config(cls, config: Mapping[str, object]) -> TargetRuleSet:
        """Rebuild rules stored with ``as_config``; file paths are not kept."""
        rules = []
        for item in cast(Sequence[Mapping[str, object]], config["rules"]):
            rules.append(
                TargetRule(
                    action=cast(RuleAction, item["action"]),
                    raw_target=str(item["raw_target"]),
                    normalized_target=str(item["target"]),
                    match_mode=cast(MatchMode, item["match_mode"]),
                    concept_id=None if item["concept_id"] is None else str(item["concept_id"]),
                    case_sensitive=bool(item["case_sensitive"]),
                    deny_scope=cast(DenyScope, item["deny_scope"]),
                    order=int(cast(int, item["order"])),
                    source="<stored>",
                    line_number=0,
                    context=tuple(cast(Sequence[str], item.get("context", ()))),
                    window=int(cast(int, item.get("window", 0))),
                )
            )
        return cls(tuple(rules), {})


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
    context: tuple[str, ...] = ()
    window: int | None = None
    word = ""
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
        if key == "context":
            context = tuple(part.strip() for part in value.split("|"))
            if any(not part or len(part.split()) != 1 for part in context):
                raise TargetRuleError(
                    f"{source}:{line_number}: context must be single words separated by '|'"
                )
            continue
        if key == "window":
            if not value.isdigit() or int(value) < 1:
                raise TargetRuleError(f"{source}:{line_number}: window must be a positive integer")
            window = int(value)
            continue
        if key == "word":
            if not value:
                raise TargetRuleError(f"{source}:{line_number}: word must not be empty")
            word = value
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
    if window is not None and not context:
        raise TargetRuleError(f"{source}:{line_number}: window requires context=<word>")
    if context and concept_id is None:
        raise TargetRuleError(f"{source}:{line_number}: context requires concept=<id>")
    if word and sign == "-":
        raise TargetRuleError(f"{source}:{line_number}: word is only supported for allow rules")
    if context and deny_scope == "document":
        raise TargetRuleError(
            f"{source}:{line_number}: context is not supported with scope=document"
        )

    normalized = normalize_for_match(raw_target).strip()
    if not normalized:
        raise TargetRuleError(f"{source}:{line_number}: target must not be empty")
    words = target_words(normalized)
    if (
        match_mode == "surface"
        and concept_id is not None
        and normalized != "*"
        and words[0][0][0] != "literal"
    ):
        warnings.warn(
            f"{source}:{line_number}: {raw_target!r} starts with a wildcard, so every "
            "position of every document must be tried; start with a literal letter "
            "when possible",
            TargetRuleWarning,
            stacklevel=4,
        )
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
        context=context,
        window=(window or DEFAULT_CONTEXT_WINDOW) if context else 0,
        word=word,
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


def target_words(target: str) -> list[list[tuple[str, str]]]:
    """Split a target into words of ("literal", char), ("any", "") or ("one", "") tokens.

    `*` matches any number of word characters and `?` exactly one; a preceding
    backslash makes either literal.
    """
    words: list[list[tuple[str, str]]] = []
    current: list[tuple[str, str]] = []
    index = 0
    while index < len(target):
        character = target[index]
        if character == "\\" and index + 1 < len(target):
            current.append(("literal", target[index + 1]))
            index += 2
            continue
        index += 1
        if character.isspace():
            if current:
                words.append(current)
                current = []
        elif character == "*":
            current.append(("any", ""))
        elif character == "?":
            current.append(("one", ""))
        else:
            current.append(("literal", character))
    if current:
        words.append(current)
    return words


def unescape_target(target: str) -> str:
    """Remove escape backslashes, keeping the characters they protect."""
    characters: list[str] = []
    index = 0
    while index < len(target):
        if target[index] == "\\" and index + 1 < len(target):
            index += 1
        characters.append(target[index])
        index += 1
    return "".join(characters)


def escape_target(target: str) -> str:
    """Escape characters that ending-list expansion would otherwise interpret."""
    return "".join(
        f"\\{character}" if character in _ESCAPABLE_TARGET_CHARACTERS else character
        for character in target
    )


def expand_rule_line(line: str, *, source: Path, line_number: int) -> list[str]:
    """Expand `{a,b}` ending lists in one signed rule into literal rule lines.

    Every expanded rule keeps the line's sign and options. Escaped `\\`, `*` and
    `?` stay escaped so that later stages keep them literal. Unsupported syntax
    is rejected here instead of silently matching as literal text.
    """
    stripped = _strip_rule_comment(line)
    if not stripped or stripped[0] not in {"+", "-"}:
        # Let parse_rule_line report the malformed rule.
        return [stripped]
    target, options_text = _split_rule_options(stripped[1:].strip())
    targets = _expand_target(target, source=source, line_number=line_number)
    suffix = f":{options_text}" if options_text else ""
    return [f"{stripped[0]}{expanded}{suffix}" for expanded in targets]


def _expand_target(target: str, *, source: Path, line_number: int) -> list[str]:
    location = f"{source}:{line_number}"
    segments: list[list[str]] = []
    literal: list[str] = []
    index = 0

    def read_escape(position: int) -> str:
        if position + 1 >= len(target):
            raise TargetRuleError(f"{location}: target must not end with '\\'")
        escaped = target[position + 1]
        if escaped not in _ESCAPABLE_TARGET_CHARACTERS:
            raise TargetRuleError(
                f"{location}: '\\{escaped}' is not a supported escape; "
                "only \\ { } , ? [ ] * can be escaped"
            )
        return f"\\{escaped}" if escaped in _WILDCARD_ESCAPES else escaped

    def unsupported() -> TargetRuleError:
        return TargetRuleError(
            f"{location}: character classes '[...]' are not supported; "
            "list the forms with {...} or use '?'"
        )

    while index < len(target):
        character = target[index]
        if character == "\\":
            literal.append(read_escape(index))
            index += 2
            continue
        if character in "[]":
            raise unsupported()
        if character == "}":
            raise TargetRuleError(f"{location}: '}}' has no matching '{{'")
        if character != "{":
            literal.append(character)
            index += 1
            continue

        segments.append(["".join(literal)])
        literal = []
        options: list[str] = []
        current: list[str] = []
        index += 1
        while True:
            if index >= len(target):
                raise TargetRuleError(f"{location}: '{{' is not closed")
            character = target[index]
            if character == "\\":
                current.append(read_escape(index))
                index += 2
                continue
            index += 1
            if character == "{":
                raise TargetRuleError(f"{location}: ending lists cannot be nested")
            if character in "[]":
                raise unsupported()
            if character == ",":
                options.append("".join(current))
                current = []
            elif character == "}":
                options.append("".join(current))
                break
            else:
                current.append(character)
        if options == [""]:
            raise TargetRuleError(f"{location}: ending list '{{}}' is empty")
        segments.append(options)
    segments.append(["".join(literal)])

    count = math.prod(len(segment) for segment in segments)
    if count > EXPANSION_LIMIT:
        raise TargetRuleError(
            f"{location}: ending lists expand to {count} targets; "
            f"the limit is {EXPANSION_LIMIT}"
        )
    if count > EXPANSION_WARNING_THRESHOLD:
        warnings.warn(
            f"{location}: ending lists expand to {count} targets",
            TargetRuleWarning,
            stacklevel=4,
        )
    # Duplicate forms add nothing; keep the first occurrence's position.
    return list(dict.fromkeys("".join(parts) for parts in product(*segments)))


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
        builder.add_line(stripped, source=source, line_number=line_number)
    return TargetRuleSet(tuple(builder.rules), {})


class _RuleBuilder:
    def __init__(self) -> None:
        self.rules: list[TargetRule] = []
        self.file_hashes: dict[str, str] = {}
        self._loading: set[Path] = set()

    def add_line(self, line: str, *, source: Path, line_number: int) -> None:
        stripped = _strip_rule_comment(line)
        written = _split_rule_options(stripped[1:].strip())[0] if stripped else ""
        for expanded in expand_rule_line(line, source=source, line_number=line_number):
            self.rules.append(replace(
                parse_rule_line(
                    expanded,
                    order=len(self.rules),
                    source=source,
                    line_number=line_number,
                ),
                written=written,
            ))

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
                if stripped.startswith("@"):
                    # A whole rules file, in place: its rules keep their order
                    # among this file's, so later rules here override them.
                    included = stripped[1:].strip()
                    if ":" in included:
                        raise TargetRuleError(
                            f"{path}:{line_number}: a rules-file include takes no options"
                        )
                    self.load((path.parent / included).resolve())
                    continue
                if (
                    len(stripped) >= 2
                    and stripped[0] in {"+", "-"}
                    and stripped[1:].lstrip().startswith("@")
                ):
                    self._expand_include(stripped, source=path, line_number=line_number)
                    continue
                self.add_line(stripped, source=path, line_number=line_number)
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
                self.add_line(
                    f"{sign}{child}{suffix}",
                    source=include_path,
                    line_number=child_line_number,
                )
        finally:
            self._loading.remove(include_path)


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
