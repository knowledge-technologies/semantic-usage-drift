"""The target rules behind a report, as written, for each concept and for all.

Rules read from a file are shown as their lines with the comment block just
above each (a rule expanded from one ``{a,b}`` line is one line); rules stored
at indexing time keep neither, and are rebuilt from their fields.
"""

from __future__ import annotations

import html
from collections.abc import Iterable, Mapping, Sequence
from functools import cache
from pathlib import Path

from tracecc.rules import TargetRule


def concept_rules_html(
    rules: Sequence[TargetRule], concept_id: str, counts: Sequence[tuple[str, int, int]],
) -> str:
    """The rules of one concept, each allow rule with its sampled occurrences.

    A concept-less allow rule is listed when it admits sampled occurrences of
    the concept; concept-less deny rules apply to all concepts and are listed once.
    """
    admitted = {(source, line): count for source, line, count in counts}
    lines = _rule_lines(
        rule for rule in rules
        if rule.concept_id == concept_id
        or (rule.concept_id is None and rule.action == "allow"
            and (rule.source, rule.line_number) in admitted)
    )
    if not lines:
        return ""
    total = sum(admitted.values())
    rows = [
        _rule_row(group, admitted.get(key, 0) if group[0].action == "allow" else None, total)
        for key, group in lines.items()
    ]
    return _rules_block(
        f"Rules ({len(rows)})",
        "Allow (+) and deny (-) rules of this concept as written, with the comment above "
        "each; counts are the sampled occurrences each allow rule admits (the last "
        "matching rule; a rule with context= only where no other allow rule matches). "
        "Rules for all concepts are on the overview.",
        rows,
    )


def shared_rules_html(rules: Sequence[TargetRule]) -> str:
    """The rules without a concept, which apply to every concept."""
    lines = _rule_lines(rule for rule in rules if rule.concept_id is None)
    if not lines:
        return ""
    return _rules_block(
        f"Rules for all concepts ({len(lines)})",
        "Rules without a concept: deny rules apply to every concept, and allow rules "
        "make each matching word a concept of its own.",
        [_rule_row(group, None, 0) for group in lines.values()],
    )


def _rule_lines(rules: Iterable[TargetRule]) -> dict[tuple[str, int], list[TargetRule]]:
    """Rules grouped by the line they were written on, in file order."""
    lines: dict[tuple[str, int], list[TargetRule]] = {}
    for rule in sorted(rules, key=lambda rule: rule.order):
        key = (rule.source, rule.line_number) if rule.line_number else (rule.source, -rule.order)
        lines.setdefault(key, []).append(rule)
    return lines


def _rule_row(group: Sequence[TargetRule], count: int | None, total: int) -> str:
    rule = group[0]
    written, comments, where = _written(rule)
    if count is None:
        counted = ""
    else:
        share = f" ({count / total:.0%})" if total and count else ""
        counted = f"{count:,}{share}"
    comment = (
        f'<div class="ruleComment">{"<br>".join(html.escape(line) for line in comments)}</div>'
        if comments else ""
    )
    return (
        f'<tr class="{"ruleAllow" if rule.action == "allow" else "ruleDeny"}">'
        f'<td class="ruleWhere">{html.escape(where)}</td>'
        f"<td>{comment}<code>{html.escape(written)}</code></td>"
        f'<td class="ruleCount">{counted}</td>'
        "</tr>"
    )


def _rules_block(title: str, caption: str, rows: Sequence[str]) -> str:
    return "\n".join([
        '<details class="ruleList">',
        f"<summary>{html.escape(title)}</summary>",
        f'<p class="plotCaption">{html.escape(caption)}</p>',
        '<table class="changeTable"><thead><tr><th>Line</th><th>Rule</th>'
        "<th>Sampled</th></tr></thead>",
        f"<tbody>{''.join(rows)}</tbody></table>",
        "</details>",
    ])


def _written(rule: TargetRule) -> tuple[str, list[str], str]:
    """The rule's line, the comment block above it, and where it was written."""
    lines = _file_lines(rule.source)
    if lines and 0 < rule.line_number <= len(lines):
        index = rule.line_number - 1
        comments = []
        above = index - 1
        while above >= 0 and lines[above].lstrip().startswith("#"):
            # Divider comments ("# --- Relief ---") keep only their words.
            comments.append(lines[above].strip().lstrip("#").strip().strip("-=").strip())
            above -= 1
        where = f"{Path(rule.source).name}:{rule.line_number}"
        return lines[index].strip(), [line for line in comments[::-1] if line], where
    return _rebuilt(rule), [], "stored"


def _rebuilt(rule: TargetRule) -> str:
    options: Mapping[str, object] = {
        "concept": rule.concept_id,
        "case": "sensitive" if rule.case_sensitive else None,
        "match": "lemma" if rule.match_mode == "lemma" else None,
        "scope": "document" if rule.deny_scope == "document" else None,
        "context": "|".join(rule.context) or None,
        "window": rule.window or None,
    }
    listed = ",".join(f"{key}={value}" for key, value in options.items() if value)
    sign = "+" if rule.action == "allow" else "-"
    return f"{sign}{rule.written or rule.raw_target}" + (f":{listed}" if listed else "")


@cache
def _file_lines(source: str) -> tuple[str, ...]:
    path = Path(source)
    if not path.is_file():
        return ()
    return tuple(path.read_text(encoding="utf-8").splitlines())
