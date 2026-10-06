"""Compatibility exports for target rules, matching and occurrence indexing.

New code should import the dedicated rules, matcher, indexing or resolution module.
"""

from tracecc.indexing import run_occurrence_indexing_pipeline
from tracecc.matcher import ResolvedOccurrence, resolve_text_occurrences
from tracecc.rules import (
    TargetRule,
    TargetRuleError,
    TargetRuleSet,
    load_target_rules,
    parse_rule_line,
    rules_from_lines,
    target_rules_config,
)

__all__ = [
    "ResolvedOccurrence",
    "TargetRule",
    "TargetRuleError",
    "TargetRuleSet",
    "load_target_rules",
    "parse_rule_line",
    "resolve_text_occurrences",
    "rules_from_lines",
    "run_occurrence_indexing_pipeline",
    "target_rules_config",
]
