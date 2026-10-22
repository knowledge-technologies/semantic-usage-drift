"""A concept's frequency over the axis, and which of its rules' words carry it.

Frequency is the concept's observations per million words of the documents in
each bin (``tracecc.report_data.bin_word_counts``), estimated from the sample:
a bin's sampled observations over its words times the sampled share. The word
mix labels each sampled occurrence with the allow rule that admits its form
and charts the rules as senses, so that a word replacing another within a
concept shows even where the senses do not change.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import chi2

from tracecc.axis import AnalysisAxis
from tracecc.inventory.changepoints import _change_points, _frequency_change_points
from tracecc.inventory.mix import _sense_mix
from tracecc.inventory.model import (
    INTERVAL_LEVEL,
    MAX_DISPLAY_SENSES,
    SENSE_PALETTE,
    BinnedCommunitySummary,
    Frequency,
    WordMix,
)
from tracecc.resolution import FormEvaluator
from tracecc.rules import TargetRule


def _admitting_rules(
    frame: pd.DataFrame, evaluator: FormEvaluator, concept_id: str,
) -> list[TargetRule | None]:
    """Each occurrence's admitting allow rule (``FormEvaluator.admitting_rule``)."""
    rules: dict[tuple[str, str | None, bool], TargetRule | None] = {}
    result = []
    for term, lemma, hyphen in zip(
        frame["term"], frame["lemma"], frame["hyphen_joined"], strict=True
    ):
        key = (str(term), None if pd.isna(lemma) else str(lemma), bool(hyphen))
        if key not in rules:
            rules[key] = evaluator.admitting_rule(*key, concept_id)
        result.append(rules[key])
    return result


def _word_labels(
    frame: pd.DataFrame, rules: Sequence[TargetRule | None],
) -> list[str]:
    """Each occurrence's admitting rule's word label, or its lowercased form without one."""
    return [
        rule.word_label if rule is not None else str(term).lower()
        for term, rule in zip(frame["term"], rules, strict=True)
    ]


def _rule_counts(rules: Sequence[TargetRule | None]) -> tuple[tuple[str, int, int], ...]:
    """Sampled occurrences per admitting rule line, as (source, line number, count)."""
    counts = Counter((rule.source, rule.line_number) for rule in rules if rule is not None)
    return tuple((source, line, count) for (source, line), count in sorted(counts.items()))


def _word_mix(
    frame: pd.DataFrame,
    rules: Sequence[TargetRule | None],
    axis: AnalysisAxis,
    comparison_groups: Sequence[str],
    *,
    units: np.ndarray,
    weights: np.ndarray,
    seed: int,
    permutations: int,
) -> WordMix | None:
    """The words' mix and change points; None when one word carries the concept."""
    words = pd.Series(_word_labels(frame, rules))
    sizes = words.value_counts()
    if len(sizes) < 2:
        return None
    raw = {word: position for position, word in enumerate(sizes.index)}
    communities = [
        BinnedCommunitySummary(
            label=str(word), raw_label=position, size=int(size), share=size / len(words),
            color=SENSE_PALETTE[position % len(SENSE_PALETTE)], examples=[],
        )
        for position, (word, size) in enumerate(sizes.items())
    ]
    labels = words.map(raw).to_numpy()
    mix, _caption = _sense_mix(frame, labels, communities, axis, comparison_groups,
                               weights=weights)
    change_points = _change_points(
        frame, labels, mix,
        {community.raw_label: community.label for community in communities[:MAX_DISPLAY_SENSES]},
        axis, units=units, weights=weights, seed=seed, permutations=permutations,
    )
    return WordMix(mix, change_points)


def _frequency(
    frame: pd.DataFrame,
    axis: AnalysisAxis,
    words: Mapping[int, int],
    available: int,
    *,
    units: np.ndarray,
    weights: np.ndarray,
    seed: int,
    permutations: int,
) -> Frequency | None:
    """Observations per million words in each bin, with intervals and change points.

    ``available`` counts the concept's observations (unique groups on a
    category axis), of which ``frame`` is a sample.
    """
    exposure = np.asarray([words.get(int(key), 0) for key in axis.keys], dtype=float)
    if not exposure.any() or frame.empty:
        return None
    sampled = frame["occurrence_id"].nunique() if axis.is_category else len(frame)
    fraction = sampled / available
    key_index = {int(key): position for position, key in enumerate(axis.keys)}
    bins = np.asarray([key_index[int(key)] for key in frame["bin"]], dtype=np.int64)
    counts = np.bincount(bins, minlength=len(exposure)).astype(float)
    scaled = fraction * exposure
    safe = np.where(scaled > 0, scaled, 1.0)
    resampled = np.stack([
        np.bincount(bins, weights=weight, minlength=len(exposure)) for weight in weights
    ])
    tail = (1.0 - INTERVAL_LEVEL) / 2.0
    # The wider of the bootstrap and the exact Poisson interval on the sampled
    # count, so that a bin of one unit does not look certain.
    poisson_low = np.where(counts > 0, chi2.ppf(tail, 2 * counts) / 2, 0.0)
    poisson_high = chi2.ppf(1.0 - tail, 2 * counts + 2) / 2
    low = np.minimum(np.quantile(resampled, tail, axis=0), poisson_low) / safe * 1e6
    high = np.maximum(np.quantile(resampled, 1.0 - tail, axis=0), poisson_high) / safe * 1e6
    present = scaled > 0

    def rates(values: np.ndarray) -> tuple[float | None, ...]:
        return tuple(
            round(float(value), 4) if shown else None
            for value, shown in zip(values, present, strict=True)
        )

    return Frequency(
        bin_labels=tuple(axis.labels),
        rates=rates(counts / safe * 1e6),
        low=rates(low),
        high=rates(high),
        occurrences=tuple(round(count / fraction) for count in counts),
        words=tuple(int(value) for value in exposure),
        categorical=axis.is_category,
        x_title=f"{axis.title}, {axis.description}",
        change_points=None if axis.is_category else _frequency_change_points(
            bins, scaled, units=units, weights=weights, seed=seed,
            permutations=permutations,
        ),
    )
