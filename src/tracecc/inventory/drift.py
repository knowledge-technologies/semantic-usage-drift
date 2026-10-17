"""Context drift: how a concept's contexts change over the axis, read from the data.

The occurrences' vectors are the clustering's (each word form centered, so a
word replacing another is not a change of context). The axis is split into
``DRIFT_SPANS`` spans of about equal occurrence counts, and the directions
along which the span averages differ most are the principal axes of their
weighted between-span covariance. An axis is shown when its variance and its
spread both pass a permutation test that moves whole units between spans (each
compared with the same-ranked axis of the permutations, as in parallel
analysis); at most
``DRIFT_MAX_AXES`` are shown, in order, and the first that fails ends the list.

Each axis is oriented so that later spans lie toward its "+" end. Per bin, the
report charts the share of occurrences on the "+" side of the median position,
with change points by the same method as the sense mix. Each end is described
by the context words most typical of it and by passages, both taken from the
occurrences farthest along the axis relative to their own bin, so that what
merely differs between periods (spelling, OCR, which periodicals exist) does
not describe the axis. Paths follow the span averages of all occurrences and
of each displayed sense on the axes, to show whether the senses drift together.
The axes hardly depend on the number of spans: for the sPeriodika poverty
concepts, Axis 1 found with 4, 8 or 16 spans, or from a cubic in the year, has
a cosine of at least 0.88 (mostly 0.98) with the one found with 8.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

import duckdb
import numpy as np
import pandas as pd

from tracecc.axis import AnalysisAxis
from tracecc.inventory.changepoints import _change_points
from tracecc.inventory.communities import _community_examples
from tracecc.inventory.mix import _sense_mix
from tracecc.inventory.model import (
    CHANGE_LEVEL,
    CHANGE_PERMUTATIONS,
    DRIFT_EXAMPLES,
    DRIFT_MAX_AXES,
    DRIFT_MIN_SENSE_OCCURRENCES,
    DRIFT_POLE_MAX,
    DRIFT_POLE_SHARE,
    DRIFT_SPANS,
    DRIFT_WORDS,
    OTHER_SENSE_COLOR,
    BinnedCommunitySummary,
    CommunityExample,
    Drift,
    DriftAxis,
    DriftPath,
)
from tracecc.matcher import WORD_TOKEN_PATTERN
from tracecc.report_data import occurrence_context_examples

PLUS_END = "+ end"
MINUS_END = "- end"
END_COLORS = ("#c2410c", "#2563eb")
ALL_OCCURRENCES = "All occurrences"
# Fewest occurrences for which drift is estimated, and shortest context word.
MIN_DRIFT_OCCURRENCES = 200
MIN_WORD_LENGTH = 3
# A word must occur in this many contexts of the two ends together.
MIN_WORD_CONTEXTS = 5


def _context_drift(
    connection: duckdb.DuckDBPyConnection,
    frame: pd.DataFrame,
    axis: AnalysisAxis,
    *,
    units: np.ndarray,
    weights: np.ndarray,
    concept_id: str,
    context_words: int,
    labels: np.ndarray | None = None,
    communities: Sequence[BinnedCommunitySummary] = (),
    show_fields: Sequence[str] = (),
    seed: int,
) -> Drift | None:
    """The drift axes of one concept; None on a category axis or a small sample.

    ``labels`` (each occurrence's sense) and ``communities`` (the displayed
    senses) add one path per sense to the path of all occurrences.
    """
    if axis.is_category or len(frame) < MIN_DRIFT_OCCURRENCES:
        return None
    vectors = np.vstack([np.asarray(vector, dtype=float) for vector in frame["vector"]])
    vectors -= vectors.mean(axis=0)
    keys = frame["bin"].to_numpy()
    periods = _equal_spans(keys, axis, DRIFT_SPANS)
    spans = _span_index(keys, periods)
    if len(periods) < 3:
        return None

    observed = _between_spans(vectors, spans, len(periods))
    unit_spans = np.zeros(int(units.max()) + 1, dtype=np.int64)
    unit_spans[units] = spans
    rng = np.random.default_rng(seed)
    null_values, null_spreads = [], []
    for _ in range(CHANGE_PERMUTATIONS):
        permuted = _between_spans(vectors, rng.permutation(unit_spans)[units], len(periods))
        null_values.append(permuted[1][:DRIFT_MAX_AXES])
        null_spreads.append([
            _spread(vectors, permuted[0], permuted[2][:, k])[0] for k in range(DRIFT_MAX_AXES)
        ])
    null_values = np.asarray(null_values)
    null_spreads = np.asarray(null_spreads)

    means, values, directions = observed
    total = float(values.sum())
    axes, shown = [], []
    for k in range(min(DRIFT_MAX_AXES, len(values))):
        if values[k] <= np.quantile(null_values[:, k], 1.0 - CHANGE_LEVEL):
            break
        direction = directions[:, k]
        spread, span_means = _spread(vectors, means, direction)
        null_spread = float(np.quantile(null_spreads[:, k], 1.0 - CHANGE_LEVEL))
        if spread <= null_spread:
            break
        if np.corrcoef(span_means, np.arange(len(span_means)))[0, 1] < 0:
            direction, span_means = -direction, -span_means
        shown.append(direction / float((vectors @ direction).std()))
        axes.append(_drift_axis(
            connection, frame, axis, vectors @ direction, direction,
            spread=spread,
            null_spread=null_spread,
            share=float(values[k]) / total if total else 0.0,
            span_means=span_means,
            units=units, weights=weights, concept_id=concept_id,
            context_words=context_words, show_fields=show_fields, seed=seed,
        ))
    paths = _drift_paths(vectors, spans, len(periods), shown, labels, communities)
    return Drift(tuple(label for label, _keys in periods), tuple(axes), paths)


def _equal_spans(
    bins: np.ndarray, axis: AnalysisAxis, count: int,
) -> list[tuple[str, tuple[int, ...]]]:
    """``count`` labelled spans of whole bins with about equal occurrence counts."""
    counts = pd.Series(bins).value_counts().reindex(list(axis.keys), fill_value=0)
    before = counts.cumsum().to_numpy() - counts.to_numpy()
    chunks = np.minimum((before * count) // max(int(counts.sum()), 1), count - 1)
    occupied = np.flatnonzero(counts.to_numpy() > 0)
    spans = [
        (int(members[0]), int(members[-1]))
        for chunk in np.unique(chunks[occupied])
        for members in [occupied[chunks[occupied] == chunk]]
    ]
    return [
        (
            axis.labels[first] if first == last else f"{axis.labels[first]} to {axis.labels[last]}",
            tuple(axis.keys[first:last + 1]),
        )
        for first, last in spans
    ]


def _span_index(bins: np.ndarray, spans: list[tuple[str, tuple[int, ...]]]) -> np.ndarray:
    """Each occurrence's span."""
    index = np.full(len(bins), -1, dtype=np.int64)
    for position, (_label, keys) in enumerate(spans):
        index[np.isin(bins, keys)] = position
    return index


def _drift_paths(
    vectors: np.ndarray,
    spans: np.ndarray,
    count: int,
    directions: list[np.ndarray],
    labels: np.ndarray | None,
    communities: Sequence[BinnedCommunitySummary],
) -> tuple[DriftPath, ...]:
    """Span averages on the shown axes (scaled to SD units): all occurrences, then each sense."""
    if not directions:
        return ()
    positions = np.column_stack([vectors @ direction for direction in directions])
    groups = [(ALL_OCCURRENCES, OTHER_SENSE_COLOR, np.ones(len(vectors), dtype=bool), 1)]
    if labels is not None:
        groups += [
            (community.label, community.color, labels == community.raw_label,
             DRIFT_MIN_SENSE_OCCURRENCES)
            for community in communities
        ]
    paths = []
    for label, color, members, least in groups:
        points = []
        for span in range(count):
            inside = members & (spans == span)
            if inside.sum() < least:
                continue
            mean = positions[inside].mean(axis=0)
            points.append((span, round(float(mean[0]), 4),
                           round(float(mean[1]), 4) if len(mean) > 1 else None))
        if len(points) > 1:
            paths.append(DriftPath(label, color, tuple(points)))
    return tuple(paths)


def _between_spans(
    vectors: np.ndarray, spans: np.ndarray, count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Span averages, and the eigenvalues (descending) and vectors of their covariance.

    The covariance weighs each span by its occurrences; the vectors are centered.
    """
    sizes = np.bincount(spans, minlength=count).astype(float)
    sums = np.stack([
        np.bincount(spans, weights=vectors[:, column], minlength=count)
        for column in range(vectors.shape[1])
    ], axis=1)
    means = sums / np.maximum(sizes, 1.0)[:, None]
    covariance = (means * sizes[:, None]).T @ means / len(vectors)
    values, directions = np.linalg.eigh(covariance)
    order = np.argsort(values)[::-1]
    return means, values[order], directions[:, order]


def _spread(
    vectors: np.ndarray, means: np.ndarray, direction: np.ndarray,
) -> tuple[float, np.ndarray]:
    """The range of the span averages along a direction, in occurrence standard deviations."""
    span_means = means @ direction
    deviation = float((vectors @ direction).std())
    if not deviation:
        return 0.0, span_means / 1.0
    return float(np.ptp(span_means)) / deviation, span_means / deviation


def _drift_axis(
    connection: duckdb.DuckDBPyConnection,
    frame: pd.DataFrame,
    axis: AnalysisAxis,
    positions: np.ndarray,
    direction: np.ndarray,
    *,
    spread: float,
    null_spread: float,
    share: float,
    span_means: np.ndarray,
    units: np.ndarray,
    weights: np.ndarray,
    concept_id: str,
    context_words: int,
    show_fields: Sequence[str],
    seed: int,
) -> DriftAxis:
    """One axis: its share past the median per bin, change points, words and passages."""
    sides = (positions <= np.median(positions)).astype(np.int64)
    ends = [
        BinnedCommunitySummary(
            label=label, raw_label=raw, size=int((sides == raw).sum()),
            share=float((sides == raw).mean()), color=color, examples=[],
        )
        for raw, (label, color) in enumerate(zip((PLUS_END, MINUS_END), END_COLORS, strict=True))
    ]
    mix, _caption = _sense_mix(frame, sides, ends, axis, weights=weights)
    change_points = _change_points(
        frame, sides, mix, {0: PLUS_END, 1: MINUS_END}, axis,
        units=units, weights=weights, seed=seed,
    )

    # The ends: farthest along the axis relative to the occurrence's own bin.
    relative = positions - pd.Series(positions).groupby(frame["bin"].to_numpy()).transform(
        "mean"
    ).to_numpy()
    size = int(min(DRIFT_POLE_MAX, max(MIN_DRIFT_OCCURRENCES // 10, DRIFT_POLE_SHARE * len(frame))))
    order = np.argsort(relative)
    plus, minus = order[::-1][:size], order[:size]
    contexts = occurrence_context_examples(
        connection,
        concept_id=concept_id,
        occurrence_ids=[str(value) for value in frame["occurrence_id"].iloc[np.r_[plus, minus]]],
        context_words=context_words,
        show_fields=show_fields,
    )
    plus_words, minus_words = _end_words(
        _context_words(frame, plus, contexts), _context_words(frame, minus, contexts)
    )

    def examples(rows: np.ndarray, sign: float) -> tuple[CommunityExample, ...]:
        return tuple(_community_examples(
            frame.iloc[rows[:DRIFT_EXAMPLES]], sign * direction, context_examples=contexts,
            fallback_term=concept_id,
        ))

    return DriftAxis(
        spread=spread,
        null_spread=null_spread,
        share=share,
        span_means=tuple(round(float(value), 4) for value in span_means),
        mix=mix,
        change_points=change_points,
        words=(plus_words, minus_words),
        examples=(examples(plus, 1.0), examples(minus, -1.0)),
    )


def _context_words(
    frame: pd.DataFrame, rows: np.ndarray, contexts: dict[str, dict[str, object]],
) -> list[set[str]]:
    """The distinct context words of each occurrence, without the occurrence itself."""
    result = []
    for occurrence_id in frame["occurrence_id"].iloc[rows]:
        loaded = contexts.get(str(occurrence_id))
        if loaded is None:
            continue
        text = str(loaded["context_text"])
        start, end = loaded.get("highlight_start"), loaded.get("highlight_end")
        if isinstance(start, int) and isinstance(end, int):
            text = f"{text[:start]} {text[end:]}"
        result.append({
            word for word in (token.casefold() for token in WORD_TOKEN_PATTERN.findall(text))
            if len(word) >= MIN_WORD_LENGTH and not word.isdigit()
        })
    return result


def _end_words(
    plus: list[set[str]], minus: list[set[str]],
) -> tuple[tuple[tuple[str, float], ...], tuple[tuple[str, float], ...]]:
    """Words typical of each end: log-odds with an informative Dirichlet prior.

    The prior is the two ends' pooled counts (Monroe, Colaresi and Quinn
    2008); a word is listed when its z-score passes the two-sided 95% level.
    """
    first, second = Counter(), Counter()
    for words in plus:
        first.update(words)
    for words in minus:
        second.update(words)
    pooled = first + second
    prior_total = float(sum(pooled.values()))
    first_total, second_total = float(sum(first.values())), float(sum(second.values()))
    scores = {}
    for word, prior in pooled.items():
        if prior < MIN_WORD_CONTEXTS:
            continue
        a, b = first[word] + prior, second[word] + prior
        delta = (np.log(a / (first_total + prior_total - a))
                 - np.log(b / (second_total + prior_total - b)))
        scores[word] = float(delta / np.sqrt(1.0 / a + 1.0 / b))
    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    z = 1.959963984540054
    return (
        tuple((word, round(score, 2)) for word, score in ranked[:DRIFT_WORDS] if score > z),
        tuple((word, round(score, 2)) for word, score in ranked[::-1][:DRIFT_WORDS] if score < -z),
    )
