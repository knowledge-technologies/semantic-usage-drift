"""Context drift: how a concept's contexts change over the axis, read from the data.

The occurrences' vectors are the clustering's (each concept word and each rule
within it centered, so a word replacing another is not a change of context). The axis is split into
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
from dataclasses import dataclass

import duckdb
import numpy as np
import pandas as pd
from scipy import sparse

from tracecc.axis import AnalysisAxis
from tracecc.inventory.changepoints import BATCH, _change_points
from tracecc.inventory.communities import _community_examples
from tracecc.inventory.mix import _sense_mix
from tracecc.inventory.model import (
    CHANGE_LEVEL,
    CHANGE_PERMUTATIONS,
    DRIFT_EXAMPLES,
    DRIFT_MAX_AXES,
    DRIFT_MIN_SENSE_OCCURRENCES,
    DRIFT_NEIGHBOUR_CONTEXTS,
    DRIFT_NEIGHBOURS,
    DRIFT_POLE_MAX,
    DRIFT_POLE_SHARE,
    DRIFT_SPANS,
    DRIFT_WORDS,
    OTHER_SENSE_COLOR,
    USAGE_WORD_SAMPLE,
    BinnedCommunitySummary,
    ChangePoints,
    CommunityExample,
    Drift,
    DriftAxis,
    DriftPath,
    DriftWord,
    SenseMix,
)
from tracecc.matcher import WORD_TOKEN_PATTERN
from tracecc.report_data import occurrence_context_examples

# The ends of an axis are named by their colors in every chart and list: the
# "+" end, toward which later spans lie, orange; the "-" end blue.
PLUS_END = "Orange"
MINUS_END = "Blue"
END_COLORS = ("#ea580c", "#2563eb")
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
    word_labels: Sequence[str] | None = None,
    show_fields: Sequence[str] = (),
    seed: int,
    permutations: int = CHANGE_PERMUTATIONS,
) -> Drift | None:
    """The drift axes of one concept; None on a category axis or a small sample.

    ``labels`` (each occurrence's sense) and ``communities`` (the displayed
    senses) add one path per sense to the path of all occurrences. ``word_labels``
    (each occurrence's concept word, as in the word mix) tell which concept words
    each end and each typical context word come with.
    """
    fitted = _fit_axes(frame, axis, units=units, seed=seed, permutations=permutations)
    if fitted is None:
        return None
    vectors, periods, spans, found = fitted
    axes = tuple(
        _drift_axis(
            connection, frame, axis, vectors @ item.direction, item.direction,
            spread=item.spread, null_spread=item.null_spread, share=item.share,
            span_means=item.span_means, units=units, weights=weights, concept_id=concept_id,
            context_words=context_words, word_labels=word_labels,
            show_fields=show_fields, seed=seed, permutations=permutations,
        )
        for item in found
    )
    shown = [item.direction / float((vectors @ item.direction).std()) for item in found]
    paths = _drift_paths(vectors, spans, len(periods), shown, labels, communities)
    return Drift(tuple(label for label, _keys in periods), axes, paths)


def drift_axis_changes(
    frame: pd.DataFrame,
    axis: AnalysisAxis,
    *,
    units: np.ndarray,
    weights: np.ndarray,
    seed: int,
    permutations: int,
) -> tuple[tuple[np.ndarray, ChangePoints | None], ...]:
    """Each drift axis's direction and change points, without words or passages.

    What another run with another seed needs to tell whether it finds the same
    axes and their changes (``tracecc.inventory.agreement``).
    """
    fitted = _fit_axes(frame, axis, units=units, seed=seed, permutations=permutations)
    if fitted is None:
        return ()
    vectors, _periods, _spans, found = fitted
    return tuple(
        (item.direction, _axis_changes(
            frame, vectors @ item.direction, axis, units=units, weights=weights, seed=seed,
            permutations=permutations,
        )[1])
        for item in found
    )


@dataclass(frozen=True)
class _FittedAxis:
    """An axis that passes the permutation test, oriented so that later spans lie "+"."""

    direction: np.ndarray
    spread: float
    null_spread: float
    share: float
    span_means: np.ndarray


def _fit_axes(
    frame: pd.DataFrame, axis: AnalysisAxis, *, units: np.ndarray, seed: int, permutations: int,
) -> tuple[np.ndarray, list[tuple[str, tuple[int, ...]]], np.ndarray, list[_FittedAxis]] | None:
    """The centered vectors, the spans, each occurrence's span and the axes that pass.

    None on a category axis, a small sample or fewer than three spans.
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
    covariance = vectors.T @ vectors / len(vectors)
    nulls = [
        _null_axes(vectors, covariance, np.stack([
            rng.permutation(unit_spans)[units] for _ in range(min(BATCH, permutations - offset))
        ]), len(periods))
        for offset in range(0, permutations, BATCH)
    ]
    null_values = np.concatenate([values for values, _spreads in nulls])
    null_spreads = np.concatenate([spreads for _values, spreads in nulls])

    means, values, directions = observed
    total = float(values.sum())
    found = []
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
        found.append(_FittedAxis(
            direction, spread, null_spread, float(values[k]) / total if total else 0.0,
            span_means,
        ))
    return vectors, periods, spans, found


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


def _null_axes(
    vectors: np.ndarray, covariance: np.ndarray, spans: np.ndarray, count: int,
) -> tuple[np.ndarray, np.ndarray]:
    """The leading ``DRIFT_MAX_AXES`` eigenvalues and spreads of a stack of span assignments.

    As ``_between_spans`` and ``_spread`` for each row of ``spans``, from the
    span-by-span matrix the between-span covariance shares its nonzero
    eigenvalues with; ``covariance`` is that of the (centered) occurrences.
    """
    stack, size = spans.shape
    rows = (np.arange(stack)[:, None] * count + spans).ravel()
    onehot = sparse.csr_matrix(
        (np.ones(stack * size), (rows, np.tile(np.arange(size), stack))),
        shape=(stack * count, size),
    )
    sizes = np.bincount(rows, minlength=stack * count).reshape(stack, count).astype(float)
    means = np.asarray(onehot @ vectors).reshape(stack, count, -1)
    means /= np.maximum(sizes, 1.0)[..., None]
    weighted = means * np.sqrt(sizes / size)[..., None]
    values, small = np.linalg.eigh(weighted @ weighted.transpose(0, 2, 1))
    values = values[:, ::-1][:, :DRIFT_MAX_AXES]
    small = small[:, :, ::-1][:, :, :DRIFT_MAX_AXES]
    directions = weighted.transpose(0, 2, 1) @ small
    directions /= np.sqrt(np.maximum(values, np.finfo(float).tiny))[:, None, :]
    deviation = np.sqrt(np.einsum("sda,de,sea->sa", directions, covariance, directions))
    spread = np.ptp(means @ directions, axis=1)
    return values, np.divide(spread, deviation, out=np.zeros_like(spread), where=deviation > 0)


def _spread(
    vectors: np.ndarray, means: np.ndarray, direction: np.ndarray,
) -> tuple[float, np.ndarray]:
    """The range of the span averages along a direction, in occurrence standard deviations."""
    span_means = means @ direction
    deviation = float((vectors @ direction).std())
    if not deviation:
        return 0.0, span_means / 1.0
    return float(np.ptp(span_means)) / deviation, span_means / deviation


def _axis_changes(
    frame: pd.DataFrame,
    positions: np.ndarray,
    axis: AnalysisAxis,
    *,
    units: np.ndarray,
    weights: np.ndarray,
    seed: int,
    permutations: int,
) -> tuple[SenseMix, ChangePoints | None]:
    """The share of each bin's occurrences on each side of the median, and its changes."""
    sides = (positions <= np.median(positions)).astype(np.int64)
    ends = [
        BinnedCommunitySummary(
            label=label, raw_label=raw, size=int((sides == raw).sum()),
            share=float((sides == raw).mean()), color=color, examples=[],
        )
        for raw, (label, color) in enumerate(zip((PLUS_END, MINUS_END), END_COLORS, strict=True))
    ]
    mix, _caption = _sense_mix(frame, sides, ends, axis, weights=weights)
    return mix, _change_points(
        frame, sides, mix, {0: PLUS_END, 1: MINUS_END}, axis,
        units=units, weights=weights, seed=seed, permutations=permutations,
    )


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
    word_labels: Sequence[str] | None,
    show_fields: Sequence[str],
    seed: int,
    permutations: int,
) -> DriftAxis:
    """One axis: its share past the median per bin, change points, words and passages."""
    mix, change_points = _axis_changes(
        frame, positions, axis, units=units, weights=weights, seed=seed,
        permutations=permutations,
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
    plus_tokens = _context_tokens(frame, plus, contexts)
    minus_tokens = _context_tokens(frame, minus, contexts)
    plus_words, minus_words = _end_words(
        [_kept(parts) for _row, parts in plus_tokens],
        [_kept(parts) for _row, parts in minus_tokens],
    )
    # Concept words only say something when the concept has more than one.
    named = word_labels if word_labels is not None and len(set(word_labels)) > 1 else None

    def examples(rows: np.ndarray, sign: float) -> tuple[CommunityExample, ...]:
        # The farthest occurrences, one per document.
        documents = frame["document_id"].iloc[rows].to_numpy()
        first = rows[np.sort(np.unique(documents, return_index=True)[1])][:DRIFT_EXAMPLES]
        return tuple(_community_examples(
            frame.iloc[first], sign * direction, context_examples=contexts,
            fallback_term=concept_id,
        ))

    deviation = float(positions.std())
    return DriftAxis(
        direction=direction,
        positions=positions / deviation if deviation > 0 else positions,
        spread=spread,
        null_spread=null_spread,
        share=share,
        span_means=tuple(round(float(value), 4) for value in span_means),
        mix=mix,
        change_points=change_points,
        words=(_with_neighbours(plus_words, plus_tokens, named),
               _with_neighbours(minus_words, minus_tokens, named)),
        concept_words=(
            () if named is None else (_concept_words(named, plus), _concept_words(named, minus))
        ),
        examples=(examples(plus, 1.0), examples(minus, -1.0)),
    )


def _usage_words(
    connection: duckdb.DuckDBPyConnection,
    frame: pd.DataFrame,
    labels: np.ndarray,
    communities: Sequence[BinnedCommunitySummary],
    *,
    concept_id: str,
    context_words: int,
    word_labels: Sequence[str] | None = None,
    seed: int,
) -> dict[int, tuple[tuple[DriftWord, ...], tuple[tuple[str, float, float], ...]]]:
    """The context words typical of each usage against the rest of the concept.

    The contexts come from a random sample of at most ``USAGE_WORD_SAMPLE`` of the
    concept's occurrences, and a usage's words are those of the drift ends' test, on
    its occurrences in the sample against the other occurrences there. So they
    describe the whole usage, not only the passages nearest its centre.
    ``word_labels`` (each occurrence's concept word) add the concept words each
    usage, and each of its words, comes with. Keys are the usages' raw labels.
    """
    unique = np.flatnonzero(~frame["occurrence_id"].duplicated().to_numpy())
    rng = np.random.default_rng(seed)
    rows = np.sort(rng.choice(unique, size=min(USAGE_WORD_SAMPLE, len(unique)), replace=False))
    contexts = occurrence_context_examples(
        connection,
        concept_id=concept_id,
        occurrence_ids=[str(value) for value in frame["occurrence_id"].iloc[rows]],
        context_words=context_words,
    )
    tokens = _context_tokens(frame, rows, contexts)
    kept = [(row, _kept(parts)) for row, parts in tokens]
    named = word_labels if word_labels is not None and len(set(word_labels)) > 1 else None
    result = {}
    for community in communities:
        raw = community.raw_label
        own = [words for row, words in kept if labels[row] == raw]
        rest = [words for row, words in kept if labels[row] != raw]
        words = _end_words(own, rest)[0] if own and rest else ()
        result[raw] = (
            _with_neighbours(words, [item for item in tokens if labels[item[0]] == raw], named),
            () if named is None else _concept_words(named, np.flatnonzero(labels == raw)),
        )
    return result


def _context_tokens(
    frame: pd.DataFrame, rows: np.ndarray, contexts: dict[str, dict[str, object]],
) -> list[tuple[int, tuple[list[str], ...]]]:
    """Each occurrence's frame row and casefolded context words before and after it."""
    result = []
    for row, occurrence_id in zip(rows, frame["occurrence_id"].iloc[rows], strict=True):
        loaded = contexts.get(str(occurrence_id))
        if loaded is None:
            continue
        text = str(loaded["context_text"])
        start, end = loaded.get("highlight_start"), loaded.get("highlight_end")
        parts = (text[:start], text[end:]) if isinstance(start, int) and isinstance(end, int) \
            else (text,)
        result.append((int(row), tuple(
            [token.casefold() for token in WORD_TOKEN_PATTERN.findall(part)] for part in parts
        )))
    return result


def _counted(word: str) -> bool:
    return len(word) >= MIN_WORD_LENGTH and not word.isdigit()


def _kept(parts: tuple[list[str], ...]) -> set[str]:
    """The distinct context words of one occurrence that are counted."""
    return {word for part in parts for word in part if _counted(word)}


def _with_neighbours(
    words: tuple[tuple[str, float], ...], tokens: list[tuple[int, tuple[list[str], ...]]],
    word_labels: Sequence[str] | None,
) -> tuple[DriftWord, ...]:
    """Each typical word with the counted words most often right next to it at its end,
    and the concept words of the occurrences it comes with."""
    result = []
    for word, z in words:
        neighbours: Counter[str] = Counter()
        targets: Counter[str] = Counter()
        contexts = 0
        for row, parts in tokens:
            found = set()
            for part in parts:
                for index, token in enumerate(part):
                    if token != word:
                        continue
                    found.update(
                        part[other] for other in (index - 1, index + 1)
                        if 0 <= other < len(part) and _counted(part[other])
                        and part[other] != word
                    )
            if any(word in part for part in parts):
                contexts += 1
                if word_labels is not None:
                    targets[word_labels[row]] += 1
            neighbours.update(sorted(found))
        result.append(DriftWord(word, z, contexts, tuple(
            (neighbour, count) for neighbour, count in neighbours.most_common(DRIFT_NEIGHBOURS)
            if count >= DRIFT_NEIGHBOUR_CONTEXTS
        ), tuple(targets.most_common())))
    return tuple(result)


def _concept_words(
    word_labels: Sequence[str], rows: np.ndarray,
) -> tuple[tuple[str, float, float], ...]:
    """Each concept word's share of an end's occurrences and of all, largest at the end first."""
    overall = Counter(word_labels)
    here = Counter(word_labels[int(row)] for row in rows)
    return tuple(
        (word, count / len(rows), overall[word] / len(word_labels))
        for word, count in here.most_common()
    )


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
