"""Change points: periods over the axis within which a concept's sense mix is stable.

The sampled occurrences of each bin are counts over the displayed senses
(and "Other"). A segmentation splits the occupied bins into periods; its cost
is the multinomial negative log-likelihood of the counts under one sense mix
per period. The best segmentation for a penalty per breakpoint is found
exactly by dynamic programming, with periods of at least
``CHANGE_MIN_PERIOD_BINS`` bins.

Units (documents, or the report's ``resample_by`` metadata, such as issues)
are the independent evidence. The penalty is the ``1 - CHANGE_LEVEL``
quantile of the best single-split gain after permuting the bins between
units, so that a series without change rarely gets a breakpoint. With
thousands of occurrences almost any difference passes, so a breakpoint must
also shift at least ``CHANGE_MIN_SHIFT`` of the usage (the total variation
distance between the two periods' sense mixes), measured at its lower
``CHANGE_LEVEL`` bootstrap bound, since the observed shift between small
samples is inflated by noise. Weaker breakpoints are merged away, the weakest
first.

Event bins stand out from their neighbouring bins (``CHANGE_EVENT_NEIGHBOURS``
on each side) by the same tests. They are left out of the segmentation, so
that a one-bin spike is an event rather than a short period. Bootstrap
resamples of units give each breakpoint its support and range.

Each displayed sense also gets its own change points, by the same method on
two columns (the sense and the rest of the concept), so that a change in a
small sense, too small to shift much of the mix, is found too. Its effect is
Cohen's h between the sense's shares, at least ``SENSE_MIN_EFFECT``, and its
penalty is the quantile of the largest gain over all senses in each
permutation, so that more senses do not mean more chance breakpoints.

A concept's frequency gets change points by the same method on two columns
per bin: its sampled occurrences and the rest of the bin's words, scaled to
the sample. With rare words this binomial is a Poisson rate. The effect is
the rate ratio, at least ``FREQUENCY_MIN_RATIO``. Its permutation places each
unit's occurrences in a random bin, in proportion to the bins' words, since
units without an occurrence are not in the sample; its bootstrap resamples
the occurrences and keeps the words fixed.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from itertools import pairwise

import numpy as np
import pandas as pd

from tracecc.axis import AnalysisAxis
from tracecc.inventory.model import (
    BOOTSTRAP_RESAMPLES,
    CHANGE_LEVEL,
    CHANGE_MIN_PERIOD_BINS,
    CHANGE_MIN_SHIFT,
    CHANGE_PERMUTATIONS,
    FREQUENCY_MIN_RATIO,
    MIN_SHARE_SAMPLES,
    SENSE_MIN_EFFECT,
    Breakpoint,
    ChangePoints,
    EventBin,
    SenseChangePoints,
    SenseMix,
    SenseShift,
)
from tracecc.inventory.uncertainty import weighted_tables

# Senses listed for each breakpoint or event bin, largest change first.
LISTED_SENSES = 2
# Bins on each side that an event bin is compared with.
CHANGE_EVENT_NEIGHBOURS = 2

# The lower bound of the shift between two groups of rows, from their row masks.
ShiftBound = Callable[[np.ndarray, np.ndarray], float]
# The senses a breakpoint or event bin lists, from the mixes before and after.
Describe = Callable[[np.ndarray, np.ndarray], tuple[SenseShift, ...]]


@dataclass(frozen=True)
class _Measure:
    """How large a change between two mixes is, and the least that counts."""

    effect: Callable[[np.ndarray, np.ndarray], float]
    threshold: float


def _change_points(
    frame: pd.DataFrame,
    labels: np.ndarray,
    sense_mix: SenseMix,
    sense_labels: dict[int, str],
    axis: AnalysisAxis,
    *,
    units: np.ndarray,
    weights: np.ndarray,
    seed: int,
) -> ChangePoints | None:
    """Periods, breakpoints and event bins of one concept; None on a category axis.

    ``sense_labels`` maps raw cluster labels to the sense-mix labels; any
    other label counts as "Other". ``units`` codes each observation's unit,
    and ``weights`` are its bootstrap weights (resamples x observations).
    """
    if axis.is_category or frame.empty:
        return None
    names = [label for label, _color in sense_mix.senses]
    index = {name: position for position, name in enumerate(names)}
    other = index.get("Other", len(names) - 1)
    senses = np.asarray([index.get(sense_labels.get(int(label), ""), other) for label in labels])
    key_index = {key: position for position, key in enumerate(axis.keys)}
    bins = np.asarray([key_index[int(key)] for key in frame["bin"]])
    occupied = np.flatnonzero(np.bincount(bins, minlength=len(axis.keys)))
    if len(occupied) < 2 * CHANGE_MIN_PERIOD_BINS:
        return ChangePoints(((int(occupied[0]), int(occupied[-1])),), (), (), 0.0)
    rows = np.searchsorted(occupied, bins)
    shape = (len(occupied), len(names))
    observed = weighted_tables(rows, senses, np.ones((1, len(rows))), shape)[0]
    resampled = weighted_tables(rows, senses, weights, shape)
    columns = [position for position, name in enumerate(names) if name != "Other"]
    if len(columns) < 2:
        columns = []  # One sense: its share against "Other" is the whole mix.

    # Permute bins between units: each unit keeps its occurrences.
    unit_rows = np.zeros(int(units.max()) + 1, dtype=np.int64)
    unit_rows[units] = rows
    rng = np.random.default_rng(seed)
    gains, sense_gains = [], []
    for _ in range(CHANGE_PERMUTATIONS):
        permuted = weighted_tables(
            rng.permutation(unit_rows)[units], senses, np.ones((1, len(rows))), shape
        )[0]
        gains.append(_best_single_split_gain(permuted))
        sense_gains.append(max(
            (_best_single_split_gain(_sense_table(permuted, column)) for column in columns),
            default=0.0,
        ))
    penalty = float(np.quantile(gains, 1.0 - CHANGE_LEVEL))
    sense_penalty = float(np.quantile(sense_gains, 1.0 - CHANGE_LEVEL))

    periods, breakpoints, events = _segment(
        observed, resampled, occupied, penalty, _MIX_SHIFT,
        lambda before, after: _shifts(names, before, after),
    )
    by_sense = []
    for column in columns:
        def describe(before: np.ndarray, after: np.ndarray, name: str = names[column]):
            return (SenseShift(name, float(before[0]), float(after[0])),)

        by_sense.append(SenseChangePoints(names[column], *_segment(
            _sense_table(observed, column), _sense_table(resampled, column), occupied,
            sense_penalty, _SENSE_EFFECT, describe,
        )))
    return ChangePoints(
        periods, breakpoints, events, penalty, tuple(by_sense), sense_penalty
    )


def _frequency_change_points(
    bins: np.ndarray,
    exposure: np.ndarray,
    *,
    units: np.ndarray,
    weights: np.ndarray,
    seed: int,
) -> ChangePoints:
    """Periods of a stable rate: occurrences per word over the bins.

    ``bins`` holds each sampled observation's bin index, ``exposure`` each
    bin's words times the sampled share of the concept's observations, and
    ``units`` and ``weights`` are as for ``_change_points``.
    """
    occupied = np.flatnonzero(exposure > 0)
    if len(occupied) < 2 * CHANGE_MIN_PERIOD_BINS:
        return ChangePoints(((int(occupied[0]), int(occupied[-1])),), (), (), 0.0)
    position = np.full(len(exposure), -1, dtype=np.int64)
    position[occupied] = np.arange(len(occupied))
    rows = position[bins]
    words = exposure[occupied]

    def table(counts: np.ndarray) -> np.ndarray:
        return np.stack([counts, np.maximum(words - counts, 0.0)], axis=-1)

    observed = table(np.bincount(rows, minlength=len(occupied)).astype(float))
    resampled = table(np.stack([
        np.bincount(rows, weights=weight, minlength=len(occupied)) for weight in weights
    ]))
    unit_counts = np.bincount(units)
    rng = np.random.default_rng(seed)
    gains = [
        _best_single_split_gain(table(np.bincount(
            rng.choice(len(occupied), size=len(unit_counts), p=words / words.sum()),
            weights=unit_counts, minlength=len(occupied),
        )))
        for _ in range(CHANGE_PERMUTATIONS)
    ]
    penalty = float(np.quantile(gains, 1.0 - CHANGE_LEVEL))

    def describe(before: np.ndarray, after: np.ndarray) -> tuple[SenseShift, ...]:
        return (SenseShift("per million words", float(before[0]) * 1e6, float(after[0]) * 1e6),)

    return ChangePoints(*_segment(observed, resampled, occupied, penalty, _RATE_RATIO, describe),
                        penalty)


def _segment(
    observed: np.ndarray,
    resampled: np.ndarray,
    occupied: np.ndarray,
    penalty: float,
    measure: _Measure,
    describe: Describe,
) -> tuple[tuple[tuple[int, int], ...], tuple[Breakpoint, ...], tuple[EventBin, ...]]:
    """Periods, breakpoints and event bins of one table of occupied rows."""

    def bound(first: np.ndarray, second: np.ndarray) -> float:
        effects = [
            measure.effect(_mix(table[first]), _mix(table[second]))
            for table in resampled
            if table[first].sum() and table[second].sum()
        ]
        return float(np.quantile(effects, CHANGE_LEVEL)) if effects else 0.0

    # Event bins are left out of the segmentation, so that a one-bin spike
    # does not become a short period.
    events = _event_bins(observed, penalty, bound, measure, describe)
    keep = np.ones(len(occupied), dtype=bool)
    keep[[row for row, _event in events]] = False
    bounds = _bounds(_detect(observed, keep, penalty, measure, bound), keep)
    # Support: breakpoints of each resample, with the observed shift alone,
    # since a bootstrap within each resample would cost a hundredfold.
    found = [
        _bounds(_detect(table, keep, penalty, measure, None), keep)[1:-1] for table in resampled
    ]

    breakpoints = []
    for start, cut, end in zip(bounds, bounds[1:], bounds[2:], strict=False):
        first, second = _rows(start, cut, keep), _rows(cut, end, keep)
        before, after = _mix(observed[first]), _mix(observed[second])
        near = [
            min(nearby, key=lambda value: abs(value - cut))
            for nearby in (
                [value for value in run if abs(value - cut) <= CHANGE_MIN_PERIOD_BINS]
                for run in found
            )
            if nearby
        ]
        breakpoints.append(Breakpoint(
            bin_index=int(occupied[cut]),
            shift=measure.effect(before, after),
            shift_low=bound(first, second),
            senses=describe(before, after),
            support=len(near) / BOOTSTRAP_RESAMPLES,
            low=int(occupied[min(near)]) if near else int(occupied[cut]),
            high=int(occupied[max(near)]) if near else int(occupied[cut]),
        ))
    periods = tuple(
        (int(occupied[start]), int(occupied[end - 1]))
        for start, end in pairwise(bounds)
    )
    return (
        periods,
        tuple(breakpoints),
        tuple(replace(event, bin_index=int(occupied[row])) for row, event in events),
    )


def _sense_table(table: np.ndarray, column: int) -> np.ndarray:
    """One sense against the rest of the concept: the last axis becomes two columns."""
    return np.stack([table[..., column], table.sum(axis=-1) - table[..., column]], axis=-1)


def _rows(start: int, end: int, keep: np.ndarray) -> np.ndarray:
    """A mask of the kept rows from start to end."""
    mask = np.zeros(len(keep), dtype=bool)
    mask[start:end] = keep[start:end]
    return mask


def _bounds(cuts: list[int], keep: np.ndarray) -> list[int]:
    """Period boundaries over all rows from breakpoints over the kept rows.

    A left-out row belongs to the period whose kept rows surround it.
    """
    kept = np.flatnonzero(keep)
    return [0, *(int(kept[cut]) for cut in cuts), len(keep)]


def _event_bins(
    observed: np.ndarray, penalty: float, bound: ShiftBound, measure: _Measure,
    describe: Describe,
) -> list[tuple[int, EventBin]]:
    """Rows that stand out from their neighbours, with the row index.

    The neighbours are up to ``CHANGE_EVENT_NEIGHBOURS`` rows on each side, so
    that a spike is told apart from a run of similar rows, which is left to
    the segmentation.
    """
    events = []
    for row in range(len(observed)):
        samples = observed[row].sum()
        if samples < MIN_SHARE_SAMPLES:
            continue
        alone = np.zeros(len(observed), dtype=bool)
        alone[row] = True
        neighbours = np.zeros(len(observed), dtype=bool)
        neighbours[max(0, row - CHANGE_EVENT_NEIGHBOURS):row + CHANGE_EVENT_NEIGHBOURS + 1] = True
        neighbours[row] = False
        if not _stands_out(observed, alone, neighbours, penalty, measure, bound):
            continue
        before, after = _mix(observed[neighbours]), _mix(observed[row])
        events.append((row, EventBin(
            bin_index=row,
            shift=measure.effect(before, after),
            shift_low=bound(neighbours, alone),
            senses=describe(before, after),
            samples=int(samples),
        )))
    return events


def _stands_out(
    observed: np.ndarray, row: np.ndarray, other: np.ndarray, penalty: float,
    measure: _Measure, bound: ShiftBound,
) -> bool:
    """Whether some rows' mix differs from other rows' by both tests."""
    first, second = observed[row].sum(axis=0), observed[other].sum(axis=0)
    if second.sum() == 0:
        return False
    gain = _cost(first + second) - _cost(first) - _cost(second)
    return gain >= penalty and bound(other, row) >= measure.threshold


def _detect(
    table: np.ndarray, keep: np.ndarray, penalty: float, measure: _Measure,
    bound: ShiftBound | None,
) -> list[int]:
    """Breakpoints over the kept rows that pass both tests.

    Without ``bound``, the shift test uses the observed shift.
    """
    kept = np.flatnonzero(keep)
    used = table[kept]
    costs = _segment_costs(used)
    cuts = _optimal_cuts(costs, penalty)

    def shift(start: int, cut: int, end: int) -> float:
        if bound is None:
            return measure.effect(_mix(used[start:cut]), _mix(used[cut:end]))
        first = np.zeros(len(table), dtype=bool)
        first[kept[start:cut]] = True
        second = np.zeros(len(table), dtype=bool)
        second[kept[cut:end]] = True
        return bound(first, second)

    while cuts:
        bounds = [0, *cuts, len(used)]
        weak = []
        for position, (start, cut, end) in enumerate(
            zip(bounds, bounds[1:], bounds[2:], strict=False)
        ):
            gain = costs[start, end] - costs[start, cut] - costs[cut, end]
            size = measure.effect(_mix(used[start:cut]), _mix(used[cut:end]))
            if (
                gain < penalty
                or size < measure.threshold
                or shift(start, cut, end) < measure.threshold
            ):
                weak.append((size, position))
        if not weak:
            break
        cuts.pop(min(weak)[1])
    return cuts


def _optimal_cuts(costs: np.ndarray, penalty: float) -> list[int]:
    """Exact penalized segmentation with periods of at least CHANGE_MIN_PERIOD_BINS rows."""
    rows = costs.shape[0] - 1
    if rows < CHANGE_MIN_PERIOD_BINS:
        return []
    best = np.full(rows + 1, np.inf)
    best[0] = -penalty
    previous = np.zeros(rows + 1, dtype=np.int64)
    for end in range(CHANGE_MIN_PERIOD_BINS, rows + 1):
        starts = np.arange(end - CHANGE_MIN_PERIOD_BINS + 1)
        candidates = best[starts] + costs[starts, end] + penalty
        previous[end] = int(np.argmin(candidates))
        best[end] = candidates[previous[end]]
    cuts = []
    end = rows
    while end > 0:
        end = int(previous[end])
        if end > 0:
            cuts.append(end)
    return sorted(cuts)


def _segment_costs(table: np.ndarray) -> np.ndarray:
    """``costs[i, j]``: negative log-likelihood of rows i..j-1 under their pooled mix."""
    prefix = np.vstack([np.zeros(table.shape[1]), np.cumsum(table, axis=0)])
    segments = prefix[None, :, :] - prefix[:, None, :]
    totals = segments.sum(axis=2, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(segments > 0, segments * np.log(segments / totals), 0.0)
    return -terms.sum(axis=2)


def _best_single_split_gain(table: np.ndarray) -> float:
    costs = _segment_costs(table)
    rows = len(table)
    splits = range(CHANGE_MIN_PERIOD_BINS, rows - CHANGE_MIN_PERIOD_BINS + 1)
    return float(costs[0, rows] - min(costs[0, cut] + costs[cut, rows] for cut in splits))


def _cost(counts: np.ndarray) -> float:
    positive = counts[counts > 0]
    return float(-(positive * np.log(positive / positive.sum())).sum())


def _mix(table: np.ndarray) -> np.ndarray:
    pooled = table.sum(axis=0) if table.ndim == 2 else table
    total = pooled.sum()
    return pooled / total if total else pooled


def _shift(before: np.ndarray, after: np.ndarray) -> float:
    """The share of usage that changes sense: total variation distance."""
    return float(0.5 * np.abs(after - before).sum())


def _cohens_h(before: np.ndarray, after: np.ndarray) -> float:
    """Cohen's h between the first column's shares of two mixes."""
    return float(abs(2 * np.arcsin(np.sqrt(after[0])) - 2 * np.arcsin(np.sqrt(before[0]))))


def _rate_ratio(before: np.ndarray, after: np.ndarray) -> float:
    """The absolute log ratio of the first column's shares; a zero share counts as tiny."""
    return float(abs(np.log(max(after[0], 1e-12) / max(before[0], 1e-12))))


_MIX_SHIFT = _Measure(_shift, CHANGE_MIN_SHIFT)
_RATE_RATIO = _Measure(_rate_ratio, float(np.log(FREQUENCY_MIN_RATIO)))
_SENSE_EFFECT = _Measure(_cohens_h, SENSE_MIN_EFFECT)


def _shifts(names: list[str], before: np.ndarray, after: np.ndarray) -> tuple[SenseShift, ...]:
    order = np.argsort(-np.abs(after - before), kind="stable")[:LISTED_SENSES]
    return tuple(
        SenseShift(names[position], float(before[position]), float(after[position]))
        for position in order
    )
