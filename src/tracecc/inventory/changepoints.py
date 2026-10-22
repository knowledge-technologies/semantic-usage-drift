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

Episodes are runs of at least ``CHANGE_MIN_PERIOD_BINS`` bins whose mix differs
from the equally long stretch just before the run and from the one just after
it (where the series ends, down to half the run), as in the "epidemic"
change-point model (Levin and Kline 1985): a change
that returns. An event bin is the one-bin case. The run most unlike its two
sides, by log-likelihood gain, must pass a permutation test calibrated on the
same search, and its effect against the two sides must pass at its lower
bootstrap bound; up to
``CHANGE_MAX_EPISODES`` are found, each outside the earlier ones. Event bins
stand out from their neighbouring bins (``CHANGE_EVENT_NEIGHBOURS`` on each
side) by the same tests. Both are left out of the segmentation, so that
breakpoints mark lasting changes, an episode a change that returns, and an
event a one-bin spike. Bootstrap resamples of units give each breakpoint and
episode its support.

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
    CHANGE_LEVEL,
    CHANGE_MAX_EPISODES,
    CHANGE_MIN_PERIOD_BINS,
    CHANGE_MIN_SHIFT,
    CHANGE_PERMUTATIONS,
    FREQUENCY_MIN_RATIO,
    MIN_SHARE_SAMPLES,
    SENSE_MIN_EFFECT,
    Breakpoint,
    ChangePoints,
    Episode,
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
    """How large a change between two mixes is, and the least that counts.

    ``effects`` compares mixes along their last axis, so many pairs at once.
    """

    effects: Callable[[np.ndarray, np.ndarray], np.ndarray]
    threshold: float

    def effect(self, before: np.ndarray, after: np.ndarray) -> float:
        return float(self.effects(before, after))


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
    permutations: int = CHANGE_PERMUTATIONS,
) -> ChangePoints | None:
    """Periods, breakpoints and event bins of one concept; None on a category axis.

    ``sense_labels`` maps raw cluster labels to the sense-mix labels; any
    other label counts as "Other". ``units`` codes each observation's unit,
    and ``weights`` are its bootstrap weights (resamples x observations);
    ``permutations`` is the size of the permutation tests.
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
    gains, sense_gains, runs, sense_runs = [], [], [], []
    unblocked = np.zeros(len(occupied), dtype=bool)
    for _ in range(permutations):
        permuted = weighted_tables(
            rng.permutation(unit_rows)[units], senses, np.ones((1, len(rows))), shape
        )[0]
        gains.append(_best_single_split_gain(permuted))
        runs.append(_best_run(permuted, unblocked, _MIX_SHIFT)[0])
        sense_gains.append(max(
            (_best_single_split_gain(_sense_table(permuted, column)) for column in columns),
            default=0.0,
        ))
        sense_runs.append(max(
            (_best_run(_sense_table(permuted, column), unblocked, _SENSE_EFFECT)[0]
             for column in columns),
            default=0.0,
        ))
    penalty = float(np.quantile(gains, 1.0 - CHANGE_LEVEL))
    sense_penalty = float(np.quantile(sense_gains, 1.0 - CHANGE_LEVEL))
    run_penalty = float(np.quantile(runs, 1.0 - CHANGE_LEVEL))
    sense_run_penalty = float(np.quantile(sense_runs, 1.0 - CHANGE_LEVEL))

    periods, breakpoints, events, episodes = _segment(
        observed, resampled, occupied, (penalty, run_penalty), _MIX_SHIFT,
        lambda before, after: _shifts(names, before, after),
    )
    by_sense = []
    for column in columns:
        def describe(before: np.ndarray, after: np.ndarray, name: str = names[column]):
            return (SenseShift(name, float(before[0]), float(after[0])),)

        by_sense.append(SenseChangePoints(names[column], *_segment(
            _sense_table(observed, column), _sense_table(resampled, column), occupied,
            (sense_penalty, sense_run_penalty), _SENSE_EFFECT, describe,
        )))
    return ChangePoints(
        periods, breakpoints, events, penalty, tuple(by_sense), sense_penalty, episodes
    )


def _frequency_change_points(
    bins: np.ndarray,
    exposure: np.ndarray,
    *,
    units: np.ndarray,
    weights: np.ndarray,
    seed: int,
    permutations: int = CHANGE_PERMUTATIONS,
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
    unblocked = np.zeros(len(occupied), dtype=bool)
    gains, runs = [], []
    for _ in range(permutations):
        permuted = table(np.bincount(
            rng.choice(len(occupied), size=len(unit_counts), p=words / words.sum()),
            weights=unit_counts, minlength=len(occupied),
        ))
        gains.append(_best_single_split_gain(permuted))
        runs.append(_best_run(permuted, unblocked, _RATE_RATIO)[0])
    penalty = float(np.quantile(gains, 1.0 - CHANGE_LEVEL))
    run_penalty = float(np.quantile(runs, 1.0 - CHANGE_LEVEL))

    def describe(before: np.ndarray, after: np.ndarray) -> tuple[SenseShift, ...]:
        return (SenseShift("per million words", float(before[0]) * 1e6, float(after[0]) * 1e6),)

    periods, breakpoints, events, episodes = _segment(
        observed, resampled, occupied, (penalty, run_penalty), _RATE_RATIO, describe
    )
    return ChangePoints(periods, breakpoints, events, penalty, episodes=episodes)


def _segment(
    observed: np.ndarray,
    resampled: np.ndarray,
    occupied: np.ndarray,
    penalties: tuple[float, float],
    measure: _Measure,
    describe: Describe,
) -> tuple[
    tuple[tuple[int, int], ...], tuple[Breakpoint, ...], tuple[EventBin, ...],
    tuple[Episode, ...],
]:
    """Periods, breakpoints, event bins and episodes of one table of occupied rows.

    ``penalties`` are the permutation thresholds of a split and of a run.
    """
    penalty, run_penalty = penalties

    def bound(first: np.ndarray, second: np.ndarray) -> float:
        effects = [
            measure.effect(_mix(table[first]), _mix(table[second]))
            for table in resampled
            if table[first].sum() and table[second].sum()
        ]
        return float(np.quantile(effects, CHANGE_LEVEL)) if effects else 0.0

    # Episodes and event bins are left out of the segmentation, so that a
    # change that returns does not become periods.
    episodes = _episodes(observed, resampled, run_penalty, bound, measure, describe)
    keep = np.ones(len(occupied), dtype=bool)
    for start, end, _episode in episodes:
        keep[start:end] = False
    events = _event_bins(observed, penalty, bound, measure, describe, ~keep)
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
            support=len(near) / len(found),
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
        tuple(
            replace(episode, first=int(occupied[start]), last=int(occupied[end - 1]))
            for start, end, episode in sorted(episodes, key=lambda item: item[0])
        ),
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


def _episodes(
    observed: np.ndarray, resampled: np.ndarray, penalty: float, bound: ShiftBound,
    measure: _Measure, describe: Describe,
) -> list[tuple[int, int, Episode]]:
    """Runs of rows unlike the rows on both sides, as (start, end, episode), best first.

    Each is the best run outside the earlier ones; the search stops at the
    first that fails a test. A run that one row carries alone is not an episode:
    that row is left to the event bins and the search goes on. Bin indices are
    rows here.
    """
    blocked = np.zeros(len(observed), dtype=bool)
    # Bins that carried a run alone: left to the event bins, out of the search.
    spikes = np.zeros(len(observed), dtype=bool)
    found = []
    while len(found) < CHANGE_MAX_EPISODES:
        gain, start, end = _best_run(observed, blocked | spikes, measure)
        if end == 0 or gain < penalty:
            break
        run = np.zeros(len(observed), dtype=bool)
        run[start:end] = True
        length = end - start
        before = np.zeros(len(observed), dtype=bool)
        before[max(0, start - length):start] = True
        after = np.zeros(len(observed), dtype=bool)
        after[end:end + length] = True
        before &= ~blocked
        after &= ~blocked
        carrier = _carrier(observed, run, before, after, measure)
        if carrier is not None:
            spikes[carrier] = True
            continue
        rest = before | after
        low = bound(rest, run)
        if low < measure.threshold:
            break
        overlaps = []
        for table in resampled:
            _gain, other_start, other_end = _best_run(table, blocked, measure)
            shared = max(0, min(end, other_end) - max(start, other_start))
            overlaps.append(shared / (max(end, other_end) - min(start, other_start)))
        before, after = _mix(observed[rest]), _mix(observed[run])
        found.append((start, end, Episode(
            first=start, last=end - 1,
            shift=measure.effect(before, after),
            shift_low=low,
            senses=describe(before, after),
            support=float(np.mean(np.asarray(overlaps) >= 0.5)),
            samples=int(observed[run].sum()),
        )))
        blocked |= run
    return found


def _carrier(
    observed: np.ndarray, run: np.ndarray, before: np.ndarray, after: np.ndarray,
    measure: _Measure,
) -> int | None:
    """The row without which the run no longer stands out from its sides, or None.

    An episode lasts: with any one of its rows left out, the run must still
    differ from each side by the threshold, the sides being closer to each other.
    """
    sides = _mix(observed[before]), _mix(observed[after])
    apart = measure.effect(*sides)
    total = observed[run].sum(axis=0)
    weakest, row_of = np.inf, None
    for row in np.flatnonzero(run):
        rest = _mix(total - observed[row])
        away = min(measure.effect(sides[0], rest), measure.effect(sides[1], rest))
        if (away < measure.threshold or apart >= away) and away < weakest:
            weakest, row_of = away, int(row)
    return row_of


def _best_run(
    table: np.ndarray, blocked: np.ndarray, measure: _Measure,
) -> tuple[float, int, int]:
    """The run of rows most unlike its neighbouring rows: (gain, start, end).

    A run of ``L >= CHANGE_MIN_PERIOD_BINS`` rows is compared with the ``L``
    rows just before it and the ``L`` just after it, or as many as the series
    has there, but at least half of ``L`` and ``CHANGE_MIN_PERIOD_BINS``
    (blocked rows count as empty), as an event bin is with its neighbours, so that a slow trend or a
    change elsewhere does not make it stand out. It must differ from each side
    by at least the measure's threshold, and the sides must be closer to each
    other than either is to the run, so that it returns: a lasting step or a
    staircase does not. The gain is in log-likelihood of the run and its sides against
    one mix; (0, 0, 0) when no run qualifies.
    """
    rows = len(table)
    used = np.where(blocked[:, None], 0.0, table)
    prefix = np.vstack([np.zeros(table.shape[1]), np.cumsum(used, axis=0)])
    starts, ends = np.meshgrid(np.arange(rows + 1), np.arange(rows + 1), indexing="ij")
    length = ends - starts
    # Sides as long as the run, shorter only where the series ends.
    first, last = np.clip(2 * starts - ends, 0, rows), np.clip(2 * ends - starts, 0, rows)
    held = np.concatenate([[0], np.cumsum(blocked)])
    # A side cut short by the series end keeps at least half the run's length.
    least = np.maximum(CHANGE_MIN_PERIOD_BINS, (length + 1) // 2)
    valid = (
        (length >= CHANGE_MIN_PERIOD_BINS) & (starts - first >= least) & (last - ends >= least)
    )
    valid &= held[ends] == held[starts]
    inside = prefix[ends] - prefix[starts]
    before = prefix[starts] - prefix[first]
    after = prefix[last] - prefix[ends]
    valid &= (inside.sum(axis=-1) > 0) & (before.sum(axis=-1) > 0) & (after.sum(axis=-1) > 0)
    if not valid.any():
        return 0.0, 0, 0
    run_mix, before_mix, after_mix = _mixes(inside), _mixes(before), _mixes(after)
    away = np.minimum(measure.effects(before_mix, run_mix), measure.effects(after_mix, run_mix))
    # It returns: the sides are closer to each other than either is to the run,
    # which a staircase (before > run > after) is not.
    valid &= (away >= measure.threshold) & (measure.effects(before_mix, after_mix) < away)
    sides = before + after
    gain = _costs(sides + inside) - _costs(inside) - _costs(sides)
    gain = np.where(valid, gain, -np.inf)
    start, end = np.unravel_index(np.argmax(gain), gain.shape)
    if not np.isfinite(gain[start, end]):
        return 0.0, 0, 0
    return float(gain[start, end]), int(start), int(end)


def _event_bins(
    observed: np.ndarray, penalty: float, bound: ShiftBound, measure: _Measure,
    describe: Describe, skipped: np.ndarray,
) -> list[tuple[int, EventBin]]:
    """Rows that stand out from their neighbours, with the row index.

    The neighbours are up to ``CHANGE_EVENT_NEIGHBOURS`` rows on each side, so
    that a spike is told apart from a run of similar rows, which is left to
    the segmentation.
    """
    events = []
    for row in range(len(observed)):
        samples = observed[row].sum()
        if samples < MIN_SHARE_SAMPLES or skipped[row]:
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


def _costs(counts: np.ndarray) -> np.ndarray:
    """``_cost`` along the last axis."""
    totals = counts.sum(axis=-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(counts > 0, counts * np.log(counts / totals), 0.0)
    return -terms.sum(axis=-1)


def _mixes(counts: np.ndarray) -> np.ndarray:
    """Counts as shares along the last axis; zero rows stay zero."""
    totals = counts.sum(axis=-1, keepdims=True)
    return np.divide(counts, totals, out=np.zeros(counts.shape), where=totals > 0)


def _mix(table: np.ndarray) -> np.ndarray:
    pooled = table.sum(axis=0) if table.ndim == 2 else table
    total = pooled.sum()
    return pooled / total if total else pooled


def _shift(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """The share of usage that changes sense: total variation distance."""
    return 0.5 * np.abs(after - before).sum(axis=-1)


def _cohens_h(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """Cohen's h between the first column's shares of two mixes."""
    return np.abs(2 * np.arcsin(np.sqrt(after[..., 0])) - 2 * np.arcsin(np.sqrt(before[..., 0])))


def _rate_ratio(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """The absolute log ratio of the first column's shares; a zero share counts as tiny."""
    return np.abs(np.log(np.maximum(after[..., 0], 1e-12) / np.maximum(before[..., 0], 1e-12)))


_MIX_SHIFT = _Measure(_shift, CHANGE_MIN_SHIFT)
_RATE_RATIO = _Measure(_rate_ratio, float(np.log(FREQUENCY_MIN_RATIO)))
_SENSE_EFFECT = _Measure(_cohens_h, SENSE_MIN_EFFECT)


def _shifts(names: list[str], before: np.ndarray, after: np.ndarray) -> tuple[SenseShift, ...]:
    order = np.argsort(-np.abs(after - before), kind="stable")[:LISTED_SENSES]
    return tuple(
        SenseShift(names[position], float(before[position]), float(after[position]))
        for position in order
    )
