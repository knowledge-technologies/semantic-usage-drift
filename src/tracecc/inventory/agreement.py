"""Agreement between runs: how many runs with other seeds find each usage and change.

A report run with ``seeds`` > 1 repeats the sampling, the clustering and the
change points of each concept with other seeds. A usage of the main run recurs
in another run when some usage there shares at least ``USAGE_MATCH`` of their
occurrences (Jaccard, over the occurrences both runs sampled). A change recurs
when the other run has a change of the same kind in the same series: a
breakpoint within ``CHANGE_MIN_PERIOD_BINS`` bins, an event bin within one bin,
or an episode overlapping by at least half. A single usage's change counts
only in a run where that usage recurs. A drift axis recurs in another run
when one of its axes points nearly the same way (``AXIS_MATCH``, the absolute
cosine of the directions), and its changes count there, with the ends swapped
when that axis points the other way. Changes that most other runs find but
the main run does not are listed as missed. ``AGREEMENT_PARTS`` names what the
other runs compare: usages, words, frequency and drift.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from tracecc.inventory.model import (
    CHANGE_MIN_PERIOD_BINS,
    ChangePoints,
    MissedChange,
)

# Jaccard of two usages' occurrences at which a usage counts as recurring.
USAGE_MATCH = 0.5
# Absolute cosine of two drift axes' directions at which an axis counts as recurring.
AXIS_MATCH = 0.8
# What runs with other seeds can compare, in the report's order.
AGREEMENT_PARTS = ("usages", "words", "frequency", "drift")


@dataclass(frozen=True)
class _Change:
    kind: str  # "breakpoint", "event" or "episode"
    first: int
    last: int


def agreement_label(runs: int, total: int) -> str:
    """robust (every run), likely (at least 80%), borderline (two or more), or single."""
    if total <= 1 or runs <= 0:
        return ""
    if runs >= total:
        return "robust"
    if runs >= math.ceil(0.8 * total):
        return "likely"
    if runs >= 2:
        return "borderline"
    return "single"


def match_usages(
    ids: np.ndarray,
    labels: np.ndarray,
    shown: dict[int, str],
    other_ids: np.ndarray,
    other_labels: np.ndarray,
    other_shown: dict[int, str],
) -> dict[str, str | None]:
    """Each shown usage's counterpart in another run, or None where none recurs.

    ``ids`` are the occurrences' IDs, ``labels`` their raw usage labels and
    ``shown`` the displayed usages' names by raw label; the same for the other
    run. A counterpart that is not displayed there counts as not recurring.
    """
    shared = np.intersect1d(ids, other_ids)
    mine = dict(zip(ids.tolist(), labels.tolist(), strict=True))
    theirs = dict(zip(other_ids.tolist(), other_labels.tolist(), strict=True))
    pairs = np.asarray([(mine[i], theirs[i]) for i in shared.tolist()], dtype=np.int64)
    found: dict[str, str | None] = {}
    for raw, name in shown.items():
        if not len(pairs):
            found[name] = None
            continue
        inside = pairs[:, 0] == raw
        size = int(inside.sum())
        best, label = 0.0, None
        for other in np.unique(pairs[inside, 1]) if size else ():
            theirs_size = int((pairs[:, 1] == other).sum())
            both = int((inside & (pairs[:, 1] == other)).sum())
            jaccard = both / (size + theirs_size - both)
            if jaccard > best:
                best, label = jaccard, int(other)
        found[name] = other_shown.get(label) if label is not None and best >= USAGE_MATCH else None
    return found


def rename_senses(found: ChangePoints | None, names: dict[str, str | None]) -> ChangePoints | None:
    """Another run's change points with its usages renamed to the main run's.

    ``names`` maps the main run's usages to the other run's (or None); usages
    of the other run without a counterpart are dropped.
    """
    if found is None:
        return None
    back = {other: mine for mine, other in names.items() if other is not None}
    return replace(found, senses=tuple(
        replace(sense, sense=back[sense.sense]) for sense in found.senses if sense.sense in back
    ))


def match_axis(
    direction: np.ndarray,
    others: Sequence[tuple[np.ndarray, ChangePoints | None]],
    ends: tuple[str, str],
) -> tuple[bool, ChangePoints | None]:
    """Whether another run has the axis along ``direction``, and that axis's changes.

    ``others`` are that run's axes (direction, change points); ``ends`` the
    names of the "+" and "-" ends, swapped in the changes of an axis that
    points the other way.
    """
    if not others:
        return False, None
    unit = direction / (np.linalg.norm(direction) or 1.0)
    cosines = [
        float(unit @ other) / (float(np.linalg.norm(other)) or 1.0) for other, _found in others
    ]
    best = int(np.argmax(np.abs(cosines)))
    if abs(cosines[best]) < AXIS_MATCH:
        return False, None
    found = others[best][1]
    if cosines[best] < 0:
        found = rename_senses(found, {ends[0]: ends[1], ends[1]: ends[0]})
    return True, found


def annotate(
    main: ChangePoints | None, others: Sequence[ChangePoints | None],
) -> ChangePoints | None:
    """The main run's change points with how many runs find each, and those it missed.

    ``others`` are the other runs' change points over the same series, their
    usages already renamed to the main run's (``rename_senses``).
    """
    if main is None:
        return None
    total = 1 + len(others)
    series = {None: main, **{sense.sense: sense for sense in main.senses}}

    def changes(found: object) -> list[_Change]:
        return (
            [_Change("breakpoint", p.bin_index, p.bin_index) for p in found.breakpoints]
            + [_Change("event", e.bin_index, e.bin_index) for e in found.events]
            + [_Change("episode", e.first, e.last) for e in found.episodes]
        )

    def of(found: ChangePoints | None, key: str | None) -> list[_Change]:
        if found is None:
            return []
        if key is None:
            return changes(found)
        return next((changes(s) for s in found.senses if s.sense == key), [])

    def runs(change: _Change, key: str | None) -> int:
        return 1 + sum(
            any(_same(change, other) for other in of(found, key)) for found in others
        )

    def counted(found: object, key: str | None) -> dict:
        return dict(
            breakpoints=tuple(
                replace(p, runs=runs(_Change("breakpoint", p.bin_index, p.bin_index), key))
                for p in found.breakpoints
            ),
            events=tuple(
                replace(e, runs=runs(_Change("event", e.bin_index, e.bin_index), key))
                for e in found.events
            ),
            episodes=tuple(
                replace(e, runs=runs(_Change("episode", e.first, e.last), key))
                for e in found.episodes
            ),
        )

    missed = []
    for key, found in series.items():
        mine = changes(found)
        groups: list[list[tuple[int, _Change]]] = []
        for index, other in enumerate(others):
            for change in of(other, key):
                if any(_same(change, own) for own in mine):
                    continue
                for group in groups:
                    if any(_same(change, seen) for _run, seen in group):
                        group.append((index, change))
                        break
                else:
                    groups.append([(index, change)])
        for group in groups:
            count = len({index for index, _change in group})
            if count > total / 2:
                first = group[0][1]
                missed.append(MissedChange(first.kind, first.first, first.last, key, count))
    return replace(
        main,
        **counted(main, None),
        senses=tuple(replace(sense, **counted(sense, sense.sense)) for sense in main.senses),
        runs=total,
        missed=tuple(sorted(missed, key=lambda m: (m.first, m.sense or ""))),
    )


def _same(change: _Change, other: _Change) -> bool:
    if change.kind != other.kind:
        return False
    if change.kind == "breakpoint":
        return abs(change.first - other.first) <= CHANGE_MIN_PERIOD_BINS
    if change.kind == "event":
        return abs(change.first - other.first) <= 1
    shared = min(change.last, other.last) - max(change.first, other.first) + 1
    return shared / (max(change.last, other.last) - min(change.first, other.first) + 1) >= 0.5
