import numpy as np
import pandas as pd
import pytest

from tracecc.axis import AnalysisAxis
from tracecc.inventory.changepoints import _change_points, _frequency_change_points
from tracecc.inventory.model import SenseMix
from tracecc.inventory.uncertainty import bootstrap_weights, observation_units


def _series(shares_by_bin: list[float], *, per_bin: int = 300, seed: int = 0):
    """Occurrences of senses 0 and 1, one document each, sense 1 at the given share."""
    rng = np.random.default_rng(seed)
    bins, labels = [], []
    for key, share in enumerate(shares_by_bin):
        bins += [key] * per_bin
        labels += list((rng.random(per_bin) < share).astype(int))
    frame = pd.DataFrame({"bin": bins, "document_id": [f"d{i}" for i in range(len(bins))]})
    mix = SenseMix(tuple(map(str, range(len(shares_by_bin)))), (("A", "#000"), ("B", "#111")),
                   (), False, "Bin")
    return frame, np.asarray(labels), mix


def _run(frame, labels, mix, axis):
    units = observation_units(frame)
    return _change_points(
        frame, labels, mix, {0: "A", 1: "B"}, axis,
        units=units, weights=bootstrap_weights(units, seed=13), seed=13,
    )


def _detect(shares: list[float], **kwargs):
    frame, labels, mix = _series(shares, **kwargs)
    return _run(frame, labels, mix,
                AnalysisAxis.numbered(list(range(len(shares))), metadata_dtype="date"))


def test_a_lasting_shift_is_one_breakpoint_with_full_support() -> None:
    found = _detect([0.2] * 8 + [0.6] * 8)

    assert [point.bin_index for point in found.breakpoints] == [8]
    point = found.breakpoints[0]
    assert point.support >= 0.9 and point.low <= 8 <= point.high
    assert abs(point.shift - 0.4) < 0.08
    assert point.senses[0].sense in {"A", "B"}
    assert found.periods == ((0, 7), (8, 15))


def test_noise_and_small_shifts_give_no_breakpoint() -> None:
    found = _detect([0.3] * 16)
    assert found.breakpoints == ()
    assert all(sense.breakpoints == () and sense.events == () for sense in found.senses)
    # Significant with this many samples, but only 5% of the usage shifts.
    assert _detect([0.3] * 8 + [0.35] * 8, per_bin=3000).breakpoints == ()


@pytest.mark.parametrize("spike", [7, 15])
def test_a_one_bin_spike_is_an_event_not_a_period(spike: int) -> None:
    shares = [0.2] * 16
    shares[spike] = 0.8
    found = _detect(shares)

    assert found.breakpoints == ()
    assert found.periods == ((0, 15),)
    assert [event.bin_index for event in found.events] == [spike]
    assert {shift.sense for shift in found.events[0].senses} == {"A", "B"}
    assert abs(found.events[0].shift - 0.6) < 0.1


def test_a_change_that_returns_is_an_episode_not_two_breakpoints() -> None:
    found = _detect([0.2] * 10 + [0.6] * 4 + [0.2] * 10)

    assert found.breakpoints == ()
    assert [(episode.first, episode.last) for episode in found.episodes] == [(10, 13)]
    episode = found.episodes[0]
    assert episode.shift_low >= 0.15 and episode.support >= 0.8
    # Each sense sees the same episode, and nothing in it is an event bin.
    assert [(e.first, e.last) for e in found.senses[0].episodes] == [(10, 13)]
    assert not any(10 <= event.bin_index <= 13 for event in found.events)


def test_an_episode_near_the_end_has_a_shorter_side() -> None:
    # Six bins up, then three back before the series ends: half the run is enough.
    found = _detect([0.2] * 12 + [0.6] * 6 + [0.2] * 3)

    assert [(episode.first, episode.last) for episode in found.episodes] == [(12, 17)]


@pytest.mark.parametrize("shares", [
    [0.2] * 10 + [0.6] * 14,  # a lasting step
    [0.1] * 8 + [0.4] * 8 + [0.7] * 8,  # a staircase
])
def test_a_lasting_change_is_no_episode(shares: list[float]) -> None:
    found = _detect(shares)

    assert found.episodes == ()
    assert found.breakpoints


def test_category_axes_have_no_change_points() -> None:
    frame, labels, mix = _series([0.2, 0.6])
    axis = AnalysisAxis.numbered([0, 1], metadata_dtype="category")

    assert _run(frame, labels, mix, axis) is None


def test_clustered_units_are_not_independent_evidence() -> None:
    # A constant 50% share, but every unit's 75 occurrences share one sense,
    # so each bin's share jumps between 0% and 100% in steps of 25%.
    rng = np.random.default_rng(1)
    bins, units, labels = [], [], []
    for key in range(16):
        for unit in range(4):
            bins += [key] * 75
            units += [f"u{key}-{unit}"] * 75
            labels += [int(rng.random() < 0.5)] * 75
    frame = pd.DataFrame({"bin": bins, "document_id": [f"d{i}" for i in range(len(bins))]})
    mix = SenseMix(tuple(map(str, range(16))), (("A", "#000"), ("B", "#111")), (), False, "Bin")
    axis = AnalysisAxis.numbered(list(range(16)), metadata_dtype="date")

    by_document = _run(frame, np.asarray(labels), mix, axis)
    by_unit = _run(frame.assign(unit=units), np.asarray(labels), mix, axis)

    assert by_document.breakpoints or by_document.events
    assert by_unit.breakpoints == () and by_unit.events == ()


def test_share_intervals_are_never_narrower_than_binomial() -> None:
    from tracecc.inventory.uncertainty import share_intervals, weighted_tables, wilson

    counts = np.array([[30.0, 10.0], [5.0, 5.0]])
    rows = np.repeat([0, 0, 1, 1], [30, 10, 5, 5])
    columns = np.repeat([0, 1, 0, 1], [30, 10, 5, 5])
    # One unit per bin: the bootstrap has no spread within a bin.
    units = rows
    tables = weighted_tables(rows, columns, bootstrap_weights(units, seed=3), (2, 2))
    low, high = share_intervals(counts, tables)
    binomial_low, binomial_high = wilson(counts, counts.sum(axis=1, keepdims=True).repeat(2, 1))

    assert (low <= binomial_low + 1e-12).all() and (high >= binomial_high - 1e-12).all()
    assert (low <= counts / counts.sum(axis=1, keepdims=True)).all()


def test_change_score_null_permutes_units() -> None:
    from tracecc.inventory.scoring import _bin_change_score

    # Senses cluster within units, as in the clustered test above.
    rng = np.random.default_rng(1)
    bins, units, labels = [], [], []
    for key in range(16):
        for unit in range(4):
            bins += [key] * 75
            units += [f"u{key}-{unit}"] * 75
            labels += [int(rng.random() < 0.5)] * 75
    frame = pd.DataFrame({"bin": bins, "document_id": [f"d{i}" for i in range(len(bins))],
                          "occurrence_id": [f"o{i}" for i in range(len(bins))]})
    labels = np.asarray(labels)

    def score(data: pd.DataFrame):
        return _bin_change_score(data, labels, bins="16 bins", null_permutations=50, seed=13)

    by_document, by_unit = score(frame), score(frame.assign(unit=units))

    # Clustered units raise the null: the same table is far less surprising.
    assert by_unit.null_mean > 5 * by_document.null_mean
    assert by_unit.null_z < by_document.null_z
    assert by_unit.effective_docs == 64 and by_document.effective_docs == len(frame)


def test_drift_spans_have_about_equal_counts() -> None:
    from tracecc.inventory.drift import _equal_spans

    keys = tuple(range(2000, 2010))
    axis = AnalysisAxis("date", keys, tuple(map(str, keys)), "1Y bins", "Date")
    spans = _equal_spans(np.repeat(keys, 20), axis, 5)
    assert spans[0] == ("2000 to 2001", keys[:2])
    assert len(spans) == 5
    assert [key for _label, members in spans for key in members] == list(keys)


def test_a_change_in_a_small_sense_is_a_sense_breakpoint() -> None:
    # C grows from 5% to 15% at bin 8, at the expense of A; B stays at 35%.
    # Only 10% of the usage shifts, too little for a breakpoint of the mix,
    # but C's own share changes by Cohen's h of about 0.34.
    rng = np.random.default_rng(2)
    bins, labels = [], []
    for key in range(16):
        shares = [0.6, 0.35, 0.05] if key < 8 else [0.5, 0.35, 0.15]
        bins += [key] * 300
        labels += list(rng.choice(3, size=300, p=shares))
    frame = pd.DataFrame({"bin": bins, "document_id": [f"d{i}" for i in range(len(bins))]})
    mix = SenseMix(tuple(map(str, range(16))), (("A", "#000"), ("B", "#111"), ("C", "#222")),
                   (), False, "Bin")
    units = observation_units(frame)
    found = _change_points(
        frame, np.asarray(labels), mix, {0: "A", 1: "B", 2: "C"},
        AnalysisAxis.numbered(list(range(16)), metadata_dtype="date"),
        units=units, weights=bootstrap_weights(units, seed=13), seed=13,
    )

    assert found.breakpoints == ()
    by_sense = {sense.sense: sense for sense in found.senses}
    assert [point.bin_index for point in by_sense["C"].breakpoints] == [8]
    point = by_sense["C"].breakpoints[0]
    assert point.senses[0].sense == "C" and point.senses[0].after > point.senses[0].before
    assert abs(point.shift - 0.34) < 0.08 and point.support >= 0.9
    assert by_sense["B"].breakpoints == () and by_sense["B"].periods == ((0, 15),)


def _frequency_series(rates: list[float], *, words: int = 1_000_000, seed: int = 0):
    """Occurrences at a rate per million words in each bin, one document each."""
    rng = np.random.default_rng(seed)
    counts = rng.poisson(np.asarray(rates) * words / 1e6)
    bins = np.repeat(np.arange(len(rates)), counts)
    units = np.arange(len(bins))
    found = _frequency_change_points(
        bins, np.full(len(rates), float(words)),
        units=units, weights=bootstrap_weights(units, seed=13), seed=13,
    )
    return found


def test_a_lasting_rise_in_frequency_is_a_breakpoint() -> None:
    found = _frequency_series([100.0] * 8 + [250.0] * 8)

    assert [point.bin_index for point in found.breakpoints] == [8]
    assert found.periods == ((0, 7), (8, 15))
    point = found.breakpoints[0]
    assert abs(np.exp(point.shift) - 2.5) < 0.3
    assert np.exp(point.shift_low) >= 1.5
    assert point.senses[0].before == pytest.approx(100.0, rel=0.1)
    assert point.senses[0].after == pytest.approx(250.0, rel=0.1)


def test_a_steady_or_slightly_changing_frequency_has_no_breakpoint() -> None:
    steady = _frequency_series([100.0] * 16)
    assert steady.breakpoints == () and steady.events == ()
    # Significant with this many words, but a rise by only a fifth.
    assert _frequency_series([100.0] * 8 + [120.0] * 8, words=5_000_000).breakpoints == ()


def test_change_points_within_a_few_bins_are_one_moment() -> None:
    from tracecc.inventory.model import (
        Breakpoint,
        ChangePoints,
        SenseChangePoints,
        SenseMix,
        SenseShift,
    )
    from tracecc.inventory.rendering import _render_change_points

    labels = tuple(str(year) for year in range(1860, 1900))
    mix = SenseMix(labels, (("beda", "#111"), ("revščina", "#222")), (), False, "Date")

    def point(index: int, sense: str, before: float, after: float) -> Breakpoint:
        return Breakpoint(index, 0.3, 0.25, (SenseShift(sense, before, after),), 0.9,
                          index - 1, index + 1)

    found = ChangePoints(
        ((0, 14), (15, 39)), (point(15, "beda", 0.06, 0.33),), (), 0.0,
        senses=(
            SenseChangePoints("beda", (), (point(14, "beda", 0.05, 0.24),), ()),
            SenseChangePoints("revščina", (), (
                point(12, "revščina", 0.76, 0.53), point(30, "revščina", 0.53, 0.36),
            ), ()),
        ),
    )
    html = _render_change_points(found, mix, "word")

    assert html.count("<tr>") == 2 + 1  # header and two moments
    assert "1872 to 1875" in html and "1875: shifts 30%" in html
    # A word's own breakpoint replaces the mix's largest changes.
    assert "beda ↑ (5% → 24%)" in html and "6% → 33%" not in html
    assert "1890" in html and "no breakpoint" in html


def test_an_episode_is_a_row_that_says_it_returns() -> None:
    from tracecc.inventory.model import ChangePoints, Episode, SenseChangePoints, SenseShift
    from tracecc.inventory.rendering import _render_change_points

    labels = tuple(str(year) for year in range(1900, 1915))
    mix = SenseMix(labels, (("S1", "#111"), ("S2", "#222")), (), False, "Date")
    whole = Episode(9, 11, 0.29, 0.28, (SenseShift("S1", 0.52, 0.24),), 1.0, 4000)
    own = Episode(9, 11, 0.59, 0.55, (SenseShift("S1", 0.52, 0.24),), 1.0, 4000)
    found = ChangePoints(((0, 14),), (), (), 0.0,
                         senses=(SenseChangePoints("S1", (), (), (), (own,)),),
                         episodes=(whole,))
    html = _render_change_points(found, mix)

    assert html.count('class="episodeRow"') == 1
    assert "1909 to 1911, then back" in html and "S1 ↓ (52% → 24%)" in html
    assert "1909 to 1911: shifts 29% (at least 28%)" in html
