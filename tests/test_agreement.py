import numpy as np

from tracecc.inventory.agreement import (
    agreement_label,
    annotate,
    match_axis,
    match_usages,
    rename_senses,
)
from tracecc.inventory.model import (
    Breakpoint,
    ChangePoints,
    Episode,
    EventBin,
    MissedChange,
    SenseChangePoints,
)


def _break(at: int) -> Breakpoint:
    return Breakpoint(bin_index=at, shift=0.3, shift_low=0.2, senses=(), support=1.0, low=at,
                      high=at)


def _event(at: int) -> EventBin:
    return EventBin(bin_index=at, shift=0.3, shift_low=0.2, senses=(), samples=50)


def _episode(first: int, last: int) -> Episode:
    return Episode(first=first, last=last, shift=0.3, shift_low=0.2, senses=(), support=1.0,
                   samples=50)


def _points(breakpoints=(), events=(), episodes=(), senses=()) -> ChangePoints:
    return ChangePoints(periods=((0, 30),), breakpoints=tuple(breakpoints), events=tuple(events),
                        penalty=1.0, senses=tuple(senses), episodes=tuple(episodes))


def test_labels_say_how_many_runs_find_a_change():
    assert [agreement_label(runs, 5) for runs in (5, 4, 3, 2, 1)] == [
        "robust", "likely", "borderline", "borderline", "single",
    ]
    assert agreement_label(1, 1) == ""


def test_a_usage_recurs_where_another_run_has_one_sharing_half_its_occurrences():
    ids = np.arange(10)
    labels = np.array([0] * 6 + [1] * 4)
    # The other run sampled occurrences 2 to 11; its usage 7 holds 2..5 of usage 0,
    # and usage 1 is split between four of its usages.
    other_ids = np.arange(2, 12)
    other_labels = np.array([7, 7, 7, 7, 8, 9, 10, 11, 8, 9])

    found = match_usages(ids, labels, {0: "U1", 1: "U2"}, other_ids, other_labels,
                         {7: "U3", 8: "U1", 9: "U2"})

    assert found == {"U1": "U3", "U2": None}


def test_a_change_counts_the_runs_that_find_one_like_it_in_the_same_series():
    main = _points(
        breakpoints=[_break(10)], events=[_event(20)], episodes=[_episode(3, 7)],
        senses=[SenseChangePoints("U1", ((0, 30),), (_break(15),), ())],
    )
    others = [
        _points(breakpoints=[_break(12)], episodes=[_episode(4, 8)],
                senses=[SenseChangePoints("U1", ((0, 30),), (_break(15),), ())]),
        _points(breakpoints=[_break(25)], events=[_event(21)],
                senses=[SenseChangePoints("U2", ((0, 30),), (_break(15),), ())]),
    ]

    found = annotate(main, others)

    assert found.runs == 3
    assert [point.runs for point in found.breakpoints] == [2]
    assert [event.runs for event in found.events] == [2]
    assert [episode.runs for episode in found.episodes] == [2]
    assert [point.runs for point in found.senses[0].breakpoints] == [2]
    assert found.missed == ()


def test_changes_most_other_runs_find_are_listed_as_missed():
    main = _points(breakpoints=[_break(10)])
    others = [_points(breakpoints=[_break(10), _break(25)]) for _ in range(3)]

    found = annotate(main, others)

    assert [point.runs for point in found.breakpoints] == [4]
    assert found.missed == (MissedChange("breakpoint", 25, 25, None, 3),)


def test_another_runs_usages_take_the_main_runs_names_or_drop_out():
    other = _points(senses=[
        SenseChangePoints("U3", ((0, 30),), (_break(5),), ()),
        SenseChangePoints("U4", ((0, 30),), (_break(9),), ()),
    ])

    renamed = rename_senses(other, {"U1": "U3", "U2": None})

    assert [sense.sense for sense in renamed.senses] == ["U1"]


def test_a_drift_axis_recurs_where_another_run_has_one_pointing_nearly_the_same_way():
    direction = np.array([1.0, 0.0, 0.0])
    near = np.array([0.95, 0.3, 0.0])
    other = np.array([0.3, 1.0, 0.0])
    changes = _points(breakpoints=[_break(12)])

    assert match_axis(direction, [(other, changes)], ("+", "-")) == (False, None)
    found, matched = match_axis(direction, [(other, None), (near, changes)], ("+", "-"))
    assert found and matched is changes
    assert match_axis(direction, [], ("+", "-")) == (False, None)


def test_an_axis_pointing_the_other_way_swaps_the_ends_of_its_changes():
    direction = np.array([1.0, 0.0])
    changes = _points(senses=[SenseChangePoints("+", ((0, 30),), (_break(5),), ()),
                              SenseChangePoints("-", ((0, 30),), (_break(9),), ())])

    found, matched = match_axis(direction, [(-direction, changes)], ("+", "-"))

    assert found
    assert {sense.sense: sense.breakpoints[0].bin_index for sense in matched.senses} == {
        "-": 5, "+": 9,
    }
