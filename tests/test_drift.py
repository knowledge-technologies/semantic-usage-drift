import numpy as np
import pandas as pd
import pytest

from tracecc.axis import AnalysisAxis
from tracecc.inventory import drift as drift_module
from tracecc.inventory.model import BinnedCommunitySummary
from tracecc.inventory.uncertainty import bootstrap_weights, observation_units


def _series(feature_share: list[float], *, per_bin: int = 150, seed: int = 0):
    """Occurrences whose context is "workers" or "god"; "workers" moves one dimension.

    The share of "workers" contexts per bin follows ``feature_share``.
    """
    rng = np.random.default_rng(seed)
    rows, contexts = [], {}
    for key, share in enumerate(feature_share):
        for _ in range(per_bin):
            index = len(rows)
            workers = rng.random() < share
            vector = rng.normal(size=8)
            vector[0] += 1.5 if workers else 0.0
            rows.append({"bin": key, "occurrence_id": index, "document_id": f"d{index}",
                         "vector": vector, "term": "beda", "workers": int(workers)})
            contexts[str(index)] = {
                "context_text": f"{'delavci vlada' if workers else 'bog srce'} beda tam",
                "term": "beda", "document_id": f"d{index}", "fields": [],
            }
    return pd.DataFrame(rows), contexts


def _drift(feature_share: list[float], monkeypatch: pytest.MonkeyPatch, *, senses=(),
           named: bool = False):
    frame, contexts = _series(feature_share)
    monkeypatch.setattr(
        drift_module, "occurrence_context_examples",
        lambda _connection, *, occurrence_ids, **_kwargs: {
            key: contexts[key] for key in occurrence_ids
        },
    )
    units = observation_units(frame)
    return drift_module._context_drift(
        None, frame, AnalysisAxis.numbered(list(range(len(feature_share))), metadata_dtype="date"),
        units=units, weights=bootstrap_weights(units, seed=13), concept_id="poverty",
        context_words=10, labels=frame["workers"].to_numpy(), communities=senses,
        word_labels=[("beda" if workers else "revščina") for workers in frame["workers"]]
        if named else None,
        seed=13,
    )


def test_a_gradual_change_of_context_is_an_axis_described_by_its_words(monkeypatch) -> None:
    found = _drift(list(np.linspace(0.1, 0.9, 16)), monkeypatch)

    assert len(found.axes) == 1
    axis = found.axes[0]
    assert axis.spread > 2 * axis.null_spread
    # The orange (+) end is where the later spans lie.
    assert axis.span_means[-1] > axis.span_means[0]
    plus, minus = ({item.word for item in words} for words in axis.words)
    assert {"delavci", "vlada"} <= plus and {"bog", "srce"} <= minus
    assert "beda" not in plus | minus
    assert len(axis.examples[0]) == 6
    # "delavci vlada" is a fixed phrase: each word shows the other as its neighbour.
    workers = next(item for item in axis.words[0] if item.word == "delavci")
    assert workers.neighbours[0][0] == "vlada"


def test_steady_contexts_have_no_axis(monkeypatch) -> None:
    found = _drift([0.5] * 16, monkeypatch)

    assert found.axes == ()
    assert len(found.spans) == 8


def test_paths_show_a_mix_change_moving_the_concept_but_not_its_senses(monkeypatch) -> None:
    from tracecc.inventory.model import BinnedCommunitySummary

    senses = [
        BinnedCommunitySummary(label, raw, 0, 0.5, color, [])
        for label, raw, color in [("god", 0, "#2563eb"), ("workers", 1, "#f97316")]
    ]
    found = _drift(list(np.linspace(0.1, 0.9, 16)), monkeypatch, senses=senses)

    every, god, workers = found.paths
    assert [path.label for path in found.paths] == [drift_module.ALL_OCCURRENCES, "god", "workers"]
    # All occurrences follow the axis's span averages; one axis has no Axis 2.
    assert [round(x, 2) for _span, x, _y in every.points] == [
        round(value, 2) for value in found.axes[0].span_means
    ]
    assert all(y is None for _span, _x, y in every.points)
    # The concept moves because the mix changes; each sense stays put.
    position = [x for _span, x, _y in every.points]
    for path in (god, workers):
        values = [x for _span, x, _y in path.points]
        assert max(values) - min(values) < (position[-1] - position[0]) / 2


def test_each_end_says_which_concept_words_it_comes_with(monkeypatch) -> None:
    found = _drift(list(np.linspace(0.1, 0.9, 16)), monkeypatch, named=True)

    axis = found.axes[0]
    plus, minus = axis.concept_words
    # The "workers" contexts are beda's: the + end is mostly beda, more than overall.
    assert plus[0][0] == "beda" and plus[0][1] > plus[0][2]
    assert minus[0][0] == "revščina"
    workers = next(item for item in axis.words[0] if item.word == "delavci")
    assert workers.targets[0][0] == "beda" and workers.targets[0][1] == workers.contexts


def test_each_usage_lists_the_words_typical_of_it_against_the_rest(monkeypatch) -> None:
    frame, contexts = _series([0.3] * 6)
    monkeypatch.setattr(
        drift_module, "occurrence_context_examples",
        lambda _connection, *, occurrence_ids, **_kwargs: {
            key: contexts[key] for key in occurrence_ids
        },
    )
    labels = frame["workers"].to_numpy()
    usages = [
        BinnedCommunitySummary(label=f"U{raw + 1}", raw_label=raw, size=int((labels == raw).sum()),
                               share=float((labels == raw).mean()), color="#000", examples=[])
        for raw in (0, 1)
    ]
    found = drift_module._usage_words(
        None, frame, labels, usages, concept_id="poverty", context_words=10,
        word_labels=[("beda" if workers else "revščina") for workers in labels], seed=13,
    )

    god, workers = ({item.word for item in found[raw][0]} for raw in (0, 1))
    assert {"bog", "srce"} <= god and not god & {"delavci", "vlada"}
    assert {"delavci", "vlada"} <= workers and not workers & {"bog", "srce"}
    # Each usage's concept words: the "workers" usage is all beda.
    assert found[1][1][0] == ("beda", 1.0, pytest.approx(float(labels.mean())))
