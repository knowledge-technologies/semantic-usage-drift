import numpy as np
import pandas as pd
import pytest

from tracecc.axis import AnalysisAxis
from tracecc.inventory import drift as drift_module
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
                         "vector": vector, "term": "beda"})
            contexts[str(index)] = {
                "context_text": f"{'delavci vlada' if workers else 'bog srce'} beda tam",
                "term": "beda", "document_id": f"d{index}", "fields": [],
            }
    return pd.DataFrame(rows), contexts


def _drift(feature_share: list[float], monkeypatch: pytest.MonkeyPatch):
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
        context_words=10, seed=13,
    )


def test_a_gradual_change_of_context_is_an_axis_described_by_its_words(monkeypatch) -> None:
    found = _drift(list(np.linspace(0.1, 0.9, 16)), monkeypatch)

    assert len(found.axes) == 1
    axis = found.axes[0]
    assert axis.spread > 2 * axis.null_spread
    # The + end is where the later spans lie.
    assert axis.span_means[-1] > axis.span_means[0]
    plus, minus = ({word for word, _z in words} for words in axis.words)
    assert {"delavci", "vlada"} <= plus and {"bog", "srce"} <= minus
    assert "beda" not in plus | minus
    assert len(axis.examples[0]) == 3


def test_steady_contexts_have_no_axis(monkeypatch) -> None:
    found = _drift([0.5] * 16, monkeypatch)

    assert found.axes == ()
    assert len(found.spans) == 8
