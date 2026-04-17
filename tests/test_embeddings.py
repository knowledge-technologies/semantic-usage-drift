from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from tracecc.db import ensure_schema
from tracecc.embeddings import (
    OccurrenceContext,
    TransformerSpanEmbedder,
    centered_token_slice,
    embed_occurrences_with_embedder,
    get_word_token_mapping,
    l2_normalize,
    starts_at_word_boundary,
    word_aligned_slice_start,
)
from tracecc.ingest import ingest_corpus
from tracecc.targets import load_targets, materialize_occurrences
from tracecc.text import TextSpan


class FakeEmbedder:
    def encode(
        self,
        contexts: list[OccurrenceContext],
    ) -> tuple[list[list[float]], list[str | None]]:
        vectors = []
        for context in contexts:
            length = max(context.target_span.end - context.target_span.start, 1)
            vectors.append(l2_normalize(np.array([float(length), 1.0, 0.5])).tolist())
        return vectors, [None] * len(contexts)


class RecordingTokenizer:
    def __init__(self) -> None:
        self.kwargs: dict[str, object] = {}
        self.pad_token_id = 0

    def __call__(self, text: str, **kwargs: object) -> dict[str, object]:
        self.kwargs = kwargs
        return {
            "offset_mapping": [(0, 0), (0, 7), (0, 0)],
            "input_ids": [101, 200, 102],
            "attention_mask": [1, 1, 1],
        }


class FakeHiddenState:
    def detach(self) -> "FakeHiddenState":
        return self

    def cpu(self) -> "FakeHiddenState":
        return self

    def numpy(self) -> np.ndarray:
        return np.array([[[0.0, 0.0], [3.0, 4.0], [0.0, 0.0], *[[0.0, 0.0]] * 125]])


class FakeModelOutput:
    last_hidden_state = FakeHiddenState()


class FakeModel:
    def __call__(self, **_kwargs: object) -> FakeModelOutput:
        return FakeModelOutput()


def test_get_word_token_mapping_uses_overlapping_offsets() -> None:
    mapping = get_word_token_mapping(
        "climate",
        [(0, 0), (0, 3), (3, 7), (0, 0)],
        TextSpan(0, 7),
    )

    assert mapping is not None
    assert mapping.token_ids == [1, 2]


def test_l2_normalize() -> None:
    normalized = l2_normalize(np.array([3.0, 4.0]))

    assert np.allclose(normalized, np.array([0.6, 0.8]))


def test_starts_at_word_boundary() -> None:
    text = "alpha beta"

    assert starts_at_word_boundary(text, (0, 2))
    assert not starts_at_word_boundary(text, (1, 3))
    assert starts_at_word_boundary(text, (6, 8))
    assert not starts_at_word_boundary(text, (0, 0))


def test_word_aligned_slice_start_prefers_word_beginning() -> None:
    text = "aa bb cc dd ee ff target gg"
    offsets = [
        (0, 1),
        (1, 2),
        (3, 4),
        (4, 5),
        (6, 7),
        (7, 8),
        (9, 10),
        (10, 11),
        (12, 13),
        (13, 14),
        (15, 16),
        (16, 17),
        (18, 21),
        (21, 24),
        (25, 26),
        (26, 27),
    ]

    start = word_aligned_slice_start(
        text,
        offsets,
        desired_start=9,
        target_start=12,
        target_end=14,
        max_length=8,
        token_count=len(offsets),
    )

    assert start == 8


def test_centered_token_slice_keeps_target_and_pads_to_max_length() -> None:
    class Tokenizer:
        pad_token_id = 0

        def __call__(self, text: str, **kwargs: object) -> dict[str, object]:
            _ = (text, kwargs)
            offsets = [(index, index + 1) for index in range(20)]
            return {
                "input_ids": list(range(20)),
                "attention_mask": [1] * 20,
                "offset_mapping": offsets,
            }

    token_slice = centered_token_slice(
        "x" * 20,
        TextSpan(12, 13),
        tokenizer=Tokenizer(),
        max_length=8,
    )

    assert not isinstance(token_slice, str)
    assert len(token_slice.input_ids) == 8
    assert len(token_slice.attention_mask) == 8
    assert token_slice.target_token_ids == [4]
    assert token_slice.input_ids == [8, 9, 10, 11, 12, 13, 14, 15]


def test_transformer_span_embedder_passes_max_length() -> None:
    embedder = TransformerSpanEmbedder.__new__(TransformerSpanEmbedder)
    tokenizer = RecordingTokenizer()
    embedder.tokenizer = tokenizer
    embedder.model = FakeModel()
    embedder.device = "cpu"
    embedder.max_length = 128

    vectors, failures = embedder.encode(
        [
            OccurrenceContext(
                occurrence_id="o1",
                document_id="d1",
                concept_id="c1",
                timestamp=None,
                text="climate",
                target_span=TextSpan(0, 7),
            )
        ]
    )

    assert tokenizer.kwargs["truncation"] is False
    assert failures == [None]
    assert np.allclose(vectors[0], [0.6, 0.8])


def test_embed_occurrences_with_fake_embedder(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.csv"
    targets = tmp_path / "targets.csv"
    pd.DataFrame(
        {
            "document_id": ["d1"],
            "text": ["Climate change is discussed."],
            "timestamp": ["2020-01-01"],
        }
    ).to_csv(corpus, index=False)
    pd.DataFrame({"concept_id": ["climate"], "term": ["climate change"]}).to_csv(
        targets,
        index=False,
    )
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    ingest_corpus(
        connection,
        corpus,
        id_col="document_id",
        text_col="text",
        timestamp_col="timestamp",
    )
    load_targets(connection, targets)
    materialize_occurrences(connection)

    count = embed_occurrences_with_embedder(
        connection,
        FakeEmbedder(),  # type: ignore[arg-type]
        model_name="fake",
        context_tokens=8,
        batch_size=2,
    )

    assert count == 1
    stored = connection.execute("SELECT dimension, vector FROM vectors").fetchone()
    assert stored is not None
    assert stored[0] == 3
    assert np.isclose(np.linalg.norm(stored[1]), 1.0)
