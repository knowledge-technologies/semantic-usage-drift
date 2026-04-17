from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from tracecc.db import ensure_schema
from tracecc.embeddings import (
    OccurrenceContext,
    embed_occurrences_with_embedder,
    get_word_token_mapping,
    l2_normalize,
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
