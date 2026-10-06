from pathlib import Path

import duckdb
import pandas as pd
import pytest

from tracecc.db import ensure_schema
from tracecc.ingest import IngestError, ingest_corpus, normalize_documents
from tracecc.occurrences import index_occurrences
from tracecc.rules import rules_from_lines


def test_normalize_documents_with_metadata() -> None:
    frame = pd.DataFrame(
        {
            "doc": ["a", "b"],
            "body": ["First text", "Second text"],
            "date": ["2020-01-01", "2020-01-02"],
            "source": ["paper", None],
        }
    )

    normalized = normalize_documents(
        frame,
        id_col="doc",
        text_col="body",
        timestamp_col="date",
        metadata_cols=["source"],
        source_file="fixture.csv",
    )

    assert list(normalized["document_id"]) == ["a", "b"]
    assert '"source": "paper"' in normalized.loc[0, "metadata"]
    assert '"source": null' in normalized.loc[1, "metadata"]


def test_normalize_documents_rejects_bad_timestamp() -> None:
    frame = pd.DataFrame({"id": ["a"], "text": ["Body"], "when": ["not-a-date"]})

    with pytest.raises(IngestError, match="Timestamps"):
        normalize_documents(
            frame,
            id_col="id",
            text_col="text",
            timestamp_col="when",
            source_file="fixture.csv",
        )


def test_ingest_corpus_upserts_documents(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.csv"
    pd.DataFrame(
        {
            "document_id": ["a", "b"],
            "text": ["First text", "Second text"],
            "timestamp": ["2020-01-01", "2020-01-02"],
            "source": ["paper", "book"],
        }
    ).to_csv(corpus, index=False)
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)

    count = ingest_corpus(
        connection,
        corpus,
        id_col="document_id",
        text_col="text",
        timestamp_col="timestamp",
        metadata_cols=["source"],
    )

    assert count == 2
    assert connection.execute("SELECT count(*) FROM documents").fetchone() == (2,)
    source_file = connection.execute(
        "SELECT source_file FROM documents WHERE document_id = 'a'"
    ).fetchone()
    assert source_file == (str(corpus),)


def test_reingesting_changed_text_invalidates_derived_rows(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.csv"
    pd.DataFrame(
        {"document_id": ["a"], "text": ["old"], "timestamp": ["2020-01-01"]}
    ).to_csv(corpus, index=False)
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    ingest_corpus(
        connection,
        corpus,
        id_col="document_id",
        text_col="text",
        timestamp_col="timestamp",
    )
    rules = rules_from_lines(["-*", "+old:concept=old"])
    index_occurrences(connection, rules)
    connection.execute(
        """
        INSERT INTO occurrence_embeddings (occurrence_id, model_name, dimension, vector)
        SELECT occurrence_id, 'test', 2, [1.0, 0.0] FROM occurrence_spans
        """
    )
    pd.DataFrame(
        {"document_id": ["a"], "text": ["new"], "timestamp": ["2020-01-01"]}
    ).to_csv(corpus, index=False)

    ingest_corpus(
        connection,
        corpus,
        id_col="document_id",
        text_col="text",
        timestamp_col="timestamp",
    )

    for table in ("occurrence_spans", "occurrence_embeddings", "scanned_documents"):
        assert connection.execute(f"SELECT count(*) FROM {table}").fetchone() == (0,)
    assert index_occurrences(connection, rules).scanned_documents == 1
