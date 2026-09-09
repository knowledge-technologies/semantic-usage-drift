from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from tracecc.db import ensure_schema
from tracecc.embeddings import OccurrenceContext
from tracecc.ingest import ingest_corpus
from tracecc.occurrence_pipeline import (
    DEFAULT_EMBEDDING_DIM,
    embed_word_occurrences,
    index_mwe_occurrences,
    index_word_occurrences,
    iter_word_spans,
    sample_occurrence_contexts,
    slovene_lemma,
)
from tracecc.pipeline_state import record_step_state, stable_config_hash, step_state_status
from tracecc.target_rules import (
    materialize_target_rule_occurrences,
    rules_from_lines,
    target_rules_config,
)


class FakeOccurrenceEmbedder:
    def encode(
        self,
        contexts: list[OccurrenceContext],
    ) -> tuple[list[list[float]], list[str | None]]:
        vectors: list[list[float]] = []
        for context in contexts:
            vector = np.zeros(DEFAULT_EMBEDDING_DIM, dtype=float)
            if "new" in context.text:
                vector[1] = 1.0
            else:
                vector[0] = 1.0
            vectors.append(vector.tolist())
        return vectors, [None] * len(contexts)


class CountingOccurrenceEmbedder(FakeOccurrenceEmbedder):
    def __init__(self) -> None:
        self.contexts: list[OccurrenceContext] = []

    def encode(
        self,
        contexts: list[OccurrenceContext],
    ) -> tuple[list[list[float]], list[str | None]]:
        self.contexts.extend(contexts)
        return super().encode(contexts)


class FailingOccurrenceEmbedder:
    def encode(
        self,
        contexts: list[OccurrenceContext],
    ) -> tuple[list[list[float]], list[str | None]]:
        raise RuntimeError("simulated embedding failure")


def _ingest_small_corpus(connection: duckdb.DuckDBPyConnection, tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.csv"
    pd.DataFrame(
        {
            "document_id": ["d1", "d2", "d3", "d4"],
            "text": [
                "alpha old beta",
                "alpha old beta second",
                "alpha new beta",
                "alpha new beta second",
            ],
            "timestamp": ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"],
        }
    ).to_csv(corpus, index=False)
    ingest_corpus(
        connection,
        corpus,
        id_col="document_id",
        text_col="text",
        timestamp_col="timestamp",
    )


def test_slovene_lemmatization_normalizes_val_forms() -> None:
    forms = ["val", "valu", "vala", "valovi", "valov", "valovih", "valove", "valom", "valoma"]

    assert {slovene_lemma(form) for form in forms} == {"val"}
    assert slovene_lemma("VALOVIH") == "val"
    assert slovene_lemma("val123") == ""


def test_slovene_word_spans_yields_lemmas() -> None:
    spans = list(
        iter_word_spans(
            "Valovi in valovih imajo valoven opis, številka 123.",
            language="sl",
        )
    )

    assert [lemma for lemma, _span in spans][:2] == ["val", "in"]


def test_pipeline_step_state_detects_changed_config() -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    rule_set = rules_from_lines(["-*", "+val:match=lemma"])
    config = {
        "language": "sl",
        "target_rules": target_rules_config(rule_set),
    }

    stored_hash = record_step_state(connection, step_name="word-index", config=config)

    assert stored_hash == stable_config_hash(config)
    assert step_state_status(connection, step_name="word-index", config=config) == "current"
    assert (
        step_state_status(
            connection,
            step_name="word-index",
            config={
                **config,
                "target_rules": target_rules_config(rules_from_lines(["-*", "+b*:match=lemma"])),
            },
        )
        == "changed"
    )
    assert (
        step_state_status(connection, step_name="occurrence-embedding", config=config)
        == "missing"
    )


def test_default_schema_uses_occurrence_embeddings() -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)

    tables = {
        str(row[0])
        for row in connection.execute(
            "SELECT table_name FROM duckdb_tables()"
        ).fetchall()
    }

    assert {
        "documents",
        "lemmas",
        "word_occurrences",
        "lemma_occurrence_embeddings",
        "schema_migrations",
    }.issubset(tables)
    assert {
        "lemma_document_prefix",
        "analysis_runs",
        "drift_scores",
        "semantic_shift_auc",
        "targets",
        "occurrences",
        "vectors",
        "embedding_failures",
        "embedding_runs",
        "occurrence_embedding_status",
        "prototype_atom_d32",
        "prototype_prefix_d32",
    }.isdisjoint(tables)


def test_schema_setup_preserves_unrelated_legacy_tables() -> None:
    connection = duckdb.connect(":memory:")
    connection.execute("CREATE TABLE drift_scores (value INTEGER)")
    connection.execute("INSERT INTO drift_scores VALUES (7)")

    ensure_schema(connection)
    ensure_schema(connection)

    assert connection.execute("SELECT value FROM drift_scores").fetchone() == (7,)
    assert connection.execute("SELECT version FROM schema_migrations").fetchall() == [(1,)]


def test_embedding_stores_one_normalized_vector_per_occurrence(tmp_path: Path) -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    _ingest_small_corpus(connection, tmp_path)
    index_word_occurrences(connection)
    embed_word_occurrences(
        connection,
        FakeOccurrenceEmbedder(),
        model_name="fake",
        batch_size=2,
    )
    alpha_id = connection.execute("SELECT lemma_id FROM lemmas WHERE lemma = 'alpha'").fetchone()[0]

    rows = connection.execute(
        """
        SELECT document_id, suppressed, vector
        FROM lemma_occurrence_embeddings
        WHERE lemma_id = ?
        ORDER BY document_id, occurrence_id
        """,
        [alpha_id],
    ).fetchall()

    assert [(row[0], bool(row[1])) for row in rows] == [
        ("d1", False),
        ("d2", False),
        ("d3", False),
        ("d4", False),
    ]
    assert np.allclose(np.asarray(rows[0][2], dtype=float)[:2], [1.0, 0.0])
    assert np.allclose(np.asarray(rows[2][2], dtype=float)[:2], [0.0, 1.0])


def test_failed_embedding_rebuild_preserves_previous_vectors(tmp_path: Path) -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    _ingest_small_corpus(connection, tmp_path)
    index_word_occurrences(connection)
    embed_word_occurrences(
        connection,
        FakeOccurrenceEmbedder(),
        model_name="working",
        batch_size=2,
    )
    before = connection.execute(
        "SELECT occurrence_id, model_name, vector FROM lemma_occurrence_embeddings ORDER BY 1"
    ).fetchall()

    with pytest.raises(RuntimeError, match="simulated embedding failure"):
        embed_word_occurrences(
            connection,
            FailingOccurrenceEmbedder(),
            model_name="broken",
            batch_size=2,
        )

    after = connection.execute(
        "SELECT occurrence_id, model_name, vector FROM lemma_occurrence_embeddings ORDER BY 1"
    ).fetchall()
    assert after == before


def test_occurrence_embeddings_keep_multiple_occurrences_in_one_document(
    tmp_path: Path,
) -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    corpus = tmp_path / "corpus.csv"
    pd.DataFrame(
        [
            {
                "document_id": "d1",
                "timestamp": "2020-01-01",
                "text": "alpha alpha",
                "source_file": "test",
            },
            {
                "document_id": "d2",
                "timestamp": "2020-01-01",
                "text": "alpha",
                "source_file": "test",
            },
            {
                "document_id": "d3",
                "timestamp": "2020-01-02",
                "text": "later alpha",
                "source_file": "test",
            },
        ]
    ).to_csv(corpus, index=False)
    ingest_corpus(
        connection,
        corpus,
        id_col="document_id",
        text_col="text",
        timestamp_col="timestamp",
    )
    index_word_occurrences(connection)

    embed_word_occurrences(
        connection,
        FakeOccurrenceEmbedder(),
        model_name="fake",
        batch_size=2,
    )
    alpha_id = connection.execute("SELECT lemma_id FROM lemmas WHERE lemma = 'alpha'").fetchone()[0]
    rows = connection.execute(
        """
        SELECT document_id, occurrence_id, vector
        FROM lemma_occurrence_embeddings
        WHERE lemma_id = ?
        ORDER BY document_id, occurrence_id
        """,
        [alpha_id],
    ).fetchall()

    assert [str(row[0]) for row in rows] == [
        "d1",
        "d1",
        "d2",
        "d3",
    ]


def test_occurrence_embedding_small_corpus_generates_contexts(tmp_path: Path) -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    _ingest_small_corpus(connection, tmp_path)

    occurrence_count = index_word_occurrences(connection, chunk_size=2)
    embedded_count = embed_word_occurrences(
        connection,
        FakeOccurrenceEmbedder(),
        model_name="fake",
        batch_size=4,
    )
    repeated_count = embed_word_occurrences(
        connection,
        FakeOccurrenceEmbedder(),
        model_name="fake",
        batch_size=4,
    )
    alpha_id = connection.execute("SELECT lemma_id FROM lemmas WHERE lemma = 'alpha'").fetchone()[0]
    contexts = sample_occurrence_contexts(
        connection,
        lemma_id=alpha_id,
        start="2020-01-03",
        end="2020-01-05",
        limit=5,
    )

    assert occurrence_count == 14
    assert embedded_count == 14
    assert repeated_count == 14
    assert (
        connection.execute(
            """
            SELECT count(*)
            FROM lemma_occurrence_embeddings
            WHERE lemma_id = ?
            """,
            [alpha_id],
        ).fetchone()
        == (4,)
    )
    tables = {
        str(row[0])
        for row in connection.execute(
            "SELECT table_name FROM duckdb_tables()"
        ).fetchall()
    }
    assert "vectors" not in tables
    assert "occurrences" not in tables
    assert "targets" not in tables
    assert "context_text" not in set(
        connection.execute(
            "SELECT column_name FROM duckdb_columns() WHERE table_name = 'word_occurrences'"
        ).fetchdf()["column_name"]
    )
    assert not contexts.empty
    assert "snippet" in contexts.columns
    assert "alpha new beta" in set(contexts["snippet"])


def test_occurrence_embedding_keeps_duplicate_target_contexts(tmp_path: Path) -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    corpus = tmp_path / "corpus.csv"
    pd.DataFrame(
        {
            "document_id": ["d1", "d2", "d3"],
            "text": [
                "first before alpha after suffix",
                "second before alpha after suffix",
                "before alpha changed",
            ],
            "timestamp": ["2020-01-01", "2020-01-02", "2020-01-03"],
        }
    ).to_csv(corpus, index=False)
    ingest_corpus(
        connection,
        corpus,
        id_col="document_id",
        text_col="text",
        timestamp_col="timestamp",
    )
    occurrence_count = materialize_target_rule_occurrences(
        connection,
        rules_from_lines(["-*", "+alpha:concept=alpha"]),
    )
    embedder = CountingOccurrenceEmbedder()

    embedded_count = embed_word_occurrences(
        connection,
        embedder,
        model_name="fake",
        context_tokens=1,
        batch_size=1,
    )
    alpha_id = connection.execute("SELECT lemma_id FROM lemmas WHERE lemma = 'alpha'").fetchone()[0]
    rows = connection.execute(
        """
        SELECT document_id
        FROM lemma_occurrence_embeddings
        WHERE lemma_id = ?
        ORDER BY document_id, occurrence_id
        """,
        [alpha_id],
    ).fetchall()

    assert occurrence_count == 3
    assert embedded_count == 3
    assert {context.document_id for context in embedder.contexts} == {"d1", "d2", "d3"}
    assert [str(row[0]) for row in rows] == ["d1", "d2", "d3"]


def test_occurrence_embedding_keeps_near_duplicate_target_contexts(
    tmp_path: Path,
) -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    shared = (
        "carbon dioxide emissions from heavy industry and transport are the most "
        "important greenhouse gas alpha causes global warming and raises atmospheric "
        "temperature"
    )
    ocr_variant = shared.replace("dioxide", "diox1de")
    corpus = tmp_path / "corpus.csv"
    pd.DataFrame(
        {
            "document_id": ["d1", "d2", "d3"],
            "text": [
                f"{' '.join(f'astronomy{i}' for i in range(40))} {shared}",
                f"{' '.join(f'budget{i}' for i in range(40))} {ocr_variant}",
                "public housing budgets alpha changed in a distinct local context",
            ],
            "timestamp": ["2020-01-01", "2020-01-02", "2020-01-03"],
        }
    ).to_csv(corpus, index=False)
    ingest_corpus(
        connection,
        corpus,
        id_col="document_id",
        text_col="text",
        timestamp_col="timestamp",
    )
    occurrence_count = materialize_target_rule_occurrences(
        connection,
        rules_from_lines(["-*", "+alpha:concept=alpha"]),
    )
    embedder = CountingOccurrenceEmbedder()

    embedded_count = embed_word_occurrences(
        connection,
        embedder,
        model_name="fake",
        context_tokens=10,
        batch_size=1,
    )

    assert occurrence_count == 3
    assert embedded_count == 3
    assert [context.document_id for context in embedder.contexts] == ["d1", "d2", "d3"]


def test_occurrence_embedding_keeps_near_duplicate_document_context_groups(
    tmp_path: Path,
) -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    text = (
        "carbon dioxide is the most important greenhouse gas alpha causes global "
        "warming and raises atmospheric temperature in recent decades"
    )
    corpus = tmp_path / "corpus.csv"
    pd.DataFrame(
        {
            "document_id": ["d1", "d2", "d3"],
            "text": [
                text,
                text.replace("dioxide", "diox1de"),
                "public housing budgets alpha changed in a distinct local context",
            ],
            "timestamp": ["2020-01-01", "2020-01-02", "2020-01-03"],
        }
    ).to_csv(corpus, index=False)
    ingest_corpus(
        connection,
        corpus,
        id_col="document_id",
        text_col="text",
        timestamp_col="timestamp",
    )
    occurrence_count = materialize_target_rule_occurrences(
        connection,
        rules_from_lines(["-*", "+alpha:concept=alpha"]),
    )
    embedder = CountingOccurrenceEmbedder()

    embedded_count = embed_word_occurrences(
        connection,
        embedder,
        model_name="fake",
        context_tokens=10,
        batch_size=1,
    )

    assert occurrence_count == 3
    assert embedded_count == 3
    assert {context.document_id for context in embedder.contexts} == {"d1", "d2", "d3"}


def test_target_rule_indexing_removes_exact_duplicate_documents(tmp_path: Path) -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    corpus = tmp_path / "corpus.csv"
    pd.DataFrame(
        {
            "document_id": ["d1", "d2", "d3"],
            "text": [
                "before alpha after",
                "before alpha after",
                "before beta after",
            ],
            "timestamp": ["2020-01-02", "2020-01-01", "2020-01-03"],
        }
    ).to_csv(corpus, index=False)
    ingest_corpus(
        connection,
        corpus,
        id_col="document_id",
        text_col="text",
        timestamp_col="timestamp",
    )

    occurrence_count = materialize_target_rule_occurrences(
        connection,
        rules_from_lines(["-*", "+alpha:concept=alpha", "+beta:concept=beta"]),
    )

    document_ids = connection.execute(
        "SELECT document_id FROM documents ORDER BY document_id"
    ).fetchall()

    assert occurrence_count == 2
    assert document_ids == [
        ("d2",),
        ("d3",),
    ]


def test_sample_occurrence_contexts_stores_debug_context_and_metadata(tmp_path: Path) -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    corpus = tmp_path / "corpus.csv"
    pd.DataFrame(
        {
            "document_id": ["d1"],
            "text": ["zero one two three alpha four five six seven eight"],
            "timestamp": ["2020-01-01"],
            "title": ["Debug title"],
            "media_name": ["Debug outlet"],
            "language": ["sl"],
        }
    ).to_csv(corpus, index=False)
    ingest_corpus(
        connection,
        corpus,
        id_col="document_id",
        text_col="text",
        timestamp_col="timestamp",
        metadata_cols=["title", "media_name", "language"],
    )
    occurrence_count = materialize_target_rule_occurrences(
        connection,
        rules_from_lines(["-*", "+alpha:concept=alpha"]),
    )
    lemma_id = connection.execute("SELECT lemma_id FROM lemmas WHERE lemma = 'alpha'").fetchone()[0]

    contexts = sample_occurrence_contexts(
        connection,
        lemma_id=lemma_id,
        start="2020-01-01",
        end="2020-01-02",
        limit=1,
        context_words=2,
    )

    assert occurrence_count == 1
    assert contexts.iloc[0]["display_snippet"] == "two three alpha four five"
    assert contexts.iloc[0]["snippet"] == "zero one two three alpha four five six seven eight"
    assert contexts.iloc[0]["title"] == "Debug title"
    assert contexts.iloc[0]["media_name"] == "Debug outlet"
    assert contexts.iloc[0]["language"] == "sl"


def test_occurrence_embedding_indexes_target_rule_slovene_lemma_only(tmp_path: Path) -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    corpus = tmp_path / "corpus.csv"
    pd.DataFrame(
        {
            "document_id": ["d1", "d2"],
            "text": [
                "Naslov\n\nValovi prihajajo v novem valu.",
                "Valoven opis in številka 123 nista cilj.",
            ],
            "timestamp": ["2020-01-01", "2020-01-02"],
        }
    ).to_csv(corpus, index=False)
    ingest_corpus(
        connection,
        corpus,
        id_col="document_id",
        text_col="text",
        timestamp_col="timestamp",
    )

    occurrence_count = materialize_target_rule_occurrences(
        connection,
        rules_from_lines(["-*", "+val:match=lemma"]),
        language="sl",
    )
    embedded_count = embed_word_occurrences(
        connection,
        FakeOccurrenceEmbedder(),
        model_name="fake",
        batch_size=2,
    )

    assert occurrence_count == 2
    assert embedded_count == 2
    assert connection.execute("SELECT lemma FROM lemmas").fetchall() == [("val",)]
    assert "context_text" not in set(
        connection.execute(
            "SELECT column_name FROM duckdb_columns() WHERE table_name = 'word_occurrences'"
        ).fetchdf()["column_name"]
    )
    assert (
        connection.execute(
            """
            SELECT count(*)
            FROM lemma_occurrence_embeddings
            """
        ).fetchone()
        == (2,)
    )


def test_ordered_rules_allow_exact_slovene_override(tmp_path: Path) -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    corpus = tmp_path / "corpus.csv"
    pd.DataFrame(
        {
            "document_id": ["d1"],
            "text": ["Valovi avti biti."],
            "timestamp": ["2020-01-01"],
        }
    ).to_csv(corpus, index=False)
    ingest_corpus(
        connection,
        corpus,
        id_col="document_id",
        text_col="text",
        timestamp_col="timestamp",
    )

    occurrence_count = materialize_target_rule_occurrences(
        connection,
        rules_from_lines(["-*", "+val:match=lemma"]),
        language="sl",
    )

    assert occurrence_count == 1
    assert connection.execute("SELECT lemma FROM lemmas").fetchall() == [("val",)]


def test_ordered_rules_skip_matching_slovene_lemmas(
    tmp_path: Path,
) -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    corpus = tmp_path / "corpus.csv"
    pd.DataFrame(
        {
            "document_id": ["d1"],
            "text": ["Avto atom biti."],
            "timestamp": ["2020-01-01"],
        }
    ).to_csv(corpus, index=False)
    ingest_corpus(
        connection,
        corpus,
        id_col="document_id",
        text_col="text",
        timestamp_col="timestamp",
    )

    occurrence_count = materialize_target_rule_occurrences(
        connection,
        rules_from_lines(["+*:match=lemma", "-a*:match=lemma", "+avto:match=lemma"]),
        language="sl",
    )

    assert occurrence_count == 2
    assert connection.execute("SELECT lemma FROM lemmas ORDER BY lemma").fetchall() == [
        ("avto",),
        ("biti",),
    ]


def test_mwe_occurrences_are_phrase_lemmas_and_embed_to_occurrences(tmp_path: Path) -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    corpus = tmp_path / "corpus.csv"
    pd.DataFrame(
        {
            "document_id": ["d1", "d2"],
            "text": [
                "Socialno varstvo ima star opis.",
                "Novo socialno varstvo ima new opis.",
            ],
            "timestamp": ["2020-01-01", "2020-01-02"],
        }
    ).to_csv(corpus, index=False)
    ingest_corpus(
        connection,
        corpus,
        id_col="document_id",
        text_col="text",
        timestamp_col="timestamp",
    )

    occurrence_count = index_mwe_occurrences(connection, terms=["socialno varstvo"])
    embedded_count = embed_word_occurrences(
        connection,
        FakeOccurrenceEmbedder(),
        model_name="fake",
        batch_size=2,
    )

    lemma_id, lemma = connection.execute("SELECT lemma_id, lemma FROM lemmas").fetchone()
    contexts = sample_occurrence_contexts(
        connection,
        lemma_id=lemma_id,
        start="2020-01-01",
        end="2020-01-03",
        limit=10,
    )

    assert occurrence_count == 2
    assert embedded_count == 2
    assert lemma == "socialno varstvo"
    assert set(contexts["snippet"]) == {
        "Socialno varstvo ima star opis.",
        "Novo socialno varstvo ima new opis.",
    }
    assert (
        connection.execute(
            """
            SELECT count(*)
            FROM lemma_occurrence_embeddings
            """
        ).fetchone()
        == (2,)
    )


def test_mwe_occurrences_can_be_filtered_with_target_rules(
    tmp_path: Path,
) -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    corpus = tmp_path / "corpus.csv"
    pd.DataFrame(
        {
            "document_id": ["d1"],
            "text": ["Socialno varstvo in socialno delo."],
            "timestamp": ["2020-01-01"],
        }
    ).to_csv(corpus, index=False)
    ingest_corpus(
        connection,
        corpus,
        id_col="document_id",
        text_col="text",
        timestamp_col="timestamp",
    )

    occurrence_count = materialize_target_rule_occurrences(
        connection,
        rules_from_lines(["+socialno varstvo:concept=socialno varstvo"]),
    )

    assert occurrence_count == 1
    assert connection.execute("SELECT lemma FROM lemmas").fetchall() == [("socialno varstvo",)]
