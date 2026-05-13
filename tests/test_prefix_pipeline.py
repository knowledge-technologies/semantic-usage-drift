from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from tracecc.db import ensure_schema
from tracecc.embeddings import OccurrenceContext
from tracecc.ingest import ingest_corpus
from tracecc.pipeline_state import record_step_state, stable_config_hash, step_state_status
from tracecc.prefix_pipeline import (
    DEFAULT_PREFIX_DIM,
    compute_prefix_drift,
    create_analysis_run,
    embed_word_occurrences_to_prefix,
    heatmap_scores_for_analysis,
    index_mwe_occurrences,
    index_word_occurrences,
    iter_word_spans,
    reconstruct_window,
    sample_occurrence_contexts,
    slovene_lemma,
    top_shifted_lemmas,
)
from tracecc.target_rules import (
    materialize_target_rule_occurrences,
    rules_from_lines,
    target_rules_config,
)


class PrefixFakeEmbedder:
    def encode(
        self,
        contexts: list[OccurrenceContext],
    ) -> tuple[list[list[float]], list[str | None]]:
        vectors: list[list[float]] = []
        for context in contexts:
            vector = np.zeros(DEFAULT_PREFIX_DIM, dtype=float)
            if "new" in context.text:
                vector[1] = 1.0
            else:
                vector[0] = 1.0
            vectors.append(vector.tolist())
        return vectors, [None] * len(contexts)


class CountingPrefixFakeEmbedder(PrefixFakeEmbedder):
    def __init__(self) -> None:
        self.contexts: list[OccurrenceContext] = []

    def encode(
        self,
        contexts: list[OccurrenceContext],
    ) -> tuple[list[list[float]], list[str | None]]:
        self.contexts.extend(contexts)
        return super().encode(contexts)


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
    assert step_state_status(connection, step_name="embedding-prefix", config=config) == "missing"


def test_default_schema_is_prefix_only() -> None:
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
        "lemma_document_prefix",
        "analysis_runs",
        "drift_scores",
        "semantic_shift_auc",
    }.issubset(tables)
    assert {
        "targets",
        "occurrences",
        "vectors",
        "embedding_failures",
        "embedding_runs",
        "occurrence_embedding_status",
        "prototype_atom_d32",
        "prototype_prefix_d32",
    }.isdisjoint(tables)


def test_prefix_reconstruction_single_multi_day_and_empty(tmp_path: Path) -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    _ingest_small_corpus(connection, tmp_path)
    index_word_occurrences(connection)
    embed_word_occurrences_to_prefix(
        connection,
        PrefixFakeEmbedder(),
        embedding_run_id="embed-a",
        model_name="fake",
        batch_size=2,
    )
    alpha_id = connection.execute("SELECT lemma_id FROM lemmas WHERE lemma = 'alpha'").fetchone()[0]

    single = reconstruct_window(
        connection,
        embedding_run_id="embed-a",
        lemma_id=alpha_id,
        start="2020-01-01",
        end="2020-01-02",
    )
    multi = reconstruct_window(
        connection,
        embedding_run_id="embed-a",
        lemma_id=alpha_id,
        start="2020-01-01",
        end="2020-01-03",
    )
    empty = reconstruct_window(
        connection,
        embedding_run_id="embed-a",
        lemma_id=alpha_id,
        start="2019-01-01",
        end="2019-01-02",
    )

    assert single.n == 1
    assert np.allclose(single.vector_sum[:2], [1.0, 0.0])
    assert multi.n == 2
    assert np.allclose(multi.vector_sum[:2], [2.0, 0.0])
    assert empty.n == 0
    assert np.allclose(empty.vector_sum, np.zeros(DEFAULT_PREFIX_DIM))


def test_prefix_rows_store_document_aggregates_but_drift_uses_daily_last(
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

    embed_word_occurrences_to_prefix(
        connection,
        PrefixFakeEmbedder(),
        embedding_run_id="embed-docs",
        model_name="fake",
        batch_size=2,
    )
    alpha_id = connection.execute("SELECT lemma_id FROM lemmas WHERE lemma = 'alpha'").fetchone()[0]
    prefix_rows = connection.execute(
        """
        SELECT day, document_id, cum_n
        FROM lemma_document_prefix
        WHERE embedding_run_id = 'embed-docs' AND lemma_id = ?
        ORDER BY prefix_order
        """,
        [alpha_id],
    ).fetchall()

    one_day = reconstruct_window(
        connection,
        embedding_run_id="embed-docs",
        lemma_id=alpha_id,
        start="2020-01-01",
        end="2020-01-02",
    )
    run_id = create_analysis_run(
        connection,
        embedding_run_id="embed-docs",
        window_size="1D",
        window_step="1D",
        min_support=1,
        analysis_run_id="analysis-docs",
    )
    scores = compute_prefix_drift(connection, analysis_run_id=run_id)

    assert [(str(row[1]), int(row[2])) for row in prefix_rows] == [
        ("d1", 2),
        ("d2", 3),
        ("d3", 4),
    ]
    assert one_day.n == 3
    assert scores.iloc[0]["left_count"] == 3
    assert scores.iloc[0]["right_count"] == 1


def test_scale_keyed_auc_and_top_selection_are_analysis_scoped(tmp_path: Path) -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    _ingest_small_corpus(connection, tmp_path)
    index_word_occurrences(connection)
    embed_word_occurrences_to_prefix(
        connection,
        PrefixFakeEmbedder(),
        embedding_run_id="embed-a",
        model_name="fake",
        batch_size=3,
    )
    run_1 = create_analysis_run(
        connection,
        embedding_run_id="embed-a",
        window_size="1D",
        window_step="1D",
        min_support=1,
        analysis_run_id="analysis-1d",
    )
    run_2 = create_analysis_run(
        connection,
        embedding_run_id="embed-a",
        window_size="2D",
        window_step="1D",
        min_support=1,
        analysis_run_id="analysis-2d",
    )

    compute_prefix_drift(connection, analysis_run_id=run_1)
    compute_prefix_drift(connection, analysis_run_id=run_2)

    auc_rows = connection.execute(
        """
        SELECT analysis_run_id, lemma_id, auc
        FROM semantic_shift_auc
        ORDER BY analysis_run_id, lemma_id
        """
    ).fetchdf()
    assert set(auc_rows["analysis_run_id"]) == {"analysis-1d", "analysis-2d"}
    duplicated_lemmas = auc_rows.groupby("lemma_id")["analysis_run_id"].nunique()
    assert int(duplicated_lemmas.max()) == 2

    top_1 = top_shifted_lemmas(connection, analysis_run_id="analysis-1d", top=30)
    top_2 = top_shifted_lemmas(connection, analysis_run_id="analysis-2d", top=30)
    assert set(top_1["analysis_run_id"]) == {"analysis-1d"}
    assert set(top_2["analysis_run_id"]) == {"analysis-2d"}


def test_prefix_drift_accepts_month_and_year_window_steps(tmp_path: Path) -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    _ingest_small_corpus(connection, tmp_path)
    index_word_occurrences(connection)
    embed_word_occurrences_to_prefix(
        connection,
        PrefixFakeEmbedder(),
        embedding_run_id="embed-a",
        model_name="fake",
        batch_size=3,
    )

    for window in ["6M", "2Y"]:
        run_id = create_analysis_run(
            connection,
            embedding_run_id="embed-a",
            window_size=window,
            window_step=window,
            min_support=1,
            analysis_run_id=f"analysis-{window}",
        )
        scores = compute_prefix_drift(connection, analysis_run_id=run_id)
        assert set(scores.columns) == set(
            [
                "analysis_run_id",
                "lemma_id",
                "concept_id",
                "window_start",
                "window_end",
                "comparison_start",
                "comparison_end",
                "score",
                "weighted_score",
                "left_impurity",
                "right_impurity",
                "left_count",
                "right_count",
                "min_support",
                "scale",
                "method",
            ]
        )


def test_prefix_only_small_corpus_generates_heatmap_inputs_and_contexts(tmp_path: Path) -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    _ingest_small_corpus(connection, tmp_path)

    occurrence_count = index_word_occurrences(connection, chunk_size=2)
    embedded_count = embed_word_occurrences_to_prefix(
        connection,
        PrefixFakeEmbedder(),
        embedding_run_id="embed-a",
        model_name="fake",
        batch_size=4,
    )
    repeated_count = embed_word_occurrences_to_prefix(
        connection,
        PrefixFakeEmbedder(),
        embedding_run_id="embed-a",
        model_name="fake",
        batch_size=4,
    )
    analysis_run_id = create_analysis_run(
        connection,
        embedding_run_id="embed-a",
        window_size="1D",
        window_step="1D",
        min_support=1,
        analysis_run_id="analysis-1d",
    )
    scores = compute_prefix_drift(connection, analysis_run_id=analysis_run_id)
    heatmap = heatmap_scores_for_analysis(connection, analysis_run_id=analysis_run_id, top=30)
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
            SELECT max(cum_n)
            FROM lemma_document_prefix
            WHERE embedding_run_id = 'embed-a'
            """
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
    assert not scores.empty
    assert set(scores["analysis_run_id"]) == {"analysis-1d"}
    assert not heatmap.empty
    assert {"lemma", "score", "window_start"}.issubset(heatmap.columns)
    assert not contexts.empty
    assert "snippet" in contexts.columns
    assert "alpha new beta" in set(contexts["snippet"])


def test_prefix_embedding_skips_duplicate_target_contexts(tmp_path: Path) -> None:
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
    embedder = CountingPrefixFakeEmbedder()

    embedded_count = embed_word_occurrences_to_prefix(
        connection,
        embedder,
        embedding_run_id="embed-dedup",
        model_name="fake",
        context_tokens=1,
        batch_size=1,
    )
    alpha_id = connection.execute("SELECT lemma_id FROM lemmas WHERE lemma = 'alpha'").fetchone()[0]
    rows = connection.execute(
        """
        SELECT day, document_id, cum_n
        FROM lemma_document_prefix
        WHERE embedding_run_id = 'embed-dedup' AND lemma_id = ?
        ORDER BY prefix_order
        """,
        [alpha_id],
    ).fetchall()

    assert occurrence_count == 3
    assert embedded_count == 2
    assert [context.document_id for context in embedder.contexts] == ["d1", "d3"]
    assert [(str(row[1]), int(row[2])) for row in rows] == [("d1", 1), ("d3", 2)]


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


def test_prefix_pipeline_indexes_target_rule_slovene_lemma_only(tmp_path: Path) -> None:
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
    embedded_count = embed_word_occurrences_to_prefix(
        connection,
        PrefixFakeEmbedder(),
        embedding_run_id="embed-val",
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
            SELECT max(cum_n)
            FROM lemma_document_prefix
            WHERE embedding_run_id = 'embed-val'
            """
        ).fetchone()
        == (2,)
    )


def test_prefix_pipeline_ordered_rules_allow_exact_slovene_override(tmp_path: Path) -> None:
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


def test_prefix_pipeline_ordered_rules_skip_matching_slovene_lemmas(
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


def test_mwe_occurrences_are_phrase_lemmas_and_embed_to_prefix(tmp_path: Path) -> None:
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
    embedded_count = embed_word_occurrences_to_prefix(
        connection,
        PrefixFakeEmbedder(),
        embedding_run_id="embed-mwe",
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
            SELECT max(cum_n)
            FROM lemma_document_prefix
            WHERE embedding_run_id = 'embed-mwe'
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
