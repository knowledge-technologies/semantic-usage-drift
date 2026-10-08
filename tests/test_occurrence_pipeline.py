import re
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from tracecc.db import ensure_schema
from tracecc.embeddings import DEFAULT_MAX_LENGTH, OccurrenceContext
from tracecc.indexing import run_occurrence_indexing_pipeline
from tracecc.ingest import ingest_corpus
from tracecc.occurrence_pipeline import (
    DEFAULT_EMBEDDING_DIM,
    _token_window_records_for_document,
    embed_word_occurrences,
    embed_word_occurrences_multi_gpu,
    index_mwe_occurrences,
    index_word_occurrences,
    iter_word_spans,
    slovene_lemma,
)
from tracecc.occurrences import index_occurrences
from tracecc.pipeline_state import (
    load_step_state,
    record_step_state,
    stable_config_hash,
    step_state_status,
)
from tracecc.report_data import prepare_report_inputs, sample_occurrence_contexts
from tracecc.resolution import CONCEPT_OCCURRENCES, ensure_concept_occurrences
from tracecc.target_rules import (
    TargetRuleSet,
    rules_from_lines,
    target_rules_config,
)


def _index(connection, rules: TargetRuleSet | list[str], **kwargs) -> int:
    """Run the shared indexing pipeline and return the number of new spans."""
    if isinstance(rules, list):
        rules = rules_from_lines(rules)
    return run_occurrence_indexing_pipeline(connection, rules, **kwargs).indexed_occurrences


def _concept_rows(connection, concept: str | None = None) -> list[tuple]:
    """(concept, document, start, end, representative, has_vector), canonical order."""
    ensure_concept_occurrences(connection)
    return connection.execute(
        f"""
        SELECT c.concept_id, c.document_id, c.char_start, c.char_end, c.representative,
               e.occurrence_id IS NOT NULL
        FROM {CONCEPT_OCCURRENCES} c
        LEFT JOIN occurrence_embeddings e USING (occurrence_id)
        WHERE ? IS NULL OR c.concept_id = ?
        ORDER BY c.concept_id, c.position, c.char_start, c.char_end
        """,
        [concept, concept],
    ).fetchall()


def _embedded_documents(connection, concept: str) -> list[str]:
    """Documents whose representative for the concept has a vector."""
    return [row[1] for row in _concept_rows(connection, concept) if row[4] and row[5]]


def _vectors(connection) -> list[tuple]:
    return connection.execute(
        "SELECT occurrence_id, model_name, vector FROM occurrence_embeddings ORDER BY 1"
    ).fetchall()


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


class FakeWindowTokenizer:
    """Small BERT-shaped tokenizer for testing shared-window layout."""

    pad_token_id = 0

    def __init__(self) -> None:
        self.token_ids: dict[str, int] = {}

    def __call__(self, text: str, **kwargs: object) -> dict[str, object]:
        ids: list[int] = []
        offsets: list[tuple[int, int]] = []
        cursor = 0
        for word in text.split():
            start = text.index(word, cursor)
            end = start + len(word)
            cursor = end
            ids.append(self.token_ids.setdefault(word, 1000 + len(self.token_ids)))
            offsets.append((start, end))
        result: dict[str, object] = {"input_ids": ids}
        if kwargs.get("return_offsets_mapping"):
            result["offset_mapping"] = offsets
        return result

    def num_special_tokens_to_add(self, *, pair: bool) -> int:
        return 3 if pair else 2

    def build_inputs_with_special_tokens(
        self,
        first_ids: list[int],
        second_ids: list[int] | None = None,
    ) -> list[int]:
        if second_ids is None:
            return [101, *first_ids, 102]
        return [101, *first_ids, 102, *second_ids, 102]

    def get_special_tokens_mask(
        self,
        first_ids: list[int],
        second_ids: list[int] | None = None,
        *,
        already_has_special_tokens: bool,
    ) -> list[int]:
        if already_has_special_tokens:
            assert second_ids is None
            return [int(token in {101, 102}) for token in first_ids]
        if second_ids is None:
            return [1, *([0] * len(first_ids)), 1]
        return [1, *([0] * len(first_ids)), 1, *([0] * len(second_ids)), 1]

    def create_token_type_ids_from_sequences(
        self,
        first_ids: list[int],
        second_ids: list[int] | None = None,
    ) -> list[int]:
        if second_ids is None:
            return [0] * (len(first_ids) + 2)
        return [0] * (len(first_ids) + 2) + [1] * (len(second_ids) + 1)


class CountingWindowEmbedder:
    max_length = 12

    def __init__(self) -> None:
        self.tokenizer = FakeWindowTokenizer()
        self.encoded_window_ids: list[int] = []

    def encode_token_windows(self, contexts):  # type: ignore[no-untyped-def]
        self.encoded_window_ids.extend(sorted({context.window_id for context in contexts}))
        vectors = []
        for context in contexts:
            vector = np.zeros(DEFAULT_EMBEDDING_DIM, dtype=float)
            vector[int(context.occurrence_id) % DEFAULT_EMBEDDING_DIM] = 1.0
            vectors.append(vector.tolist())
        return vectors, [None] * len(contexts)


class SplitWordTokenizer(FakeWindowTokenizer):
    """Tokenizer that represents every whitespace word with two subtokens."""

    def __init__(self) -> None:
        super().__init__()
        self.first_piece_ids: set[int] = set()

    def __call__(self, text: str, **kwargs: object) -> dict[str, object]:
        ids: list[int] = []
        offsets: list[tuple[int, int]] = []
        cursor = 0
        for word in text.split():
            start = text.index(word, cursor)
            end = start + len(word)
            cursor = end
            first_id = self.token_ids.setdefault(word, 2000 + (2 * len(self.token_ids)))
            middle = start + max(1, len(word) // 2)
            ids.extend([first_id, first_id + 1])
            offsets.extend([(start, middle), (middle, end)])
            self.first_piece_ids.add(first_id)
        result: dict[str, object] = {"input_ids": ids}
        if kwargs.get("return_offsets_mapping"):
            result["offset_mapping"] = offsets
        return result


class TokenlessControlTokenizer(FakeWindowTokenizer):
    """Model a fast tokenizer that discards standalone OCR/control fragments."""

    def __call__(self, text: str, **kwargs: object) -> dict[str, object]:
        ids: list[int] = []
        offsets: list[tuple[int, int]] = []
        for match in re.finditer(r"\S+", text):
            if all(char in "\ufeff\u200b\x07" for char in match.group()):
                continue
            ids.append(self.token_ids.setdefault(match.group(), 1000 + len(self.token_ids)))
            offsets.append(match.span())
        result: dict[str, object] = {"input_ids": ids}
        if kwargs.get("return_offsets_mapping"):
            result["offset_mapping"] = offsets
        return result


def _window_test_row(
    occurrence_id: int,
    *,
    token_index: int,
    title: str,
    body: str,
) -> tuple[object, ...]:
    words = body.split()
    char_start = sum(len(word) + 1 for word in words[:token_index])
    char_end = char_start + len(words[token_index])
    return (
        occurrence_id,
        "document",
        char_start,
        char_end,
        title,
        body,
    )


def test_shared_windows_put_title_before_start_and_after_end_targets() -> None:
    tokenizer = FakeWindowTokenizer()
    body = " ".join(f"body{index}" for index in range(13))
    rows = [
        _window_test_row(1, token_index=0, title="title first", body=body),
        _window_test_row(2, token_index=12, title="title first", body=body),
    ]

    records, window_count = _token_window_records_for_document(
        rows,
        tokenizer=tokenizer,
        max_length=12,
        stride=5,
        first_window_id=10,
    )

    title_ids = {tokenizer.token_ids["title"], tokenizer.token_ids["first"]}
    start_input, start_target = records[0][3], records[0][6]
    end_input, end_target = records[1][3], records[1][6]
    assert window_count == 2
    assert max(index for index, token in enumerate(start_input) if token in title_ids) < min(
        start_target
    )
    assert min(index for index, token in enumerate(end_input) if token in title_ids) > max(
        end_target
    )
    assert len(start_input) == len(end_input) == 12


def test_nearby_occurrences_share_one_prepared_window() -> None:
    tokenizer = FakeWindowTokenizer()
    body = " ".join(f"word{index}" for index in range(15))
    rows = [
        _window_test_row(1, token_index=0, title="article title", body=body),
        _window_test_row(2, token_index=1, title="article title", body=body),
    ]

    records, window_count = _token_window_records_for_document(
        rows,
        tokenizer=tokenizer,
        max_length=12,
        stride=5,
        first_window_id=20,
    )

    assert window_count == 1
    assert records[0][0] == records[1][0] == 20
    assert records[0][3] == records[1][3]
    assert records[0][6] != records[1][6]


def test_shared_window_boundaries_do_not_split_whitespace_words() -> None:
    tokenizer = SplitWordTokenizer()
    body = " ".join(f"token{index}" for index in range(12))
    rows = [_window_test_row(1, token_index=7, title="", body=body)]

    records, window_count = _token_window_records_for_document(
        rows,
        tokenizer=tokenizer,
        max_length=12,
        stride=5,
        first_window_id=1,
    )

    input_ids = records[0][3]
    attended = sum(records[0][4])
    assert window_count == 1
    assert input_ids[1] in tokenizer.first_piece_ids
    assert input_ids[attended - 2] not in tokenizer.first_piece_ids
    assert len(records[0][6]) == 2


@pytest.mark.parametrize("control", ["\ufeff", "\u200b", "\x07"])
def test_tokenless_ocr_fragments_do_not_abort_window_assignment(control: str) -> None:
    tokenizer = TokenlessControlTokenizer()
    body = f"{control} alpha beta {control} is real {control}"
    target_start = body.index("alpha")
    row = (
        1,
        "document",
        target_start,
        target_start + len("alpha beta"),
        "",
        body,
    )

    records, window_count = _token_window_records_for_document(
        [row],
        tokenizer=tokenizer,
        max_length=6,
        stride=3,
        first_window_id=10,
    )

    assert window_count == 1
    assert records[0][0] == 10
    assert records[0][6] == [1, 2]
    assert records[0][3][1:5] == [
        tokenizer.token_ids[word] for word in ("alpha", "beta", "is", "real")
    ]


def test_dense_document_assigns_every_target_to_a_shared_window() -> None:
    tokenizer = FakeWindowTokenizer()
    body = " ".join(f"word{index}" for index in range(1200))
    matches = list(re.finditer(r"\S+", body))
    rows = [
        (
            index + 1,
            "document",
            match.start(),
            match.end(),
            "document title",
            body,
        )
        for index, match in enumerate(matches)
    ]

    records, window_count = _token_window_records_for_document(
        rows,
        tokenizer=tokenizer,
        max_length=12,
        stride=5,
        first_window_id=1,
    )

    assert len(records) == len(rows)
    assert window_count < len(rows) // 2
    for index, record in enumerate(records):
        assert record[1] == index + 1
        assert [record[3][token_id] for token_id in record[6]] == [
            tokenizer.token_ids[f"word{index}"]
        ]


def test_occurrence_embedding_encodes_each_occupied_window_once(tmp_path: Path) -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    corpus = tmp_path / "window-corpus.csv"
    pd.DataFrame(
        {
            "document_id": ["d1"],
            "text": ["alpha beta one two three four five six seven eight nine"],
            "timestamp": ["2020-01-01"],
        }
    ).to_csv(corpus, index=False)
    ingest_corpus(
        connection,
        corpus,
        id_col="document_id",
        text_col="text",
        default_ordering="$.timestamp:date",
    )
    connection.execute("UPDATE documents SET title = 'A useful headline'")
    _index(connection, ["-*", "+alpha", "+beta"])
    embedder = CountingWindowEmbedder()

    embedded_count = embed_word_occurrences(
        connection,
        embedder,
        model_name="fake-window",
        dimension=DEFAULT_EMBEDDING_DIM,
        context_tokens=5,
        batch_size=2,
    )

    assert embedded_count == 2
    assert len(embedder.encoded_window_ids) == 1
    assert connection.execute(
        "SELECT count(*) FROM occurrence_embeddings"
    ).fetchone() == (2,)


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
        default_ordering="$.timestamp:date",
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


def test_default_schema_uses_concept_free_occurrences() -> None:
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
        "occurrence_spans",
        "context_matches",
        "scanned_documents",
        "occurrence_embeddings",
    }.issubset(tables)
    assert {
        "lemmas",
        "word_occurrences",
        "lemma_occurrence_embeddings",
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


@pytest.mark.parametrize("table", ["word_occurrences", "lemma_occurrence_embeddings"])
def test_schema_rejects_concept_bound_occurrence_tables(table: str) -> None:
    connection = duckdb.connect(":memory:")
    connection.execute(f"CREATE TABLE {table} (occurrence_row_id BIGINT)")

    with pytest.raises(RuntimeError, match="rebuild the database"):
        ensure_schema(connection)


def test_schema_setup_preserves_unrelated_legacy_tables() -> None:
    connection = duckdb.connect(":memory:")
    connection.execute("CREATE TABLE drift_scores (value INTEGER)")
    connection.execute("INSERT INTO drift_scores VALUES (7)")

    ensure_schema(connection)
    ensure_schema(connection)

    assert connection.execute("SELECT value FROM drift_scores").fetchone() == (7,)


def test_embedding_stores_one_normalized_vector_per_occurrence(tmp_path: Path) -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    _ingest_small_corpus(connection, tmp_path)
    _index(connection, ["-*", "+alpha:concept=alpha"])
    embed_word_occurrences(
        connection,
        FakeOccurrenceEmbedder(),
        model_name="fake",
        batch_size=2,
    )

    rows = connection.execute(
        f"""
        SELECT c.document_id, e.vector
        FROM {CONCEPT_OCCURRENCES} c JOIN occurrence_embeddings e USING (occurrence_id)
        WHERE c.concept_id = 'alpha'
        ORDER BY c.document_id
        """
    ).fetchall()

    assert [row[0] for row in rows] == ["d1", "d2", "d3", "d4"]
    assert np.allclose(np.asarray(rows[0][1], dtype=float)[:2], [1.0, 0.0])
    assert np.allclose(np.asarray(rows[1][1], dtype=float)[:2], [1.0, 0.0])
    assert np.allclose(np.asarray(rows[2][1], dtype=float)[:2], [0.0, 1.0])


def test_dedup_recipe_change_regroups_without_rescanning_or_reembedding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tracecc.dedup as dedup
    import tracecc.occurrences as occurrences

    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    text = (
        "carbon dioxide is the most important greenhouse gas alpha causes global "
        "warming and raises atmospheric temperature in recent decades"
    )
    corpus = tmp_path / "corpus.csv"
    pd.DataFrame({
        "document_id": ["d1", "d2"],
        "text": [text, text.replace("dioxide", "diox1de")],
        "timestamp": ["2020-01-01", "2020-01-02"],
    }).to_csv(corpus, index=False)
    ingest_corpus(
        connection, corpus, id_col="document_id", text_col="text",
        default_ordering="$.timestamp:date"
    )
    rules = rules_from_lines(["-*", "+alpha:concept=alpha"])
    with monkeypatch.context() as legacy:
        # A stricter legacy recipe keeps the OCR reprint in its own group.
        legacy.setattr(occurrences, "DEDUP_CONFIG", {**dedup.DEDUP_CONFIG, "feature_hash": "x"})
        legacy.setattr(dedup, "RAPIDFUZZ_THRESHOLD", 101.0)
        _index(connection, rules)
        assert embed_word_occurrences(
            connection, FakeOccurrenceEmbedder(), model_name="fake"
        ) == 2

    def groups() -> list[tuple[int, int]]:
        return connection.execute(
            "SELECT occurrence_id, group_id FROM occurrence_spans ORDER BY occurrence_id"
        ).fetchall()

    before_groups = groups()
    before_vectors = _vectors(connection)
    assert len({group for _, group in before_groups}) == 2

    # Rules and documents are unchanged: only the new dedup recipe triggers work.
    assert _index(connection, rules) == 0
    assert [occurrence for occurrence, _ in groups()] == [o for o, _ in before_groups]
    assert len({group for _, group in groups()}) == 1
    assert _vectors(connection) == before_vectors
    assert load_step_state(connection, step_name="occurrence-groups").config == dedup.DEDUP_CONFIG
    # The surviving representative already has its vector.
    assert embed_word_occurrences(connection, FakeOccurrenceEmbedder(), model_name="fake") == 0
    assert _index(connection, rules) == 0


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
    before = _vectors(connection)

    with pytest.raises(RuntimeError, match="simulated embedding failure"):
        embed_word_occurrences(
            connection,
            FailingOccurrenceEmbedder(),
            model_name="broken",
            batch_size=2,
        )

    assert _vectors(connection) == before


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
        default_ordering="$.timestamp:date",
    )
    index_word_occurrences(connection)

    embed_word_occurrences(
        connection,
        FakeOccurrenceEmbedder(),
        model_name="fake",
        batch_size=2,
    )

    assert _embedded_documents(connection, "alpha") == [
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
    contexts = sample_occurrence_contexts(
        connection,
        prepare_report_inputs(connection),
        concept_id="alpha",
        start="2020-01-03",
        end="2020-01-05",
        limit=5,
    )
    representatives = connection.execute(
        f"SELECT count(DISTINCT occurrence_id) FROM {CONCEPT_OCCURRENCES} WHERE representative"
    ).fetchone()[0]

    assert occurrence_count == 14
    assert embedded_count == representatives
    assert repeated_count == 0
    assert _embedded_documents(connection, "alpha") == ["d1", "d2", "d3", "d4"]
    tables = {
        str(row[0])
        for row in connection.execute("SELECT table_name FROM duckdb_tables()").fetchall()
    }
    assert "vectors" not in tables
    assert "occurrences" not in tables
    assert "targets" not in tables
    assert "context_text" not in set(
        connection.execute(
            "SELECT column_name FROM duckdb_columns() WHERE table_name = 'occurrence_spans'"
        ).fetchdf()["column_name"]
    )
    assert not contexts.empty
    assert "snippet" in contexts.columns
    assert "alpha new beta" in set(contexts["snippet"])


def test_occurrence_embedding_uses_only_canonical_target_contexts(tmp_path: Path) -> None:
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
        default_ordering="$.timestamp:date",
    )
    occurrence_count = _index(connection, ["-*", "+alpha:concept=alpha"])
    embedder = CountingOccurrenceEmbedder()

    embedded_count = embed_word_occurrences(
        connection,
        embedder,
        model_name="fake",
        context_tokens=1,
        batch_size=1,
    )

    assert occurrence_count == 3
    assert embedded_count == 2
    assert {context.document_id for context in embedder.contexts} == {"d1", "d3"}
    assert _embedded_documents(connection, "alpha") == ["d1", "d3"]


def test_occurrence_embedding_drops_near_duplicate_target_contexts(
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
        default_ordering="$.timestamp:date",
    )
    occurrence_count = _index(connection, ["-*", "+alpha:concept=alpha"])
    embedder = CountingOccurrenceEmbedder()

    embedded_count = embed_word_occurrences(
        connection,
        embedder,
        model_name="fake",
        context_tokens=10,
        batch_size=1,
    )

    assert occurrence_count == 3
    assert embedded_count == 2
    assert {context.document_id for context in embedder.contexts} == {"d1", "d3"}


def test_occurrence_embedding_drops_near_duplicate_document_context_groups(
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
        default_ordering="$.timestamp:date",
    )
    occurrence_count = _index(connection, ["-*", "+alpha:concept=alpha"])
    embedder = CountingOccurrenceEmbedder()

    embedded_count = embed_word_occurrences(
        connection,
        embedder,
        model_name="fake",
        context_tokens=10,
        batch_size=1,
    )

    assert occurrence_count == 3
    assert embedded_count == 2
    assert {context.document_id for context in embedder.contexts} == {"d1", "d3"}

    occurrence_rows = connection.execute(
        """
        SELECT occurrence_id, document_id, group_id,
               octet_length(left_minhash), octet_length(right_minhash)
        FROM occurrence_spans
        ORDER BY document_id
        """
    ).fetchall()
    first_id = int(occurrence_rows[0][0])
    assert occurrence_rows == [
        (first_id, "d1", first_id, 24, 24),
        (int(occurrence_rows[1][0]), "d2", first_id, None, None),
        (int(occurrence_rows[2][0]), "d3", int(occurrence_rows[2][0]), 24, 24),
    ]
    assert [row[4] for row in _concept_rows(connection, "alpha")] == [True, False, True]


def test_reindex_preserves_ids_and_a_later_ingested_reprint_joins_the_group(
    tmp_path: Path,
) -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    corpus = tmp_path / "corpus.csv"
    text = (
        "carbon dioxide is the most important greenhouse gas alpha causes global "
        "warming and raises atmospheric temperature in recent decades"
    )
    pd.DataFrame({
        "document_id": ["later"],
        "text": [text],
        "timestamp": ["2020-01-02"],
    }).to_csv(corpus, index=False)
    ingest_corpus(
        connection, corpus, id_col="document_id", text_col="text",
        default_ordering="$.timestamp:date"
    )
    rules = rules_from_lines(["-*", "+alpha:concept=alpha"])
    _index(connection, rules)
    later_id = int(connection.execute("SELECT occurrence_id FROM occurrence_spans").fetchone()[0])
    embed_word_occurrences(connection, FakeOccurrenceEmbedder(), model_name="fake")
    _index(connection, rules)
    assert connection.execute("SELECT occurrence_id FROM occurrence_spans").fetchone() == (
        later_id,
    )

    pd.DataFrame({
        "document_id": ["older"],
        "text": [text.replace("dioxide", "diox1de")],
        "timestamp": ["2020-01-01"],
    }).to_csv(corpus, index=False)
    ingest_corpus(
        connection, corpus, id_col="document_id", text_col="text",
        default_ordering="$.timestamp:date"
    )
    _index(connection, rules)
    rows = connection.execute(
        """
        SELECT o.occurrence_id, o.document_id, o.group_id
        FROM occurrence_spans o JOIN documents d USING (document_id)
        ORDER BY d.position
        """
    ).fetchall()
    older_id = int(rows[1][0])
    assert rows == [(later_id, "later", later_id), (older_id, "older", later_id)]
    # Earliest means first ingested: an older date arriving later never moves
    # the representative, so no new vector is needed.
    assert [(row[1], row[4]) for row in _concept_rows(connection, "alpha")] == [
        ("later", True),
        ("older", False),
    ]
    assert embed_word_occurrences(connection, FakeOccurrenceEmbedder(), model_name="fake") == 0
    assert {row[0] for row in _vectors(connection)} == {later_id}


@pytest.mark.parametrize("kind", ["words", "mwe"])
def test_convenience_indexers_remove_exact_duplicate_documents(tmp_path: Path, kind: str) -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    corpus = tmp_path / "duplicates.csv"
    pd.DataFrame({
        "document_id": ["late", "early"],
        "text": ["socialno varstvo", "socialno varstvo"],
        "timestamp": ["2020-01-02", "2020-01-01"],
    }).to_csv(corpus, index=False)
    ingest_corpus(
        connection, corpus, id_col="document_id", text_col="text",
        default_ordering="$.timestamp:date"
    )
    if kind == "words":
        assert index_word_occurrences(connection) == 2
    else:
        assert index_mwe_occurrences(connection, terms=["socialno varstvo"]) == 1
    # The first ingested copy is kept, whatever the dates say.
    assert connection.execute("SELECT document_id FROM documents").fetchall() == [("late",)]
    assert connection.execute(
        "SELECT DISTINCT document_id FROM occurrence_spans"
    ).fetchall() == [("late",)]


@pytest.mark.parametrize("preindex", [False, True])
def test_shared_indexing_pipeline_deduplicates_documents_and_reconciles(
    tmp_path: Path, preindex: bool,
) -> None:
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
        default_ordering="$.timestamp:date",
    )

    rules = rules_from_lines(["-*", "+alpha:concept=alpha", "+beta:concept=beta"])
    if preindex:
        # The lower-level indexer retains documents; the pipeline deletes them.
        assert index_occurrences(connection, rules).new_occurrences == 3
        assert connection.execute(
            "SELECT document_id FROM documents ORDER BY document_id"
        ).fetchall() == [("d1",), ("d2",), ("d3",)]
    result = run_occurrence_indexing_pipeline(connection, rules)
    assert result.removed_documents == 1
    assert result.indexed_occurrences == (0 if preindex else 2)
    assert connection.execute(
        "SELECT document_id FROM documents ORDER BY document_id"
    ).fetchall() == [
        ("d1",),
        ("d3",),
    ]
    assert connection.execute("SELECT count(*) FROM occurrence_spans").fetchone() == (2,)
    repeated = run_occurrence_indexing_pipeline(connection, rules)
    assert repeated.removed_documents == 0
    assert repeated.indexed_occurrences == 0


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
        default_ordering="$.timestamp:date",
        title_col="title",
    )
    occurrence_count = _index(connection, ["-*", "+alpha:concept=alpha"])
    embed_word_occurrences(connection, FakeOccurrenceEmbedder(), model_name="fake")

    contexts = sample_occurrence_contexts(
        connection,
        prepare_report_inputs(connection),
        concept_id="alpha",
        start="2020-01-01",
        end="2020-01-02",
        limit=1,
        context_words=2,
        show_fields=["$.media_name", "$.language"],
    )

    assert occurrence_count == 1
    assert contexts.iloc[0]["display_snippet"] == "two three alpha four five"
    assert contexts.iloc[0]["snippet"] == "zero one two three alpha four five six seven eight"
    assert contexts.iloc[0]["title"] == "Debug title"
    assert contexts.iloc[0]["$.media_name"] == "Debug outlet"
    assert contexts.iloc[0]["$.language"] == "sl"
    assert "media_name" not in sample_occurrence_contexts(
        connection,
        prepare_report_inputs(connection),
        concept_id="alpha",
        start="2020-01-01",
        end="2020-01-02",
    ).columns.str.cat()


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
        default_ordering="$.timestamp:date",
    )

    occurrence_count = _index(connection, ["-*", "+val:match=lemma"], language="sl")
    embedded_count = embed_word_occurrences(
        connection,
        FakeOccurrenceEmbedder(),
        model_name="fake",
        batch_size=2,
    )

    assert occurrence_count == 2
    assert embedded_count == 2
    assert {row[0] for row in _concept_rows(connection)} == {"val"}
    assert "context_text" not in set(
        connection.execute(
            "SELECT column_name FROM duckdb_columns() WHERE table_name = 'occurrence_spans'"
        ).fetchdf()["column_name"]
    )
    assert connection.execute("SELECT count(*) FROM occurrence_embeddings").fetchone() == (2,)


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
        default_ordering="$.timestamp:date",
    )

    occurrence_count = _index(connection, ["-*", "+val:match=lemma"], language="sl")

    assert occurrence_count == 1
    assert {row[0] for row in _concept_rows(connection)} == {"val"}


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
        default_ordering="$.timestamp:date",
    )

    _index(
        connection,
        ["+*:match=lemma", "-a*:match=lemma", "+avto:match=lemma"],
        language="sl",
    )

    # Every word is indexed once; the rules decide which become concepts.
    assert sorted({row[0] for row in _concept_rows(connection)}) == ["avto", "biti"]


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
        default_ordering="$.timestamp:date",
    )

    occurrence_count = index_mwe_occurrences(connection, terms=["socialno varstvo"])
    embedded_count = embed_word_occurrences(
        connection,
        FakeOccurrenceEmbedder(),
        model_name="fake",
        batch_size=2,
    )

    (lemma,) = {row[0] for row in _concept_rows(connection)}
    contexts = sample_occurrence_contexts(
        connection,
        prepare_report_inputs(connection),
        concept_id=lemma,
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
    assert connection.execute("SELECT count(*) FROM occurrence_embeddings").fetchone() == (2,)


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
        default_ordering="$.timestamp:date",
    )

    occurrence_count = _index(connection, ["+socialno varstvo:concept=socialno varstvo"])

    assert occurrence_count == 1
    assert {row[0] for row in _concept_rows(connection)} == {"socialno varstvo"}


@pytest.mark.parametrize("prepared_windows", [False, True])
def test_embedding_device_changes_reuse_vectors_including_legacy_cache(
    tmp_path, monkeypatch, prepared_windows,
):
    db_path = tmp_path / "devices.duckdb"
    connection = duckdb.connect(str(db_path))
    ensure_schema(connection)
    _ingest_small_corpus(connection, tmp_path)
    _index(connection, ["-*", "+alpha"])
    embedder = CountingWindowEmbedder() if prepared_windows else CountingOccurrenceEmbedder()
    if prepared_windows:
        embedder.max_length = DEFAULT_MAX_LENGTH
    config = {"model": "fake", "embedding_devices": ["cuda:0"]}
    assert embed_word_occurrences(
        connection, embedder, model_name="fake", embedding_config=config,
    ) > 0
    vectors = connection.execute(
        "SELECT * FROM occurrence_embeddings ORDER BY occurrence_id"
    ).fetchall()
    state = load_step_state(connection, step_name="occurrence-embedding-cache")
    assert state is not None
    assert "embedding_devices" not in state.config["pipeline_config"]
    # Simulate a database written before devices were excluded from the cache.
    legacy_config = state.config
    legacy_config["pipeline_config"]["embedding_devices"] = ["cuda:0"]
    record_step_state(connection, step_name="occurrence-embedding-cache", config=legacy_config)
    record_step_state(connection, step_name="occurrence-embedding", config=config)
    revised = {"model": "fake", "embedding_devices": ["cuda:0", "cuda:1"]}
    assert step_state_status(
        connection, step_name="occurrence-embedding", config=revised,
        ignored_keys=("embedding_devices",),
    ) == "current"
    assert step_state_status(
        connection, step_name="occurrence-embedding", config={"model": "different"},
        ignored_keys=("embedding_devices",),
    ) == "changed"
    assert embed_word_occurrences(
        connection, embedder, model_name="fake", embedding_config=revised,
    ) == 0
    assert connection.execute(
        "SELECT * FROM occurrence_embeddings ORDER BY occurrence_id"
    ).fetchall() == vectors
    if prepared_windows:
        from transformers import AutoTokenizer

        monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: embedder.tokenizer)
        connection.close()
        # Switch execution paths as well as GPU count; no GPU work is needed.
        assert embed_word_occurrences_multi_gpu(
            str(db_path), model_name="fake", devices=["cuda:0", "cuda:1"],
            embedding_config=revised,
        ) == 0
        connection = duckdb.connect(str(db_path))
        assert connection.execute(
            "SELECT * FROM occurrence_embeddings ORDER BY occurrence_id"
        ).fetchall() == vectors
    connection.close()


@pytest.mark.parametrize("prepared_windows", [False, True])
def test_denying_a_groups_earliest_copy_embeds_the_next_included_copy(
    tmp_path, prepared_windows,
):
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    corpus = tmp_path / "duplicates.csv"
    text = " ".join([*(f"before{i}" for i in range(12)), "Tesla",
                     *(f"after{i}" for i in range(20))])
    pd.DataFrame({
        "document_id": ["early", "late"],
        "text": [text + " blocked", text],
        "timestamp": ["2020-01-01", "2020-01-02"],
    }).to_csv(corpus, index=False)
    ingest_corpus(
        connection, corpus, id_col="document_id", text_col="text",
        default_ordering="$.timestamp:date"
    )
    _index(connection, ["-*", "+Tesla:concept=tesla"])
    early_id, late_id = [row[0] for row in connection.execute(
        "SELECT occurrence_id FROM occurrence_spans ORDER BY document_id"
    ).fetchall()]
    assert connection.execute(
        "SELECT group_id FROM occurrence_spans WHERE occurrence_id = ?", [late_id]
    ).fetchone() == (early_id,)
    embedder = CountingWindowEmbedder() if prepared_windows else CountingOccurrenceEmbedder()
    assert embed_word_occurrences(connection, embedder, model_name="fake", context_tokens=4) == 1

    assert _index(connection, [
        "-*", "+Tesla:concept=tesla", "-blocked:concept=tesla,scope=document",
    ]) == 0
    # The group is unchanged, but tesla now excludes the earliest copy.
    assert [(row[1], row[4]) for row in _concept_rows(connection, "tesla")] == [("late", True)]
    assert embed_word_occurrences(connection, embedder, model_name="fake", context_tokens=4) == 1
    assert {row[0] for row in _vectors(connection)} == {early_id, late_id}


@pytest.mark.parametrize("prepared_windows", [False, True])
def test_rule_edits_embed_only_new_representatives_and_keep_vectors(
    tmp_path,
    prepared_windows,
):
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    corpus = tmp_path / "incremental.csv"
    pd.DataFrame(
        {
            "document_id": ["d1"],
            "text": ["Tesla Tesla Motors NATO"],
            "timestamp": ["2020-01-01"],
        }
    ).to_csv(corpus, index=False)
    ingest_corpus(
        connection, corpus, id_col="document_id", text_col="text",
        default_ordering="$.timestamp:date"
    )
    rules = rules_from_lines(["-*", "+Tesla:concept=tesla", "+NATO:concept=nato"])
    _index(connection, rules)
    embedder = CountingWindowEmbedder() if prepared_windows else CountingOccurrenceEmbedder()
    assert embed_word_occurrences(connection, embedder, model_name="fake", context_tokens=4) == 3
    first_vectors = _vectors(connection)

    # An unchanged run performs neither scanning nor embedding.
    assert _index(connection, rules) == 0
    assert embed_word_occurrences(connection, embedder, model_name="fake", context_tokens=4) == 0

    # Renaming a concept reuses every vector.
    assert _index(connection, ["-*", "+Tesla:concept=company", "+NATO:concept=nato"]) == 0
    assert embed_word_occurrences(connection, embedder, model_name="fake", context_tokens=4) == 0

    # A new pattern adds one span; only it needs a vector.
    changed = rules_from_lines(
        ["-*", "+Tesla:concept=tesla", "+Tesla Motors:concept=tesla", "+NATO:concept=nato"]
    )
    assert _index(connection, changed) == 1
    assert [
        (row[2], row[3]) for row in _concept_rows(connection, "tesla")
    ] == [(0, 5), (6, 18)]
    assert embed_word_occurrences(connection, embedder, model_name="fake", context_tokens=4) == 1
    assert _vectors(connection)[: len(first_vectors)] == first_vectors

    # A deny edit excludes spans without touching any vector.
    denied = rules_from_lines([
        "-*", "+Tesla:concept=tesla", "+Tesla Motors:concept=tesla",
        "-Tesla Motors:concept=tesla", "+NATO:concept=nato",
    ])
    assert _index(connection, denied) == 0
    assert [(row[2], row[3]) for row in _concept_rows(connection, "tesla")] == [(0, 5)]
    assert embed_word_occurrences(connection, embedder, model_name="fake", context_tokens=4) == 0
    assert len(_vectors(connection)) == 4

    # Changing the embedding recipe re-embeds the current representatives only.
    assert embed_word_occurrences(connection, embedder, model_name="fake", context_tokens=5) == 2
    assert len(_vectors(connection)) == 2
    assert embed_word_occurrences(
        connection, embedder, model_name="fake", context_tokens=5, force=True,
    ) == 2

    # Removing a concept keeps its vectors for later rule sets.
    _index(connection, ["-*", "+NATO:concept=nato"])
    assert len(_vectors(connection)) == 2
    assert embed_word_occurrences(connection, embedder, model_name="fake", context_tokens=5) == 0


def test_mwe_terms_with_rule_syntax_characters_match_literally(tmp_path: Path) -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    corpus = tmp_path / "terms.csv"
    pd.DataFrame({
        "document_id": ["doc"],
        "text": ["Vprašanje kdo? zakaj je ostalo, {in tako} naprej."],
        "timestamp": ["2020-01-01"],
    }).to_csv(corpus, index=False)
    ingest_corpus(
        connection, corpus, id_col="document_id", text_col="text",
        default_ordering="$.timestamp:date"
    )

    assert index_mwe_occurrences(connection, terms=["kdo? zakaj", "{in tako}"]) == 2
    assert sorted({row[0] for row in _concept_rows(connection)}) == ["kdo? zakaj", "{in tako}"]
