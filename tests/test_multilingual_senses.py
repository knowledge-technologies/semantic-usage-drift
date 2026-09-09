# ruff: noqa: RUF001

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pytest

import tracecc.multilingual_corpus as ml_core
from tracecc.db import ensure_schema
from tracecc.embeddings import OccurrenceContext
from tracecc.occurrence_pipeline import DEFAULT_EMBEDDING_DIM, sample_occurrence_contexts
from tracecc.pipeline_state import load_step_state, stable_config_hash
from tracecc.target_rules import (
    load_target_rules,
    materialize_target_rule_occurrences,
    resolve_text_occurrences,
    rules_from_lines,
)

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts/run_multilingual_senses.py"
SPEC = importlib.util.spec_from_file_location("run_multilingual_senses", SCRIPT_PATH)
assert SPEC is not None
ml_script = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(ml_script)

CLEAN_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts/clean_ml_duckdb_fast.py"
CLEAN_SPEC = importlib.util.spec_from_file_location("clean_ml_duckdb_fast", CLEAN_SCRIPT_PATH)
assert CLEAN_SPEC is not None
ml_clean_script = importlib.util.module_from_spec(CLEAN_SPEC)
assert CLEAN_SPEC.loader is not None
CLEAN_SPEC.loader.exec_module(ml_clean_script)


class FakeOccurrenceEmbedder:
    def encode(
        self,
        contexts: list[OccurrenceContext],
    ) -> tuple[list[list[float]], list[str | None]]:
        vectors: list[list[float]] = []
        for context in contexts:
            vector = np.zeros(DEFAULT_EMBEDDING_DIM, dtype=float)
            vector[0 if context.concept_id == "1" else 1] = 1.0
            vectors.append(vector.tolist())
        return vectors, [None] * len(contexts)


def _keyword_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    defaults = {
        "created": "2020-01-01T00:00:00.000Z",
        "media_uuid": "m1",
        "media_name": "Outlet",
        "section_uuid": "s1",
        "section_name": "News",
        "media_type": "print",
        "country": "SI",
        "language": "sl",
        "url": "",
    }
    return pd.DataFrame([{**defaults, **row} for row in rows])


def test_default_target_file_maps_representative_variants() -> None:
    rule_set = load_target_rules(Path("data/ml_kw_targets.txt"))
    rules_by_concept = {
        concept: {
            rule.normalized_target
            for rule in rule_set.rules
            if rule.action == "allow" and rule.concept_id == concept
        }
        for concept in {"zda", "nato", "tesla", "ikea", "volkswagen", "global_warming"}
    }

    assert rule_set.rules[0].action == "deny"
    assert rule_set.rules[0].normalized_target == "*"
    assert "usa" in rules_by_concept["zda"]
    assert "сад" in rules_by_concept["zda"]
    assert "united states of america" in rules_by_concept["zda"]
    assert "nato" in rules_by_concept["nato"]
    assert "северноатлантски савез" in rules_by_concept["nato"]
    assert "globalno segrevanje" in rules_by_concept["global_warming"]
    assert "tesla" in rules_by_concept["tesla"]
    latin_nato = [
        rule
        for rule in rule_set.rules
        if rule.action == "allow" and rule.concept_id == "nato" and rule.raw_target == "NATO"
    ]
    assert latin_nato and latin_nato[0].case_sensitive
    assert "volkswagen" in rules_by_concept


def test_default_target_file_denies_novi_sad_as_zda_span() -> None:
    rule_set = load_target_rules(Path("data/ml_kw_targets.txt"))

    occurrences = resolve_text_occurrences(
        "SAD, SAD-a, SAD-u, SAD-om, SAD-i, SAD-h in SAD-e ostanejo. "
        "NOVI SAD ne. "
        "САД, САД-а, САД-у, САД-ом, САД-и, САД-х и САД-е остају. "
        "НОВИ САД не.",
        rule_set,
    )

    assert [(item.concept_id, item.matched_term) for item in occurrences] == [
        ("zda", "SAD"),
        ("zda", "SAD-a"),
        ("zda", "SAD-u"),
        ("zda", "SAD-om"),
        ("zda", "SAD-i"),
        ("zda", "SAD-h"),
        ("zda", "SAD-e"),
        ("zda", "САД"),
        ("zda", "САД-а"),
        ("zda", "САД-у"),
        ("zda", "САД-ом"),
        ("zda", "САД-и"),
        ("zda", "САД-х"),
        ("zda", "САД-е"),
    ]


def test_default_target_file_skips_short_vw_acronym() -> None:
    rule_set = load_target_rules(Path("data/ml_kw_targets.txt"))

    occurrences = resolve_text_occurrences("VW in VW-a ostaneta, vw in vw-a ne.", rule_set)

    assert [(item.concept_id, item.matched_term) for item in occurrences] == []


def test_default_multilingual_input_is_combined_cleaned_parquet() -> None:
    assert ml_script.default_input_paths() == [
        Path("data/ml-kw-match.duckdb-fast.cleaned.parquet")
    ]


def test_embedding_devices_normalizes_cuda_ordinals() -> None:
    assert ml_script.embedding_devices("0,1,cuda:2,cpu") == [
        "cuda:0",
        "cuda:1",
        "cuda:2",
        "cpu",
    ]


def test_default_target_file_excludes_tesla_document_blacklist_variants() -> None:
    rule_set = load_target_rules(Path("data/ml_kw_targets.txt"))

    standalone_occurrences = resolve_text_occurrences(
        "Tesla in Tesle. Тесла и Тесле.",
        rule_set,
    )
    blacklisted_texts = [
        "Tesla ne ostane, ker je omenjen Nikola Tesla.",
        "Tesle tudi ne zaradi Nikole Tesle.",
        "Тесла не остане због Никола Тесла.",
        "Тесле такође не због Николе Тесле.",
        "Tesla Electric Company odstrani dokument.",
        "Tesla ne ostane zaradi N. Tesle.",
        "Tesla ne ostane zaradi Tesla Banke.",
        "Tesla ne ostane zaradi Tesline Banke.",
        "Tesla ne ostane zaradi Kina Tesla.",
        "Tesla ne ostane zaradi Tesla Fabrike Sijalica.",
        "Tesla ne ostane zaradi Fabrike Sijalica Tesle.",
        "Tesla ne ostane zaradi Mötley Crüeja.",
        "Tesla ne ostane zaradi Motley Crueja.",
    ]

    assert [(item.concept_id, item.matched_term) for item in standalone_occurrences] == [
        ("tesla", "Tesla"),
        ("tesla", "Tesle"),
        ("tesla", "Тесла"),
        ("tesla", "Тесле"),
    ]
    for text in blacklisted_texts:
        assert resolve_text_occurrences(text, rule_set) == []


def test_duckdb_cleanup_drops_rows_when_published_created_gap_exceeds_six_months(
    tmp_path: Path,
) -> None:
    source = tmp_path / "ml-kw-match-00.csv"
    output = tmp_path / "ml-kw-match.cleaned.parquet"
    _keyword_frame(
        [
            {
                "uuid": "kept-exact",
                "published": "2020-01-01T00:00:00.000Z",
                "categories": "['zda']",
                "title": "Title",
                "body": "Body",
                "created": "2020-07-01T00:00:00.000Z",
            },
            {
                "uuid": "kept-missing",
                "published": "",
                "categories": "['volkswagen']",
                "title": "Volkswagen",
                "body": "Body",
                "created": "2024-05-22T05:17:33.877Z",
            },
            {
                "uuid": "dropped",
                "published": "2020-01-01T00:00:00.000Z",
                "categories": "['nato']",
                "title": "NATO",
                "body": "Body",
                "created": "2020-07-02T00:00:00.000Z",
            },
        ]
    ).to_csv(source, index=False)
    connection = duckdb.connect(":memory:")
    try:
        ml_clean_script.load_all_shards(connection, [source])
        ml_clean_script.clean_loaded_shards(connection)
        assert ml_clean_script.export_cleaned(connection, output) == 2
    finally:
        connection.close()

    rows = pd.read_parquet(output)

    assert sorted(rows["uuid"]) == ["kept-exact", "kept-missing"]


def test_duckdb_native_ingestion_preserves_text_timestamp_and_metadata(tmp_path: Path) -> None:
    shard = tmp_path / "ml-kw-match.cleaned.csv"
    _keyword_frame(
        [
            {
                "uuid": "d1",
                "created": "2024-05-22T05:17:33.877Z",
                "published": None,
                "categories": "['volkswagen']",
                "title": "Volkswagen",
                "body": "Body",
                "media_name": "Delo",
            }
        ]
    ).to_csv(shard, index=False)
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)

    assert ml_core.ingest_multilingual_csv_native(connection, shard) == 1
    row = connection.execute(
        """
        SELECT document_id, timestamp, text, metadata->>'media_name', metadata->>'categories'
        FROM documents
        """
    ).fetchone()

    assert row == (
        "d1",
        pd.Timestamp("2024-05-22T05:17:33.877").to_pydatetime(),
        "Volkswagen\n\nBody",
        "Delo",
        "['volkswagen']",
    )


def test_duckdb_native_reingestion_invalidates_changed_document_derivatives(
    tmp_path: Path,
) -> None:
    shard = tmp_path / "ml-kw-match.cleaned.csv"
    source_row = {
        "uuid": "d1",
        "published": "2020-01-01T00:00:00.000Z",
        "categories": "['climate']",
        "title": "Climate",
        "body": "Old body",
    }
    _keyword_frame([source_row]).to_csv(shard, index=False)
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    ml_core.ingest_multilingual_csv_native(connection, shard)
    connection.execute("INSERT INTO lemmas (lemma_id, lemma) VALUES (1, 'climate')")
    connection.execute(
        """
        INSERT INTO word_occurrences (
            occurrence_id, lemma_id, document_id, char_start, char_end, timestamp
        ) VALUES ('o1', 1, 'd1', 0, 7, '2020-01-01')
        """
    )
    connection.execute(
        """
        INSERT INTO lemma_occurrence_embeddings (
            occurrence_id, lemma_id, document_id, timestamp, model_name, dimension, vector
        ) VALUES ('o1', 1, 'd1', '2020-01-01', 'fake', 2, [1.0, 0.0])
        """
    )

    _keyword_frame([{**source_row, "body": "New body"}]).to_csv(shard, index=False)
    ml_core.ingest_multilingual_csv_native(connection, shard)

    assert connection.execute("SELECT text FROM documents").fetchone()[0] == "Climate\n\nNew body"
    assert connection.execute("SELECT count(*) FROM word_occurrences").fetchone()[0] == 0
    assert (
        connection.execute("SELECT count(*) FROM lemma_occurrence_embeddings").fetchone()[0]
        == 0
    )


def test_duckdb_native_ingestion_filters_large_published_created_gap(tmp_path: Path) -> None:
    shard = tmp_path / "ml-kw-match.cleaned.csv"
    _keyword_frame(
        [
            {
                "uuid": "kept",
                "published": "2020-01-01T00:00:00.000Z",
                "created": "2020-07-01T00:00:00.000Z",
                "categories": "['zda']",
                "title": "ZDA",
                "body": "Body",
            },
            {
                "uuid": "dropped",
                "published": "2020-01-01T00:00:00.000Z",
                "created": "2020-07-02T00:00:00.000Z",
                "categories": "['nato']",
                "title": "NATO",
                "body": "Body",
            },
        ]
    ).to_csv(shard, index=False)
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)

    assert ml_core.ingest_multilingual_csv_native(connection, shard) == 1

    assert connection.execute("SELECT document_id FROM documents").fetchall() == [("kept",)]


def test_duckdb_native_ingestion_accepts_parquet(tmp_path: Path) -> None:
    shard = tmp_path / "ml-kw-match.cleaned.parquet"
    _keyword_frame(
        [
            {
                "uuid": "d1",
                "published": "2020-01-01T00:00:00.000Z",
                "categories": "['zda']",
                "title": "Prihaja Carlos Ghosn",
                "body": "Renault-Nissan v ZDA.",
            }
        ]
    ).to_parquet(shard, index=False)
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)

    assert ml_core.ingest_multilingual_csv_native(connection, shard) == 1
    assert connection.execute("SELECT text FROM documents").fetchone()[0] == (
        "Prihaja Carlos Ghosn\n\nRenault-Nissan v ZDA."
    )


def test_category_indexing_uses_target_rule_concepts_and_deduplicates(tmp_path: Path) -> None:
    shard = tmp_path / "ml-kw-match-00.cleaned.csv"
    _keyword_frame(
        [
            {
                "uuid": "d1",
                "published": "2020-01-01T00:00:00.000Z",
                "categories": "['zda']",
                "title": "ZDA and NATO",
                "body": "U.S.A. and SAD met the United States. ZDA.",
            },
            {
                "uuid": "d2",
                "published": "2020-01-02T00:00:00.000Z",
                "categories": "['global_warming']",
                "title": "Climate",
                "body": "globalno segrevanje and globalno segrevanje",
            },
        ]
    ).to_csv(shard, index=False)
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    ml_core.ingest_multilingual_csv_native(connection, shard)

    count = ml_core.run_multilingual_occurrence_pipeline(
        connection,
        rule_set=rules_from_lines(
            [
                "-*",
                "+zda:concept=zda",
                "+zda:concept=zda",
                "+sad:concept=zda",
                "+united states:concept=zda",
                "+u.s.a.:concept=zda",
                "+NATO:concept=nato,case=sensitive",
                "+globalno segrevanje:concept=global_warming",
            ]
        ),
        index_config={"target_rules": "test"},
        embedding_config={"model": "fake"},
        model_name="fake",
        embedder=FakeOccurrenceEmbedder(),
    )
    indexed = count[0]

    rows = connection.execute(
        """
        SELECT l.lemma, count(*) AS n
        FROM word_occurrences o
        JOIN lemmas l USING (lemma_id)
        GROUP BY l.lemma
        ORDER BY l.lemma
        """
    ).fetchall()
    assert indexed == 7
    assert rows == [("global_warming", 2), ("zda", 5)]


def test_multilingual_report_contexts_use_source_phrase_not_concept_id() -> None:
    from tracecc.inventory import occurrence_context_examples

    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    connection.execute(
        """
        INSERT INTO documents (document_id, timestamp, text, metadata, source_file)
        VALUES (
            'd1',
            '2020-01-01',
            'Straße omenja globalno segrevanje v Evropi.',
            '{"categories":["global_warming"]}'::JSON,
            'test'
        )
        """
    )
    materialize_target_rule_occurrences(
        connection,
        rules_from_lines(["-*", "+globalno segrevanje:concept=global_warming"]),
    )
    lemma_id = int(
        connection.execute("SELECT lemma_id FROM lemmas WHERE lemma = 'global_warming'").fetchone()[
            0
        ]
    )
    occurrence_id = str(
        connection.execute("SELECT occurrence_id FROM word_occurrences").fetchone()[0]
    )

    contexts = sample_occurrence_contexts(
        connection,
        lemma_id=lemma_id,
        start=pd.Timestamp("2020-01-01"),
        end=pd.Timestamp("2020-01-02"),
        limit=1,
        context_words=4,
    )
    assert contexts.iloc[0]["lemma"] == "global_warming"
    assert contexts.iloc[0]["matched_text"] == "globalno segrevanje"
    assert "globalno segrevanje" in contexts.iloc[0]["snippet"]

    examples = occurrence_context_examples(
        connection,
        lemma_id=lemma_id,
        occurrence_ids=[occurrence_id],
        context_words=4,
    )
    example = examples[occurrence_id]
    assert example["term"] == "globalno segrevanje"
    assert "globalno segrevanje" in str(example["context_text"])
    start = int(example["highlight_start"])
    end = int(example["highlight_end"])
    assert str(example["context_text"])[start:end] == "globalno segrevanje"
    assert "global_warming" not in str(example["context_text"])


def test_inventory_snippet_fallback_does_not_fabricate_shifted_term() -> None:
    from tracecc.inventory import _centered_snippet

    snippet = _centered_snippet(
        "Razprava omenja globalno segrevanje v Evropi.",
        "obalno segrevanje v",
    )

    assert "globalno segrevanje" in snippet
    assert "<strong>" not in snippet


def test_inventory_snippet_renders_exact_span() -> None:
    from tracecc.inventory import CommunityExample, _render_example

    example = CommunityExample(
        timestamp="2006-11-09",
        context_text="odnose z Rusijo. ZDA pa namerava sporočiti, da",
        highlight_start=17,
        highlight_end=20,
        term="USA",
    )

    assert _render_example(example) == (
        "2006-11-09: odnose z Rusijo. <strong>ZDA</strong> pa namerava sporočiti, da"
    )


def test_inventory_snippet_offsets_survive_whitespace() -> None:
    from tracecc.inventory import CommunityExample, _render_example

    context = "odnose z Rusijo.\nZDA pa namerava sporočiti"
    start = context.index("ZDA")
    example = CommunityExample(
        timestamp="2006-11-09",
        context_text=context,
        highlight_start=start,
        highlight_end=start + len("ZDA"),
        term="USA",
    )

    assert "<strong>ZDA</strong>" in _render_example(example)


def test_timeline_sense_inventory_uses_occurrence_embeddings() -> None:
    from tracecc.inventory import (
        render_timeline_sense_inventory_html,
        timeline_sense_inventory_for_concept,
    )

    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    connection.execute("INSERT INTO lemmas (lemma_id, lemma) VALUES (1, 'global_warming')")
    rows = []
    embedding_rows = []
    for index, day in enumerate(pd.date_range("2020-01-01", periods=6, freq="D"), start=1):
        document_id = f"d{index}"
        text = f"Dokument omenja globalno segrevanje {index}."
        start = text.index("globalno")
        end = start + len("globalno segrevanje")
        rows.append((document_id, day, text, "{}", "test", f"o{index}", start, end))
        vector = np.asarray([1.0, 0.0] if index % 2 else [0.0, 1.0], dtype=float)
        embedding_rows.append((f"o{index}", 1, document_id, day, "fake", 2, vector.tolist()))
    connection.executemany(
        """
        INSERT INTO documents (document_id, timestamp, text, metadata, source_file)
        VALUES (?, ?, ?, ?::JSON, ?)
        """,
        [
            (document_id, day, text, metadata, source_file)
            for document_id, day, text, metadata, source_file, *_rest in rows
        ],
    )
    connection.executemany(
        """
        INSERT INTO word_occurrences (
            occurrence_id, lemma_id, document_id, char_start, char_end, timestamp
        )
        VALUES (?, 1, ?, ?, ?, ?)
        """,
        [
            (occurrence_id, document_id, start, end, day)
            for document_id, day, _text, _metadata, _source_file, occurrence_id, start, end in rows
        ],
    )
    connection.executemany(
        """
        INSERT INTO lemma_occurrence_embeddings (
            occurrence_id, lemma_id, document_id, timestamp, model_name,
            dimension, vector
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        embedding_rows,
    )
    connection.execute(
        "UPDATE lemma_occurrence_embeddings SET suppressed = true WHERE occurrence_id = 'o6'"
    )

    inventory = timeline_sense_inventory_for_concept(
        connection,
        concept_id="global_warming",
        context_words=4,
        max_sample=10,
        seed=13,
    )
    html = render_timeline_sense_inventory_html(inventory)

    assert inventory is not None
    assert inventory.available_nodes == 5
    assert inventory.change_score.nmi_time_sense >= 0.0
    assert inventory.change_score.active_time_bins > 0
    assert inventory.change_score.ranking_bin == "quarter"
    assert not inventory.change_score.eligible
    assert "Whole-timeline sense mix" in html
    assert "Ranking score:" in html
    assert "quarter bins" in html
    assert "Ineligible for ranking gates" in html
    assert "globalno segrevanje" in html


def _insert_dedup_occurrence(
    connection: duckdb.DuckDBPyConnection,
    *,
    occurrence_id: str,
    lemma_id: int,
    document_id: str,
    timestamp: str,
    lemma_text: str,
    vector: list[float],
    text: str | None = None,
) -> None:
    document_text = text or f"Before {lemma_text} after."
    char_start = document_text.index(lemma_text)
    char_end = char_start + len(lemma_text)
    connection.execute(
        """
        INSERT INTO documents (document_id, timestamp, text, metadata, source_file)
        VALUES (?, ?, ?, '{}'::JSON, 'test')
        """,
        [document_id, timestamp, document_text],
    )
    connection.execute(
        """
        INSERT INTO word_occurrences (
            occurrence_id, lemma_id, document_id, char_start, char_end, timestamp
        )
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        [occurrence_id, lemma_id, document_id, char_start, char_end, timestamp],
    )
    connection.execute(
        """
        INSERT INTO lemma_occurrence_embeddings (
            occurrence_id, lemma_id, document_id, timestamp, model_name,
            dimension, vector
        )
        VALUES (?, ?, ?, ?, 'fake', 2, ?)
        """,
        [occurrence_id, lemma_id, document_id, timestamp, vector],
    )


def test_suppress_duplicate_occurrences_marks_duplicate_contexts() -> None:
    from tracecc.dedup import suppress_duplicate_occurrences

    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    connection.execute("INSERT INTO lemmas (lemma_id, lemma) VALUES (1, 'target')")
    for index in range(1, 4):
        _insert_dedup_occurrence(
            connection,
            occurrence_id=f"o{index}",
            lemma_id=1,
            document_id=f"d{index}",
            timestamp=f"2020-01-0{index}",
            lemma_text="target",
            vector=[1.0, 0.0],
        )

    result = suppress_duplicate_occurrences(
        connection,
        min_cluster_size=2,
        top_per_cluster=3,
        max_sample=10,
    )
    rows = connection.execute(
        """
        SELECT occurrence_id, suppressed
        FROM lemma_occurrence_embeddings
        ORDER BY occurrence_id
        """
    ).fetchall()

    assert result.suppressed == 2
    assert rows == [("o1", False), ("o2", True), ("o3", True)]


def test_suppress_duplicate_occurrences_does_not_compare_across_concepts() -> None:
    from tracecc.dedup import suppress_duplicate_occurrences

    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    connection.execute("INSERT INTO lemmas (lemma_id, lemma) VALUES (1, 'alpha'), (2, 'beta')")
    _insert_dedup_occurrence(
        connection,
        occurrence_id="o1",
        lemma_id=1,
        document_id="d1",
        timestamp="2020-01-01",
        lemma_text="target",
        vector=[1.0, 0.0],
        text="Before target after.",
    )
    _insert_dedup_occurrence(
        connection,
        occurrence_id="o2",
        lemma_id=2,
        document_id="d2",
        timestamp="2020-01-02",
        lemma_text="target",
        vector=[1.0, 0.0],
        text="Before target after.",
    )

    result = suppress_duplicate_occurrences(
        connection,
        min_cluster_size=2,
        top_per_cluster=2,
        max_sample=10,
    )
    suppressed = connection.execute(
        "SELECT COUNT(*) FROM lemma_occurrence_embeddings WHERE suppressed = true"
    ).fetchone()[0]

    assert result.suppressed == 0
    assert suppressed == 0


def test_suppress_duplicate_occurrences_dry_run_does_not_mutate_db(
    tmp_path: Path,
) -> None:
    from typer.testing import CliRunner

    from tracecc.cli import app

    db_path = tmp_path / "dedup.duckdb"
    connection = duckdb.connect(str(db_path))
    ensure_schema(connection)
    connection.execute("INSERT INTO lemmas (lemma_id, lemma) VALUES (1, 'target')")
    for index in range(1, 4):
        _insert_dedup_occurrence(
            connection,
            occurrence_id=f"o{index}",
            lemma_id=1,
            document_id=f"d{index}",
            timestamp=f"2020-01-0{index}",
            lemma_text="target",
            vector=[1.0, 0.0],
        )
    connection.close()

    result = CliRunner().invoke(
        app,
        [
            "suppress-duplicate-occurrences",
            "--db",
            str(db_path),
            "--min-cluster-size",
            "2",
            "--top-per-cluster",
            "3",
            "--dry-run",
        ],
    )
    connection = duckdb.connect(str(db_path))
    suppressed = connection.execute(
        "SELECT COUNT(*) FROM lemma_occurrence_embeddings WHERE suppressed = true"
    ).fetchone()[0]
    connection.close()

    assert result.exit_code == 0
    assert "Would suppress 2 duplicate occurrences" in result.stdout
    assert suppressed == 0


def test_dedup_reduces_timeline_sense_inventory_available_nodes() -> None:
    from tracecc.dedup import suppress_duplicate_occurrences
    from tracecc.inventory import timeline_sense_inventory_for_concept

    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    connection.execute("INSERT INTO lemmas (lemma_id, lemma) VALUES (1, 'target')")
    for index in range(1, 4):
        _insert_dedup_occurrence(
            connection,
            occurrence_id=f"o{index}",
            lemma_id=1,
            document_id=f"d{index}",
            timestamp=f"2020-01-0{index}",
            lemma_text="target",
            vector=[1.0, 0.0],
        )

    before = timeline_sense_inventory_for_concept(connection, concept_id="target", max_sample=10)
    suppress_duplicate_occurrences(
        connection,
        min_cluster_size=2,
        top_per_cluster=3,
        max_sample=10,
    )
    after = timeline_sense_inventory_for_concept(connection, concept_id="target", max_sample=10)

    assert before is not None
    assert after is not None
    assert before.available_nodes == 3
    assert after.available_nodes == 1


def test_sense_report_does_not_mutate_suppressed(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from tracecc.cli import app

    db_path = tmp_path / "report.duckdb"
    out_path = tmp_path / "report.html"
    connection = duckdb.connect(str(db_path))
    ensure_schema(connection)
    connection.execute("INSERT INTO lemmas (lemma_id, lemma) VALUES (1, 'target')")
    for index in range(1, 4):
        _insert_dedup_occurrence(
            connection,
            occurrence_id=f"o{index}",
            lemma_id=1,
            document_id=f"d{index}",
            timestamp=f"2020-01-0{index}",
            lemma_text="target",
            vector=[1.0, 0.0],
        )
    connection.close()

    result = CliRunner().invoke(
        app,
        [
            "sense-report",
            "--db",
            str(db_path),
            "--out",
            str(out_path),
            "--max-sample",
            "10",
        ],
    )
    connection = duckdb.connect(str(db_path))
    suppressed = connection.execute(
        "SELECT COUNT(*) FROM lemma_occurrence_embeddings WHERE suppressed = true"
    ).fetchone()[0]
    connection.close()

    assert result.exit_code == 0
    assert suppressed == 0
    assert out_path.exists()


def test_timeline_sense_inventory_fetches_only_representative_contexts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tracecc.inventory as inventory_module
    from tracecc.inventory import (
        render_timeline_sense_inventory_html,
        timeline_sense_inventory_for_concept,
    )

    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    connection.execute("INSERT INTO lemmas (lemma_id, lemma) VALUES (1, 'target')")
    embedding_rows = []
    for index, day in enumerate(pd.date_range("2020-01-01", periods=40, freq="D"), start=1):
        embedding_rows.append((f"o{index}", 1, f"d{index}", day, "fake", 2, [1.0, 0.0]))
    connection.executemany(
        """
        INSERT INTO lemma_occurrence_embeddings (
            occurrence_id, lemma_id, document_id, timestamp, model_name,
            dimension, vector
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        embedding_rows,
    )

    requested_occurrence_ids: list[str] = []

    def fake_context_examples(
        connection: duckdb.DuckDBPyConnection,
        *,
        lemma_id: int,
        occurrence_ids: list[str],
        context_words: int,
    ) -> dict[str, dict[str, object]]:
        del connection, lemma_id, context_words
        requested_occurrence_ids.extend(occurrence_ids)
        return {
            occurrence_id: {
                "document_id": occurrence_id.replace("o", "d"),
                "term": "target",
                "context_text": f"context for {occurrence_id} target",
                "highlight_start": len(f"context for {occurrence_id} "),
                "highlight_end": len(f"context for {occurrence_id} target"),
            }
            for occurrence_id in occurrence_ids
        }

    monkeypatch.setattr(inventory_module, "occurrence_context_examples", fake_context_examples)

    result = timeline_sense_inventory_for_concept(
        connection,
        concept_id="target",
        max_sample=40,
        seed=13,
    )
    html = render_timeline_sense_inventory_html(result)

    assert result is not None
    assert len(requested_occurrence_ids) <= 10
    assert len(requested_occurrence_ids) < result.sampled_nodes
    assert "context for" in html


def test_timeline_score_bins_use_fixed_calendar_resolution() -> None:
    from tracecc.inventory import _timeline_score_bins

    timestamps = pd.Series(pd.date_range("2020-01-01", periods=6, freq="D"))

    assert set(_timeline_score_bins(timestamps, ranking_bin="quarter")) == {"2020Q1"}
    assert set(_timeline_score_bins(timestamps, ranking_bin="month")) == {"2020-01"}
    assert set(_timeline_score_bins(timestamps, ranking_bin="year")) == {"2020"}


def test_local_gap_weights_preserve_local_similarity_contrast() -> None:
    import torch

    from tracecc.inventory import _local_gap_directed_weights

    values = torch.tensor(
        [
            [0.99, 0.98, 0.97],
            [0.99, 0.95, 0.90],
        ],
        dtype=torch.float32,
    )

    weights = _local_gap_directed_weights(
        values,
        alpha=0.25,
        beta=1.0,
        quality_gamma=0.5,
    )

    assert torch.all(weights[:, :-1] > weights[:, 1:])
    assert weights[1, 0] / weights[1, 1] > weights[0, 0] / weights[0, 1]


def test_timeline_change_score_ranks_temporal_sense_dependence() -> None:
    from tracecc.inventory import build_timeline_sense_inventory

    dates = pd.date_range("2020-01-01", periods=8, freq="QS")
    changed_rows = []
    stable_rows = []
    for quarter_index, day in enumerate(dates):
        early = quarter_index < len(dates) // 2
        for within_quarter in range(75):
            row_index = (quarter_index * 75) + within_quarter
            changed_vector = [1.0, 0.0] if early else [0.0, 1.0]
            stable_vector = [1.0, 0.0] if within_quarter % 2 == 0 else [0.0, 1.0]
            changed_rows.append(
                {
                    "document_id": f"changed-{row_index}",
                    "timestamp": day + pd.Timedelta(days=within_quarter),
                    "occurrence_count": 1,
                    "vector": changed_vector,
                    "term": "target",
                    "context_text": "changed target",
                }
            )
            stable_rows.append(
                {
                    "document_id": f"stable-{row_index}",
                    "timestamp": day + pd.Timedelta(days=within_quarter),
                    "occurrence_count": 1,
                    "vector": stable_vector,
                    "term": "target",
                    "context_text": "stable target",
                }
            )

    changed = build_timeline_sense_inventory(
        pd.DataFrame(changed_rows),
        concept_id="changed",
        available_nodes=len(changed_rows),
        null_permutations=20,
        seed=7,
    )
    stable = build_timeline_sense_inventory(
        pd.DataFrame(stable_rows),
        concept_id="stable",
        available_nodes=len(stable_rows),
        null_permutations=20,
        seed=7,
    )

    assert changed is not None
    assert stable is not None
    assert changed.change_score.eligible
    assert stable.change_score.eligible
    assert changed.change_score.nmi_time_sense > stable.change_score.nmi_time_sense
    assert changed.change_score.score > stable.change_score.score


def test_word_index_config_changes_when_target_rules_or_inputs_change(tmp_path: Path) -> None:
    raw = tmp_path / "ml-kw-match-00.csv"
    raw.write_text("a\n1\n", encoding="utf-8")
    targets = tmp_path / "targets.txt"
    targets.write_text("+zda:concept=zda\n", encoding="utf-8")

    config_v1 = ml_core.word_index_config(
        inputs=[raw],
        cleaned_outputs=[tmp_path / "cleaned.csv"],
        keep_cleaned=False,
        rule_set=load_target_rules(targets),
    )
    targets.write_text(
        "+zda:concept=zda\n+NATO:concept=nato,case=sensitive\n",
        encoding="utf-8",
    )
    config_v2 = ml_core.word_index_config(
        inputs=[raw],
        cleaned_outputs=[tmp_path / "cleaned.csv"],
        keep_cleaned=False,
        rule_set=load_target_rules(targets),
    )
    raw.write_text("a\n2\n", encoding="utf-8")
    config_v3 = ml_core.word_index_config(
        inputs=[raw],
        cleaned_outputs=[tmp_path / "cleaned.csv"],
        keep_cleaned=False,
        rule_set=load_target_rules(targets),
    )

    assert stable_config_hash(config_v1) != stable_config_hash(config_v2)
    assert stable_config_hash(config_v2) != stable_config_hash(config_v3)
    assert "target_rules" in config_v1


def test_tiny_fixture_runs_ingest_index_and_fake_embeddings(tmp_path: Path) -> None:
    shards = []
    for index, category, body in [
        (0, "zda", "ZDA old"),
        (1, "nato", "NATO new"),
    ]:
        shard = tmp_path / f"ml-kw-match-0{index}.cleaned.csv"
        _keyword_frame(
            [
                {
                    "uuid": f"d{index}",
                    "published": f"2020-01-0{index + 1}T00:00:00.000Z",
                    "categories": f"['{category}']",
                    "title": category,
                    "body": body,
                }
            ]
        ).to_csv(shard, index=False)
        shards.append(shard)
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)

    assert ml_script.ingest_multilingual_keyword_shards(connection, shards) == 2
    rule_set = rules_from_lines(
        ["-*", "+zda:concept=zda", "+NATO:concept=nato,case=sensitive"]
    )
    index_config = ml_core.word_index_config(
        inputs=shards,
        cleaned_outputs=shards,
        keep_cleaned=True,
        rule_set=rule_set,
    )
    embedding_config = {
        "model": "fake",
        "embedding_dim": DEFAULT_EMBEDDING_DIM,
        "context_radius": 64,
    }
    indexed, embedded = ml_core.run_multilingual_occurrence_pipeline(
        connection,
        rule_set=rule_set,
        index_config=index_config,
        embedding_config=embedding_config,
        model_name="fake",
        embedder=FakeOccurrenceEmbedder(),
        batch_size=1,
    )

    assert indexed == 3
    assert embedded == 3
    embedded_count = connection.execute(
        "SELECT count(*) FROM lemma_occurrence_embeddings "
    ).fetchone()[0]

    assert embedded_count == 3


def test_script_no_embedding_indexes_without_embedding_rows(
    tmp_path: Path,
    monkeypatch,
) -> None:
    raw = tmp_path / "ml-kw-match-00.csv"
    cleaned = tmp_path / "ml-kw-match-00.cleaned.csv"
    db_path = tmp_path / "ml.duckdb"
    targets = tmp_path / "targets.txt"
    _keyword_frame(
        [
            {
                "uuid": "d1",
                "published": "2020-01-01T00:00:00.000Z",
                "categories": "['zda']",
                "title": "ZDA",
                "body": "SAD and U.S.A.",
            }
        ]
    ).to_csv(raw, index=False)
    raw.replace(cleaned)
    raw.write_text("placeholder\n", encoding="utf-8")
    targets.write_text("-*\n+zda:concept=zda\n+sad:concept=zda\n+u.s.a.:concept=zda\n")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_multilingual_senses.py",
            "--input",
            str(cleaned),
            "--targets",
            str(targets),
            "--db",
            str(db_path),
            "--no-embedding",
        ],
    )

    ml_script.main()

    connection = duckdb.connect(str(db_path))
    try:
        occurrence_count = connection.execute("SELECT count(*) FROM word_occurrences").fetchone()[0]
        occurrence_embedding_count = connection.execute(
            "SELECT count(*) FROM lemma_occurrence_embeddings"
        ).fetchone()[0]
        assert occurrence_count == 3
        assert occurrence_embedding_count == 0
        assert load_step_state(connection, step_name="word-index") is not None
        assert load_step_state(connection, step_name="occurrence-embedding") is None
    finally:
        connection.close()
