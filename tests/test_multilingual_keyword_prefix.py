from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

import tracecc.multilingual_keyword_prefix as ml_core
from tracecc.db import ensure_schema
from tracecc.embeddings import OccurrenceContext
from tracecc.pipeline_state import load_step_state, stable_config_hash
from tracecc.prefix_pipeline import DEFAULT_PREFIX_DIM, sample_occurrence_contexts
from tracecc.target_rules import (
    load_target_rules,
    materialize_target_rule_occurrences,
    resolve_text_occurrences,
    rules_from_lines,
)

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts/run_multilingual_keyword_prefix.py"
SPEC = importlib.util.spec_from_file_location("run_multilingual_keyword_prefix", SCRIPT_PATH)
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


class PrefixFakeEmbedder:
    def encode(
        self,
        contexts: list[OccurrenceContext],
    ) -> tuple[list[list[float]], list[str | None]]:
        vectors: list[list[float]] = []
        for context in contexts:
            vector = np.zeros(DEFAULT_PREFIX_DIM, dtype=float)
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
    latin_vw = [
        rule
        for rule in rule_set.rules
        if rule.action == "allow" and rule.concept_id == "volkswagen" and rule.raw_target == "VW"
    ]
    assert latin_vw and latin_vw[0].case_sensitive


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


def test_default_target_file_matches_only_uppercase_vw_acronym() -> None:
    rule_set = load_target_rules(Path("data/ml_kw_targets.txt"))

    occurrences = resolve_text_occurrences("VW in VW-a ostaneta, vw in vw-a ne.", rule_set)

    assert [(item.concept_id, item.matched_term) for item in occurrences] == [
        ("volkswagen", "VW"),
        ("volkswagen", "VW-a"),
    ]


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

    count = ml_core.run_multilingual_keyword_prefix(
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
        embedding_config={"embedding_run_id": "skip", "model": "fake"},
        model_name="fake",
        embedding_run_id="skip",
        embedder=PrefixFakeEmbedder(),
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
    from tracecc.cli import _prefix_delta_units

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

    connection.execute(
        """
        INSERT INTO lemma_document_prefix (
            embedding_run_id, lemma_id, day, prefix_order, document_id, cum_n, cum_vector_sum
        )
        VALUES ('run', ?, '2020-01-01', 0, 'd1', 1, [1.0, 0.0])
        """,
        [lemma_id],
    )
    units = _prefix_delta_units(
        connection,
        embedding_run_id="run",
        lemma_id=lemma_id,
        start=pd.Timestamp("2020-01-01"),
        end=pd.Timestamp("2020-01-02"),
        side="current",
        context_words=4,
        limit=1,
        seed=13,
    )
    assert units.iloc[0]["term"] == "globalno segrevanje"
    assert "globalno segrevanje" in units.iloc[0]["context_text"]
    start = int(units.iloc[0]["highlight_start"])
    end = int(units.iloc[0]["highlight_end"])
    assert units.iloc[0]["context_text"][start:end] == "globalno segrevanje"
    assert "global_warming" not in units.iloc[0]["context_text"]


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


def test_prefix_delta_inventory_balances_side_samples() -> None:
    from tracecc.cli import _prefix_delta_inventory_html

    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    connection.execute("INSERT INTO lemmas (lemma_id, lemma) VALUES (1, 'global_warming')")
    rows = []
    prefix_rows = []
    cumulative = np.zeros(2, dtype=float)
    for index, day in enumerate(pd.date_range("2020-01-01", periods=6, freq="D"), start=1):
        document_id = f"d{index}"
        text = f"Dokument omenja globalno segrevanje {index}."
        start = text.index("globalno")
        end = start + len("globalno segrevanje")
        rows.append((document_id, day, text, "{}", "test", f"o{index}", start, end))
        vector = np.asarray([1.0, 0.0] if index % 2 else [0.0, 1.0], dtype=float)
        cumulative = cumulative + vector
        prefix_rows.append(("run", 1, day.date(), index - 1, document_id, index, cumulative.tolist()))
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
        INSERT INTO lemma_document_prefix (
            embedding_run_id, lemma_id, day, prefix_order, document_id, cum_n, cum_vector_sum
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        prefix_rows,
    )

    html = _prefix_delta_inventory_html(
        connection,
        pd.Series(
            {
                "concept_id": "global_warming",
                "lemma_id": 1,
                "comparison_start": pd.Timestamp("2020-01-01"),
                "comparison_end": pd.Timestamp("2020-01-05"),
                "window_start": pd.Timestamp("2020-01-05"),
                "window_end": pd.Timestamp("2020-01-07"),
            }
        ),
        embedding_run_id="run",
        context_words=4,
        inventory_sample=10,
        inventory_seed=13,
    )

    assert "Baseline side: 2 sampled nodes from 4 available" in html
    assert "Current side: 2 sampled nodes from 2 available" in html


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


def test_tiny_fixture_runs_ingest_index_and_fake_prefix(tmp_path: Path) -> None:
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
        "embedding_run_id": "fake-ml",
        "model": "fake",
        "prefix_dim": DEFAULT_PREFIX_DIM,
        "context_radius": 64,
    }
    indexed, embedded = ml_core.run_multilingual_keyword_prefix(
        connection,
        rule_set=rule_set,
        index_config=index_config,
        embedding_config=embedding_config,
        model_name="fake",
        embedding_run_id="fake-ml",
        embedder=PrefixFakeEmbedder(),
        batch_size=1,
    )

    assert indexed == 3
    assert embedded == 3
    embedded_count = connection.execute(
        "SELECT count(*) FROM lemma_document_prefix WHERE embedding_run_id = 'fake-ml'"
    ).fetchone()[0]

    assert embedded_count == 2


def test_script_no_embedding_indexes_without_prefix_rows(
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
            "run_multilingual_keyword_prefix.py",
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
        prefix_count = connection.execute("SELECT count(*) FROM lemma_document_prefix").fetchone()[0]
        assert occurrence_count == 3
        assert prefix_count == 0
        assert load_step_state(connection, step_name="word-index") is not None
        assert load_step_state(connection, step_name="embedding-prefix") is None
    finally:
        connection.close()
