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
    rules_from_lines,
)

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts/run_multilingual_keyword_prefix.py"
SPEC = importlib.util.spec_from_file_location("run_multilingual_keyword_prefix", SCRIPT_PATH)
assert SPEC is not None
ml_script = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(ml_script)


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


def test_default_cleaned_paths() -> None:
    inputs = [Path("data/ml-kw-match-00.csv"), Path("data/ml-kw-match-01.csv")]

    assert ml_script.default_cleaned_paths(inputs, Path("data/cleaned")) == [
        Path("data/cleaned/ml-kw-match-00.cleaned.csv"),
        Path("data/cleaned/ml-kw-match-01.cleaned.csv"),
    ]


def test_clean_multilingual_shards_uses_combined_cleaner(
    tmp_path: Path,
    monkeypatch,
) -> None:
    source = tmp_path / "ml-kw-match-00.csv"
    output = tmp_path / "cleaned/ml-kw-match-00.cleaned.csv"
    _keyword_frame(
        [
            {
                "uuid": "d1",
                "published": "2020-01-01T00:00:00.000Z",
                "categories": "['zda']",
                "title": "Title",
                "body": "Body",
            }
        ]
    ).to_csv(source, index=False)
    calls: list[tuple[Path, Path, Any]] = []

    def fake_clean(
        input_path: Path,
        output_path: Path,
        **kwargs: Any,
    ) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
        calls.append((input_path, output_path, kwargs))
        pd.read_csv(input_path).to_csv(output_path, index=False)
        return ((0, 0, 0), (0, 0, 0))

    monkeypatch.setattr(ml_script, "clean_corpus_file_with_second_pass", fake_clean)

    cleaned = ml_script.clean_multilingual_shards([source], [output])

    assert cleaned == [output]
    assert output.exists()
    assert len(calls) == 1
    assert calls[0][2]["main_text_col"] == "body"
    assert calls[0][2]["second_pass_text_cols"] == ["title", "body"]


def test_clean_multilingual_shards_keep_cleaned_skips_existing(
    tmp_path: Path,
    monkeypatch,
) -> None:
    source = tmp_path / "ml-kw-match-00.csv"
    output = tmp_path / "cleaned/ml-kw-match-00.cleaned.csv"
    source.write_text("uuid,body,title\n", encoding="utf-8")
    output.parent.mkdir(parents=True)
    output.write_text("already clean", encoding="utf-8")

    def fail_clean(*_args: Any, **_kwargs: Any) -> tuple[int, int, int]:
        raise AssertionError("cleaner should not run")

    monkeypatch.setattr(ml_script, "clean_corpus_file_with_second_pass", fail_clean)

    assert ml_script.clean_multilingual_shards([source], [output], keep_cleaned=True) == [output]


def test_documents_from_multilingual_frame_falls_back_to_created_timestamp() -> None:
    frame = _keyword_frame(
        [
            {
                "uuid": "d1",
                "created": "2024-05-22T05:17:33.877Z",
                "published": None,
                "categories": "['volkswagen']",
                "title": "Volkswagen",
                "body": "Body",
            }
        ]
    )

    documents = ml_core.documents_from_multilingual_frame(frame, source_file=Path("fixture.csv"))

    assert str(documents.loc[0, "timestamp"]) == "2024-05-22 05:17:33.877000+00:00"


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
    documents = ml_core.documents_from_multilingual_frame(pd.read_csv(shard), source_file=shard)
    connection.register("_docs", documents)
    try:
        connection.execute(
            """
            INSERT INTO documents (document_id, timestamp, text, metadata, source_file)
            SELECT document_id, timestamp, text, metadata::JSON, source_file
            FROM _docs
            """
        )
    finally:
        connection.unregister("_docs")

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
        INSERT INTO lemma_day_prefix (embedding_run_id, lemma_id, day, cum_n, cum_vector_sum)
        VALUES ('run', ?, '2020-01-01', 1, [1.0, 0.0])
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
        prefix_rows.append(("run", 1, day.date(), index, cumulative.tolist()))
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
        INSERT INTO lemma_day_prefix (embedding_run_id, lemma_id, day, cum_n, cum_vector_sum)
        VALUES (?, ?, ?, ?, ?)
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
        "SELECT count(*) FROM lemma_day_prefix WHERE embedding_run_id = 'fake-ml'"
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
            str(raw),
            "--cleaned-output",
            str(cleaned),
            "--keep-cleaned",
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
        prefix_count = connection.execute("SELECT count(*) FROM lemma_day_prefix").fetchone()[0]
        assert occurrence_count == 3
        assert prefix_count == 0
        assert load_step_state(connection, step_name="word-index") is not None
        assert load_step_state(connection, step_name="embedding-prefix") is None
    finally:
        connection.close()
