# ruff: noqa: RUF001

from __future__ import annotations

import importlib.util
import json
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
from tracecc.indexing import run_occurrence_indexing_pipeline
from tracecc.occurrence_pipeline import DEFAULT_EMBEDDING_DIM
from tracecc.pipeline_state import load_step_state, stable_config_hash
from tracecc.report_data import (
    occurrence_context_examples,
    prepare_report_inputs,
    sample_occurrence_contexts,
)
from tracecc.target_rules import (
    load_target_rules,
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


def _index_documents(
    connection: duckdb.DuckDBPyConnection,
    documents: list[tuple[str, object, str]],
    rule_lines: list[str],
    vectors: dict[str, list[float]] | None = None,
) -> None:
    """Insert documents, index them with the rules, and attach vectors by document."""
    connection.executemany(
        """
        INSERT INTO documents (document_id, timestamp, body, metadata, source_file)
        VALUES (?, ?, ?, '{}'::JSON, 'test')
        """,
        documents,
    )
    run_occurrence_indexing_pipeline(connection, rules_from_lines(rule_lines))
    for document_id, vector in (vectors or {}).items():
        connection.execute(
            """
            INSERT INTO occurrence_embeddings (occurrence_id, model_name, dimension, vector)
            SELECT occurrence_id, 'fake', ?, ? FROM occurrence_spans WHERE document_id = ?
            """,
            [len(vector), vector, document_id],
        )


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
    assert ml_script.default_input_paths() == [Path("data/ml-kw-match.duckdb-fast.cleaned.parquet")]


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

    assert ml_core.ingest_multilingual_files(connection, [shard]).documents == 1
    row = connection.execute(
        """
        SELECT document_id, timestamp, title, body,
               metadata->>'media_name', metadata->>'categories'
        FROM documents
        """
    ).fetchone()

    assert row == (
        "d1",
        pd.Timestamp("2024-05-22T05:17:33.877").to_pydatetime(),
        "Volkswagen",
        "Body",
        "Delo",
        "['volkswagen']",
    )
    metadata = json.loads(connection.execute("SELECT metadata FROM documents").fetchone()[0])
    # Every source field except the model input stays, as written.
    assert metadata == {
        "uuid": "d1",
        "created": "2024-05-22T05:17:33.877Z",
        "published": None,
        "categories": "['volkswagen']",
        "media_uuid": "m1",
        "media_name": "Delo",
        "section_uuid": "s1",
        "section_name": "News",
        "media_type": "print",
        "country": "SI",
        "language": "sl",
        "url": None,
    }


@pytest.mark.parametrize(
    ("change", "forgets"),
    [
        ({"body": "New body"}, True),
        ({"title": "New title"}, True),
        ({"categories": "['climate', 'zda']", "media_name": "Delo"}, False),
    ],
)
def test_duckdb_native_reingestion_invalidates_only_changed_model_input(
    tmp_path: Path, change: dict[str, str], forgets: bool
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
    ml_core.ingest_multilingual_files(connection, [shard])
    run_occurrence_indexing_pipeline(connection, rules_from_lines(["-*", "+body:concept=c"]))
    connection.execute(
        """
        INSERT INTO occurrence_embeddings (occurrence_id, model_name, dimension, vector)
        SELECT occurrence_id, 'fake', 2, [1.0, 0.0] FROM occurrence_spans
        """
    )

    _keyword_frame([{**source_row, **change}]).to_csv(shard, index=False)
    ml_core.ingest_multilingual_files(connection, [shard])

    assert connection.execute("SELECT title, body FROM documents").fetchone() == (
        change.get("title", "Climate"),
        change.get("body", "Old body"),
    )
    remaining = 0 if forgets else 1
    assert connection.execute("SELECT count(*) FROM occurrence_spans").fetchone()[0] == remaining
    assert connection.execute(
        "SELECT count(*) FROM occurrence_embeddings"
    ).fetchone()[0] == remaining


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

    assert ml_core.ingest_multilingual_files(connection, [shard]).documents == 1

    assert connection.execute("SELECT document_id FROM documents").fetchall() == [("kept",)]


def test_multilingual_import_numbers_source_rows_and_rejects_repeated_ids(
    tmp_path: Path,
) -> None:
    rows = [
        {"uuid": "kept-1", "published": "2020-01-01T00:00:00.000Z", "title": "A", "body": "A"},
        {
            "uuid": "skipped",
            "published": "2020-01-01T00:00:00.000Z",
            "created": "2020-07-02T00:00:00.000Z",
            "title": "B",
            "body": "B",
        },
        {"uuid": "kept-3", "published": "2020-01-03T00:00:00.000Z", "title": "C", "body": "C"},
    ]
    first = tmp_path / "ml-kw-match-00.cleaned.csv"
    second = tmp_path / "ml-kw-match-01.cleaned.csv"
    _keyword_frame([{**row, "categories": "['zda']"} for row in rows]).to_csv(first, index=False)
    _keyword_frame([{**rows[2], "categories": "['zda']"}]).to_csv(second, index=False)
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)

    assert ml_core.ingest_multilingual_files(connection, [first], rows_per_batch=1).documents == 2
    # The skipped row keeps its place, so the checkpoint is the source's last row.
    assert connection.execute(
        "SELECT status, checkpoint_source, checkpoint_row FROM imports"
    ).fetchall() == [("complete", 0, 3)]

    with pytest.raises(ValueError, match=r"'kept-3' .* was already imported from"):
        ml_core.ingest_multilingual_files(connection, [first, second], restart=True)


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

    assert ml_core.ingest_multilingual_files(connection, [shard]).documents == 1
    assert connection.execute("SELECT title, body FROM documents").fetchone() == (
        "Prihaja Carlos Ghosn",
        "Renault-Nissan v ZDA.",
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
    ml_core.ingest_multilingual_files(connection, [shard])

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
        SELECT concept_id, count(*) AS n
        FROM concept_occurrences
        GROUP BY concept_id
        ORDER BY concept_id
        """
    ).fetchall()
    assert indexed == 6
    assert rows == [("global_warming", 2), ("zda", 4)]


def test_multilingual_report_contexts_use_source_phrase_not_concept_id() -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    connection.execute(
        """
        INSERT INTO documents (document_id, timestamp, body, metadata, source_file)
        VALUES (
            'd1',
            '2020-01-01',
            'Straße omenja globalno segrevanje v Evropi.',
            '{"categories":["global_warming"]}'::JSON,
            'test'
        )
        """
    )
    run_occurrence_indexing_pipeline(
        connection,
        rules_from_lines(["-*", "+globalno segrevanje:concept=global_warming"]),
    )
    occurrence_id = str(
        connection.execute("SELECT occurrence_id FROM occurrence_spans").fetchone()[0]
    )

    connection.execute(
        """
        INSERT INTO occurrence_embeddings (occurrence_id, model_name, dimension, vector)
        SELECT occurrence_id, 'fake', 2, [1.0, 0.0] FROM occurrence_spans
        """
    )
    contexts = sample_occurrence_contexts(
        connection,
        prepare_report_inputs(connection),
        concept_id="global_warming",
        start=pd.Timestamp("2020-01-01"),
        end=pd.Timestamp("2020-01-02"),
        limit=1,
        context_words=4,
    )
    assert contexts.iloc[0]["concept_id"] == "global_warming"
    assert contexts.iloc[0]["matched_text"] == "globalno segrevanje"
    assert "globalno segrevanje" in contexts.iloc[0]["snippet"]

    examples = occurrence_context_examples(
        connection,
        concept_id="global_warming",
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
    from tracecc.inventory.rendering import _centered_snippet

    snippet = _centered_snippet(
        "Razprava omenja globalno segrevanje v Evropi.",
        "obalno segrevanje v",
    )

    assert "globalno segrevanje" in snippet
    assert "<strong>" not in snippet


def test_inventory_snippet_renders_exact_span() -> None:
    from tracecc.inventory.model import CommunityExample
    from tracecc.inventory.rendering import _render_example

    example = CommunityExample(
        timestamp="2006-11-09",
        context_text="odnose z Rusijo. ZDA pa namerava sporočiti, da",
        highlight_start=17,
        highlight_end=20,
        term="USA",
    )

    assert _render_example(example) == (
        '<span class="exampleTimestamp">2006-11-09</span>'
        "odnose z Rusijo. "
        '<strong class="exampleTerm">ZDA</strong> pa namerava sporočiti, da'
    )


def test_inventory_snippet_offsets_survive_whitespace() -> None:
    from tracecc.inventory.model import CommunityExample
    from tracecc.inventory.rendering import _render_example

    context = "odnose z Rusijo.\nZDA pa namerava sporočiti"
    start = context.index("ZDA")
    example = CommunityExample(
        timestamp="2006-11-09",
        context_text=context,
        highlight_start=start,
        highlight_end=start + len("ZDA"),
        term="USA",
    )

    rendered = _render_example(example)

    assert '<strong class="exampleTerm">ZDA</strong>' in rendered
    assert '<span class="exampleTimestamp">2006-11-09</span>' in rendered


def test_timeline_sense_inventory_uses_occurrence_embeddings() -> None:
    from tracecc.inventory.rendering import render_timeline_sense_inventory_html
    from tracecc.inventory.timeline import timeline_sense_inventory_for_concept

    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    topics = ["morju", "gozdovih", "mestih", "poljih", "gorah", "rekah"]
    documents = []
    vectors = {}
    for index, day in enumerate(pd.date_range("2020-01-01", periods=6, freq="D"), start=1):
        document_id = f"d{index}"
        topic = topics[index - 1]
        documents.append(
            (document_id, day, f"Poročilo {index} o {topic} omenja globalno segrevanje {topic}.")
        )
        vectors[document_id] = [1.0, 0.0] if index % 2 else [0.0, 1.0]
    _index_documents(
        connection, documents, ["-*", "+globalno segrevanje:concept=global_warming"], vectors
    )

    inventory = timeline_sense_inventory_for_concept(
        connection,
        prepare_report_inputs(connection),
        concept_id="global_warming",
        context_words=4,
        max_sample=10,
        seed=13,
    )
    html = render_timeline_sense_inventory_html(inventory)

    assert inventory is not None
    assert inventory.available_nodes == 6
    assert inventory.change_score.nmi_time_sense >= 0.0
    assert inventory.change_score.active_time_bins > 0
    assert inventory.change_score.ranking_bin == "quarter"
    assert not inventory.change_score.eligible
    assert "Whole-timeline sense mix" in html
    assert "Context geometry" in html
    assert "First two PCs explain" in html
    assert 'alt="PCA of contextual occurrences and yearly frame paths for global_warming"' in html
    assert 'class="chipGrid"' in html
    assert "quarter bins" in html
    assert "Ineligible for ranking gates" in html
    assert "globalno segrevanje" in html


def test_timeline_sense_inventory_fetches_only_representative_contexts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tracecc.inventory.timeline as inventory_module
    from tracecc.inventory.rendering import render_timeline_sense_inventory_html
    from tracecc.inventory.timeline import timeline_sense_inventory_for_concept

    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    # Distinct words around each target keep the contexts from being near-duplicates.
    rng = np.random.default_rng(7)
    vocabulary = [f"{stem}{suffix}" for stem in "bcdfgklmnprstvz" for suffix in ("ar", "en", "ol")]
    documents = []
    for index, day in enumerate(pd.date_range("2020-01-01", periods=40, freq="D"), start=1):
        words = rng.choice(vocabulary, size=8, replace=False)
        body = " ".join([*words[:4], "target", *words[4:]])
        documents.append((f"d{index}", day, body))
    _index_documents(
        connection,
        documents,
        ["-*", "+target:concept=target"],
        {document_id: [1.0, 0.0] for document_id, _day, _body in documents},
    )

    requested_occurrence_ids: list[str] = []

    def fake_context_examples(
        connection: duckdb.DuckDBPyConnection,
        *,
        concept_id: str,
        occurrence_ids: list[str],
        context_words: int,
    ) -> dict[str, dict[str, object]]:
        del connection, concept_id, context_words
        requested_occurrence_ids.extend(occurrence_ids)
        return {
            occurrence_id: {
                "document_id": f"d{occurrence_id}",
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
        prepare_report_inputs(connection),
        concept_id="target",
        max_sample=40,
        seed=13,
    )
    html = render_timeline_sense_inventory_html(result)

    assert result is not None
    assert len(requested_occurrence_ids) <= 15
    assert len(requested_occurrence_ids) < result.sampled_nodes
    assert "context for" in html


def test_geometry_endpoint_passages_match_first_and_last_plotted_years() -> None:
    from tracecc.inventory.communities import _community_examples
    from tracecc.inventory.geometry import _geometry_endpoint_selections
    from tracecc.inventory.model import GeometryEndpointExample, TimelineCommunitySummary
    from tracecc.inventory.rendering import _render_geometry_endpoint_examples

    rows = []
    for year, vector in [(2007, [1.0, 0.0, 0.0]), (2024, [0.0, 1.0, 0.0])]:
        for index in range(300):
            rows.append({
                "occurrence_id": str(len(rows) + 1),
                "document_id": f"{year}-{index}",
                "timestamp": pd.Timestamp(f"{year}-06-01"),
                "vector": vector,
                "term": "target",
                "context_text": f"{year} discusses target in context",
                "language": "sl" if year == 2007 else "sr",
            })
    frame = pd.DataFrame(rows)
    labels = np.zeros(len(frame), dtype=int)
    community = TimelineCommunitySummary(
        label="S1", raw_label=0, size=len(frame), share=1.0,
        color="#2563eb", plot_uri="", examples=[],
    )

    selections = _geometry_endpoint_selections(frame, labels, [community])
    endpoint_examples = [
        GeometryEndpointExample(
            frame_label=selection.frame_label,
            color=selection.color,
            position=selection.position,
            year=selection.year,
            example=_community_examples(
                frame.iloc[[selection.row_index]],
                np.asarray(frame.iloc[selection.row_index]["vector"]),
            )[0],
        )
        for selection in selections
    ]
    html = _render_geometry_endpoint_examples(endpoint_examples)

    assert [(item.position, item.year) for item in selections] == [
        ("First", 2007), ("Last", 2024)
    ]
    assert "First · 2007 · sl" in html
    assert "Last · 2024 · sr" in html
    assert "2007 discusses" in html and "2024 discusses" in html


def test_timeline_score_bins_use_fixed_calendar_resolution() -> None:
    from tracecc.inventory.scoring import _timeline_score_bins

    timestamps = pd.Series(pd.date_range("2020-01-01", periods=6, freq="D"))

    assert set(_timeline_score_bins(timestamps, ranking_bin="quarter")) == {"2020Q1"}
    assert set(_timeline_score_bins(timestamps, ranking_bin="month")) == {"2020-01"}
    assert set(_timeline_score_bins(timestamps, ranking_bin="year")) == {"2020"}


def test_unweighted_mutual_graph_keeps_only_reciprocal_neighbors() -> None:
    from tracecc.inventory.clustering import _build_unweighted_mutual_graph

    neighbors = np.asarray(
        [
            [1, 2],
            [0, 2],
            [1, 3],
            [2, 1],
        ]
    )

    edges, density = _build_unweighted_mutual_graph(neighbors)

    assert set(edges) == {(0, 1), (1, 2), (2, 3)}
    assert density == pytest.approx(0.5)


def test_edge_consensus_weights_square_partition_agreement() -> None:
    from tracecc.inventory.clustering import _edge_consensus_weights

    edges = [(0, 1), (1, 2), (2, 3)]
    partitions = [
        np.asarray([0, 0, 1, 1]),
        np.asarray([4, 4, 7, 7]),
        np.asarray([2, 3, 3, 3]),
    ]

    weights = _edge_consensus_weights(edges, partitions, exponent=2.0)

    assert weights == pytest.approx([(2 / 3) ** 2, (1 / 3) ** 2, 1.0])


def test_average_linkage_merge_is_invariant_to_community_labels() -> None:
    from tracecc.inventory.clustering import (
        _merge_leiden_communities_average_linkage,
        _normalized_mutual_information,
    )

    vectors = np.asarray(
        [
            [1.0, 0.0],
            [0.9, 0.1],
            [0.8, 0.2],
            [0.0, 1.0],
            [0.1, 0.9],
            [0.2, 0.8],
            [0.95, 0.05],
            [0.85, 0.15],
            [0.05, 0.95],
            [0.15, 0.85],
        ]
    )
    labels = np.asarray([10, 10, 10, 20, 20, 20, 30, 30, 40, 40])
    renamed = np.asarray([7, 7, 7, 3, 3, 3, 99, 99, 4, 4])

    attached = _merge_leiden_communities_average_linkage(
        vectors,
        labels,
        tiny_fraction=0.3,
    )
    attached_renamed = _merge_leiden_communities_average_linkage(
        vectors,
        renamed,
        tiny_fraction=0.3,
    )

    assert _normalized_mutual_information(attached, attached_renamed) == pytest.approx(1.0)
    assert attached[6] == attached[0]
    assert attached[8] == attached[3]


def test_average_linkage_keeps_supported_cores_separate_and_attaches_fragments() -> None:
    from tracecc.inventory.clustering import _merge_leiden_communities_average_linkage

    vectors = np.asarray(
        [
            [1.0, 0.0],
            [1.0, 0.01],
            [1.0, -0.01],
            [0.99, 0.1],
            [0.99, 0.11],
            [0.99, 0.09],
            [-1.0, 0.0],
            [-0.99, 0.1],
        ]
    )
    labels = np.asarray([10, 10, 10, 20, 20, 20, 30, 40])

    merged = _merge_leiden_communities_average_linkage(
        vectors,
        labels,
        tiny_fraction=0.3,
    )

    assert merged[0] != merged[3]
    assert merged[6] == merged[7]
    assert merged[6] in {merged[0], merged[3]}


def test_average_linkage_attaches_outlier_after_first_core_merge_is_blocked() -> None:
    from tracecc.inventory.clustering import _merge_leiden_communities_average_linkage

    vectors = np.vstack(
        [
            np.tile([1.0, 0.0], (500, 1)),
            np.tile([0.99, 0.1], (500, 1)),
            np.tile([-1.0, 0.2], (5, 1)),
        ]
    )
    labels = np.repeat([10, 20, 30], [500, 500, 5])

    merged = _merge_leiden_communities_average_linkage(
        vectors,
        labels,
        tiny_fraction=0.02,
    )

    assert merged[0] != merged[500]
    assert merged[1000] == merged[500]
    assert sorted(np.unique(merged, return_counts=True)[1]) == [500, 505]
    renamed = _merge_leiden_communities_average_linkage(
        vectors,
        np.repeat([99, 2, 42], [500, 500, 5]),
        tiny_fraction=0.02,
    )
    assert np.array_equal(merged, renamed)


def test_framing_vectors_remove_frequent_target_form_offsets() -> None:
    from tracecc.inventory.clustering import _framing_vectors, normalize_rows

    rng = np.random.default_rng(7)
    rows = []
    for term, form_offset in (
        ("form-a", np.array([3.0, 0.0, 0.0, 0.0])),
        ("form-b", np.array([0.0, 3.0, 0.0, 0.0])),
    ):
        for index in range(120):
            semantic_signal = np.array([0.0, 0.0, 1.0 if index % 2 else -1.0, 0.2 * rng.normal()])
            rows.append({"term": term, "vector": form_offset + semantic_signal})
    frame = pd.DataFrame(rows)

    original = normalize_rows(
        np.vstack([np.asarray(vector, dtype=float) for vector in frame["vector"]])
    )
    transformed = _framing_vectors(frame)
    terms = frame["term"].to_numpy()
    original_form_gap = np.linalg.norm(
        original[terms == "form-a"].mean(axis=0) - original[terms == "form-b"].mean(axis=0)
    )
    transformed_form_gap = np.linalg.norm(
        transformed[terms == "form-a"].mean(axis=0) - transformed[terms == "form-b"].mean(axis=0)
    )

    assert transformed.dtype == np.float32
    assert np.isfinite(transformed).all()
    assert np.allclose(np.linalg.norm(transformed, axis=1), 1.0)
    assert transformed_form_gap < original_form_gap * 0.05


def test_framing_vectors_require_target_forms() -> None:
    from tracecc.inventory.clustering import _framing_vectors

    with pytest.raises(ValueError, match="term column"):
        _framing_vectors(pd.DataFrame({"vector": [[1.0, 0.0], [0.0, 1.0]]}))


def test_partition_nmi_ignores_label_names_and_detects_disagreement() -> None:
    from tracecc.inventory.clustering import _normalized_mutual_information

    partition = np.array([0, 0, 1, 1, 2, 2])
    relabeled = np.array([7, 7, 3, 3, 9, 9])
    crossed = np.array([0, 1, 0, 1, 0, 1])

    assert _normalized_mutual_information(partition, relabeled) == pytest.approx(1.0)
    assert _normalized_mutual_information(partition, crossed) == pytest.approx(0.0)


def test_timeline_change_score_ranks_temporal_sense_dependence() -> None:
    from tracecc.inventory.timeline import build_timeline_sense_inventory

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


def test_early_late_diagnostics_split_by_occurrence_mass() -> None:
    from tracecc.inventory.scoring import _early_late_jsd, _max_emergence

    counts = np.array(
        [
            [400.0, 0.0],
            [400.0, 0.0],
            [0.0, 25.0],
            [0.0, 25.0],
            [0.0, 25.0],
            [0.0, 25.0],
            [0.0, 25.0],
            [0.0, 25.0],
            [0.0, 25.0],
            [0.0, 25.0],
        ]
    )

    assert _max_emergence(counts) > 0.99
    assert _early_late_jsd(counts) > 0.68


def test_max_cluster_concentration_ignores_unsupported_clusters() -> None:
    from tracecc.inventory.scoring import _max_cluster_concentration

    unsupported = np.array(
        [
            [4.0, 24.0],
            [0.0, 24.0],
            [0.0, 24.0],
            [0.0, 24.0],
            [0.0, 24.0],
        ]
    )

    assert _max_cluster_concentration(unsupported) == 0.0

    supported = unsupported.copy()
    supported[:, 0] = 0.0
    supported[0, 0] = 62.5

    assert _max_cluster_concentration(supported) > 0.9


def test_dominant_change_type_requires_null_significance() -> None:
    from tracecc.inventory.model import _TimelineNullDiagnostics
    from tracecc.inventory.scoring import _dominant_change_type

    weak_null = _TimelineNullDiagnostics(
        nmi_mean=0.0,
        nmi_std=0.0,
        jsd_mean=0.30,
        jsd_std=0.20,
        emergence_mean=0.20,
        emergence_std=0.10,
        concentration_mean=0.10,
        concentration_std=0.05,
    )
    assert (
        _dominant_change_type(
            early_late_jsd=0.31,
            max_emergence=0.21,
            max_cluster_concentration=0.11,
            null=weak_null,
        )
        == "weak temporal dependence"
    )

    strong_null = _TimelineNullDiagnostics(
        nmi_mean=0.0,
        nmi_std=0.0,
        jsd_mean=0.01,
        jsd_std=0.02,
        emergence_mean=0.01,
        emergence_std=0.02,
        concentration_mean=0.01,
        concentration_std=0.02,
    )
    assert (
        _dominant_change_type(
            early_late_jsd=0.50,
            max_emergence=0.02,
            max_cluster_concentration=0.02,
            null=strong_null,
        )
        == "early-late redistribution"
    )


@pytest.mark.parametrize("effect", [0.0, 1e-6, 0.01])
def test_disabled_null_permutations_require_minimum_change_effect(effect: float) -> None:
    from tracecc.inventory.scoring import _dominant_change_type, _timeline_null_stats

    null = _timeline_null_stats(
        time_bins=np.array([0, 0, 1, 1]),
        cluster_labels=np.array([0, 1, 0, 1]),
        weights=np.ones(4),
        null_permutations=0,
        seed=7,
    )
    assert (
        _dominant_change_type(
            early_late_jsd=effect,
            max_emergence=effect,
            max_cluster_concentration=effect,
            null=null,
        )
        == "weak temporal dependence"
    )


def test_zero_variance_null_selects_largest_excess_above_effect_floor() -> None:
    from dataclasses import replace

    from tracecc.inventory.model import _TimelineNullDiagnostics
    from tracecc.inventory.scoring import _dominant_change_type

    null = _TimelineNullDiagnostics(
        nmi_mean=0.0,
        nmi_std=0.0,
        jsd_mean=0.0,
        jsd_std=0.0,
        emergence_mean=0.0,
        emergence_std=0.0,
        concentration_mean=0.0,
        concentration_std=0.0,
    )
    assert (
        _dominant_change_type(
            early_late_jsd=0.02,
            max_emergence=0.4,
            max_cluster_concentration=0.1,
            null=null,
        )
        == "sense emergence"
    )
    # A constant, nonzero permutation null still requires excess over its mean.
    null = replace(null, jsd_mean=0.2)
    assert (
        _dominant_change_type(
            early_late_jsd=0.200001,
            max_emergence=0.0,
            max_cluster_concentration=0.0,
            null=null,
        )
        == "weak temporal dependence"
    )


def test_score_band_labels() -> None:
    from tracecc.inventory.scoring import score_band

    assert score_band(0.0) == "very low"
    assert score_band(0.009) == "very low"
    assert score_band(0.01) == "low"
    assert score_band(0.049) == "low"
    assert score_band(0.05) == "medium"
    assert score_band(0.149) == "medium"
    assert score_band(0.15) == "high"
    assert score_band(0.299) == "high"
    assert score_band(0.30) == "very high"
    assert score_band(0.50) == "very high"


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
    config_filtered = ml_core.word_index_config(
        inputs=[raw],
        cleaned_outputs=[tmp_path / "cleaned.csv"],
        keep_cleaned=False,
        rule_set=load_target_rules(targets),
        restrict_to_categories=True,
    )
    assert config_v3["restrict_to_categories"] is False
    assert stable_config_hash(config_v3) != stable_config_hash(config_filtered)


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
    rule_set = rules_from_lines(["-*", "+zda:concept=zda", "+NATO:concept=nato,case=sensitive"])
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

    assert indexed == 2
    assert embedded == 2
    embedded_count = connection.execute(
        "SELECT count(*) FROM occurrence_embeddings"
    ).fetchone()[0]

    assert embedded_count == 2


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
        occurrence_count = connection.execute("SELECT count(*) FROM occurrence_spans").fetchone()[0]
        occurrence_embedding_count = connection.execute(
            "SELECT count(*) FROM occurrence_embeddings"
        ).fetchone()[0]
        assert occurrence_count == 2
        assert occurrence_embedding_count == 0
        assert load_step_state(connection, step_name="word-index") is not None
        assert load_step_state(connection, step_name="occurrence-embedding") is None
    finally:
        connection.close()
