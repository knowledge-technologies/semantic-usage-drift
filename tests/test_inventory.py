from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from tracecc.db import ensure_schema
from tracecc.inventory import (
    _centered_snippet,
    _community_examples,
    _filter_display_communities,
    _merge_tiny_communities,
    _render_example,
    build_sense_inventory,
)
from tracecc.visualize import write_snippet_report


def _insert_occurrence(
    connection: duckdb.DuckDBPyConnection,
    *,
    occurrence_id: str,
    document_id: str,
    timestamp: str,
    vector: list[float],
    context_text: str,
    concept_id: str = "sense",
) -> None:
    connection.execute(
        """
        INSERT INTO occurrences (
            occurrence_id,
            document_id,
            concept_id,
            term,
            char_start,
            char_end,
            context_text,
            timestamp
        )
        VALUES (?, ?, ?, ?, 0, 1, ?, ?)
        """,
        [occurrence_id, document_id, concept_id, concept_id, context_text, timestamp],
    )
    connection.execute(
        """
        INSERT INTO vectors (
            occurrence_id,
            concept_id,
            document_id,
            timestamp,
            model_name,
            dimension,
            vector
        )
        VALUES (?, ?, ?, ?, 'fake', ?, ?)
        """,
        [occurrence_id, concept_id, document_id, timestamp, len(vector), vector],
    )


def _inventory_period_row() -> pd.Series:
    return pd.Series(
        {
            "concept_id": "sense",
            "window_start": pd.Timestamp("2020-02-01"),
            "window_end": pd.Timestamp("2020-02-02"),
            "comparison_start": pd.Timestamp("2020-01-01"),
            "comparison_end": pd.Timestamp("2020-01-02"),
        }
    )


def test_build_sense_inventory_produces_communities() -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    rows = [
        ("b1", "doc-b1", "2020-01-01", [1.0, 0.0], "baseline alpha 1"),
        ("b2", "doc-b2", "2020-01-01", [0.99, 0.01], "baseline alpha 2"),
        ("b3", "doc-b3", "2020-01-01", [1.01, -0.01], "baseline alpha 3"),
        ("b4", "doc-b4", "2020-01-01", [0.98, 0.02], "baseline alpha 4"),
        ("b5", "doc-b5", "2020-01-01", [1.02, -0.02], "baseline alpha 5"),
        ("b6", "doc-b6", "2020-01-01", [0.97, 0.03], "baseline alpha 6"),
        ("b7", "doc-b7", "2020-01-01", [0.0, 1.0], "baseline beta 1"),
        ("b8", "doc-b8", "2020-01-01", [0.01, 0.99], "baseline beta 2"),
        ("b9", "doc-b9", "2020-01-01", [-0.01, 1.01], "baseline beta 3"),
        ("b10", "doc-b10", "2020-01-01", [0.02, 1.0], "baseline beta 4"),
        ("b11", "doc-b11", "2020-01-01", [-0.02, 1.02], "baseline beta 5"),
        ("b12", "doc-b12", "2020-01-01", [0.03, 0.98], "baseline beta 6"),
        ("b13", "doc-b13", "2020-01-01", [0.70, 0.70], "baseline tiny"),
        ("c1", "doc-c1", "2020-02-01", [1.0, 0.0], "current alpha 1"),
        ("c2", "doc-c2", "2020-02-01", [0.98, 0.02], "current alpha 2"),
        ("c3", "doc-c3", "2020-02-01", [1.01, -0.01], "current alpha 3"),
        ("c4", "doc-c4", "2020-02-01", [0.99, 0.01], "current alpha 4"),
        ("c5", "doc-c5", "2020-02-01", [1.02, -0.02], "current alpha 5"),
        ("c6", "doc-c6", "2020-02-01", [0.97, 0.03], "current alpha 6"),
        ("c7", "doc-c7", "2020-02-01", [0.0, 1.0], "current beta 1"),
        ("c8", "doc-c8", "2020-02-01", [0.02, 0.98], "current beta 2"),
        ("c9", "doc-c9", "2020-02-01", [-0.01, 1.02], "current beta 3"),
        ("c10", "doc-c10", "2020-02-01", [0.01, 1.01], "current beta 4"),
        ("c11", "doc-c11", "2020-02-01", [-0.02, 1.02], "current beta 5"),
        ("c12", "doc-c12", "2020-02-01", [0.03, 0.98], "current beta 6"),
        ("c13", "doc-c13", "2020-02-01", [0.68, 0.72], "current tiny"),
    ]
    for occurrence_id, document_id, timestamp, vector, context_text in rows:
        _insert_occurrence(
            connection,
            occurrence_id=occurrence_id,
            document_id=document_id,
            timestamp=timestamp,
            vector=vector,
            context_text=context_text,
        )

    inventory = build_sense_inventory(
        connection,
        _inventory_period_row(),
        sample_fraction=1.0,
        min_sample=1,
        max_sample=30,
        mutual_k=2,
        tiny_fraction=0.2,
        seed=7,
    )

    assert inventory is not None
    assert inventory.baseline is not None
    assert inventory.current is not None
    assert len(inventory.communities) >= 1
    total_joint = sum(c.baseline_size + c.current_size for c in inventory.communities)
    assert 0 < total_joint <= 26
    assert inventory.current.expanded_start == inventory.current.original_start
    assert inventory.current.expanded_end == inventory.current.original_end


def test_merge_tiny_communities_merges_below_ten() -> None:
    vectors = np.array(
        [[1, 0]] * 10 + [[0, 1]] * 10 + [[1, 1]],
        dtype=float,
    )
    labels = np.array([0] * 10 + [1] * 10 + [2])
    merged = _merge_tiny_communities(None, vectors, labels, tiny_fraction=0.02)
    unique, counts = np.unique(merged, return_counts=True)
    assert len(unique) == 2
    assert all(c >= 10 for c in counts)


def test_build_sense_inventory_expands_small_baseline(tmp_path: Path) -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    rows = [
        ("b1", "doc-b1", "2020-01-01", [1.0, 0.0], "baseline alpha 1"),
        ("b2", "doc-b2", "2020-01-01", [0.99, 0.01], "baseline alpha 2"),
        ("b3", "doc-b3", "2020-01-02", [0.0, 1.0], "baseline beta 1"),
        ("b4", "doc-b4", "2020-01-02", [0.01, 0.99], "baseline beta 2"),
        ("c1", "doc-c1", "2020-02-01", [1.0, 0.0], "current alpha 1"),
        ("c2", "doc-c2", "2020-02-01", [0.99, 0.01], "current alpha 2"),
        ("c3", "doc-c3", "2020-02-01", [0.0, 1.0], "current beta 1"),
        ("c4", "doc-c4", "2020-02-01", [0.01, 0.99], "current beta 2"),
    ]
    for occurrence_id, document_id, timestamp, vector, context_text in rows:
        _insert_occurrence(
            connection,
            occurrence_id=occurrence_id,
            document_id=document_id,
            timestamp=timestamp,
            vector=vector,
            context_text=context_text,
        )

    inventory = build_sense_inventory(
        connection,
        pd.Series(
            {
                "concept_id": "sense",
                "window_start": pd.Timestamp("2020-02-01"),
                "window_end": pd.Timestamp("2020-02-02"),
                "comparison_start": pd.Timestamp("2020-01-01"),
                "comparison_end": pd.Timestamp("2020-01-02"),
            }
        ),
        sample_fraction=1.0,
        min_sample=8,
        max_sample=20,
        mutual_k=2,
        tiny_fraction=0.2,
        seed=7,
    )

    assert inventory is not None
    assert inventory.baseline is not None
    assert (
        inventory.baseline.expanded_start < inventory.baseline.original_start
        or inventory.baseline.expanded_end > inventory.baseline.original_end
    )


def test_build_sense_inventory_marks_sparse_current_without_expanding_it() -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    rows = [
        ("b1", "doc-b1", "2020-01-01", [1.0, 0.0], "baseline alpha 1"),
        ("b2", "doc-b2", "2020-01-02", [0.9, 0.1], "baseline alpha 2"),
        ("b3", "doc-b3", "2020-01-03", [0.8, 0.2], "baseline alpha 3"),
        ("c1", "doc-c1", "2020-02-01", [0.0, 1.0], "current beta 1"),
        ("c2", "doc-c2", "2020-02-01", [0.1, 0.9], "current beta 2"),
    ]
    for occurrence_id, document_id, timestamp, vector, context_text in rows:
        _insert_occurrence(
            connection,
            occurrence_id=occurrence_id,
            document_id=document_id,
            timestamp=timestamp,
            vector=vector,
            context_text=context_text,
        )

    inventory = build_sense_inventory(
        connection,
        _inventory_period_row(),
        sample_fraction=1.0,
        min_sample=1,
        max_sample=200,
        mutual_k=2,
        tiny_fraction=0.2,
        seed=7,
    )

    assert inventory is not None
    assert inventory.current is not None
    assert inventory.current.original_nodes == 2
    assert inventory.current.expanded_start == inventory.current.original_start
    assert inventory.current.expanded_end == inventory.current.original_end
    assert inventory.current.is_sparse
    assert inventory.current.min_display_nodes == 50


def test_build_sense_inventory_expands_baseline_to_match_current_sample_size() -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    baseline_rows = [
        ("b1", "doc-b1", "2020-01-01", [1.0, 0.0], "baseline alpha 1"),
        ("b2", "doc-b2", "2020-01-02", [0.99, 0.01], "baseline alpha 2"),
        ("b3", "doc-b3", "2020-01-03", [0.98, 0.02], "baseline alpha 3"),
        ("b4", "doc-b4", "2020-01-04", [0.97, 0.03], "baseline alpha 4"),
    ]
    current_rows = [
        ("c1", "doc-c1", "2020-02-01", [0.0, 1.0], "current beta 1"),
        ("c2", "doc-c2", "2020-02-01", [0.01, 0.99], "current beta 2"),
        ("c3", "doc-c3", "2020-02-01", [0.02, 0.98], "current beta 3"),
    ]
    for occurrence_id, document_id, timestamp, vector, context_text in baseline_rows + current_rows:
        _insert_occurrence(
            connection,
            occurrence_id=occurrence_id,
            document_id=document_id,
            timestamp=timestamp,
            vector=vector,
            context_text=context_text,
        )

    inventory = build_sense_inventory(
        connection,
        pd.Series(
            {
                "concept_id": "sense",
                "window_start": pd.Timestamp("2020-02-01"),
                "window_end": pd.Timestamp("2020-02-02"),
                "comparison_start": pd.Timestamp("2020-01-03"),
                "comparison_end": pd.Timestamp("2020-01-04"),
            }
        ),
        sample_fraction=1.0,
        min_sample=1,
        max_sample=200,
        mutual_k=2,
        tiny_fraction=0.2,
        seed=7,
    )

    assert inventory is not None
    assert inventory.current is not None
    assert inventory.baseline is not None
    assert inventory.current.sampled_nodes == 3
    assert inventory.baseline.target_nodes == inventory.current.sampled_nodes
    assert inventory.baseline.sampled_nodes == inventory.current.sampled_nodes
    assert inventory.baseline.expanded_start < inventory.baseline.original_start


def test_build_sense_inventory_downsamples_current_when_baseline_cannot_match() -> None:
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    baseline_rows = [
        ("b1", "doc-b1", "2020-01-03", [1.0, 0.0], "baseline alpha 1"),
        ("b2", "doc-b2", "2020-01-04", [0.99, 0.01], "baseline alpha 2"),
    ]
    current_rows = [
        ("c1", "doc-c1", "2020-02-01", [0.0, 1.0], "current beta 1"),
        ("c2", "doc-c2", "2020-02-01", [0.01, 0.99], "current beta 2"),
        ("c3", "doc-c3", "2020-02-01", [0.02, 0.98], "current beta 3"),
        ("c4", "doc-c4", "2020-02-01", [0.03, 0.97], "current beta 4"),
    ]
    for occurrence_id, document_id, timestamp, vector, context_text in baseline_rows + current_rows:
        _insert_occurrence(
            connection,
            occurrence_id=occurrence_id,
            document_id=document_id,
            timestamp=timestamp,
            vector=vector,
            context_text=context_text,
        )

    inventory = build_sense_inventory(
        connection,
        pd.Series(
            {
                "concept_id": "sense",
                "window_start": pd.Timestamp("2020-02-01"),
                "window_end": pd.Timestamp("2020-02-02"),
                "comparison_start": pd.Timestamp("2020-01-03"),
                "comparison_end": pd.Timestamp("2020-01-04"),
            }
        ),
        sample_fraction=1.0,
        min_sample=1,
        max_sample=200,
        mutual_k=2,
        tiny_fraction=0.2,
        seed=7,
    )

    assert inventory is not None
    assert inventory.current is not None
    assert inventory.baseline is not None
    assert inventory.baseline.sampled_nodes == 2
    assert inventory.current.sampled_nodes == 2
    assert inventory.baseline.target_nodes == 2
    assert inventory.current.target_nodes == 2


def test_write_snippet_report_embeds_sense_inventory(tmp_path: Path) -> None:
    db_path = tmp_path / "inventory.duckdb"
    connection = duckdb.connect(str(db_path))
    ensure_schema(connection)
    rows = [
        ("b1", "doc-b1", "2020-01-01", [1.0, 0.0], "baseline alpha 1"),
        ("b2", "doc-b2", "2020-01-01", [0.99, 0.01], "baseline alpha 2"),
        ("c1", "doc-c1", "2020-02-01", [0.0, 1.0], "current beta 1"),
        ("c2", "doc-c2", "2020-02-01", [0.01, 0.99], "current beta 2"),
    ]
    for occurrence_id, document_id, timestamp, vector, context_text in rows:
        _insert_occurrence(
            connection,
            occurrence_id=occurrence_id,
            document_id=document_id,
            timestamp=timestamp,
            vector=vector,
            context_text=context_text,
        )
    connection.close()

    snippets_path = tmp_path / "snippets.csv"
    output_path = tmp_path / "report.html"
    pd.DataFrame(
        [
            {
                "concept_id": "sense",
                "window_start": "2020-02-01",
                "window_end": "2020-02-02",
                "comparison_start": "2020-01-01",
                "comparison_end": "2020-01-02",
                "score": 0.9,
                "side": "current",
                "occurrence_id": "c1",
                "document_id": "doc-c1",
                "timestamp": "2020-02-01",
                "term": "sense",
                "snippet": "current example",
                "contribution_score": 0.9,
                "rank": 1,
            },
            {
                "concept_id": "sense",
                "window_start": "2020-02-01",
                "window_end": "2020-02-02",
                "comparison_start": "2020-01-01",
                "comparison_end": "2020-01-02",
                "score": 0.8,
                "side": "baseline",
                "occurrence_id": "b1",
                "document_id": "doc-b1",
                "timestamp": "2020-01-01",
                "term": "sense",
                "snippet": "baseline example",
                "contribution_score": 0.8,
                "rank": 1,
            },
        ]
    ).to_csv(snippets_path, index=False)

    write_snippet_report(
        snippets_path,
        output_path,
        db=db_path,
        top_periods=1,
        top_snippets=1,
    )

    content = output_path.read_text(encoding="utf-8")
    assert "Sense inventory" in content
    assert "inventoryPair" in content
    assert "S1" in content
    assert "Sparse supporting data" in content


def test_filter_display_communities_keeps_only_right_supported_senses() -> None:
    kept = _filter_display_communities(
        [
            {"baseline_size": 20, "current_size": 6},
            {"baseline_size": 10, "current_size": 4},
            {"baseline_size": 5, "current_size": 5},
        ]
    )

    assert [int(item["current_size"]) for item in kept] == [6, 5]


def test_filter_display_communities_keeps_largest_when_all_are_small() -> None:
    kept = _filter_display_communities(
        [
            {"baseline_size": 20, "current_size": 3},
            {"baseline_size": 10, "current_size": 4},
            {"baseline_size": 5, "current_size": 2},
        ]
    )

    assert len(kept) == 1
    assert int(kept[0]["current_size"]) == 4


def test_centered_snippet_centers_on_term() -> None:
    context = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima"
    result = _centered_snippet(context, "golf", width=30)
    rendered = _render_example(result)
    assert "<strong>golf</strong>" in rendered
    assert "golf" in rendered


def test_centered_snippet_falls_back_when_term_absent() -> None:
    result = _centered_snippet("no target here", "missing", width=30)
    rendered = _render_example(result)
    assert "<strong>missing</strong>" in rendered


def test_centered_snippet_word_boundary_no_substring_match() -> None:
    result = _centered_snippet("prebivalstvo je veliko", "val", width=30)
    rendered = _render_example(result)
    assert "prebivalstvo" not in rendered


def test_centered_snippet_word_boundary_matches_standalone_word() -> None:
    result = _centered_snippet("ta val je zelo velik", "val", width=30)
    rendered = _render_example(result)
    assert "<strong>val</strong>" in rendered


def test_centered_snippet_collapses_newlines_into_context() -> None:
    result = _centered_snippet("alpha beta\nsense\ngamma delta", "sense", width=40)
    rendered = _render_example(result)
    assert "\n" not in rendered
    assert "alpha beta" in rendered
    assert "gamma delta" in rendered


def test_community_examples_are_capped_at_five() -> None:
    members = pd.DataFrame(
        [
            {
                "timestamp": pd.Timestamp("2020-01-01"),
                "term": "sense",
                "context_text": f"baseline sense example {index}",
                "vector": [1.0, 0.0],
            }
            for index in range(6)
        ]
    )

    examples = _community_examples(members, np.array([1.0, 0.0]))

    assert len(examples) == 5


def test_sense_inventory_examples_always_contain_target_word(tmp_path: Path) -> None:
    db_path = tmp_path / "inventory.duckdb"
    connection = duckdb.connect(str(db_path))
    ensure_schema(connection)
    long_prefix = "word " * 40
    long_suffix = " word" * 40
    rows = [
        (
            "b1",
            "doc-b1",
            "2020-01-01",
            [1.0, 0.0],
            f"{long_prefix}sense in the middle{long_suffix}",
        ),
        (
            "b2",
            "doc-b2",
            "2020-01-01",
            [0.99, 0.01],
            f"{long_prefix}sense in the middle{long_suffix}",
        ),
        (
            "c1",
            "doc-c1",
            "2020-02-01",
            [1.0, 0.0],
            f"{long_prefix}sense in the middle{long_suffix}",
        ),
        (
            "c2",
            "doc-c2",
            "2020-02-01",
            [0.99, 0.01],
            f"{long_prefix}sense in the middle{long_suffix}",
        ),
    ]
    for occurrence_id, document_id, timestamp, vector, context_text in rows:
        _insert_occurrence(
            connection,
            occurrence_id=occurrence_id,
            document_id=document_id,
            timestamp=timestamp,
            vector=vector,
            context_text=context_text,
        )
    connection.close()

    snippets_path = tmp_path / "snippets.csv"
    output_path = tmp_path / "report.html"
    pd.DataFrame(
        [
            {
                "concept_id": "sense",
                "window_start": "2020-02-01",
                "window_end": "2020-02-02",
                "comparison_start": "2020-01-01",
                "comparison_end": "2020-01-02",
                "score": 0.9,
                "side": "current",
                "occurrence_id": "c1",
                "document_id": "doc-c1",
                "timestamp": "2020-02-01",
                "term": "sense",
                "snippet": "example",
                "contribution_score": 0.9,
                "rank": 1,
            },
            {
                "concept_id": "sense",
                "window_start": "2020-02-01",
                "window_end": "2020-02-02",
                "comparison_start": "2020-01-01",
                "comparison_end": "2020-01-02",
                "score": 0.8,
                "side": "baseline",
                "occurrence_id": "b1",
                "document_id": "doc-b1",
                "timestamp": "2020-01-01",
                "term": "sense",
                "snippet": "example",
                "contribution_score": 0.8,
                "rank": 1,
            },
        ]
    ).to_csv(snippets_path, index=False)

    write_snippet_report(
        snippets_path,
        output_path,
        db=db_path,
        top_periods=1,
        top_snippets=1,
    )

    content = output_path.read_text(encoding="utf-8")
    assert "<strong>sense</strong>" in content
