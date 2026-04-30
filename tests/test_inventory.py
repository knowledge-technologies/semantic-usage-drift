from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from tracecc.db import ensure_schema
from tracecc.inventory import (
    _adaptive_resolution,
    _build_mutual_graph,
    _candidate_mutual_k_limit,
    _choose_adaptive_mutual_k,
    _cluster_occurrences,
    _centered_snippet,
    _community_examples,
    _filter_display_communities,
    _graph_stats,
    _merge_tiny_communities,
    _render_example,
    _topk_similarity_percentiles,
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


def _cluster_frame(total_nodes: int) -> pd.DataFrame:
    half = total_nodes // 2
    rows: list[dict[str, object]] = []
    for index in range(half):
        rows.append({"vector": [1.0, 0.0], "side": "baseline", "term": "sense", "context_text": ""})
    for index in range(total_nodes - half):
        rows.append({"vector": [0.0, 1.0], "side": "current", "term": "sense", "context_text": ""})
    return pd.DataFrame(rows)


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
    assert inventory.realized_mutual_k <= _candidate_mutual_k_limit(
        mutual_k=inventory.mutual_k,
        node_count=26,
    )
    assert 0.0 <= inventory.graph_density <= 1.0
    assert inventory.current.expanded_start == inventory.current.original_start
    assert inventory.current.expanded_end == inventory.current.original_end


def test_merge_tiny_communities_uses_relative_threshold_for_small_samples() -> None:
    vectors = np.array(
        [[1, 0]] * 10 + [[0, 1]] * 10 + [[1, 1]],
        dtype=float,
    )
    labels = np.array([0] * 10 + [1] * 10 + [2])
    merged = _merge_tiny_communities(None, vectors, labels, tiny_fraction=0.02)
    unique, counts = np.unique(merged, return_counts=True)
    assert len(unique) == 2
    assert all(c >= 10 for c in counts)


def test_merge_tiny_communities_does_not_impose_ten_item_floor_on_twenty_nodes() -> None:
    vectors = np.array(
        [[1, 0]] * 8 + [[0, 1]] * 7 + [[1, 1]] * 5,
        dtype=float,
    )
    labels = np.array([0] * 8 + [1] * 7 + [2] * 5)

    merged = _merge_tiny_communities(None, vectors, labels, tiny_fraction=0.02)

    unique, counts = np.unique(merged, return_counts=True)
    assert len(unique) == 3
    assert sorted(counts.tolist()) == [5, 7, 8]


def test_adaptive_resolution_rises_for_small_dense_graphs() -> None:
    dense_small = _adaptive_resolution(node_count=20, density=0.4)
    sparse_large = _adaptive_resolution(node_count=200, density=0.1)
    same_density_small = _adaptive_resolution(node_count=20, density=0.15)
    same_density_large = _adaptive_resolution(node_count=200, density=0.15)

    assert dense_small > sparse_large
    assert 0.05 <= sparse_large <= 0.5
    assert 0.05 <= dense_small <= 0.5
    assert same_density_small / same_density_large < 2.0


def test_choose_adaptive_mutual_k_avoids_complete_graph_at_twenty_nodes() -> None:
    import torch

    frame = _cluster_frame(20)
    vectors = np.vstack(frame["vector"].to_numpy())
    similarity = torch.from_numpy(vectors.astype(float)) @ torch.from_numpy(vectors.astype(float)).T
    similarity.fill_diagonal_(float("-inf"))
    topk_values, topk_indices = similarity.topk(19, dim=1)
    topk_percentiles = _topk_similarity_percentiles(similarity, topk_values)

    realized_k = _choose_adaptive_mutual_k(topk_indices, topk_percentiles, node_count=20)
    edge_indices, _edge_weights, density = _build_mutual_graph(
        topk_indices,
        topk_percentiles,
        k=realized_k,
    )

    assert realized_k < 19
    assert density < 0.3
    assert len(edge_indices) < 190


def test_cluster_occurrences_preserves_separable_groups_for_twenty_nodes() -> None:
    result = _cluster_occurrences(
        _cluster_frame(20),
        mutual_k=20,
        tiny_fraction=0.02,
        seed=7,
    )

    assert result.realized_mutual_k < 19
    assert result.graph_density < 0.3
    assert len(np.unique(result.raw_labels)) > 1


def test_adaptive_k_scales_across_inventory_sizes() -> None:
    expectations = {
        10: 0.5,
        20: 0.3,
        50: 0.25,
        200: 0.25,
    }

    for total_nodes, max_density in expectations.items():
        result = _cluster_occurrences(
            _cluster_frame(total_nodes),
            mutual_k=20,
            tiny_fraction=0.02,
            seed=7,
        )
        assert result.realized_mutual_k <= 20
        if total_nodes > 1:
            assert result.realized_mutual_k < total_nodes - 1
        assert result.graph_density <= max_density
        assert len(np.unique(result.raw_labels)) > 1


def test_candidate_mutual_k_limit_grows_with_square_root_of_inventory_size() -> None:
    assert _candidate_mutual_k_limit(mutual_k=20, node_count=20) == 20
    assert _candidate_mutual_k_limit(mutual_k=20, node_count=500) == 23
    assert _candidate_mutual_k_limit(mutual_k=20, node_count=2000) == 45


def test_cluster_occurrences_avoids_micro_components_for_large_samples() -> None:
    result = _cluster_occurrences(
        _cluster_frame(2000),
        mutual_k=20,
        tiny_fraction=0.02,
        seed=7,
    )

    assert result.realized_mutual_k >= 20
    assert len(np.unique(result.labels)) < 200


def test_graph_stats_reports_component_ratio_and_density() -> None:
    stats = _graph_stats(node_count=4, edge_indices=[(0, 1), (1, 2)])

    assert stats.edge_count == 2
    assert np.isclose(stats.average_degree, 1.0)
    assert np.isclose(stats.density, 2.0 / 6.0)
    assert np.isclose(stats.largest_component_ratio, 0.75)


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
    assert "density" in content


def test_filter_display_communities_uses_capped_max_side_threshold() -> None:
    kept = _filter_display_communities(
        [
            {"baseline_size": 20, "current_size": 6},
            {"baseline_size": 10, "current_size": 4},
            {"baseline_size": 5, "current_size": 5},
        ]
    )

    assert [(int(item["baseline_size"]), int(item["current_size"])) for item in kept] == [
        (20, 6),
        (5, 5),
        (10, 4),
    ]


def test_filter_display_communities_keeps_only_senses_meeting_peak_side_threshold() -> None:
    kept = _filter_display_communities(
        [
            {"baseline_size": 20, "current_size": 3},
            {"baseline_size": 10, "current_size": 4},
            {"baseline_size": 5, "current_size": 2},
        ]
    )

    assert [(int(item["baseline_size"]), int(item["current_size"])) for item in kept] == [
        (10, 4),
        (20, 3),
        (5, 2),
    ]


def test_filter_display_communities_caps_threshold_at_five() -> None:
    kept = _filter_display_communities(
        [
            {"baseline_size": 20, "current_size": 10},
            {"baseline_size": 6, "current_size": 8},
            {"baseline_size": 8, "current_size": 6},
        ]
    )

    assert [(int(item["baseline_size"]), int(item["current_size"])) for item in kept] == [
        (20, 10),
        (6, 8),
        (8, 6),
    ]


def test_filter_display_communities_uses_peak_size_when_below_five() -> None:
    kept = _filter_display_communities(
        [
            {"baseline_size": 4, "current_size": 1},
            {"baseline_size": 2, "current_size": 4},
            {"baseline_size": 3, "current_size": 3},
            {"baseline_size": 1, "current_size": 2},
        ]
    )

    assert [(int(item["baseline_size"]), int(item["current_size"])) for item in kept] == [
        (2, 4),
        (4, 1),
    ]


def test_filter_display_communities_orders_by_current_size_descending() -> None:
    kept = _filter_display_communities(
        [
            {"baseline_size": 6, "current_size": 7},
            {"baseline_size": 20, "current_size": 5},
            {"baseline_size": 8, "current_size": 9},
        ]
    )

    assert [(int(item["baseline_size"]), int(item["current_size"])) for item in kept] == [
        (8, 9),
        (6, 7),
        (20, 5),
    ]


def test_filter_display_communities_limits_to_ten_senses() -> None:
    kept = _filter_display_communities(
        [
            {"baseline_size": 5 + index, "current_size": 20 - index}
            for index in range(12)
        ]
    )

    assert len(kept) == 10
    assert int(kept[0]["current_size"]) == 20
    assert int(kept[-1]["current_size"]) == 11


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


def test_centered_snippet_matches_case_insensitively_and_preserves_source_case() -> None:
    result = _centered_snippet("Invalidi v Idriji opozarjajo na težave", "invalidi", width=50)
    rendered = _render_example(result)
    assert "<strong>Invalidi</strong>" in rendered
    assert "opozarjajo na težave" in rendered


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
