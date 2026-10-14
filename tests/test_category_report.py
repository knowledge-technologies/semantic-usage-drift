import json
from dataclasses import replace

import duckdb
import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from tracecc.axis import AnalysisAxis, parse_axis, parse_filter
from tracecc.cli import app
from tracecc.db import ensure_schema
from tracecc.indexing import run_occurrence_indexing_pipeline
from tracecc.inventory.model import GeometryProjection
from tracecc.inventory.scoring import _bin_change_score, _bin_null_stats
from tracecc.report_data import (
    MissingVectorsError,
    observation_count,
    prepare_report_inputs,
    sampled_observations,
)
from tracecc.rules import rules_from_lines

TEXT = (
    "Scientists presented new climate measurements from the polar stations showing "
    "faster warming than the models had predicted for the decade."
)


def _database(path=":memory:"):
    connection = duckdb.connect(str(path))
    ensure_schema(connection)
    rows = [
        ("a", TEXT, {"outlet": "A", "language": "sl"}),
        ("copy-a", TEXT, {"outlet": ["A", "A", "B"], "language": "en"}),
        ("b", TEXT.replace("stations showing", "stations, showing"),
         {"outlet": "B", "language": "sl"}),
        ("c", "Poverty in cities brings hardship to children and their families.",
         {"outlet": "C", "language": "sl"}),
        ("missing", "Another climate in a remote valley.", {"language": "sl"}),
    ]
    connection.executemany(
        "INSERT INTO documents (document_id, position, body, metadata, source_file) "
        "VALUES (?, ?, ?, ?, 'test')",
        [(doc, index + 1, text, json.dumps(metadata))
         for index, (doc, text, metadata) in enumerate(rows)],
    )
    run_occurrence_indexing_pipeline(connection, rules_from_lines([
        "-*", "+climate:concept=climate", "+climate:concept=weather", "+poverty:concept=poverty",
    ]))
    connection.execute(
        "INSERT INTO occurrence_embeddings (occurrence_id, model_name, dimension, vector) "
        "SELECT occurrence_id, 'fake', 3, [1.0, occurrence_id * 0.1, 0.2] FROM occurrence_spans"
    )
    prepare_report_inputs(connection)  # Finish lazy grouping before checking report invariants.
    return connection


def _state(connection):
    return (
        connection.execute("SELECT * FROM occurrence_embeddings ORDER BY occurrence_id").fetchall(),
        connection.execute("SELECT * FROM occurrence_spans ORDER BY occurrence_id").fetchall(),
    )


def _observations(connection):
    return connection.execute(
        "SELECT concept_id, embedding_document_id, axis_document_id, bin_label, "
        "embedding_passes_filters FROM report_observations ORDER BY concept_id, bin"
    ).fetchall()


def test_category_dedup_is_per_concept_group_and_category_with_fixed_vectors():
    connection = _database()
    state = _state(connection)
    inputs = prepare_report_inputs(connection, axis=parse_axis("$.outlet:category"))
    assert inputs.analysis_axis.labels == ("A", "B", "C")
    assert _observations(connection) == [
        ("climate", "a", "a", "A", True),
        ("climate", "a", "copy-a", "B", True),
        ("poverty", "c", "c", "C", True),
        ("weather", "a", "a", "A", True),
        ("weather", "a", "copy-a", "B", True),
    ]
    # The missing-value group counts once in exclusions, not once per category.
    assert (inputs.groups, inputs.filtered_groups, inputs.groups_without_value) == (5, 0, 2)
    assert observation_count(connection, inputs, concept_id="climate") == 1
    sampled = sampled_observations(connection, inputs, concept_id="climate", sample_indices=[0])
    assert sampled.bin_label.tolist() == ["A", "B"]
    assert len(set(sampled.occurrence_id)) == 1
    assert sampled.vector.tolist()[0].tolist() == sampled.vector.tolist()[1].tolist()
    assert _state(connection) == state

    reordered = prepare_report_inputs(connection, axis=parse_axis("$.outlet"),
                                      categories=["C", "B", "A"])
    assert reordered.analysis_axis.labels == ("C", "B", "A")
    assert _state(connection) == state
    assert "totals across categories count memberships" in " ".join(inputs.summary_lines())


def test_category_filters_use_same_member_for_all_conditions():
    connection = _database()
    state = _state(connection)
    inputs = prepare_report_inputs(connection, axis=parse_axis("$.outlet:category"),
                                   filters=[parse_filter("$.outlet=B"),
                                            parse_filter("$.language=sl")])
    assert _observations(connection) == [
        ("climate", "a", "b", "B", False), ("weather", "a", "b", "B", False),
    ]
    assert inputs.filtered_groups == 3
    assert inputs.groups_without_value == 0
    assert _state(connection) == state


def test_missing_vectors_count_groups_not_category_memberships():
    connection = _database()
    connection.execute("DELETE FROM occurrence_embeddings WHERE occurrence_id IN "
                       "(SELECT occurrence_id FROM occurrence_spans WHERE document_id = 'a')")
    with pytest.raises(MissingVectorsError) as caught:
        prepare_report_inputs(connection, axis=parse_axis("$.outlet:category"))
    assert caught.value.missing == {"climate": 1, "weather": 1}


def test_category_cli_builds_html_without_temporal_labels(tmp_path):
    path = tmp_path / "corpus.duckdb"
    connection = _database(path)
    state = _state(connection)
    connection.close()
    out = tmp_path / "report.html"
    result = CliRunner().invoke(app, [
        "sense-report", "--db", str(path), "--out", str(out),
        "--axis", "$.outlet:category", "--categories", "C,B,A", "--concept", "climate",
        "--null-permutations", "0",
    ])
    assert result.exit_code == 0, result.output
    html = out.read_text()
    assert "Category order: C, B, A" in html
    assert "association type" in html
    assert "Association score" in html
    assert "early-late" not in html
    assert "sense emergence" not in html
    assert "categories have no temporal order" in html
    assert "group category" in html
    assert "Timezone:" not in result.output
    connection = duckdb.connect(str(path))
    assert _state(connection) == state


def test_category_cluster_and_geometry_use_one_vector_per_group(monkeypatch):
    from tracecc.inventory import binned, geometry

    # Enough unique groups in each category to draw centroids and representative passages.
    rng = np.random.default_rng(42)
    vectors = rng.normal(size=(35, 4))
    frame = pd.DataFrame([
        {"occurrence_id": index, "document_id": str(index), "bin": key,
         "bin_label": label, "vector": vector, "term": "climate"}
        for key, label in enumerate(["A", "B"])
        for index, vector in enumerate(vectors)
    ])
    original = binned.cluster_occurrences
    seen = []

    def cluster_once(frame, **kwargs):
        seen.append(frame.occurrence_id.tolist())
        result = original(frame, **kwargs)
        return replace(result, labels=np.zeros(len(frame), dtype=int),
                       raw_labels=np.zeros(len(frame), dtype=int))

    monkeypatch.setattr(binned, "cluster_occurrences", cluster_once)

    monkeypatch.setattr(geometry, "GEOMETRY_MIN_BIN_OCCURRENCES", 25)
    monkeypatch.setattr(geometry, "GEOMETRY_MAX_PCA_PER_BIN", 25)
    axis = AnalysisAxis("category", (0, 1), ("A", "B"), "2 categories", "Category")
    inventory = binned.build_binned_sense_inventory(
        frame, concept_id="climate", available_nodes=35, axis=axis, null_permutations=3,
    )
    assert seen == [list(range(35))]
    assert inventory.sampled_nodes == 35
    assert inventory.change_score.effective_docs == 35
    assert inventory.change_score.early_late_jsd == inventory.change_score.max_emergence == 0
    assert inventory.geometry_examples
    assert {example.position for example in inventory.geometry_examples} == {"Category"}
    # Categories are marked so the chart labels centroids instead of joining them.
    assert inventory.geometry.categorical
    assert [len(path) for _sense, path in inventory.geometry.paths] == [2]
    binned.build_binned_sense_inventory(
        frame.iloc[::-1], concept_id="climate", available_nodes=35,
        axis=AnalysisAxis("category", (0, 1), ("B", "A"), "2 categories", "Category"),
        null_permutations=0,
    )
    assert seen == [list(range(35)), list(range(35))]


def test_category_null_preserves_group_membership(monkeypatch):
    from tracecc.inventory import scoring

    observed = []
    original = scoring._weighted_bin_cluster_counts

    def counts(**kwargs):
        observed.append(kwargs["cluster_labels"].copy())
        return original(**kwargs)

    monkeypatch.setattr(scoring, "_weighted_bin_cluster_counts", counts)
    _bin_null_stats(bin_keys=np.array([0, 0, 1, 1]),
                    cluster_labels=np.array([0, 1, 0, 1]), weights=np.ones(4),
                    group_ids=np.array([10, 20, 10, 20]), null_permutations=12, seed=13)
    assert len(observed) == 12
    assert all(labels[0] == labels[2] and labels[1] == labels[3] for labels in observed)
    frame = pd.DataFrame({"bin": [0, 0, 1, 1], "occurrence_id": [10, 20, 10, 20]})
    score = _bin_change_score(frame, np.array([0, 1, 0, 1]), bins="2 categories",
                              null_permutations=12, seed=13, categorical=True)
    assert score.effective_docs == 2
    assert score.dominant_change_type == "weak dependence on the axis"


def test_two_category_comparison_can_be_ranked_and_is_order_independent():
    frame = pd.DataFrame({"occurrence_id": np.arange(1000),
                          "bin": np.repeat([0, 1], 500)})
    labels = np.repeat([0, 1], 500)
    score = _bin_change_score(frame, labels, bins="2 categories", null_permutations=20,
                              seed=13, categorical=True)
    assert score.eligible
    assert score.score > 0.5
    assert score.dominant_change_type == "category association"
    frame["bin"] = 1 - frame["bin"]
    reordered = _bin_change_score(frame, labels, bins="2 categories", null_permutations=20,
                                  seed=13, categorical=True)
    assert reordered.score == pytest.approx(score.score)
    assert reordered.null_mean == pytest.approx(score.null_mean)


def test_display_and_score_share_top_frames_by_unique_groups(monkeypatch):
    from tracecc.inventory import binned, geometry, scoring
    from tracecc.inventory.model import _ClusterResult

    # Ten frames have 20 distinct usages each. An eleventh has only two,
    # each reprinted in 30 categories: its 60 memberships must not promote it.
    rows = []
    occurrence = 0
    for label in range(11):
        for _ in range(20 if label < 10 else 2):
            for category in range(30 if label == 10 else 1):
                rows.append({
                    "occurrence_id": occurrence, "document_id": str(occurrence),
                    "bin": category, "bin_label": str(category),
                    "vector": np.eye(11)[label], "term": "poverty", "frame_label": label,
                })
            occurrence += 1
    frame = pd.DataFrame(rows)
    axis = AnalysisAxis("category", tuple(range(30)), tuple(map(str, range(30))),
                        "30 categories", "Category")

    def known_clusters(unique, **kwargs):
        labels = unique.frame_label.to_numpy()
        return _ClusterResult(labels, labels, np.vstack(unique.vector), 1, 0.1, 1.0)

    monkeypatch.setattr(binned, "cluster_occurrences", known_clusters)
    empty_projection = GeometryProjection((), (), (), (), False, "", "")
    monkeypatch.setattr(
        binned, "_geometry_projection", lambda *args, **kwargs: (empty_projection, "")
    )
    monkeypatch.setattr(binned, "_geometry_endpoint_selections", lambda *args, **kwargs: [])
    scored_labels = []
    original_counts = scoring._weighted_bin_cluster_counts

    def score_counts(**kwargs):
        scored_labels.append(kwargs["cluster_labels"].copy())
        return original_counts(**kwargs)

    monkeypatch.setattr(scoring, "_weighted_bin_cluster_counts", score_counts)
    plotted_counts = []
    original_bin_counts = geometry._bin_counts

    def plot_counts(frame, columns, axis):
        counts = original_bin_counts(frame, columns, axis)
        plotted_counts.append(counts)
        return counts

    monkeypatch.setattr(geometry, "_bin_counts", plot_counts)
    inventory = binned.build_binned_sense_inventory(
        frame, concept_id="poverty", available_nodes=202, axis=axis, null_permutations=0,
    )
    assert [community.raw_label for community in inventory.communities] == list(range(10))
    assert [community.size for community in inventory.communities] == [20] * 10
    assert all(community.share == pytest.approx(20 / 202) for community in inventory.communities)
    assert scored_labels[0].tolist() == [label if label < 10 else -1
                                        for label in frame.frame_label]
    counts = plotted_counts[0]
    assert counts.loc[0, "S10"] == 20
    assert counts.loc[0, "S1"] == 20
    assert counts.loc[1, "S1"] == 0
    assert counts.loc[1, "10"] == 2  # Undisplayed frame, not mislabeled as S1.


def test_frame_examples_and_support_count_unique_groups():
    from tracecc.inventory.communities import _summarize_binned_communities

    frame = pd.DataFrame([
        {"occurrence_id": occurrence, "document_id": str(occurrence),
         "bin": category, "bin_label": str(category), "vector": vector, "term": "poverty"}
        for occurrence, vector, categories in [(1, [1.0, 0.0], range(30)),
                                               (2, [0.0, 1.0], range(1))]
        for category in categories
    ])
    communities = _summarize_binned_communities(frame, np.zeros(len(frame), dtype=int),
                                               categorical=True)
    assert communities[0].size == 2
    assert communities[0].share == 1.0
    assert sorted(example.occurrence_id for example in communities[0].examples) == ["1", "2"]


def test_category_plot_maps_raw_labels_to_the_selected_frames(monkeypatch):
    from tracecc.inventory import geometry
    from tracecc.inventory.communities import _summarize_binned_communities

    # Label 1 leads by distinct usages; label 0 leads by memberships.
    frame = pd.DataFrame([
        {"occurrence_id": occurrence, "document_id": str(occurrence), "bin": key,
         "bin_label": str(key), "vector": [1.0, 0.0], "term": "poverty"}
        for occurrence, keys in [(1, range(3)), (2, range(1)), (3, range(1))]
        for key in keys
    ])
    labels = np.array([0, 0, 0, 1, 1])
    communities = _summarize_binned_communities(frame, labels, categorical=True)
    assert [community.raw_label for community in communities] == [1, 0]
    seen = []
    original_counts = geometry._bin_counts

    def counts(frame, columns, axis):
        result = original_counts(frame, columns, axis)
        seen.append(result)
        return result

    monkeypatch.setattr(geometry, "_bin_counts", counts)
    geometry._sense_mix(
        frame, labels, communities,
        AnalysisAxis("category", (0, 1, 2), ("A", "B", "C"), "3 categories", "Category"),
    )
    assert seen[0]["S1"].tolist() == [2, 0, 0]
    assert seen[0]["S2"].tolist() == [1, 1, 1]
