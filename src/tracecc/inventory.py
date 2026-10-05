"""Leiden sense inventory helpers for occurrence reports."""

from __future__ import annotations

import base64
import re
from dataclasses import dataclass, replace
from io import BytesIO
from math import ceil
from typing import Any, cast

import duckdb
import numpy as np
import pandas as pd

from tracecc.text import TextSpan, context_slice


@dataclass(frozen=True)
class CommunityExample:
    timestamp: str
    context_text: str
    highlight_start: int | None = None
    highlight_end: int | None = None
    term: str = ""
    document_id: str = ""
    occurrence_id: str = ""
    language: str = ""


@dataclass(frozen=True)
class CommunitySummary:
    label: str
    baseline_size: int
    current_size: int
    baseline_share: float
    current_share: float
    centroid: np.ndarray
    baseline_examples: list[CommunityExample]
    current_examples: list[CommunityExample]


@dataclass(frozen=True)
class TimelineCommunitySummary:
    label: str
    raw_label: int
    size: int
    share: float
    color: str
    plot_uri: str
    examples: list[CommunityExample]


@dataclass(frozen=True)
class GeometryEndpointSelection:
    frame_label: str
    color: str
    position: str
    year: int
    row_index: int


@dataclass(frozen=True)
class GeometryEndpointExample:
    frame_label: str
    color: str
    position: str
    year: int
    example: CommunityExample


@dataclass(frozen=True)
class TimelineChangeScore:
    score: float
    nmi_time_sense: float
    null_mean: float
    null_z: float
    ranking_bin: str
    eligible: bool
    ineligibility_reasons: tuple[str, ...]
    reliability: float
    effective_docs: float
    active_time_bins: int
    sense_entropy: float
    non_dominant_sense_mass: float
    supported_clusters: int
    early_late_jsd: float
    max_emergence: float
    max_cluster_concentration: float
    dominant_change_type: str


@dataclass(frozen=True)
class TimelineSenseInventory:
    concept_id: str
    sampled_nodes: int
    available_nodes: int
    max_sample: int
    bucket_label: str
    plot_uri: str
    geometry_plot_uri: str
    geometry_plot_caption: str
    geometry_examples: list[GeometryEndpointExample]
    communities: list[TimelineCommunitySummary]
    realized_mutual_k: int
    graph_density: float
    resolution: float
    change_score: TimelineChangeScore


@dataclass(frozen=True)
class _ClusterResult:
    labels: np.ndarray
    raw_labels: np.ndarray
    vectors: np.ndarray
    realized_mutual_k: int
    graph_density: float
    resolution: float


@dataclass(frozen=True)
class _TimelineNullDiagnostics:
    nmi_mean: float
    nmi_std: float
    jsd_mean: float
    jsd_std: float
    emergence_mean: float
    emergence_std: float
    concentration_mean: float
    concentration_std: float


MAX_DISPLAY_COMMUNITY_THRESHOLD = 5
MAX_DISPLAY_SENSES = 10
VISIBLE_EXAMPLES = 5
EXAMPLE_POOL = 15
EXAMPLE_SNIPPET_WIDTH = 200
GEOMETRY_MIN_YEAR_OCCURRENCES = 300
GEOMETRY_MIN_FRAME_YEAR_OCCURRENCES = 25
GEOMETRY_MAX_PCA_PER_YEAR = 300
TIMELINE_CLUSTER_PALETTE = [
    "#2563eb",
    "#f97316",
    "#10b981",
    "#8b5cf6",
    "#ec4899",
    "#06b6d4",
    "#eab308",
    "#ef4444",
    "#14b8a6",
    "#64748b",
]
DEFAULT_CPM_RESOLUTION = 0.0003
DEFAULT_MUTUAL_K = 26
LEIDEN_INITIAL_RUNS = 8
LEIDEN_CONSENSUS_RUNS = 5
LEIDEN_MAX_WORKERS = 8
CONSENSUS_EDGE_EXPONENT = 2.0
FORM_CENTERING_MIN_COUNT = 100
PARTIAL_WHITENING_POWER = 0.25
WHITENING_EIGENVALUE_RELATIVE_FLOOR = 1e-6
MIN_RANKING_EFFECTIVE_DOCS = 500.0
MIN_RANKING_ACTIVE_BINS = 6
MIN_RANKING_SENSE_ENTROPY = 0.35
MIN_RANKING_NON_DOMINANT_MASS = 0.10
MIN_RANKING_SUPPORTED_CLUSTERS = 2
MIN_RANKING_CLUSTER_MASS = 0.05
MIN_DIAGNOSTIC_Z = 2.0
MIN_DIAGNOSTIC_EFFECT = 0.01
SCORE_BAND_VERY_LOW = 0.01
SCORE_BAND_LOW = 0.05
SCORE_BAND_MEDIUM = 0.15
SCORE_BAND_HIGH = 0.30


def build_timeline_sense_inventory(
    frame: pd.DataFrame,
    *,
    concept_id: str,
    available_nodes: int,
    max_sample: int = 50000,
    mutual_k: int = DEFAULT_MUTUAL_K,
    tiny_fraction: float = 0.02,
    ranking_bin: str = "quarter",
    null_permutations: int = 100,
    seed: int = 13,
) -> TimelineSenseInventory | None:
    if frame.empty:
        return None
    working = frame.copy()
    working["timestamp"] = pd.to_datetime(working["timestamp"])
    cluster_result = cluster_occurrences(
        working,
        mutual_k=mutual_k,
        tiny_fraction=tiny_fraction,
        seed=seed,
    )
    working["vector"] = list(cluster_result.vectors)
    return _build_clustered_timeline_sense_inventory(
        working,
        cluster_result=cluster_result,
        concept_id=concept_id,
        available_nodes=available_nodes,
        max_sample=max_sample,
        ranking_bin=ranking_bin,
        null_permutations=null_permutations,
        seed=seed,
        fallback_term=concept_id,
    )


def _build_clustered_timeline_sense_inventory(
    working: pd.DataFrame,
    *,
    cluster_result: _ClusterResult,
    concept_id: str,
    available_nodes: int,
    max_sample: int,
    ranking_bin: str,
    null_permutations: int,
    seed: int,
    fallback_term: str = "",
    context_examples: dict[str, dict[str, object]] | None = None,
    geometry_selections: list[GeometryEndpointSelection] | None = None,
) -> TimelineSenseInventory:
    communities = _summarize_timeline_communities(
        working,
        cluster_result.labels,
        context_examples=context_examples,
        fallback_term=fallback_term,
    )
    change_score = _timeline_change_score(
        working,
        cluster_result.labels,
        ranking_bin=ranking_bin,
        null_permutations=null_permutations,
        seed=seed,
    )
    plot_uri, smoothing_label = _timeline_sense_plot_uri(
        working,
        cluster_result.labels,
        communities,
    )
    geometry_plot_uri, geometry_plot_caption = _geometry_pca_plot_uri(
        working,
        cluster_result.labels,
        communities,
        seed=seed,
    )
    if geometry_selections is None:
        geometry_selections = _geometry_endpoint_selections(
            working, cluster_result.labels, communities
        )
    geometry_examples = [
        GeometryEndpointExample(
            frame_label=selection.frame_label,
            color=selection.color,
            position=selection.position,
            year=selection.year,
            example=_community_examples(
                working.iloc[[selection.row_index]],
                np.asarray(working.iloc[selection.row_index]["vector"], dtype=float),
                context_examples=context_examples,
                fallback_term=fallback_term,
            )[0],
        )
        for selection in geometry_selections
    ]
    communities = [
        replace(
            community,
            plot_uri=_cluster_timeline_plot_uri(
                working,
                cluster_result.labels,
                raw_label=community.raw_label,
                label=community.label,
                color=community.color,
            ),
        )
        for community in communities
    ]
    return TimelineSenseInventory(
        concept_id=concept_id,
        sampled_nodes=len(working),
        available_nodes=available_nodes,
        max_sample=max_sample,
        bucket_label=smoothing_label,
        plot_uri=plot_uri,
        geometry_plot_uri=geometry_plot_uri,
        geometry_plot_caption=geometry_plot_caption,
        geometry_examples=geometry_examples,
        communities=communities,
        realized_mutual_k=cluster_result.realized_mutual_k,
        graph_density=cluster_result.graph_density,
        resolution=cluster_result.resolution,
        change_score=change_score,
    )


def render_timeline_sense_inventory_html(inventory: TimelineSenseInventory | None) -> str:
    if inventory is None:
        return ""
    change_score = inventory.change_score
    band = score_band(change_score.score)
    chips = [
        _metric_chip(
            "Score",
            f"{change_score.score:.4f} · {band.capitalize()}",
            "Ranking score: NMI(T;S) above the permutation null mean, times reliability. "
            "Zero when the concept is ineligible for ranking gates. Qualitative band: "
            "very low < 0.01, low < 0.05, medium < 0.15, high < 0.30, otherwise very high.",
        ),
        _metric_chip(
            "NMI(T;S)",
            f"{change_score.nmi_time_sense:.4f}",
            "Normalized mutual information between time bins and senses: how much "
            "knowing the time of an occurrence tells you about its sense. Minor senses "
            "beyond the top 10 are aggregated into an 'other' bucket.",
        ),
        _metric_chip(
            "null z",
            f"{change_score.null_z:.2f}",
            "Standard deviations above the mean score of time-shuffled permutation nulls.",
        ),
        _metric_chip(
            "reliability",
            f"{change_score.reliability:.2f}",
            "Product of coverage gates: effective documents, active time bins, "
            "sense entropy, and non-dominant mass.",
        ),
        _metric_chip(
            "H(C)",
            f"{change_score.sense_entropy:.2f}",
            "Entropy of the sense distribution in nats (C = the sense distribution); "
            "higher means senses are more balanced. Minor senses beyond the top 10 "
            "are aggregated into an 'other' bucket.",
        ),
        _metric_chip(
            "non-dominant",
            f"{change_score.non_dominant_sense_mass:.2f}",
            "Share of occurrences outside the dominant sense.",
        ),
        _metric_chip(
            "change type",
            change_score.dominant_change_type,
            "Temporal diagnostic with the largest advantage over its time-shuffle null "
            "(z >= 2), among supported senses (>= 5% of occurrences): early-late "
            "redistribution, sense emergence, or temporal concentration. When null "
            "variance is zero (including disabled permutations), the excess must exceed "
            "0.01; this fallback is descriptive, not a significance test.",
        ),
    ]
    status = (
        '<p class="inventoryStatus inventoryStatusOk">Eligible for ranking gates.</p>'
        if change_score.eligible
        else (
            '<p class="inventoryStatus inventoryStatusWarn">Ineligible for ranking gates: '
            + html_escape(", ".join(change_score.ineligibility_reasons))
            + "</p>"
        )
    )
    sampling_note = (
        f"Leiden inventory over {inventory.sampled_nodes:,} sampled occurrences "
        f"from {inventory.available_nodes:,} available "
        f"(cap {inventory.max_sample:,}, mutual k={inventory.realized_mutual_k}, "
        f"density {inventory.graph_density:.3f}, CPM resolution {inventory.resolution:g}, "
        f"{change_score.ranking_bin} bins). "
        "Sense metrics use a Laplace-smoothed (alpha = 0.5) time x sense table; "
        "senses beyond the top 10 aggregate into an 'other' bucket."
    )
    community_rows = "\n".join(
        _render_timeline_community_row(community)
        for community in inventory.communities[:MAX_DISPLAY_SENSES]
    )
    return "\n".join(
        [
            '<section class="senseInventory timelineSenseInventory">',
            "<h4>Whole-timeline sense mix</h4>",
            '<div class="senseInventoryIntro">',
            f'<p class="inventorySampling">{html_escape(sampling_note)}</p>',
            '<div class="chipGrid">',
            *chips,
            "</div>",
            status,
            "</div>",
            '<div class="timelineSensePlot">',
            (
                f'<img src="{inventory.plot_uri}" '
                f'alt="Whole-timeline sense mix for {html_escape(inventory.concept_id)}">'
            ),
            f'<p class="plotCaption">Plot smoothing: {html_escape(inventory.bucket_label)}.</p>',
            "</div>",
            '<div class="timelineSensePlot geometryPcaPlot">',
            "<h4>Context geometry</h4>",
            (
                f'<img src="{inventory.geometry_plot_uri}" '
                f'alt="PCA of contextual occurrences and yearly frame paths for '
                f'{html_escape(inventory.concept_id)}">'
            ),
            f'<p class="plotCaption">{html_escape(inventory.geometry_plot_caption)}</p>',
            "</div>",
            (
                _render_geometry_endpoint_examples(inventory.geometry_examples)
                if inventory.geometry_examples else ""
            ),
            '<div class="timelineSenseClusters">',
            community_rows or '<p class="inventoryEmpty">No communities were detected.</p>',
            "</div>",
            "</section>",
        ]
    )


def _render_geometry_endpoint_examples(examples: list[GeometryEndpointExample]) -> str:
    by_frame: dict[str, list[GeometryEndpointExample]] = {}
    for item in examples:
        by_frame.setdefault(item.frame_label, []).append(item)
    cards = []
    for frame_label, endpoints in by_frame.items():
        endpoint_rows = []
        for item in endpoints:
            language = f" · {html_escape(item.example.language)}" if item.example.language else ""
            endpoint_rows.append(
                '<div class="geometryEndpoint">'
                f'<span class="geometryEndpointTitle">{html_escape(item.position)} '
                f'· {item.year}{language}</span>'
                f'<p>{_render_example(item.example)}</p>'
                '</div>'
            )
        cards.append(
            '<div class="geometryExampleCard">'
            f'<strong><span class="communityDot" style="background: '
            f'{html_escape(endpoints[0].color)}"></span>{html_escape(frame_label)}</strong>'
            + "".join(endpoint_rows)
            + '</div>'
        )
    return "\n".join([
        '<div class="geometryExamples">',
        '<h5>Passages at the path endpoints</h5>',
        '<p class="plotCaption">Each passage is a real occurrence nearest its '
        'frame-year average in the full frame-processed embedding space.</p>',
        '<div class="geometryExamplesGrid">',
        *cards,
        '</div>',
        '</div>',
    ])


def _metric_chip(label: str, value: str, tooltip: str) -> str:
    return "\n".join(
        [
            f'<div class="chip" title="{html_escape(tooltip)}">',
            f'<span class="chipLabel">{html_escape(label)}</span>',
            f'<span class="chipValue">{html_escape(value)}</span>',
            "</div>",
        ]
    )


def timeline_sense_inventory_for_concept(
    connection: duckdb.DuckDBPyConnection,
    *,
    concept_id: str,
    max_sample: int = 50000,
    context_words: int = 10,
    ranking_bin: str = "quarter",
    null_permutations: int = 100,
    seed: int = 13,
) -> TimelineSenseInventory | None:
    """Load sampled occurrence embeddings for one concept and build its timeline inventory."""
    lemma_row = connection.execute(
        "SELECT lemma_id FROM lemmas WHERE lemma = ?",
        [concept_id],
    ).fetchone()
    if lemma_row is None:
        return None
    lemma_id = int(lemma_row[0])
    available_nodes = int(
        connection.execute(
            """
            SELECT COUNT(*)
            FROM lemma_occurrence_embeddings
            WHERE lemma_id = ?
            """,
            [lemma_id],
        ).fetchone()[0]
    )
    if available_nodes == 0:
        return None
    sample_indices = timeline_sample_indices(
        available_nodes,
        max_sample=max_sample,
        seed=seed,
    )
    sample_frame = pd.DataFrame({"idx": sample_indices})
    connection.register("_tracecc_timeline_sample_indices", sample_frame)
    try:
        frame = connection.execute(
            """
            WITH ordered AS (
                SELECT
                    row_number() OVER (
                        ORDER BY e.timestamp, e.document_id, e.occurrence_row_id
                    ) - 1
                        AS idx,
                    e.occurrence_row_id AS occurrence_id
                FROM lemma_occurrence_embeddings e
                WHERE e.lemma_id = ?
            ),
            selected AS (
                SELECT o.occurrence_id
                FROM ordered o
                JOIN _tracecc_timeline_sample_indices s USING (idx)
            )
            SELECT
                e.occurrence_row_id AS occurrence_id,
                e.document_id,
                e.timestamp,
                e.vector,
                coalesce(
                    substring(d.body, w.char_start + 1, w.char_end - w.char_start),
                    ?
                ) AS term
            FROM lemma_occurrence_embeddings e
            JOIN selected s ON s.occurrence_id = e.occurrence_row_id
            LEFT JOIN word_occurrences w
              ON w.occurrence_row_id = e.occurrence_row_id
            LEFT JOIN documents d ON d.document_id = e.document_id
            ORDER BY e.timestamp, e.document_id, e.occurrence_row_id
            """,
            [lemma_id, concept_id],
        ).fetchdf()
    finally:
        connection.unregister("_tracecc_timeline_sample_indices")
    if frame.empty:
        return None
    working = frame.copy()
    working["timestamp"] = pd.to_datetime(working["timestamp"])
    cluster_result = cluster_occurrences(
        working,
        mutual_k=DEFAULT_MUTUAL_K,
        tiny_fraction=0.02,
        seed=seed,
    )
    working["vector"] = list(cluster_result.vectors)
    preliminary_communities = _summarize_timeline_communities(
        working,
        cluster_result.labels,
        fallback_term=concept_id,
    )
    geometry_selections = _geometry_endpoint_selections(
        working, cluster_result.labels, preliminary_communities
    )
    representative_occurrence_ids = sorted(
        {
            example.occurrence_id
            for community in preliminary_communities
            for example in community.examples
            if example.occurrence_id
        }
        | {
            str(working.iloc[selection.row_index]["occurrence_id"])
            for selection in geometry_selections
        }
    )
    examples = occurrence_context_examples(
        connection,
        lemma_id=lemma_id,
        occurrence_ids=representative_occurrence_ids,
        context_words=context_words,
    )
    return _build_clustered_timeline_sense_inventory(
        working,
        cluster_result=cluster_result,
        concept_id=concept_id,
        available_nodes=available_nodes,
        max_sample=max_sample,
        ranking_bin=ranking_bin,
        null_permutations=null_permutations,
        seed=seed,
        fallback_term=concept_id,
        context_examples=examples,
        geometry_selections=geometry_selections,
    )


def timeline_sample_indices(total_count: int, *, max_sample: int, seed: int) -> list[int]:
    if max_sample <= 0:
        raise ValueError("max_sample must be positive")
    if total_count <= max_sample:
        return list(range(total_count))
    rng = np.random.default_rng(seed)
    return sorted(int(value) for value in rng.choice(total_count, size=max_sample, replace=False))


def occurrence_context_examples(
    connection: duckdb.DuckDBPyConnection,
    *,
    lemma_id: int,
    occurrence_ids: list[str],
    context_words: int,
) -> dict[str, dict[str, object]]:
    if not occurrence_ids:
        return {}
    occurrences = pd.DataFrame({"occurrence_id": sorted(set(occurrence_ids))})
    occurrences["occurrence_id"] = pd.to_numeric(occurrences["occurrence_id"])
    connection.register("_tracecc_context_occurrences", occurrences)
    try:
        rows = connection.execute(
            """
            SELECT
                o.occurrence_row_id AS occurrence_id,
                o.document_id,
                l.lemma,
                substring(d.body, o.char_start + 1, o.char_end - o.char_start) AS matched_text,
                json_extract_string(d.metadata, '$.language') AS language,
                d.body,
                o.char_start,
                o.char_end
            FROM word_occurrences o
            JOIN lemmas l USING (lemma_id)
            JOIN documents d USING (document_id)
            JOIN _tracecc_context_occurrences w
              ON w.occurrence_id = o.occurrence_row_id
            WHERE o.lemma_id = ?
            ORDER BY o.occurrence_row_id
            """,
            [lemma_id],
        ).fetchall()
    finally:
        connection.unregister("_tracecc_context_occurrences")

    examples: dict[str, dict[str, object]] = {}
    for (
        occurrence_id, document_id, lemma, matched_text,
        language, text, char_start, char_end,
    ) in rows:
        sliced = context_slice(
            str(text),
            TextSpan(int(char_start), int(char_end)),
            token_radius=context_words,
        )
        term = str(matched_text) if matched_text is not None and str(matched_text) else str(lemma)
        examples[str(occurrence_id)] = {
            "document_id": str(document_id),
            "term": term,
            "language": str(language) if language is not None else "",
            "context_text": sliced.text,
            "highlight_start": sliced.target_span.start,
            "highlight_end": sliced.target_span.end,
        }
    return examples


def occurrence_vectors(
    connection: duckdb.DuckDBPyConnection,
    *,
    concept_id: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    frame = connection.execute(
        """
        SELECT e.occurrence_row_id AS occurrence_id, e.document_id, e.timestamp,
            substring(d.body, o.char_start + 1, o.char_end - o.char_start) AS term,
            d.body AS context_text, e.vector
        FROM lemma_occurrence_embeddings e
        JOIN word_occurrences o USING (occurrence_row_id)
        JOIN lemmas l ON l.lemma_id = e.lemma_id
        JOIN documents d ON d.document_id = e.document_id
        WHERE l.lemma = ?
          AND e.timestamp >= ? AND e.timestamp < ?
        ORDER BY o.timestamp, o.occurrence_row_id
        """,
        [concept_id, start, end],
    ).fetchdf()
    if frame.empty:
        return frame
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    return frame


def target_sample_size(
    original_nodes: int,
    *,
    sample_fraction: float,
    min_sample: int,
    max_sample: int,
) -> int:
    base = max(1, original_nodes)
    target = ceil(base * sample_fraction)
    return min(max(target, min_sample), max_sample)


def sample_occurrences(
    frame: pd.DataFrame,
    *,
    sample_size: int,
    seed: int,
) -> pd.DataFrame:
    if sample_size >= len(frame):
        return frame.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(len(frame), size=sample_size, replace=False))
    return cast(pd.DataFrame, frame.iloc[indices]).reset_index(drop=True)


def cluster_occurrences(
    frame: pd.DataFrame,
    *,
    mutual_k: int,
    tiny_fraction: float,
    seed: int,
    resolution: float = DEFAULT_CPM_RESOLUTION,
) -> _ClusterResult:
    vectors = _framing_vectors(frame)
    if len(frame) <= 1:
        labels = np.zeros(len(frame), dtype=int)
        return _ClusterResult(
            labels=labels,
            raw_labels=labels,
            vectors=vectors,
            realized_mutual_k=0,
            graph_density=0.0,
            resolution=resolution,
        )

    realized_k = min(mutual_k, len(frame) - 1)
    if realized_k <= 0:
        labels = np.arange(len(frame), dtype=int)
        return _ClusterResult(
            labels=labels,
            raw_labels=labels,
            vectors=vectors,
            realized_mutual_k=0,
            graph_density=0.0,
            resolution=resolution,
        )

    _topk_values, topk_indices = _topk_similar_vectors(vectors, k=realized_k)
    edge_indices, graph_density = _build_unweighted_mutual_graph(topk_indices)

    if len(edge_indices) == 0:
        labels = np.arange(len(frame), dtype=int)
        merged = _merge_leiden_communities_average_linkage(
            vectors,
            labels,
            tiny_fraction=tiny_fraction,
        )
        return _ClusterResult(
            labels=merged,
            raw_labels=labels,
            vectors=vectors,
            realized_mutual_k=realized_k,
            graph_density=graph_density,
            resolution=resolution,
        )

    import igraph as ig
    import leidenalg

    graph = ig.Graph(n=len(frame), edges=edge_indices, directed=False)
    graph.es["weight"] = [1.0] * len(edge_indices)
    labels, selected_resolution = _consensus_leiden_membership(
        graph,
        leidenalg_module=leidenalg,
        resolution=resolution,
        seed=seed,
    )
    merged = _merge_leiden_communities_average_linkage(
        vectors,
        labels,
        tiny_fraction=tiny_fraction,
    )
    return _ClusterResult(
        labels=merged,
        raw_labels=labels,
        vectors=vectors,
        realized_mutual_k=realized_k,
        graph_density=graph_density,
        resolution=selected_resolution,
    )


def _consensus_leiden_membership(
    graph: Any,
    *,
    leidenalg_module: Any,
    resolution: float,
    seed: int,
) -> tuple[np.ndarray, float]:
    """Stabilize Leiden by learning edge weights from repeated partitions."""
    initial = _leiden_partitions(
        graph,
        leidenalg_module=leidenalg_module,
        resolution=resolution,
        seeds=range(seed, seed + LEIDEN_INITIAL_RUNS),
    )
    consensus_weights = _edge_consensus_weights(
        graph.get_edgelist(),
        initial,
        exponent=CONSENSUS_EDGE_EXPONENT,
    )
    mean_weight = float(consensus_weights.mean())
    if mean_weight <= 0.0:
        return _partition_medoid(initial), resolution

    consensus_graph = graph.copy()
    consensus_graph.es["weight"] = consensus_weights.tolist()
    consensus_resolution = resolution * mean_weight
    final = _leiden_partitions(
        consensus_graph,
        leidenalg_module=leidenalg_module,
        resolution=consensus_resolution,
        seeds=range(
            seed + LEIDEN_INITIAL_RUNS,
            seed + LEIDEN_INITIAL_RUNS + LEIDEN_CONSENSUS_RUNS,
        ),
    )
    return _partition_medoid(final), consensus_resolution


def _leiden_partitions(
    graph: Any,
    *,
    leidenalg_module: Any,
    resolution: float,
    seeds: Any,
) -> list[np.ndarray]:
    candidate_seeds = list(seeds)
    if not candidate_seeds:
        return []

    # Fully converged Leiden runs are independent for a fixed graph. The C
    # extension holds the Python GIL, so threads do not help; forkserver workers
    # reduce report latency while retaining exactly the same seeded partitions.
    from multiprocessing import current_process, get_all_start_methods, get_context

    module_name = getattr(leidenalg_module, "__name__", "")
    can_parallelize = "forkserver" in get_all_start_methods() and not current_process().daemon
    worker_count = min(LEIDEN_MAX_WORKERS, len(candidate_seeds))
    if module_name == "leidenalg" and can_parallelize and worker_count > 1:
        try:
            context = get_context("forkserver")
            with context.Pool(
                processes=worker_count,
                initializer=_initialize_leiden_worker,
                initargs=(graph, resolution),
            ) as pool:
                return pool.map(_converged_leiden_worker, candidate_seeds)
        except OSError:
            pass

    return [
        _converged_leiden_partition(
            graph,
            leidenalg_module=leidenalg_module,
            resolution=resolution,
            seed=candidate_seed,
        )
        for candidate_seed in candidate_seeds
    ]


_LEIDEN_WORKER_GRAPH: Any | None = None
_LEIDEN_WORKER_RESOLUTION = 0.0


def _initialize_leiden_worker(graph: Any, resolution: float) -> None:
    global _LEIDEN_WORKER_GRAPH, _LEIDEN_WORKER_RESOLUTION
    _LEIDEN_WORKER_GRAPH = graph
    _LEIDEN_WORKER_RESOLUTION = resolution


def _converged_leiden_worker(seed: int) -> np.ndarray:
    import leidenalg

    if _LEIDEN_WORKER_GRAPH is None:
        raise RuntimeError("Leiden worker graph was not initialized")
    return _converged_leiden_partition(
        _LEIDEN_WORKER_GRAPH,
        leidenalg_module=leidenalg,
        resolution=_LEIDEN_WORKER_RESOLUTION,
        seed=seed,
    )


def _converged_leiden_partition(
    graph: Any,
    *,
    leidenalg_module: Any,
    resolution: float,
    seed: int,
) -> np.ndarray:
    return np.asarray(
        leidenalg_module.find_partition(
            graph,
            leidenalg_module.CPMVertexPartition,
            weights=graph.es["weight"],
            resolution_parameter=resolution,
            seed=seed,
            n_iterations=-1,
        ).membership,
        dtype=int,
    )


def _edge_consensus_weights(
    edge_indices: list[tuple[int, int]],
    partitions: list[np.ndarray],
    *,
    exponent: float,
) -> np.ndarray:
    if not edge_indices:
        return np.empty(0, dtype=np.float32)
    if not partitions:
        raise ValueError("at least one partition is required")
    edges = np.asarray(edge_indices, dtype=np.int64)
    agreement = np.zeros(len(edges), dtype=np.float32)
    for partition in partitions:
        agreement += partition[edges[:, 0]] == partition[edges[:, 1]]
    agreement /= float(len(partitions))
    return np.power(agreement, exponent).astype(np.float32, copy=False)


def _partition_medoid(partitions: list[np.ndarray]) -> np.ndarray:
    if not partitions:
        raise ValueError("at least one partition is required")
    agreement = np.asarray(
        [
            [_normalized_mutual_information(left, right) for right in partitions]
            for left in partitions
        ]
    )
    return partitions[int(np.argmax(agreement.mean(axis=1)))]


def _normalized_mutual_information(left: np.ndarray, right: np.ndarray) -> float:
    if len(left) != len(right):
        raise ValueError("partition lengths differ")
    if len(left) == 0:
        return 1.0
    _left_values, left_inverse = np.unique(left, return_inverse=True)
    _right_values, right_inverse = np.unique(right, return_inverse=True)
    contingency = np.zeros(
        (int(left_inverse.max()) + 1, int(right_inverse.max()) + 1),
        dtype=float,
    )
    np.add.at(contingency, (left_inverse, right_inverse), 1.0)
    joint = contingency / float(len(left))
    left_mass = joint.sum(axis=1)
    right_mass = joint.sum(axis=0)
    nonzero = joint > 0.0
    expected = left_mass[:, None] * right_mass[None, :]
    mutual_information = float(np.sum(joint[nonzero] * np.log(joint[nonzero] / expected[nonzero])))
    positive_left = left_mass[left_mass > 0.0]
    left_entropy = float(-np.sum(positive_left * np.log(positive_left)))
    right_entropy = float(
        -np.sum(right_mass[right_mass > 0.0] * np.log(right_mass[right_mass > 0.0]))
    )
    denominator = left_entropy + right_entropy
    return 1.0 if denominator <= 0.0 else (2.0 * mutual_information) / denominator


def _framing_vectors(frame: pd.DataFrame) -> np.ndarray:
    """Remove target-form geometry and mildly whiten vectors for frame clustering."""
    if "term" not in frame.columns:
        raise ValueError("frame clustering requires a term column")
    if frame.empty:
        return np.empty((0, 0), dtype=np.float32)

    vectors = np.vstack([np.asarray(vector, dtype=np.float32) for vector in frame["vector"]])
    vectors = normalize_rows(vectors)
    vectors -= vectors.mean(axis=0, keepdims=True)

    forms = frame["term"].fillna("").astype(str).str.casefold().to_numpy()
    _unique_forms, inverse, counts = np.unique(
        forms,
        return_inverse=True,
        return_counts=True,
    )
    for group_index in np.flatnonzero(counts >= FORM_CENTERING_MIN_COUNT):
        group_mask = inverse == group_index
        vectors[group_mask] -= vectors[group_mask].mean(axis=0, keepdims=True)

    # Rare forms retain a small residual mean, so restore a common origin before
    # estimating the covariance that defines the whitening transform.
    vectors -= vectors.mean(axis=0, keepdims=True)
    if len(vectors) <= 1:
        return normalize_rows(vectors).astype(np.float32, copy=False)

    covariance = (vectors.T @ vectors) / float(len(vectors) - 1)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    if len(eigenvalues) == 0 or float(eigenvalues[0]) <= 0.0:
        return normalize_rows(vectors).astype(np.float32, copy=False)

    active = eigenvalues > (eigenvalues[0] * WHITENING_EIGENVALUE_RELATIVE_FLOOR)
    active_values = eigenvalues[active]
    active_vectors = eigenvectors[:, active]
    scores = vectors @ active_vectors
    whitened = (scores * np.power(active_values, -PARTIAL_WHITENING_POWER)) @ active_vectors.T
    return normalize_rows(whitened).astype(np.float32, copy=False)


def _topk_similar_vectors(vectors: np.ndarray, *, k: int) -> tuple[Any, Any]:
    import torch

    node_count = int(vectors.shape[0])
    if node_count <= 4000:
        t_vecs = torch.from_numpy(vectors)
        similarity = t_vecs @ t_vecs.T
        similarity.fill_diagonal_(float("-inf"))
        return similarity.topk(k, dim=1)

    from usearch.index import Index

    query_count = min(node_count, (2 * k) + 1)
    index = Index(
        ndim=int(vectors.shape[1]),
        metric="cos",
        dtype="bf16",
        connectivity=32,
        expansion_add=64,
        expansion_search=max(64, 2 * k),
    )
    keys = np.arange(node_count, dtype=np.uint64)
    index.add(keys, vectors.astype(np.float32, copy=False), threads=1)
    matches = index.search(
        vectors.astype(np.float32, copy=False),
        count=query_count,
        exact=False,
        threads=1,
    )
    match_keys = matches.keys.astype(np.int64, copy=False)
    match_distances = matches.distances.astype(np.float32, copy=False)
    keep = match_keys != np.arange(node_count, dtype=np.int64)[:, None]
    keep_rank = np.cumsum(keep, axis=1)
    selected = keep & (keep_rank <= k)
    selected_counts = selected.sum(axis=1)
    if np.any(selected_counts < k):
        min_count = int(selected_counts.min(initial=0))
        raise RuntimeError(f"USEARCH returned {min_count} non-self neighbors for k={k}")
    top_indices = match_keys[selected].reshape(node_count, k)
    top_values = 1.0 - match_distances[selected].reshape(node_count, k)
    return torch.from_numpy(top_values), torch.from_numpy(top_indices)


def _build_unweighted_mutual_graph(
    topk_indices: Any,
) -> tuple[list[tuple[int, int]], float]:
    from scipy import sparse

    indices = _as_numpy_array(topk_indices).astype(np.int64, copy=False)
    node_count, k = indices.shape
    rows = np.repeat(np.arange(node_count, dtype=np.int64), k)
    directed = sparse.csr_matrix(
        (np.ones(node_count * k, dtype=np.int8), (rows, indices.reshape(-1))),
        shape=(node_count, node_count),
    )
    mutual = sparse.triu(directed.multiply(directed.T), k=1).tocoo()
    edges = list(
        zip(
            mutual.row.astype(np.int64, copy=False).tolist(),
            mutual.col.astype(np.int64, copy=False).tolist(),
            strict=True,
        )
    )
    density = (2.0 * len(edges)) / float(node_count * max(node_count - 1, 1))
    return edges, density


def _as_numpy_array(values: Any) -> np.ndarray:
    if hasattr(values, "detach"):
        values = values.detach()
    if hasattr(values, "cpu"):
        values = values.cpu()
    if hasattr(values, "numpy"):
        return cast(np.ndarray, values.numpy())
    return np.asarray(values)


def _merge_leiden_communities_average_linkage(
    vectors: np.ndarray,
    labels: np.ndarray,
    *,
    tiny_fraction: float,
) -> np.ndarray:
    """Merge Leiden microcommunities without combining two supported cores."""
    if len(labels) == 0:
        return labels
    threshold = max(3, ceil(len(labels) * tiny_fraction))
    unique_labels, counts = np.unique(labels, return_counts=True)
    if len(unique_labels) <= 1:
        return np.zeros(len(labels), dtype=int)

    member_indices = {int(label): np.flatnonzero(labels == label) for label in unique_labels}
    count_by_label = {
        int(label): int(count) for label, count in zip(unique_labels, counts, strict=True)
    }
    # Numeric Leiden labels are arbitrary. Ordering by the first occurrence makes
    # linkage tie-breaking and final labels invariant to a relabelled partition.
    ordered_labels = sorted(
        (int(label) for label in unique_labels),
        key=lambda label: int(member_indices[label][0]),
    )
    supported = {
        index for index, label in enumerate(ordered_labels) if count_by_label[label] >= threshold
    }
    if not supported:
        largest_size = int(counts.max())
        fallback_label = min(
            (label for label in ordered_labels if count_by_label[label] == largest_size),
            key=lambda label: int(member_indices[label][0]),
        )
        supported = {ordered_labels.index(fallback_label)}

    centroids = np.vstack(
        [_community_centroid(vectors[member_indices[label]]) for label in ordered_labels]
    )
    similarities = np.clip(centroids @ centroids.T, -1.0, 1.0)
    distances = 1.0 - similarities
    np.fill_diagonal(distances, 0.0)

    from scipy.cluster.hierarchy import linkage
    from scipy.spatial.distance import squareform

    hierarchy = linkage(
        squareform(distances, checks=False),
        method="average",
    )
    community_count = len(ordered_labels)
    members: dict[int, list[int]] = {index: [index] for index in range(community_count)}
    contains_supported = np.zeros((2 * community_count) - 1, dtype=bool)
    contains_supported[list(supported)] = True
    active = set(range(community_count))
    for step, merge in enumerate(hierarchy):
        left, right = int(merge[0]), int(merge[1])
        if contains_supported[left] and contains_supported[right]:
            break
        merged = community_count + step
        members[merged] = members.pop(left) + members.pop(right)
        contains_supported[merged] = contains_supported[left] or contains_supported[right]
        active.remove(left)
        active.remove(right)
        active.add(merged)

    # The first prohibited core-to-core merge can precede every merge involving
    # a distant fragment. Attach those remaining fragments by average linkage
    # to the active groups that contain a supported core.
    core_nodes = sorted(
        (node for node in active if contains_supported[node]),
        key=lambda node: min(members[node]),
    )
    residual_nodes = sorted(
        (node for node in active if not contains_supported[node]),
        key=lambda node: min(members[node]),
    )
    core_members = {node: tuple(members[node]) for node in core_nodes}
    for node in residual_nodes:
        nearest_core = min(
            core_nodes,
            key=lambda core: (
                float(distances[np.ix_(members[node], core_members[core])].mean()),
                min(core_members[core]),
            ),
        )
        members[nearest_core].extend(members.pop(node))
        active.remove(node)

    groups = sorted(
        (members[node] for node in active),
        key=lambda group: min(
            int(member_indices[ordered_labels[community_index]][0]) for community_index in group
        ),
    )
    result = np.empty(len(labels), dtype=int)
    for final_label, group in enumerate(groups):
        occurrence_indices = np.concatenate(
            [member_indices[ordered_labels[community_index]] for community_index in group]
        )
        result[occurrence_indices] = final_label
    return result


def summarize_joint_communities(
    frame: pd.DataFrame,
    labels: np.ndarray,
    *,
    baseline_total: int,
    current_total: int,
) -> list[CommunitySummary]:
    vector_matrix = np.vstack([np.asarray(vector, dtype=float) for vector in frame["vector"]])
    sides = frame["side"].values
    baseline_mask_global = sides == "baseline"
    current_mask_global = sides == "current"

    communities: list[dict[str, Any]] = []
    ordered_labels = sorted(
        np.unique(labels),
        key=lambda value: (-int((labels == value).sum()), int(value)),
    )
    for label in ordered_labels:
        member_mask = labels == label
        baseline_member_mask = member_mask & baseline_mask_global
        current_member_mask = member_mask & current_mask_global

        baseline_members = cast(pd.DataFrame, frame[baseline_member_mask]).reset_index(drop=True)
        current_members = cast(pd.DataFrame, frame[current_member_mask]).reset_index(drop=True)

        centroid = _community_centroid(vector_matrix[member_mask])

        baseline_size = int(baseline_member_mask.sum())
        current_size = int(current_member_mask.sum())
        baseline_share = baseline_size / baseline_total if baseline_total > 0 else 0.0
        current_share = current_size / current_total if current_total > 0 else 0.0

        communities.append(
            {
                "baseline_size": baseline_size,
                "current_size": current_size,
                "baseline_share": baseline_share,
                "current_share": current_share,
                "centroid": centroid,
                "baseline_examples": _community_examples(baseline_members, centroid),
                "current_examples": _community_examples(current_members, centroid),
            }
        )

    displayed = _filter_display_communities(communities)
    return [
        CommunitySummary(
            label=f"S{index}",
            baseline_size=int(item["baseline_size"]),
            current_size=int(item["current_size"]),
            baseline_share=float(item["baseline_share"]),
            current_share=float(item["current_share"]),
            centroid=cast(np.ndarray, item["centroid"]),
            baseline_examples=cast(list[CommunityExample], item["baseline_examples"]),
            current_examples=cast(list[CommunityExample], item["current_examples"]),
        )
        for index, item in enumerate(displayed, start=1)
    ]


def _filter_display_communities(communities: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not communities:
        return []
    left_sizes = [int(item["baseline_size"]) for item in communities]
    right_sizes = [int(item["current_size"]) for item in communities]
    threshold = min(
        MAX_DISPLAY_COMMUNITY_THRESHOLD,
        max(left_sizes, default=0),
        max(right_sizes, default=0),
    )
    qualifying = [
        item
        for item in communities
        if int(item["baseline_size"]) >= threshold or int(item["current_size"]) >= threshold
    ]
    displayed = qualifying if qualifying else communities
    ordered = sorted(
        displayed,
        key=lambda item: (
            -int(item["current_size"]),
            -int(item["baseline_size"]),
        ),
    )
    return ordered[:MAX_DISPLAY_SENSES]


def _summarize_timeline_communities(
    frame: pd.DataFrame,
    labels: np.ndarray,
    *,
    context_examples: dict[str, dict[str, object]] | None = None,
    fallback_term: str = "",
) -> list[TimelineCommunitySummary]:
    if frame.empty:
        return []
    vectors = np.vstack([np.asarray(vector, dtype=float) for vector in frame["vector"]])
    total = len(frame)
    summaries: list[TimelineCommunitySummary] = []
    for index, label in enumerate(
        sorted(np.unique(labels), key=lambda value: (-int((labels == value).sum()), int(value))),
        start=1,
    ):
        if index > MAX_DISPLAY_SENSES:
            break
        member_mask = labels == label
        members = cast(pd.DataFrame, frame[member_mask]).reset_index(drop=True)
        centroid = _community_centroid(vectors[member_mask])
        size = int(member_mask.sum())
        summaries.append(
            TimelineCommunitySummary(
                label=f"S{index}",
                raw_label=int(label),
                size=size,
                share=size / float(total) if total else 0.0,
                color=TIMELINE_CLUSTER_PALETTE[(index - 1) % len(TIMELINE_CLUSTER_PALETTE)],
                plot_uri="",
                examples=_community_examples(
                    members,
                    centroid,
                    context_examples=context_examples,
                    fallback_term=fallback_term,
                ),
            )
        )
    return summaries


def _timeline_change_score(
    frame: pd.DataFrame,
    labels: np.ndarray,
    *,
    ranking_bin: str,
    null_permutations: int,
    seed: int,
) -> TimelineChangeScore:
    ranking_bin = _normalize_ranking_bin(ranking_bin)
    if frame.empty or len(labels) == 0:
        return TimelineChangeScore(
            score=0.0,
            nmi_time_sense=0.0,
            null_mean=0.0,
            null_z=0.0,
            ranking_bin=ranking_bin,
            eligible=False,
            ineligibility_reasons=("insufficient data",),
            reliability=0.0,
            effective_docs=0.0,
            active_time_bins=0,
            sense_entropy=0.0,
            non_dominant_sense_mass=0.0,
            supported_clusters=0,
            early_late_jsd=0.0,
            max_emergence=0.0,
            max_cluster_concentration=0.0,
            dominant_change_type="insufficient data",
        )

    working = frame.copy()
    working["timestamp"] = pd.to_datetime(working["timestamp"])
    weights = _occurrence_sense_weights(working)
    binned = _timeline_score_bins(working["timestamp"], ranking_bin=ranking_bin)
    score_labels = _score_cluster_labels(labels)
    counts = _weighted_time_cluster_counts(
        time_bins=binned,
        cluster_labels=score_labels,
        weights=weights,
    )
    nmi = _normalized_time_sense_mi(counts)
    early_late_jsd = _early_late_jsd(counts)
    max_emergence = _max_emergence(counts)
    max_concentration = _max_cluster_concentration(counts)
    null = _timeline_null_stats(
        time_bins=binned,
        cluster_labels=score_labels,
        weights=weights,
        null_permutations=null_permutations,
        seed=seed,
    )
    null_mean = null.nmi_mean
    null_z = (nmi - null_mean) / null.nmi_std if null.nmi_std > 0.0 else 0.0
    active_bins = int((counts.sum(axis=1) > 0).sum())
    effective_docs = _effective_sample_size(weights)
    sense_entropy, non_dominant_mass, supported_clusters = _cluster_support_metrics(
        cluster_labels=score_labels,
        weights=weights,
    )
    ineligibility_reasons = _ranking_ineligibility_reasons(
        effective_docs=effective_docs,
        active_bins=active_bins,
        sense_entropy=sense_entropy,
        non_dominant_mass=non_dominant_mass,
        supported_clusters=supported_clusters,
    )
    eligible = not ineligibility_reasons
    reliability = _timeline_reliability(
        effective_docs=effective_docs,
        active_bins=active_bins,
        sense_entropy=sense_entropy,
        non_dominant_mass=non_dominant_mass,
    )
    adjusted = max(0.0, nmi - null_mean)
    return TimelineChangeScore(
        score=float(reliability * adjusted) if eligible else 0.0,
        nmi_time_sense=float(nmi),
        null_mean=float(null_mean),
        null_z=float(null_z),
        ranking_bin=ranking_bin,
        eligible=eligible,
        ineligibility_reasons=ineligibility_reasons,
        reliability=float(reliability),
        effective_docs=float(effective_docs),
        active_time_bins=active_bins,
        sense_entropy=float(sense_entropy),
        non_dominant_sense_mass=float(non_dominant_mass),
        supported_clusters=supported_clusters,
        early_late_jsd=float(early_late_jsd),
        max_emergence=float(max_emergence),
        max_cluster_concentration=float(max_concentration),
        dominant_change_type=_dominant_change_type(
            early_late_jsd=early_late_jsd,
            max_emergence=max_emergence,
            max_cluster_concentration=max_concentration,
            null=null,
        ),
    )


def _occurrence_sense_weights(frame: pd.DataFrame) -> np.ndarray:
    return np.ones(len(frame), dtype=float)


def _normalize_ranking_bin(ranking_bin: str) -> str:
    normalized = ranking_bin.strip().lower()
    aliases = {
        "m": "month",
        "monthly": "month",
        "q": "quarter",
        "quarterly": "quarter",
        "y": "year",
        "annual": "year",
        "yearly": "year",
    }
    normalized = aliases.get(normalized, normalized)
    if normalized not in {"month", "quarter", "year"}:
        raise ValueError("ranking_bin must be one of: month, quarter, year")
    return normalized


def _timeline_score_bins(timestamps: pd.Series, *, ranking_bin: str) -> np.ndarray:
    values = pd.to_datetime(timestamps)
    if values.empty:
        return np.asarray([], dtype=object)
    ranking_bin = _normalize_ranking_bin(ranking_bin)
    if ranking_bin == "month":
        periods = values.dt.to_period("M")
    elif ranking_bin == "quarter":
        periods = values.dt.to_period("Q")
    else:
        periods = values.dt.to_period("Y")
    return periods.astype(str).to_numpy(dtype=object)


def _score_cluster_labels(labels: np.ndarray) -> np.ndarray:
    if len(labels) == 0:
        return labels
    ordered = sorted(
        np.unique(labels),
        key=lambda value: (-int((labels == value).sum()), int(value)),
    )
    keep = {int(label) for label in ordered[:MAX_DISPLAY_SENSES]}
    return np.asarray([int(label) if int(label) in keep else -1 for label in labels], dtype=int)


def _weighted_time_cluster_counts(
    *,
    time_bins: np.ndarray,
    cluster_labels: np.ndarray,
    weights: np.ndarray,
    alpha: float = 0.5,
) -> np.ndarray:
    if len(time_bins) == 0 or len(cluster_labels) == 0:
        return np.zeros((0, 0), dtype=float)
    unique_times = {value: index for index, value in enumerate(sorted(set(time_bins)))}
    unique_clusters = {
        value: index
        for index, value in enumerate(sorted(set(int(label) for label in cluster_labels)))
    }
    counts = np.full((len(unique_times), len(unique_clusters)), alpha, dtype=float)
    for time_bin, cluster_label, weight in zip(time_bins, cluster_labels, weights, strict=True):
        counts[unique_times[time_bin], unique_clusters[int(cluster_label)]] += float(weight)
    return counts


def _normalized_time_sense_mi(counts: np.ndarray) -> float:
    total = float(counts.sum())
    if total <= 0.0 or counts.shape[0] <= 1 or counts.shape[1] <= 1:
        return 0.0
    probabilities = counts / total
    p_time = probabilities.sum(axis=1)
    p_cluster = probabilities.sum(axis=0)
    expected = np.outer(p_time, p_cluster)
    positive = probabilities > 0.0
    mutual_information = float(
        np.sum(probabilities[positive] * np.log(probabilities[positive] / expected[positive]))
    )
    cluster_positive = p_cluster > 0.0
    cluster_entropy = float(
        -np.sum(p_cluster[cluster_positive] * np.log(p_cluster[cluster_positive]))
    )
    if cluster_entropy <= 0.0:
        return 0.0
    return float(np.clip(mutual_information / cluster_entropy, 0.0, 1.0))


def _timeline_null_stats(
    *,
    time_bins: np.ndarray,
    cluster_labels: np.ndarray,
    weights: np.ndarray,
    null_permutations: int,
    seed: int,
) -> _TimelineNullDiagnostics:
    if null_permutations <= 0 or len(cluster_labels) <= 1:
        return _TimelineNullDiagnostics(
            nmi_mean=0.0,
            nmi_std=0.0,
            jsd_mean=0.0,
            jsd_std=0.0,
            emergence_mean=0.0,
            emergence_std=0.0,
            concentration_mean=0.0,
            concentration_std=0.0,
        )
    rng = np.random.default_rng(seed + 1009)
    nmi_scores = np.empty(null_permutations, dtype=float)
    jsd_scores = np.empty(null_permutations, dtype=float)
    emergence_scores = np.empty(null_permutations, dtype=float)
    concentration_scores = np.empty(null_permutations, dtype=float)
    for index in range(null_permutations):
        shuffled = np.asarray(cluster_labels).copy()
        rng.shuffle(shuffled)
        null_counts = _weighted_time_cluster_counts(
            time_bins=time_bins,
            cluster_labels=shuffled,
            weights=weights,
        )
        nmi_scores[index] = _normalized_time_sense_mi(null_counts)
        jsd_scores[index] = _early_late_jsd(null_counts)
        emergence_scores[index] = _max_emergence(null_counts)
        concentration_scores[index] = _max_cluster_concentration(null_counts)

    def mean_std(values: np.ndarray) -> tuple[float, float]:
        mean = float(values.mean())
        std = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        return mean, std

    nmi_mean, nmi_std = mean_std(nmi_scores)
    jsd_mean, jsd_std = mean_std(jsd_scores)
    emergence_mean, emergence_std = mean_std(emergence_scores)
    concentration_mean, concentration_std = mean_std(concentration_scores)
    return _TimelineNullDiagnostics(
        nmi_mean=nmi_mean,
        nmi_std=nmi_std,
        jsd_mean=jsd_mean,
        jsd_std=jsd_std,
        emergence_mean=emergence_mean,
        emergence_std=emergence_std,
        concentration_mean=concentration_mean,
        concentration_std=concentration_std,
    )


def _effective_sample_size(weights: np.ndarray) -> float:
    total = float(weights.sum())
    squared = float(np.square(weights).sum())
    if squared <= 0.0:
        return 0.0
    return (total * total) / squared


def _cluster_support_metrics(
    *,
    cluster_labels: np.ndarray,
    weights: np.ndarray,
) -> tuple[float, float, int]:
    if len(cluster_labels) == 0 or len(weights) == 0:
        return 0.0, 0.0, 0
    frame = pd.DataFrame({"cluster": cluster_labels, "weight": weights})
    masses = frame.groupby("cluster")["weight"].sum().to_numpy(dtype=float)
    distribution = _distribution(masses)
    if len(distribution) == 0:
        return 0.0, 0.0, 0
    sense_entropy = _entropy(distribution)
    non_dominant_mass = 1.0 - float(distribution.max())
    supported_clusters = int((distribution >= MIN_RANKING_CLUSTER_MASS).sum())
    return sense_entropy, non_dominant_mass, supported_clusters


def _ranking_ineligibility_reasons(
    *,
    effective_docs: float,
    active_bins: int,
    sense_entropy: float,
    non_dominant_mass: float,
    supported_clusters: int,
) -> tuple[str, ...]:
    reasons: list[str] = []
    if effective_docs < MIN_RANKING_EFFECTIVE_DOCS:
        reasons.append(f"effective sample size < {MIN_RANKING_EFFECTIVE_DOCS:.0f}")
    if active_bins < MIN_RANKING_ACTIVE_BINS:
        reasons.append(f"active bins < {MIN_RANKING_ACTIVE_BINS}")
    if sense_entropy < MIN_RANKING_SENSE_ENTROPY:
        reasons.append(f"sense entropy < {MIN_RANKING_SENSE_ENTROPY:.2f}")
    if non_dominant_mass < MIN_RANKING_NON_DOMINANT_MASS:
        reasons.append(f"non-dominant mass < {MIN_RANKING_NON_DOMINANT_MASS:.2f}")
    if supported_clusters < MIN_RANKING_SUPPORTED_CLUSTERS:
        reasons.append(
            f"senses with >= {MIN_RANKING_CLUSTER_MASS:.0%} of occurrences < "
            f"{MIN_RANKING_SUPPORTED_CLUSTERS}"
        )
    return tuple(reasons)


def _timeline_reliability(
    *,
    effective_docs: float,
    active_bins: int,
    sense_entropy: float,
    non_dominant_mass: float,
) -> float:
    return float(
        min(1.0, effective_docs / 1000.0)
        * min(1.0, active_bins / 8.0)
        * min(1.0, sense_entropy / 0.70)
        * min(1.0, non_dominant_mass / 0.25)
    )


def _early_late_split(active: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split chronologically sorted rows so each side holds about half the mass."""
    row_mass = active.sum(axis=1).astype(float)
    total = float(row_mass.sum())
    cumulative = np.cumsum(row_mass)
    split = int(np.searchsorted(cumulative, total / 2.0, side="left")) + 1
    split = max(1, min(split, active.shape[0] - 1))
    return active[:split].sum(axis=0), active[split:].sum(axis=0)


def _early_late_jsd(counts: np.ndarray) -> float:
    active = counts[counts.sum(axis=1) > 0]
    if active.shape[0] < 2:
        return 0.0
    early, late = _early_late_split(active)
    return _jensen_shannon_divergence(_distribution(early), _distribution(late))


def _max_emergence(counts: np.ndarray) -> float:
    active = counts[counts.sum(axis=1) > 0]
    if active.shape[0] < 2:
        return 0.0
    early, late = _early_late_split(active)
    late_distribution = _distribution(late)
    if late_distribution.size == 0:
        return 0.0
    return float(np.max(late_distribution - _distribution(early)))


def _max_cluster_concentration(counts: np.ndarray) -> float:
    total = float(counts.sum())
    if total <= 0.0 or counts.shape[0] <= 1:
        return 0.0
    p_time = counts.sum(axis=1) / total
    time_entropy = _entropy(p_time)
    if time_entropy <= 0.0:
        return 0.0
    support_mass = MIN_RANKING_CLUSTER_MASS * total
    cluster_totals = counts.sum(axis=0)
    concentrations = []
    for index, cluster_total in enumerate(cluster_totals):
        if cluster_total < support_mass:
            continue
        time_given_cluster = counts[:, index] / cluster_total
        concentrations.append(1.0 - (_entropy(time_given_cluster) / time_entropy))
    return float(max(0.0, max(concentrations, default=0.0)))


def _jensen_shannon_divergence(left: np.ndarray, right: np.ndarray) -> float:
    middle = 0.5 * (left + right)
    return 0.5 * _kl_divergence(left, middle) + 0.5 * _kl_divergence(right, middle)


def _kl_divergence(left: np.ndarray, right: np.ndarray) -> float:
    positive = (left > 0.0) & (right > 0.0)
    if not positive.any():
        return 0.0
    return float(np.sum(left[positive] * np.log(left[positive] / right[positive])))


def _distribution(values: np.ndarray) -> np.ndarray:
    total = float(values.sum())
    if total <= 0.0:
        return np.zeros_like(values, dtype=float)
    return values.astype(float) / total


def _entropy(probabilities: np.ndarray) -> float:
    positive = probabilities > 0.0
    if not positive.any():
        return 0.0
    return float(-np.sum(probabilities[positive] * np.log(probabilities[positive])))


def _diagnostic_z(value: float, mean: float, std: float) -> float:
    if std > 0.0:
        return (value - mean) / std
    return float("inf") if value - mean > MIN_DIAGNOSTIC_EFFECT else 0.0


def _dominant_change_type(
    *,
    early_late_jsd: float,
    max_emergence: float,
    max_cluster_concentration: float,
    null: _TimelineNullDiagnostics,
) -> str:
    diagnostics = [
        ("early-late redistribution", early_late_jsd, null.jsd_mean, null.jsd_std),
        ("sense emergence", max_emergence, null.emergence_mean, null.emergence_std),
        (
            "temporal concentration",
            max_cluster_concentration,
            null.concentration_mean,
            null.concentration_std,
        ),
    ]
    scored = [
        (_diagnostic_z(value, mean, std), value - mean, label)
        for label, value, mean, std in diagnostics
    ]
    best_z, _, best_label = max(scored, key=lambda item: (item[0], item[1]))
    return best_label if best_z >= MIN_DIAGNOSTIC_Z else "weak temporal dependence"


def score_band(score: float) -> str:
    """Qualitative strength of the ranking score on its [0, 1] scale."""
    if score < SCORE_BAND_VERY_LOW:
        return "very low"
    if score < SCORE_BAND_LOW:
        return "low"
    if score < SCORE_BAND_MEDIUM:
        return "medium"
    if score < SCORE_BAND_HIGH:
        return "high"
    return "very high"


def _geometry_endpoint_selections(
    frame: pd.DataFrame,
    labels: np.ndarray,
    communities: list[TimelineCommunitySummary],
) -> list[GeometryEndpointSelection]:
    """Find the real occurrence nearest each plotted path endpoint in full vector space."""
    if frame.empty:
        return []
    years = pd.to_datetime(frame["timestamp"]).dt.year.to_numpy(dtype=int)
    counts = pd.Series(years).value_counts()
    eligible_years = sorted(
        int(year) for year, count in counts.items()
        if count >= GEOMETRY_MIN_YEAR_OCCURRENCES
    )
    if not eligible_years:
        return []
    vectors = np.vstack([np.asarray(vector, dtype=np.float64) for vector in frame["vector"]])
    year_document_count = pd.DataFrame({"year": years, "document_id": frame["document_id"]})
    document_multiplicity = year_document_count.groupby(["year", "document_id"])[
        "document_id"
    ].transform("size").to_numpy(dtype=float)
    weights = 1.0 / document_multiplicity
    selections: list[GeometryEndpointSelection] = []
    for community in communities:
        supported_years = [
            year for year in eligible_years
            if np.count_nonzero((years == year) & (labels == community.raw_label))
            >= GEOMETRY_MIN_FRAME_YEAR_OCCURRENCES
        ]
        if not supported_years:
            continue
        endpoint_years = [("First", supported_years[0])]
        if len(supported_years) > 1:
            endpoint_years.append(("Last", supported_years[-1]))
        for position, year in endpoint_years:
            indices = np.flatnonzero((years == year) & (labels == community.raw_label))
            centroid = np.average(vectors[indices], axis=0, weights=weights[indices])
            distances = np.sum(np.square(vectors[indices] - centroid), axis=1)
            selected_index = int(indices[int(np.argmin(distances))])
            selections.append(
                GeometryEndpointSelection(
                    frame_label=community.label,
                    color=community.color,
                    position=position,
                    year=year,
                    row_index=selected_index,
                )
            )
    return selections


def _draw_temporal_centroid_path(
    axis: Any,
    points: np.ndarray,
    *,
    color: Any,
    label: str,
) -> None:
    """Draw chronological points from light to dark with arrows at both ends."""
    from matplotlib.colors import to_rgb

    base = np.asarray(to_rgb(color), dtype=float)
    light = 0.68 * np.ones(3) + 0.32 * base
    dark = 0.72 * base
    if len(points) == 1:
        axis.scatter(points[0, 0], points[0, 1], color=dark, s=31,
                     edgecolors="black", linewidths=0.7, zorder=4)
        axis.text(points[0, 0], points[0, 1], label, color=dark, fontsize=8)
        return
    shades = np.stack([
        (1.0 - fraction) * light + fraction * dark
        for fraction in np.linspace(0.0, 1.0, len(points))
    ])
    for index in range(len(points) - 1):
        shade = (shades[index] + shades[index + 1]) / 2
        start, end = points[index], points[index + 1]
        if index == 0 or index == len(points) - 2:
            axis.annotate(
                "", xy=end, xytext=start,
                arrowprops={
                    "arrowstyle": "-|>", "color": shade, "lw": 1.5,
                    "mutation_scale": 10, "shrinkA": 2, "shrinkB": 2,
                },
            )
        else:
            axis.plot([start[0], end[0]], [start[1], end[1]],
                      color=shade, linewidth=1.35, zorder=2)
    if len(points) > 2:
        axis.scatter(points[1:-1, 0], points[1:-1, 1],
                     c=shades[1:-1], s=13, linewidths=0, zorder=3)
    axis.scatter(points[[0, -1], 0], points[[0, -1], 1],
                 c=shades[[0, -1]], s=31, edgecolors="black",
                 linewidths=0.7, zorder=4)
    axis.text(points[-1, 0], points[-1, 1], label, color=dark, fontsize=8)


def _geometry_pca_plot_uri(
    frame: pd.DataFrame,
    labels: np.ndarray,
    communities: list[TimelineCommunitySummary],
    *,
    seed: int,
) -> tuple[str, str]:
    """Show frame locations and annual paths in one fixed PCA projection."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    vectors = np.vstack([np.asarray(vector, dtype=np.float64) for vector in frame["vector"]])
    years = pd.to_datetime(frame["timestamp"]).dt.year.to_numpy(dtype=int)
    counts = pd.Series(years).value_counts()
    eligible_years = sorted(
        int(year) for year, count in counts.items()
        if count >= GEOMETRY_MIN_YEAR_OCCURRENCES
    )
    rng = np.random.default_rng(seed)
    if eligible_years:
        per_year = min(GEOMETRY_MAX_PCA_PER_YEAR, max(1, 6000 // len(eligible_years)))
        sample = np.sort(np.concatenate([
            rng.choice(np.flatnonzero(years == year), size=per_year, replace=False)
            for year in eligible_years
        ]))
        sample_note = (
            f"{per_year} occurrences per year with at least "
            f"{GEOMETRY_MIN_YEAR_OCCURRENCES}, seed {seed}"
        )
    else:
        sample = np.sort(rng.choice(len(frame), size=min(len(frame), 6000), replace=False))
        sample_note = f"up to 6,000 occurrences, seed {seed}"

    fit = vectors[sample]
    center = fit.mean(axis=0)
    _, singular_values, components = np.linalg.svd(fit - center, full_matrices=False)
    coordinates = (vectors - center) @ components[:2].T
    if coordinates.shape[1] == 1:
        coordinates = np.column_stack([coordinates[:, 0], np.zeros(len(frame))])
    explained = (
        float(np.square(singular_values[:2]).sum() / np.square(singular_values).sum())
        if np.square(singular_values).sum() > 0
        else 0.0
    )

    year_document_count = pd.DataFrame({"year": years, "document_id": frame["document_id"]})
    document_multiplicity = year_document_count.groupby(["year", "document_id"])[
        "document_id"
    ].transform("size").to_numpy(dtype=float)
    weights = 1.0 / document_multiplicity
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), constrained_layout=True)
    display_labels = {community.raw_label for community in communities}
    unshown = sample[~np.isin(labels[sample], list(display_labels))]
    if len(unshown):
        axes[0].scatter(coordinates[unshown, 0], coordinates[unshown, 1],
                        s=5, alpha=0.18, color="#94a3b8", label="Other")
    for community in communities:
        member_sample = sample[labels[sample] == community.raw_label]
        if len(member_sample):
            axes[0].scatter(
                coordinates[member_sample, 0], coordinates[member_sample, 1],
                s=5, alpha=0.28, color=community.color, label=community.label,
            )
        path = []
        for year in eligible_years:
            indices = np.flatnonzero((years == year) & (labels == community.raw_label))
            if len(indices) < GEOMETRY_MIN_FRAME_YEAR_OCCURRENCES:
                continue
            point = np.average(coordinates[indices, :2], axis=0, weights=weights[indices])
            path.append(point)
        if path:
            points = np.stack(path)
            _draw_temporal_centroid_path(
                axes[1], points, color=community.color, label=community.label
            )
    axes[0].set_title("Time-balanced occurrence sample" if eligible_years else "Occurrence sample")
    axes[1].set_title("Annual frame centroids; earlier light, later dark")
    for axis in axes:
        axis.set_xlabel("PC1")
        axis.set_ylabel("PC2")
        axis.grid(alpha=0.15)
    if communities:
        axes[0].legend(ncol=2, fontsize=8, markerscale=3)
    fig.savefig(buffer := BytesIO(), format="png", dpi=140)
    plt.close(fig)
    caption = (
        f"First two PCs explain {explained:.1%} of variation in the PCA fit sample "
        f"({sample_note}). Points are occurrences; paths join yearly frame centroids "
        "in chronological order. Black outlines mark the first and last points; "
        "arrows show the first and last steps. Each document contributes total weight "
        "one per year "
        "to the centroids. This 2D view leaves out variation in other dimensions."
    )
    return f"data:image/png;base64,{base64.b64encode(buffer.getvalue()).decode('ascii')}", caption


def _timeline_sense_plot_uri(
    frame: pd.DataFrame,
    labels: np.ndarray,
    communities: list[TimelineCommunitySummary],
) -> tuple[str, str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    working = frame.copy()
    working["timestamp"] = pd.to_datetime(working["timestamp"])
    ordered_labels = sorted(
        np.unique(labels),
        key=lambda value: (-int((labels == value).sum()), int(value)),
    )
    label_map = {
        int(raw_label): communities[index].label
        for index, raw_label in enumerate(ordered_labels)
        if index < len(communities)
    }
    working["_cluster"] = [label_map.get(int(label), str(label)) for label in labels]
    working["_day"] = working["timestamp"].dt.normalize()
    counts = working.groupby(["_day", "_cluster"]).size().unstack(fill_value=0).sort_index()
    if counts.empty:
        counts = pd.DataFrame()
    display_labels = [community.label for community in communities[:MAX_DISPLAY_SENSES]]
    smoothed = pd.DataFrame()
    smoothing_label = "28-day rolling mean of daily document-aggregate counts"
    if not counts.empty:
        full_index = pd.date_range(counts.index.min(), counts.index.max(), freq="D")
        daily = counts.reindex(full_index, fill_value=0).reindex(
            columns=display_labels,
            fill_value=0,
        )
        smoothed = daily.rolling(window=28, min_periods=1, center=True).mean()
        if len(smoothed) > 900:
            smoothed = smoothed.resample("W-MON").mean()
            smoothing_label += ", plotted weekly"

    fig, axis = plt.subplots(figsize=(11, 3.6))
    if smoothed.empty:
        axis.text(0.5, 0.5, "No timeline samples", ha="center", va="center")
    else:
        color_by_label = {community.label: community.color for community in communities}
        for label in smoothed.columns:
            axis.plot(
                smoothed.index,
                smoothed[label],
                linewidth=1.4,
                label=label,
                color=color_by_label.get(str(label)),
            )
        axis.legend(loc="upper left", ncol=min(4, max(1, len(smoothed.columns))), fontsize=8)
    axis.set_ylabel("Smoothed sampled occurrences")
    axis.set_xlabel("Time")
    axis.set_title("Whole-timeline sense mix")
    fig.autofmt_xdate()
    fig.tight_layout()
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=110)
    plt.close(fig)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}", smoothing_label


def _cluster_timeline_plot_uri(
    frame: pd.DataFrame,
    labels: np.ndarray,
    *,
    raw_label: int,
    label: str,
    color: str,
) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    working = frame.copy()
    working["timestamp"] = pd.to_datetime(working["timestamp"])
    working["_day"] = working["timestamp"].dt.normalize()
    working["_selected"] = labels == raw_label
    counts = working.groupby(["_day", "_selected"]).size().unstack(fill_value=0).sort_index()
    fig, axis = plt.subplots(figsize=(9.5, 2.8))
    if counts.empty:
        axis.text(0.5, 0.5, "No timeline samples", ha="center", va="center")
    else:
        full_index = pd.date_range(counts.index.min(), counts.index.max(), freq="D")
        selected = counts.reindex(full_index, fill_value=0).get(
            True,
            pd.Series(0, index=full_index),
        )
        smoothed = selected.rolling(window=28, min_periods=1, center=True).mean()
        if len(smoothed) > 900:
            smoothed = smoothed.resample("W-MON").mean()
        axis.plot(smoothed.index, smoothed.to_numpy(dtype=float), linewidth=1.5, color=color)
    axis.set_ylabel("Samples")
    axis.set_xlabel("Time")
    axis.set_title(f"{label} timeline")
    fig.autofmt_xdate()
    fig.tight_layout()
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=110)
    plt.close(fig)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _render_timeline_community_row(community: TimelineCommunitySummary) -> str:
    visible_examples = community.examples[:VISIBLE_EXAMPLES]
    hidden_examples = community.examples[VISIBLE_EXAMPLES:]
    visible_lines = "\n".join(
        f"<li>{_render_example(example)}</li>" for example in visible_examples
    )
    visible_html = visible_lines or (
        '<li class="inventoryExampleEmpty">No examples available.</li>'
    )
    more_block = ""
    if hidden_examples:
        hidden_lines = "\n".join(
            f"<li>{_render_example(example)}</li>" for example in hidden_examples
        )
        more_block = "\n".join(
            [
                '<details class="inventoryMoreExamples">',
                f"<summary>Show {len(hidden_examples)} more examples</summary>",
                f'<ul class="inventoryExamples">{hidden_lines}</ul>',
                "</details>",
            ]
        )
    return "\n".join(
        [
            '<div class="timelineSenseCluster">',
            '<div class="inventoryCommunityHeader">',
            (
                '<strong class="inventoryCommunityLabel">'
                f'<span class="communityDot" '
                f'style="background: {html_escape(community.color)}"></span>'
                f"{html_escape(community.label)}</strong>"
            ),
            f'<span class="inventoryCommunitySize">{community.size:,} samples</span>',
            f'<span class="inventoryShare">{community.share * 100:.1f}%</span>',
            "</div>",
            (
                '<div class="inventoryBar inventoryBarCurrent">'
                f'<span style="width: {community.share * 100:.1f}%; '
                f'background: {html_escape(community.color)}"></span></div>'
            ),
            '<div class="timelineSensePlot">',
            (
                f'<img src="{community.plot_uri}" '
                f'alt="Timeline for {html_escape(community.label)}">'
                if community.plot_uri
                else ""
            ),
            "</div>",
            f'<ul class="inventoryExamples">{visible_html}</ul>',
            more_block,
            "</div>",
        ]
    )


def _centered_snippet(context_text: str, term: str, *, width: int = EXAMPLE_SNIPPET_WIDTH) -> str:
    context_text = " ".join(context_text.split())
    match = re.search(rf"\b{re.escape(term)}\b", context_text, flags=re.IGNORECASE)
    if match is None:
        if len(context_text) <= width:
            return html_escape(context_text)
        return html_escape(context_text[:width].rstrip() + "...")
    return _centered_snippet_at(context_text, match.start(), match.end(), width=width)


def _centered_snippet_at(
    context_text: str,
    highlight_start: int,
    highlight_end: int,
    *,
    width: int = EXAMPLE_SNIPPET_WIDTH,
) -> str:
    highlight_start = max(0, min(highlight_start, len(context_text)))
    highlight_end = max(highlight_start, min(highlight_end, len(context_text)))
    matched_term = context_text[highlight_start:highlight_end]
    head = context_text[:highlight_start]
    tail = context_text[highlight_end:]
    budget = max(0, width - (highlight_end - highlight_start))
    head_budget = budget // 2
    tail_budget = budget - head_budget
    if len(head) <= head_budget:
        tail_budget += head_budget - len(head)
    elif len(tail) <= tail_budget:
        head_budget += tail_budget - len(tail)
    head_start = max(0, len(head) - head_budget)
    tail_end = min(len(tail), tail_budget)
    snippet_head = ("..." if head_start > 0 else "") + head[head_start:]
    snippet_tail = tail[:tail_end] + ("..." if tail_end < len(tail) else "")
    return (
        html_escape(snippet_head)
        + '<strong class="exampleTerm">'
        + html_escape(matched_term)
        + "</strong>"
        + html_escape(snippet_tail)
    )


def _community_examples(
    members: pd.DataFrame,
    centroid: np.ndarray,
    *,
    context_examples: dict[str, dict[str, object]] | None = None,
    fallback_term: str = "",
) -> list[CommunityExample]:
    if members.empty:
        return []
    vectors = np.vstack([np.asarray(vector, dtype=float) for vector in members["vector"]])
    vectors = normalize_rows(vectors)
    centroid = _normalize_vector(centroid)
    scores = vectors @ centroid
    ranked = np.argsort(-scores)[:EXAMPLE_POOL]
    examples: list[CommunityExample] = []
    for index in ranked:
        row = members.iloc[int(index)]
        occurrence_id = str(row.get("occurrence_id", ""))
        document_id = str(row.get("document_id", ""))
        loaded = context_examples.get(occurrence_id, {}) if context_examples is not None else {}
        timestamp = _format_date(_timestamp(row["timestamp"]))
        term = str(loaded.get("term", row.get("term", fallback_term)))
        context_text = str(loaded.get("context_text", row.get("context_text", term)))
        highlight_start = _optional_int(loaded.get("highlight_start", row.get("highlight_start")))
        highlight_end = _optional_int(loaded.get("highlight_end", row.get("highlight_end")))
        loaded_document_id = str(loaded.get("document_id", document_id))
        language = str(loaded.get("language", row.get("language", "")))
        examples.append(
            CommunityExample(
                timestamp=timestamp,
                context_text=context_text,
                highlight_start=highlight_start,
                highlight_end=highlight_end,
                term=term,
                document_id=loaded_document_id,
                occurrence_id=occurrence_id,
                language=language,
            )
        )
    return examples


def _optional_int(value: object) -> int | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except TypeError:
        pass
    return int(cast(Any, value))


def _render_example(example: CommunityExample) -> str:
    if example.highlight_start is not None and example.highlight_end is not None:
        snippet = _centered_snippet_at(
            example.context_text,
            example.highlight_start,
            example.highlight_end,
        )
    else:
        snippet = _centered_snippet(example.context_text, example.term)
    timestamp = f'<span class="exampleTimestamp">{html_escape(example.timestamp)}</span>'
    return f"{timestamp}{snippet}"


def _community_centroid(vectors: np.ndarray) -> np.ndarray:
    if vectors.size == 0:
        return np.zeros(1, dtype=float)
    centroid = np.asarray(vectors, dtype=float).mean(axis=0)
    return _normalize_vector(centroid)


def normalize_rows(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return vectors / norms


def _normalize_vector(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        return np.asarray(vector, dtype=float)
    return np.asarray(vector, dtype=float) / norm


def _timestamp(value: object) -> pd.Timestamp:
    return cast(pd.Timestamp, pd.Timestamp(cast(Any, value)))


def _format_date(value: pd.Timestamp) -> str:
    return value.strftime("%Y-%m-%d")


def html_escape(value: str) -> str:
    import html

    return html.escape(value)
