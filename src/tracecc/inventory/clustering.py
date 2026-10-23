"""Occurrence sampling, framing vectors and consensus Leiden clustering."""

from __future__ import annotations

from math import ceil
from typing import Any, cast

import numpy as np
import pandas as pd

from tracecc.inventory.model import (
    CENTERING_PRIOR,
    CONSENSUS_EDGE_EXPONENT,
    LEIDEN_CONSENSUS_RUNS,
    LEIDEN_INITIAL_RUNS,
    LEIDEN_MAX_WORKERS,
    LEIDEN_POOL_MIN_EDGES,
    PARTIAL_WHITENING_POWER,
    RELATIVE_CPM_RESOLUTION,
    WHITENING_EIGENVALUE_RELATIVE_FLOOR,
    _ClusterResult,
)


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
    relative_resolution: float = RELATIVE_CPM_RESOLUTION,
) -> _ClusterResult:
    """Cluster occurrences with consensus Leiden (CPM) on a mutual-kNN graph.

    The CPM resolution is ``relative_resolution`` times the graph's edge density.
    """
    vectors = _framing_vectors(frame)
    if len(frame) <= 1:
        labels = np.zeros(len(frame), dtype=int)
        return _ClusterResult(
            labels=labels,
            raw_labels=labels,
            vectors=vectors,
            realized_mutual_k=0,
            graph_density=0.0,
            resolution=0.0,
            relative_resolution=relative_resolution,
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
            resolution=0.0,
            relative_resolution=relative_resolution,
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
            resolution=0.0,
            relative_resolution=relative_resolution,
        )

    import igraph as ig

    graph = ig.Graph(n=len(frame), edges=edge_indices, directed=False)
    graph.es["weight"] = [1.0] * len(edge_indices)
    labels, selected_resolution = _consensus_leiden_membership(
        graph,
        resolution=relative_resolution * graph_density,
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
        relative_resolution=relative_resolution,
    )


def _consensus_leiden_membership(
    graph: Any,
    *,
    resolution: float,
    seed: int,
) -> tuple[np.ndarray, float]:
    """Stabilize Leiden by learning edge weights from repeated partitions."""
    initial = _leiden_partitions(
        graph,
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
    resolution: float,
    seeds: Any,
) -> list[np.ndarray]:
    candidate_seeds = list(seeds)
    if not candidate_seeds:
        return []

    # Fully converged Leiden runs are independent for a fixed graph. igraph holds
    # the Python GIL, so threads do not help; forkserver workers reduce report
    # latency while retaining exactly the same seeded partitions. Starting them
    # takes about half a second, more than the runs themselves on a small graph.
    from multiprocessing import current_process, get_all_start_methods, get_context

    can_parallelize = (
        graph.ecount() >= LEIDEN_POOL_MIN_EDGES
        and "forkserver" in get_all_start_methods()
        and not current_process().daemon
    )
    worker_count = min(LEIDEN_MAX_WORKERS, len(candidate_seeds))
    if can_parallelize and worker_count > 1:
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
        _converged_leiden_partition(graph, resolution=resolution, seed=candidate_seed)
        for candidate_seed in candidate_seeds
    ]


_LEIDEN_WORKER_GRAPH: Any | None = None
_LEIDEN_WORKER_RESOLUTION = 0.0


def _initialize_leiden_worker(graph: Any, resolution: float) -> None:
    global _LEIDEN_WORKER_GRAPH, _LEIDEN_WORKER_RESOLUTION
    _LEIDEN_WORKER_GRAPH = graph
    _LEIDEN_WORKER_RESOLUTION = resolution


def _converged_leiden_worker(seed: int) -> np.ndarray:
    if _LEIDEN_WORKER_GRAPH is None:
        raise RuntimeError("Leiden worker graph was not initialized")
    return _converged_leiden_partition(
        _LEIDEN_WORKER_GRAPH,
        resolution=_LEIDEN_WORKER_RESOLUTION,
        seed=seed,
    )


def _converged_leiden_partition(
    graph: Any,
    *,
    resolution: float,
    seed: int,
) -> np.ndarray:
    """Run igraph's Leiden (CPM) to convergence with a seeded random generator.

    igraph's generator is process-wide, so it is restored afterwards.
    """
    import random

    import igraph as ig

    ig.set_random_number_generator(random.Random(seed))
    try:
        membership = graph.community_leiden(
            objective_function="CPM",
            weights="weight",
            resolution=resolution,
            n_iterations=-1,
        ).membership
    finally:
        ig.set_random_number_generator(random)
    return np.asarray(membership, dtype=int)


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
    """Remove word and spelling geometry and mildly whiten vectors for frame clustering.

    Centering is in two steps: each concept word's average (``word``, the rules'
    word= name), so that a word replacing another is no change of context, then
    each admitting rule's remaining average within its word (``rule``), so that a
    spelling variant with a rule of its own (revšin*, ubožtv*) is none either.
    Inflected forms are not centered: Slovene endings carry the construction
    (v stiski, blažiti stisko), which is part of a usage. Each step removes
    n / (n + CENTERING_PRIOR) of a group's average, so rare groups are centered in
    part. Without ``word`` and ``rule`` (no rules at hand), each form is centered.
    """
    if "term" not in frame.columns:
        raise ValueError("frame clustering requires a term column")
    if frame.empty:
        return np.empty((0, 0), dtype=np.float32)

    vectors = np.vstack([np.asarray(vector, dtype=np.float32) for vector in frame["vector"]])
    vectors = normalize_rows(vectors)
    vectors -= vectors.mean(axis=0, keepdims=True)

    forms = frame["term"].fillna("").astype(str).str.casefold().to_numpy()
    if "word" in frame.columns and "rule" in frame.columns:
        words = frame["word"].astype(str).to_numpy()
        _center_groups(vectors, words)
        _center_groups(vectors, np.asarray([
            f"{word}\x00{rule}" for word, rule in zip(words, frame["rule"].astype(str), strict=True)
        ]))
    else:
        _center_groups(vectors, forms)

    # Shrunk centering leaves part of each group's average, so restore a common
    # origin before estimating the covariance that defines the whitening transform.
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


def _center_groups(vectors: np.ndarray, groups: np.ndarray) -> None:
    """Subtract n / (n + CENTERING_PRIOR) of each group's average, in place."""
    _unique, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    sums = np.zeros((len(counts), vectors.shape[1]), dtype=np.float64)
    np.add.at(sums, inverse, vectors)
    shrunk = sums / (counts + CENTERING_PRIOR)[:, None]
    vectors -= shrunk[inverse].astype(vectors.dtype, copy=False)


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
