"""Sensitivity of sense clusters and change points to the clustering parameters.

Varies one parameter at a time around the report's defaults: the Leiden seed,
the CPM resolution (a factor on the report's density-relative resolution), the
mutual-kNN k, and the merge step's tiny fraction (also
crossed with the resolution, since the merge absorbs what a finer resolution
splits off). Every variant reuses the report's sample, framing vectors and the
downstream seed, so only the clustering differs. Each variant is compared with
the baseline on its labels (ARI, NMI, best-match Jaccard per displayed sense)
and on its change points.

Run with: python scripts/cluster_sensitivity.py --db data/speriodika.duckdb --out DIR
  [--relative --rules rules/poverty_sl.txt --resample-by '$.issue_id']
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from tracecc.axis import parse_axis, parse_bins
from tracecc.db import connect
from tracecc.inventory.changepoints import _change_points
from tracecc.inventory.clustering import (
    _build_unweighted_mutual_graph,
    _consensus_leiden_membership,
    _framing_vectors,
    _merge_leiden_communities_average_linkage,
    _normalized_mutual_information,
    _topk_similar_vectors,
)
from tracecc.inventory.communities import _summarize_binned_communities
from tracecc.inventory.frequency import _admitting_rules, _word_labels
from tracecc.inventory.mix import _sense_mix
from tracecc.inventory.model import (
    DEFAULT_MUTUAL_K,
    MAX_DISPLAY_SENSES,
    RELATIVE_CPM_RESOLUTION,
)
from tracecc.inventory.scoring import _bin_change_score, score_band
from tracecc.inventory.uncertainty import bootstrap_weights, observation_units
from tracecc.report_data import (
    observation_count,
    observation_sample_indices,
    observed_concepts,
    prepare_report_inputs,
    sampled_observations,
)
from tracecc.resolution import FormEvaluator
from tracecc.rules import load_target_rules

SEED = 13
TINY = 0.02
SEEDS = (13, 113, 213, 313, 413)
RESOLUTION_FACTORS = (0.25, 0.5, 1.0, 2.0, 4.0)
KS = (13, 18, 26, 39, 52)
TINIES = (0.005, 0.01, 0.02, 0.04, 0.08)
NEAR_BINS = 2
RELATIVE_FACTORS = (0.25, 0.4, 0.6, 0.8, 1.0)


def adjusted_rand(left: np.ndarray, right: np.ndarray) -> float:
    _, left = np.unique(left, return_inverse=True)
    _, right = np.unique(right, return_inverse=True)
    table = np.zeros((left.max() + 1, right.max() + 1))
    np.add.at(table, (left, right), 1)

    def pairs(values: np.ndarray) -> float:
        return float((values * (values - 1) / 2).sum())

    both, rows, columns = pairs(table), pairs(table.sum(1)), pairs(table.sum(0))
    expected = rows * columns / pairs(np.array([len(left)]))
    top = (rows + columns) / 2
    return 1.0 if top == expected else (both - expected) / (top - expected)


def purity(left: np.ndarray, right: np.ndarray) -> float:
    """Share of occurrences in the left cluster's majority right cluster.

    Near 1 when ``left`` refines ``right`` (its clusters nest inside right's).
    """
    _, left = np.unique(left, return_inverse=True)
    _, right = np.unique(right, return_inverse=True)
    table = np.zeros((left.max() + 1, right.max() + 1))
    np.add.at(table, (left, right), 1)
    return float(table.max(axis=1).sum() / len(left))


def best_jaccard(base: np.ndarray, label: int, other: np.ndarray) -> tuple[float, float]:
    """Best Jaccard of one baseline sense in another labelling, and its containment."""
    members = base == label
    candidates, overlaps = np.unique(other[members], return_counts=True)
    sizes = np.array([(other == candidate).sum() for candidate in candidates])
    jaccard = overlaps / (members.sum() + sizes - overlaps)
    return float(jaccard.max()), float(overlaps.max() / members.sum())


def downstream(frame: pd.DataFrame, labels: np.ndarray, axis, units, weights, concept: str):
    communities = _summarize_binned_communities(frame, labels, fallback_term=concept)
    mix, _ = _sense_mix(frame, labels, communities, axis, (), weights=weights)
    points = _change_points(
        frame, labels, mix,
        {c.raw_label: c.label for c in communities[:MAX_DISPLAY_SENSES]}, axis,
        units=units, weights=weights, seed=SEED,
    )
    score = _bin_change_score(
        frame, labels, bins=axis.description, null_permutations=100, seed=SEED,
        display_labels=[c.raw_label for c in communities],
    )
    return communities, points, score


def years(axis, indices) -> list[int]:
    return [int(str(axis.labels[index])[:4]) for index in indices]


def recovered(base: list[int], other: list[int]) -> tuple[float, int]:
    """Share of baseline years matched within NEAR_BINS, and the unmatched extras."""
    hit = sum(any(abs(b - o) <= NEAR_BINS for o in other) for b in base)
    extra = sum(not any(abs(b - o) <= NEAR_BINS for b in base) for o in other)
    return (hit / len(base) if base else 1.0), extra


def analyse(connection, inputs, concept: str, resample_by: str) -> tuple[list, list]:
    axis = inputs.analysis_axis
    total = observation_count(connection, inputs, concept_id=concept)
    frame = sampled_observations(
        connection, inputs, concept_id=concept,
        sample_indices=observation_sample_indices(total, max_sample=50000, seed=SEED),
        unit_path=resample_by,
    )
    vectors = _framing_vectors(frame)
    frame = frame.assign(vector=list(vectors))
    units = observation_units(frame)
    weights = bootstrap_weights(units, seed=SEED)

    graphs = {}

    def graph(k: int):
        if k not in graphs:
            import igraph as ig

            _, indices = _topk_similar_vectors(vectors, k=min(k, len(frame) - 1))
            edges, density = _build_unweighted_mutual_graph(indices)
            built = ig.Graph(n=len(frame), edges=edges, directed=False)
            built.es["weight"] = [1.0] * len(edges)
            graphs[k] = built, density
        return graphs[k]

    raws = {}

    def raw(k: int, factor: float, seed: int) -> np.ndarray:
        key = (k, factor, seed)
        if key not in raws:
            built, density = graph(k)
            raws[key] = _consensus_leiden_membership(
                built, resolution=RELATIVE_CPM_RESOLUTION * factor * density, seed=seed
            )[0]
        return raws[key]

    variants: list[tuple[str, str, int, float, int, float]] = [("baseline", "", DEFAULT_MUTUAL_K,
                                                                1.0, SEED, TINY)]
    variants += [("seed", str(s), DEFAULT_MUTUAL_K, 1.0, s, TINY) for s in SEEDS if s != SEED]
    variants += [("k", str(k), k, 1.0, SEED, TINY) for k in KS if k != DEFAULT_MUTUAL_K]
    variants += [
        ("resolution x tiny", f"{f:g}x / {t:g}", DEFAULT_MUTUAL_K, f, SEED, t)
        for f in RESOLUTION_FACTORS for t in TINIES if (f, t) != (1.0, TINY)
    ]
    variants += [("seed x tiny", f"{s} / {t:g}", DEFAULT_MUTUAL_K, 1.0, s, t)
                 for s in SEEDS if s != SEED for t in (0.005, 0.08)]

    rows, sense_rows = [], []
    base = None
    for group, value, k, factor, seed, tiny in variants:
        started = time.time()
        raw_labels = raw(k, factor, seed)
        labels = _merge_leiden_communities_average_linkage(vectors, raw_labels, tiny_fraction=tiny)
        communities, points, score = downstream(frame, labels, axis, units, weights, concept)
        breaks = years(axis, [p.bin_index for p in points.breakpoints]) if points else []
        events = years(axis, [e.bin_index for e in points.events]) if points else []
        shown = {c.raw_label for c in communities[:MAX_DISPLAY_SENSES]}
        if base is None:
            base = labels, communities, breaks, events
        base_labels, base_communities, base_breaks, base_events = base
        jaccards = [best_jaccard(base_labels, c.raw_label, labels) for c in base_communities]
        break_hit, break_extra = recovered(base_breaks, breaks)
        event_hit, event_extra = recovered(base_events, events)
        sizes = np.unique(raw_labels, return_counts=True)[1]
        rows.append({
            "concept": concept, "group": group, "value": value, "k": k,
            "resolution_factor": factor, "seed": seed, "tiny": tiny,
            "leiden_communities": len(sizes),
            "leiden_supported": int((sizes >= max(3, np.ceil(len(labels) * tiny))).sum()),
            "senses": len(np.unique(labels)),
            "other_share": float(1 - np.isin(labels, list(shown)).mean()),
            "ari": adjusted_rand(base_labels, labels),
            "nmi": _normalized_mutual_information(base_labels, labels),
            "nested_in_baseline": purity(labels, base_labels),
            "baseline_nested_in": purity(base_labels, labels),
            "min_jaccard": min(j for j, _ in jaccards),
            "median_jaccard": float(np.median([j for j, _ in jaccards])),
            "score": score.score, "band": score_band(score.score),
            "breakpoints": " ".join(map(str, breaks)), "events": " ".join(map(str, events)),
            "breaks_recovered": break_hit, "breaks_extra": break_extra,
            "events_recovered": event_hit, "events_extra": event_extra,
            "seconds": round(time.time() - started, 1),
        })
        for community, (jaccard, containment) in zip(base_communities, jaccards, strict=True):
            sense_rows.append({
                "concept": concept, "sense": community.label, "share": community.share,
                "group": group, "value": value, "jaccard": jaccard, "containment": containment,
            })
        print(f"  {group:<18} {value:<12} senses {rows[-1]['senses']:>2} "
              f"ARI {rows[-1]['ari']:.2f} breaks {rows[-1]['breakpoints'] or '-'}", flush=True)
    return rows, sense_rows


def reproducible_share(labelled: list[np.ndarray], *, threshold: float = 0.5) -> float:
    """Share of occurrences in usages that reappear under the other seeds.

    A usage reappears when its median best Jaccard against the other seeds'
    labellings is at least ``threshold``; the share is averaged over seeds.
    """
    shares = []
    for i, labels in enumerate(labelled):
        others = [other for j, other in enumerate(labelled) if j != i]
        kept = 0
        for label in np.unique(labels):
            jaccards = [best_jaccard(labels, label, other)[0] for other in others]
            if np.median(jaccards) >= threshold:
                kept += int((labels == label).sum())
        shares.append(kept / len(labels))
    return float(np.mean(shares))


def relative_sweep(connection, inputs, concept: str, resample_by: str | None,
                   evaluator: FormEvaluator | None) -> list[dict]:
    """Resolution as a multiple r of the graph's edge density, over seeds.

    Agreement is between seeds at the same r, not with the baseline: ARI over
    whole labellings, and the share of occurrences in usages that reappear.
    """
    axis = inputs.analysis_axis
    total = observation_count(connection, inputs, concept_id=concept)
    frame = sampled_observations(
        connection, inputs, concept_id=concept,
        sample_indices=observation_sample_indices(total, max_sample=50000, seed=SEED),
        unit_path=resample_by,
    )
    if evaluator is not None:
        admitting = _admitting_rules(frame, evaluator, concept)
        frame["word"] = _word_labels(frame, admitting)
        frame["rule"] = [
            "" if rule is None else f"{rule.source}:{rule.line_number}" for rule in admitting
        ]
    vectors = _framing_vectors(frame)
    frame = frame.assign(vector=list(vectors))
    units = observation_units(frame)
    weights = bootstrap_weights(units, seed=SEED)
    import igraph as ig

    _, indices = _topk_similar_vectors(vectors, k=min(DEFAULT_MUTUAL_K, len(frame) - 1))
    edges, density = _build_unweighted_mutual_graph(indices)
    graph = ig.Graph(n=len(frame), edges=edges, directed=False)
    graph.es["weight"] = [1.0] * len(edges)
    rows = []
    for factor in RELATIVE_FACTORS:
        labelled = []
        for seed in SEEDS:
            started = time.time()
            raw_labels = _consensus_leiden_membership(
                graph, resolution=factor * density, seed=seed
            )[0]
            labels = _merge_leiden_communities_average_linkage(
                vectors, raw_labels, tiny_fraction=TINY
            )
            communities, points, score = downstream(frame, labels, axis, units, weights, concept)
            shown = {c.raw_label for c in communities[:MAX_DISPLAY_SENSES]}
            shares = np.unique(labels, return_counts=True)[1] / len(labels)
            labelled.append(labels)
            rows.append({
                "concept": concept, "n": len(frame), "density": density, "r": factor,
                "seed": seed, "usages": len(shares), "largest": float(shares.max()),
                "entropy": float(-(shares * np.log(shares)).sum()),
                "other_share": float(1 - np.isin(labels, list(shown)).mean()),
                "score": score.score,
                "breakpoints": " ".join(map(str, years(
                    axis, [p.bin_index for p in points.breakpoints]))) if points else "",
                "events": " ".join(map(str, years(
                    axis, [e.bin_index for e in points.events]))) if points else "",
                "seconds": round(time.time() - started, 1),
            })
        pairs = [adjusted_rand(a, b) for i, a in enumerate(labelled) for b in labelled[i + 1:]]
        reproducible = reproducible_share(labelled)
        for row in rows[-len(SEEDS):]:
            row["seed_ari_median"] = float(np.median(pairs))
            row["seed_ari_min"] = float(np.min(pairs))
            row["reproducible_share"] = reproducible
        print(f"  r {factor:<5} usages {[r['usages'] for r in rows[-len(SEEDS):]]} "
              f"seed ARI {np.median(pairs):.2f} (min {np.min(pairs):.2f}) "
              f"reproducible {reproducible:.0%} breaks "
              f"{[r['breakpoints'] or '-' for r in rows[-len(SEEDS):]]}", flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--axis", default="$.date:date")
    parser.add_argument("--bins", default="1Y")
    parser.add_argument("--resample-by", default=None,
                        help="metadata path of the resampling unit (default: the document)")
    parser.add_argument("--rules", type=Path, default=None,
                        help="the report's rules, to center by concept word and rule as it does")
    parser.add_argument("--concept", action="append")
    parser.add_argument("--relative", action="store_true",
                        help="sweep the resolution relative to the graph's edge density")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    connection = connect(args.db, read_only=True)
    inputs = prepare_report_inputs(
        connection, axis=parse_axis(args.axis), concepts=args.concept,
        bins=parse_bins(args.bins), filters=[], categories=[],
    )
    evaluator = None if args.rules is None else FormEvaluator(load_target_rules(args.rules).rules)
    all_rows, all_senses = [], []
    for concept in observed_concepts(connection, inputs):
        print(concept, flush=True)
        if args.relative:
            all_rows += relative_sweep(connection, inputs, concept, args.resample_by, evaluator)
            pd.DataFrame(all_rows).to_csv(args.out / "relative.csv", index=False)
            continue
        rows, senses = analyse(connection, inputs, concept, args.resample_by)
        all_rows += rows
        all_senses += senses
        pd.DataFrame(all_rows).to_csv(args.out / "variants.csv", index=False)
        pd.DataFrame(all_senses).to_csv(args.out / "senses.csv", index=False)


if __name__ == "__main__":
    main()
