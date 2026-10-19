"""Change scores between axis bins and senses, with permutation diagnostics.

Every occurrence carries the report bin it falls in (``bin``, a sortable key);
scores compare those bins, whether they are calendar or corpus-order bins.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from tracecc.inventory.model import (
    MIN_DIAGNOSTIC_EFFECT,
    MIN_DIAGNOSTIC_Z,
    MIN_RANKING_ACTIVE_BINS,
    MIN_RANKING_CLUSTER_MASS,
    MIN_RANKING_EFFECTIVE_DOCS,
    MIN_RANKING_NON_DOMINANT_MASS,
    MIN_RANKING_SENSE_ENTROPY,
    MIN_RANKING_SUPPORTED_CLUSTERS,
    SCORE_BAND_HIGH,
    SCORE_BAND_LOW,
    SCORE_BAND_MEDIUM,
    SCORE_BAND_VERY_LOW,
    ChangeScore,
    _NullDiagnostics,
)
from tracecc.inventory.selection import displayed_frame_labels
from tracecc.inventory.uncertainty import observation_units


def _bin_change_score(
    frame: pd.DataFrame,
    labels: np.ndarray,
    *,
    bins: str,
    null_permutations: int,
    seed: int,
    categorical: bool = False,
    display_labels: Sequence[int] | None = None,
) -> ChangeScore:
    """Score how much an occurrence's bin (``frame["bin"]``) tells about its sense.

    ``bins`` describes the report's bins for display.
    """
    if frame.empty or len(labels) == 0:
        return ChangeScore(
            score=0.0,
            nmi_bin_sense=0.0,
            null_mean=0.0,
            null_z=0.0,
            bins=bins,
            eligible=False,
            ineligibility_reasons=("insufficient data",),
            reliability=0.0,
            effective_docs=0.0,
            active_bins=0,
            sense_entropy=0.0,
            non_dominant_sense_mass=0.0,
            supported_clusters=0,
            early_late_jsd=0.0,
            max_emergence=0.0,
            max_cluster_concentration=0.0,
            dominant_change_type="insufficient data",
        )

    weights = _occurrence_sense_weights(frame)
    binned = frame["bin"].to_numpy()
    unique = ~frame["occurrence_id"].duplicated().to_numpy() if categorical else np.ones(
        len(frame), dtype=bool
    )
    if display_labels is None:
        display_labels = displayed_frame_labels(labels[unique])
    kept_labels = set(display_labels)
    score_labels = np.asarray([label if label in kept_labels else -1 for label in labels])
    counts = _weighted_bin_cluster_counts(
        bin_keys=binned,
        cluster_labels=score_labels,
        weights=weights,
    )
    nmi = _normalized_bin_sense_mi(counts)
    early_late_jsd = 0.0 if categorical else _early_late_jsd(counts)
    max_emergence = 0.0 if categorical else _max_emergence(counts)
    max_concentration = _max_cluster_concentration(counts)
    units = None if categorical else observation_units(frame)
    null = _bin_null_stats(
        bin_keys=binned,
        cluster_labels=score_labels,
        weights=weights,
        null_permutations=null_permutations,
        seed=seed,
        group_ids=frame["occurrence_id"].to_numpy() if categorical else None,
        unit_ids=units,
    )
    null_mean = null.nmi_mean
    null_z = (nmi - null_mean) / null.nmi_std if null.nmi_std > 0.0 else 0.0
    active_bins = int((counts.sum(axis=1) > 0).sum())
    # Independent evidence: resampling units on a date axis or in corpus
    # order, occurrences (weighted) on a category axis.
    effective_docs = (
        _effective_sample_size(weights[unique]) if units is None
        else float(len(np.unique(units)))
    )
    sense_entropy, non_dominant_mass, supported_clusters = _cluster_support_metrics(
        cluster_labels=score_labels[unique],
        weights=weights[unique],
    )
    ineligibility_reasons = _ranking_ineligibility_reasons(
        effective_docs=effective_docs,
        active_bins=active_bins,
        sense_entropy=sense_entropy,
        non_dominant_mass=non_dominant_mass,
        supported_clusters=supported_clusters,
        min_active_bins=2 if categorical else MIN_RANKING_ACTIVE_BINS,
    )
    eligible = not ineligibility_reasons
    reliability = _ranking_reliability(
        effective_docs=effective_docs,
        active_bins=active_bins,
        sense_entropy=sense_entropy,
        non_dominant_mass=non_dominant_mass,
        bin_coverage_target=2 if categorical else 8,
    )
    adjusted = max(0.0, nmi - null_mean)
    return ChangeScore(
        score=float(reliability * adjusted) if eligible else 0.0,
        nmi_bin_sense=float(nmi),
        null_mean=float(null_mean),
        null_z=float(null_z),
        bins=bins,
        eligible=eligible,
        ineligibility_reasons=ineligibility_reasons,
        reliability=float(reliability),
        effective_docs=float(effective_docs),
        active_bins=active_bins,
        sense_entropy=float(sense_entropy),
        non_dominant_sense_mass=float(non_dominant_mass),
        supported_clusters=supported_clusters,
        early_late_jsd=float(early_late_jsd),
        max_emergence=float(max_emergence),
        max_cluster_concentration=float(max_concentration),
        dominant_change_type=(
            "category association"
            if _diagnostic_z(nmi, null_mean, null.nmi_std) >= MIN_DIAGNOSTIC_Z
            else "weak dependence on the axis"
        ) if categorical else _dominant_change_type(
            early_late_jsd=early_late_jsd,
            max_emergence=max_emergence,
            max_cluster_concentration=max_concentration,
            null=null,
        ),
    )


def _occurrence_sense_weights(frame: pd.DataFrame) -> np.ndarray:
    return np.ones(len(frame), dtype=float)


def _score_cluster_labels(labels: np.ndarray) -> np.ndarray:
    if len(labels) == 0:
        return labels
    keep = set(displayed_frame_labels(labels))
    return np.asarray([int(label) if int(label) in keep else -1 for label in labels], dtype=int)


def _weighted_bin_cluster_counts(
    *,
    bin_keys: np.ndarray,
    cluster_labels: np.ndarray,
    weights: np.ndarray,
    alpha: float = 0.5,
) -> np.ndarray:
    if len(bin_keys) == 0 or len(cluster_labels) == 0:
        return np.zeros((0, 0), dtype=float)
    unique_bins = {value: index for index, value in enumerate(sorted(set(bin_keys)))}
    unique_clusters = {
        value: index
        for index, value in enumerate(sorted(set(int(label) for label in cluster_labels)))
    }
    counts = np.full((len(unique_bins), len(unique_clusters)), alpha, dtype=float)
    for bin_key, cluster_label, weight in zip(bin_keys, cluster_labels, weights, strict=True):
        counts[unique_bins[bin_key], unique_clusters[int(cluster_label)]] += float(weight)
    return counts


def _normalized_bin_sense_mi(counts: np.ndarray) -> float:
    total = float(counts.sum())
    if total <= 0.0 or counts.shape[0] <= 1 or counts.shape[1] <= 1:
        return 0.0
    probabilities = counts / total
    p_bin = probabilities.sum(axis=1)
    p_cluster = probabilities.sum(axis=0)
    expected = np.outer(p_bin, p_cluster)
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


def _bin_null_stats(
    *,
    bin_keys: np.ndarray,
    cluster_labels: np.ndarray,
    weights: np.ndarray,
    null_permutations: int,
    seed: int,
    group_ids: np.ndarray | None = None,
    unit_ids: np.ndarray | None = None,
) -> _NullDiagnostics:
    """Null statistics of the bin/sense table.

    Category axes shuffle senses between occurrence groups (``group_ids``).
    With ``unit_ids``, the bins are permuted between units, which keep their
    occurrences together; otherwise senses are shuffled between observations.
    """
    if null_permutations <= 0 or len(cluster_labels) <= 1:
        return _NullDiagnostics(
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
    if group_ids is not None:
        _, first, inverse = np.unique(group_ids, return_index=True, return_inverse=True)
        group_labels = cluster_labels[first]
    if unit_ids is not None:
        _, unit_first, unit_inverse = np.unique(unit_ids, return_index=True, return_inverse=True)
        unit_bins = np.asarray(bin_keys)[unit_first]
    for index in range(null_permutations):
        shuffled = np.asarray(cluster_labels).copy()
        null_bins = bin_keys
        if unit_ids is not None:
            null_bins = rng.permutation(unit_bins)[unit_inverse]
        elif group_ids is None:
            rng.shuffle(shuffled)
        else:
            shuffled = rng.permutation(group_labels)[inverse]
        null_counts = _weighted_bin_cluster_counts(
            bin_keys=null_bins,
            cluster_labels=shuffled,
            weights=weights,
        )
        nmi_scores[index] = _normalized_bin_sense_mi(null_counts)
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
    return _NullDiagnostics(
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
    min_active_bins: int = MIN_RANKING_ACTIVE_BINS,
) -> tuple[str, ...]:
    reasons: list[str] = []
    if effective_docs < MIN_RANKING_EFFECTIVE_DOCS:
        reasons.append(f"effective sample size < {MIN_RANKING_EFFECTIVE_DOCS:.0f}")
    if active_bins < min_active_bins:
        reasons.append(f"active bins < {min_active_bins}")
    if sense_entropy < MIN_RANKING_SENSE_ENTROPY:
        reasons.append(f"usage entropy < {MIN_RANKING_SENSE_ENTROPY:.2f}")
    if non_dominant_mass < MIN_RANKING_NON_DOMINANT_MASS:
        reasons.append(f"non-dominant mass < {MIN_RANKING_NON_DOMINANT_MASS:.2f}")
    if supported_clusters < MIN_RANKING_SUPPORTED_CLUSTERS:
        reasons.append(
            f"usages with >= {MIN_RANKING_CLUSTER_MASS:.0%} of occurrences < "
            f"{MIN_RANKING_SUPPORTED_CLUSTERS}"
        )
    return tuple(reasons)


def _ranking_reliability(
    *,
    effective_docs: float,
    active_bins: int,
    sense_entropy: float,
    non_dominant_mass: float,
    bin_coverage_target: int = 8,
) -> float:
    return float(
        min(1.0, effective_docs / 1000.0)
        * min(1.0, active_bins / bin_coverage_target)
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
    p_bin = counts.sum(axis=1) / total
    bin_entropy = _entropy(p_bin)
    if bin_entropy <= 0.0:
        return 0.0
    support_mass = MIN_RANKING_CLUSTER_MASS * total
    cluster_totals = counts.sum(axis=0)
    concentrations = []
    for index, cluster_total in enumerate(cluster_totals):
        if cluster_total < support_mass:
            continue
        bin_given_cluster = counts[:, index] / cluster_total
        concentrations.append(1.0 - (_entropy(bin_given_cluster) / bin_entropy))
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
    null: _NullDiagnostics,
) -> str:
    diagnostics = [
        ("early-late redistribution", early_late_jsd, null.jsd_mean, null.jsd_std),
        ("usage emergence", max_emergence, null.emergence_mean, null.emergence_std),
        (
            "concentration in few bins",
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
    return best_label if best_z >= MIN_DIAGNOSTIC_Z else "weak dependence on the axis"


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
