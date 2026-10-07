"""Time/sense change scores and their permutation diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tracecc.inventory.model import (
    MAX_DISPLAY_SENSES,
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
    TimelineChangeScore,
    _TimelineNullDiagnostics,
)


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
