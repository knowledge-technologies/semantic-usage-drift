"""Data classes and constants shared by the sense-inventory modules."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CommunityExample:
    # Where the passage sits on the report axis: its own raw value, and the
    # group's axis source when another member places the group on the axis.
    label: str
    context_text: str
    highlight_start: int | None = None
    highlight_end: int | None = None
    term: str = ""
    document_id: str = ""
    occurrence_id: str = ""
    # Values of the metadata fields a report was asked to show.
    fields: tuple[str, ...] = ()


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
class GeometryProjection:
    """Occurrences and per-bin frame centroids in one fixed 2D PCA projection.

    ``points`` are sampled occurrences as (x, y, sense index, bin index);
    ``paths`` are (sense index, centroids as (x, y, bin index) in axis order).
    Sense indices refer to ``senses`` (label, color), with "Other" last when
    occurrences outside the displayed senses were sampled.
    """

    senses: tuple[tuple[str, str], ...]
    points: tuple[tuple[float, float, int, int], ...]
    paths: tuple[tuple[int, tuple[tuple[float, float, int], ...]], ...]
    bin_labels: tuple[str, ...]
    categorical: bool
    left_title: str
    right_title: str


@dataclass(frozen=True)
class SenseMix:
    """Sampled occurrences per bin and sense, for the report's interactive chart.

    ``counts[b][s]`` counts sense ``senses[s]`` in bin ``bin_labels[b]``; the
    last sense is "Other" when senses beyond the displayed ones occur. With a
    report comparison, ``group_counts[g]`` holds the same counts for the
    occurrences of group ``groups[g]``.
    """

    bin_labels: tuple[str, ...]
    senses: tuple[tuple[str, str], ...]
    counts: tuple[tuple[int, ...], ...]
    categorical: bool
    x_title: str
    groups: tuple[str, ...] = ()
    group_counts: tuple[tuple[tuple[int, ...], ...], ...] = ()


@dataclass(frozen=True)
class BinnedCommunitySummary:
    label: str
    raw_label: int
    size: int
    share: float
    color: str
    examples: list[CommunityExample]


@dataclass(frozen=True)
class GeometryEndpointSelection:
    frame_label: str
    color: str
    position: str
    bin_label: str
    row_index: int


@dataclass(frozen=True)
class GeometryEndpointExample:
    frame_label: str
    color: str
    position: str
    bin_label: str
    example: CommunityExample


@dataclass(frozen=True)
class ChangeScore:
    score: float
    nmi_bin_sense: float
    null_mean: float
    null_z: float
    bins: str
    eligible: bool
    ineligibility_reasons: tuple[str, ...]
    reliability: float
    effective_docs: float
    active_bins: int
    sense_entropy: float
    non_dominant_sense_mass: float
    supported_clusters: int
    early_late_jsd: float
    max_emergence: float
    max_cluster_concentration: float
    dominant_change_type: str


@dataclass(frozen=True)
class BinnedSenseInventory:
    concept_id: str
    sampled_nodes: int
    available_nodes: int
    max_sample: int
    bucket_label: str
    sense_mix: SenseMix
    geometry: GeometryProjection
    geometry_plot_caption: str
    geometry_examples: list[GeometryEndpointExample]
    communities: list[BinnedCommunitySummary]
    realized_mutual_k: int
    graph_density: float
    resolution: float
    change_score: ChangeScore
    metadata_dtype: str | None = None


@dataclass(frozen=True)
class _ClusterResult:
    labels: np.ndarray
    raw_labels: np.ndarray
    vectors: np.ndarray
    realized_mutual_k: int
    graph_density: float
    resolution: float


@dataclass(frozen=True)
class _NullDiagnostics:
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
OTHER_SENSE_COLOR = "#94a3b8"
# The comparison group of documents matching none of the compared values.
COMPARISON_OTHER = "All others"
# Fewest sampled occurrences in a bin from which a per-sense chart draws a
# share; fewer give shares of mostly 0% or 100%.
MIN_SHARE_SAMPLES = 10
VISIBLE_EXAMPLES = 5
EXAMPLE_POOL = 15
EXAMPLE_SNIPPET_WIDTH = 200
GEOMETRY_MIN_BIN_OCCURRENCES = 300
GEOMETRY_MIN_FRAME_BIN_OCCURRENCES = 25
GEOMETRY_MAX_PCA_PER_BIN = 300
SENSE_PALETTE = [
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
