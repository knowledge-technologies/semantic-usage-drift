"""Data classes and constants shared by the sense-inventory modules."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CommunityExample:
    # Where the passage sits on the report ordering: its own raw value, and the
    # group's coordinate source when another member supplies it.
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
