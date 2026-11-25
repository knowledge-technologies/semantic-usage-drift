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
    low: tuple[tuple[float, ...], ...] = ()
    high: tuple[tuple[float, ...], ...] = ()
    comparison: GroupComparison | None = None


@dataclass(frozen=True)
class GroupComparison:
    """Each sense's share within each compared group, pooled over shared bins.

    ``bins`` are the indices of the bins in which every group has at least
    ``MIN_SHARE_SAMPLES`` sampled occurrences; ``shares``, ``low`` and
    ``high`` are groups x senses.
    """

    bins: tuple[int, ...]
    totals: tuple[int, ...]
    shares: tuple[tuple[float, ...], ...]
    low: tuple[tuple[float, ...], ...]
    high: tuple[tuple[float, ...], ...]


@dataclass(frozen=True)
class BinnedCommunitySummary:
    """A displayed usage. ``words`` are the context words typical of it against the
    rest of the concept, and ``concept_words`` each concept word's share of its
    occurrences and of all, as for a drift end."""

    label: str
    raw_label: int
    size: int
    share: float
    color: str
    examples: list[CommunityExample]
    words: tuple[DriftWord, ...] = ()
    concept_words: tuple[tuple[str, float, float], ...] = ()
    # Runs, this one included, in which the usage recurs (0: not compared).
    recurs: int = 0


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
class SenseShift:
    """One sense's share before and after a change, or in a period and one bin."""

    sense: str
    before: float
    after: float


@dataclass(frozen=True)
class Breakpoint:
    """The first bin of a new period, and how often resampled documents find it.

    ``support`` is the share of bootstrap resamples with a breakpoint within
    ``CHANGE_MIN_PERIOD_BINS`` bins, and ``low``/``high`` the range of those
    breakpoints (bin indices). ``shift_low`` is the lower ``CHANGE_LEVEL``
    bootstrap bound of ``shift``.
    """

    bin_index: int
    shift: float
    shift_low: float
    senses: tuple[SenseShift, ...]
    support: float
    low: int
    high: int
    # Runs with other seeds, this one included, that find it (0: not compared).
    runs: int = 0


@dataclass(frozen=True)
class EventBin:
    """A bin whose sense mix stands out from its neighbouring bins."""

    bin_index: int
    shift: float
    shift_low: float
    senses: tuple[SenseShift, ...]
    samples: int
    runs: int = 0


@dataclass(frozen=True)
class Episode:
    """A run of bins whose mix differs from the bins before it and after it.

    ``first`` and ``last`` are bin indices; ``shift`` and ``shift_low`` compare
    the run with the equally long stretches just before and after it (outside
    other episodes), and ``senses`` list the change from those to the run.
    ``support`` is the share of bootstrap resamples whose best run overlaps
    this one by at least half.
    """

    first: int
    last: int
    shift: float
    shift_low: float
    senses: tuple[SenseShift, ...]
    support: float
    samples: int
    runs: int = 0


@dataclass(frozen=True)
class SenseChangePoints:
    """Periods of one sense's share, by the same method as the sense mix.

    ``shift`` and ``shift_low`` of its breakpoints and event bins are Cohen's h
    between the sense's shares, and ``senses`` lists the sense alone.
    """

    sense: str
    periods: tuple[tuple[int, int], ...]
    breakpoints: tuple[Breakpoint, ...]
    events: tuple[EventBin, ...]
    episodes: tuple[Episode, ...] = ()


@dataclass(frozen=True)
class MissedChange:
    """A change that most runs with other seeds find but the main run does not.

    ``kind`` is "breakpoint", "event" or "episode"; ``first`` and ``last`` are
    bin indices from the first run that finds it; ``sense`` is the main run's
    usage or word (None for the whole mix); ``runs`` counts the runs that find it.
    """

    kind: str
    first: int
    last: int
    sense: str | None
    runs: int


@dataclass(frozen=True)
class ChangePoints:
    """Periods of a stable sense mix over the axis, their breakpoints and event bins.

    ``periods`` are (first, last) bin indices; ``penalty`` is the permutation
    threshold a breakpoint's gain in log-likelihood had to reach. ``senses``
    holds each displayed sense's own change points, with ``sense_penalty`` the
    threshold shared by all of them.
    """

    periods: tuple[tuple[int, int], ...]
    breakpoints: tuple[Breakpoint, ...]
    events: tuple[EventBin, ...]
    penalty: float
    senses: tuple[SenseChangePoints, ...] = ()
    sense_penalty: float = 0.0
    episodes: tuple[Episode, ...] = ()
    # Runs compared (1: no other seeds) and the changes most of them find but
    # this run does not.
    runs: int = 1
    missed: tuple[MissedChange, ...] = ()


@dataclass(frozen=True)
class Frequency:
    """A concept's occurrences per million words in each bin, and its change points.

    ``rates``, ``low`` and ``high`` are per million words; ``occurrences``
    estimates each bin's observations from the sample, and ``words`` is the
    bin's exposure; a bin without words has no rate. In ``change_points``, a
    breakpoint's ``shift`` and ``shift_low`` are absolute log rate ratios, and
    its one ``SenseShift`` holds the rates before and after.
    """

    bin_labels: tuple[str, ...]
    rates: tuple[float | None, ...]
    low: tuple[float | None, ...]
    high: tuple[float | None, ...]
    occurrences: tuple[int, ...]
    words: tuple[int, ...]
    categorical: bool
    x_title: str
    change_points: ChangePoints | None = None


@dataclass(frozen=True)
class WordMix:
    """Which rules' words carry a concept, per bin: the sense-mix charts over words.

    A word is the ``word_label`` of the allow rule that admits an occurrence's
    form; ``mix`` and ``change_points`` treat each as a sense.
    """

    mix: SenseMix
    change_points: ChangePoints | None


@dataclass(frozen=True)
class DriftAxis:
    """One direction along which a concept's contexts change between spans.

    ``spread`` is the range of the span averages along the axis in standard
    deviations of the occurrences' positions, and ``null_spread`` its
    ``1 - CHANGE_LEVEL`` quantile when spans are permuted between units.
    ``share`` is the axis's part of the variation between span averages.
    ``mix`` counts each bin's occurrences on the "+" and "-" side of the
    median position, with ``change_points`` on that share. ``words`` hold the
    context words typical of each end ("+" first), with log-odds z-scores, and
    ``examples`` passages from each end.
    """

    # The unit direction in the clustering's vector space, "+" end positive.
    direction: np.ndarray
    # Each sampled occurrence's position on the axis, in standard deviations
    # from the concept's mean, in the order of the concept's working sample.
    positions: np.ndarray
    spread: float
    null_spread: float
    share: float
    span_means: tuple[float, ...]
    mix: SenseMix
    change_points: ChangePoints | None
    words: tuple[tuple[DriftWord, ...], tuple[DriftWord, ...]]
    examples: tuple[tuple[CommunityExample, ...], tuple[CommunityExample, ...]]
    # Per end ("+" first): each concept word's share there and overall; empty
    # for a concept of one word.
    concept_words: tuple[tuple[tuple[str, float, float], ...], ...] = ()
    # Runs, this one included, that find an axis of nearly the same direction
    # (0: not compared).
    recurs: int = 0


@dataclass(frozen=True)
class DriftWord:
    """A context word typical of one end of a drift axis, with its usual neighbours.

    ``z`` is its log-odds z-score, ``contexts`` the end's contexts it occurs in,
    ``neighbours`` the words next to it most often there, and ``targets`` the
    concept words of the occurrences it comes with, each with its count.
    """

    word: str
    z: float
    contexts: int
    neighbours: tuple[tuple[str, int], ...] = ()
    targets: tuple[tuple[str, int], ...] = ()


@dataclass(frozen=True)
class Drift:
    """How a concept's contexts change over the axis, beyond which words carry it.

    ``spans`` label the equal-count spans the axes are fit on; ``axes`` lists
    those that pass the permutation test, at most ``DRIFT_MAX_AXES``; ``paths``
    follow all occurrences and each displayed sense over the spans on them.
    """

    spans: tuple[str, ...]
    axes: tuple[DriftAxis, ...]
    paths: tuple[DriftPath, ...] = ()


@dataclass(frozen=True)
class DriftPath:
    """The span averages of all occurrences or of one sense, on the drift axes.

    ``points`` are (span index, Axis 1 position, Axis 2 position or None), in
    standard deviations of the occurrences' positions; a sense skips spans with
    fewer than ``DRIFT_MIN_SENSE_OCCURRENCES`` of its occurrences.
    """

    label: str
    color: str
    points: tuple[tuple[int, float, float | None], ...]


@dataclass(frozen=True)
class BinnedSenseInventory:
    concept_id: str
    sampled_nodes: int
    available_nodes: int
    max_sample: int
    bucket_label: str
    sense_mix: SenseMix
    communities: list[BinnedCommunitySummary]
    realized_mutual_k: int
    graph_density: float
    resolution: float
    # The CPM resolution as a multiple of the graph's edge density, as set.
    relative_resolution: float
    change_score: ChangeScore
    change_points: ChangePoints | None = None
    metadata_dtype: str | None = None
    words: WordMix | None = None
    frequency: Frequency | None = None
    drift: Drift | None = None
    # Sampled occurrences per admitting allow rule line: (source, line, count).
    rule_counts: tuple[tuple[str, int, int], ...] = ()
    # Runs with other seeds compared with this one, this one included.
    runs: int = 1
    # Each sampled occurrence's usage ("Other" beyond the displayed ones) and
    # concept word: (occurrence ID, usage, word), in occurrence-ID order.
    # Each sampled occurrence's ID, usage, concept word and position on each
    # drift axis.
    assigned: tuple[tuple[int, str, str, tuple[float, ...]], ...] = ()


@dataclass(frozen=True)
class _ClusterResult:
    labels: np.ndarray
    raw_labels: np.ndarray
    vectors: np.ndarray
    realized_mutual_k: int
    graph_density: float
    resolution: float
    relative_resolution: float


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
# The usage of occurrences beyond the displayed ones.
OTHER_USAGE = "Other"
# The comparison group of documents matching none of the compared values.
COMPARISON_OTHER = "All others"
# Fewest sampled occurrences in a bin from which a per-sense chart draws a
# share; fewer give shares of mostly 0% or 100%.
MIN_SHARE_SAMPLES = 10
# Change points: a breakpoint must pass a document permutation test at this
# level and shift at least this share of the usage; periods span at least
# this many bins.
CHANGE_LEVEL = 0.05
CHANGE_MIN_SHIFT = 0.15
CHANGE_MIN_PERIOD_BINS = 3
CHANGE_PERMUTATIONS = 1000
# At most this many episodes (runs of bins unlike the bins on both sides) per series.
CHANGE_MAX_EPISODES = 3
# A single sense's change point must change its share by at least this
# Cohen's h (|2 asin sqrt p1 - 2 asin sqrt p2|; 0.2 is "small"), which weighs a
# change in a rare sense more than the same change in a common one.
SENSE_MIN_EFFECT = 0.2
# Context drift: axes are fit on this many spans of about equal occurrence
# counts; at most this many axes are shown; the words of each end come from
# this share of the occurrences (at most DRIFT_POLE_MAX), farthest along the
# axis within their own bin.
DRIFT_SPANS = 8
DRIFT_MAX_AXES = 2
DRIFT_POLE_SHARE = 0.1
DRIFT_POLE_MAX = 1500
DRIFT_WORDS = 8
DRIFT_EXAMPLES = 6
# A typical word shows up to this many neighbours, each next to it in at least
# DRIFT_NEIGHBOUR_CONTEXTS of the end's contexts.
DRIFT_NEIGHBOURS = 3
DRIFT_NEIGHBOUR_CONTEXTS = 3
# A typical word is listed under the concept word that carries at least this
# share of its contexts; each end lists at least this many concept words.
DRIFT_MAIN_TARGET = 2 / 3
DRIFT_CONCEPT_WORDS = 4
# A usage's context words come from a random sample of at most this many of the
# concept's occurrences, its own against the rest.
USAGE_WORD_SAMPLE = 6000
# A sense's drift path skips spans with fewer of its occurrences than this.
DRIFT_MIN_SENSE_OCCURRENCES = 25
# A frequency change point must change the rate by at least this factor.
FREQUENCY_MIN_RATIO = 1.5
# Bootstrap resamples of units (see tracecc.inventory.uncertainty), and the
# level of every interval drawn from them.
BOOTSTRAP_RESAMPLES = 500
INTERVAL_LEVEL = 0.95
VISIBLE_EXAMPLES = 5
EXAMPLE_POOL = 15
EXAMPLE_SNIPPET_WIDTH = 200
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
# CPM resolution as a multiple of the kNN graph's edge density (Reichardt-Bornholdt
# with an Erdos-Renyi null), so that it means the same for every sample size and k.
RELATIVE_CPM_RESOLUTION = 0.4
DEFAULT_MUTUAL_K = 26
LEIDEN_INITIAL_RUNS = 8
LEIDEN_CONSENSUS_RUNS = 5
LEIDEN_MAX_WORKERS = 8
# Fewest graph edges for which the Leiden runs go to worker processes.
LEIDEN_POOL_MIN_EDGES = 50_000
CONSENSUS_EDGE_EXPONENT = 2.0
# Centering removes n / (n + CENTERING_PRIOR) of a group's average: almost all of a
# frequent word's or form's, part of a rare one's, whose average is mostly noise.
CENTERING_PRIOR = 20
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
