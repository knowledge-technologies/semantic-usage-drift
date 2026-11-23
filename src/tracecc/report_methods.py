"""How a report's charts and lists are found, for its overview tab.

The concept tabs keep a short caption per chart that links here (``method_link``),
so that the method is written once and the tabs stay readable.
"""

from __future__ import annotations

import html

from tracecc.inventory.agreement import AXIS_MATCH
from tracecc.inventory.changepoints import CHANGE_EVENT_NEIGHBOURS
from tracecc.inventory.drift import MINUS_END, PLUS_END
from tracecc.inventory.model import (
    BOOTSTRAP_RESAMPLES,
    CENTERING_PRIOR,
    CHANGE_LEVEL,
    CHANGE_MAX_EPISODES,
    CHANGE_MIN_PERIOD_BINS,
    CHANGE_MIN_SHIFT,
    CHANGE_PERMUTATIONS,
    DRIFT_CONCEPT_WORDS,
    DRIFT_EXAMPLES,
    DRIFT_MAIN_TARGET,
    DRIFT_MAX_AXES,
    DRIFT_MIN_SENSE_OCCURRENCES,
    DRIFT_NEIGHBOUR_CONTEXTS,
    DRIFT_NEIGHBOURS,
    DRIFT_POLE_MAX,
    DRIFT_POLE_SHARE,
    DRIFT_SPANS,
    DRIFT_WORDS,
    FREQUENCY_MIN_RATIO,
    INTERVAL_LEVEL,
    MAX_DISPLAY_SENSES,
    MIN_SHARE_SAMPLES,
    RELATIVE_CPM_RESOLUTION,
    SENSE_MIN_EFFECT,
    USAGE_WORD_SAMPLE,
)


def method_link(key: str) -> str:
    """A link from a concept tab's caption to the method on the overview."""
    return f' <a class="methodLink" href="#method-{key}">How?</a>'


def methods_html(
    categorical: bool = False,
    resolution: float = RELATIVE_CPM_RESOLUTION,
    permutations: int = CHANGE_PERMUTATIONS,
    resamples: int = BOOTSTRAP_RESAMPLES,
) -> str:
    """The overview's "How to read this report": one part per chart or list.

    ``resolution`` is the report's CPM resolution, a multiple of the graph's density;
    ``permutations`` and ``resamples`` size its change tests and bootstrap intervals.
    """
    parts = [
        ("rules", "Rules", [
            "A concept's tab opens with its rules, each as written in the rules file with "
            "the comment above it. Allow (+) rules admit a form into the concept and deny (-) "
            "rules remove it; for each allow rule, the count is the sampled occurrences it "
            "admits: the last allow rule that matches, and a rule with context= only where "
            "no other allow rule matches. Rules for all concepts are listed above.",
        ]),
        ("frequency", "Frequency", [
            "Occurrences per million words of the documents in each bin, estimated from the "
            "sample: sampled occurrences over the bin's words, times the sampled share. Words "
            "are runs of letters and digits in the text; each exact-duplicate document counts "
            "once, but near-duplicate documents count separately while a concept counts each "
            "near-duplicate group once, so heavily reprinted text lowers the rate. The band "
            f"is a {INTERVAL_LEVEL:.0%} interval, the wider of a bootstrap over resampling "
            "units and the exact Poisson interval on the sampled count.",
            "Its change points are found as for the usage mix (below), on two columns per "
            "bin: sampled occurrences and the rest of the bin's words. A breakpoint must "
            f"change the rate by a factor of at least {FREQUENCY_MIN_RATIO:g} at its lower "
            f"{CHANGE_LEVEL:.0%} bootstrap bound, and pass a permutation test that places "
            "each resampling unit's occurrences in a random bin in proportion to the bins' "
            "words; the bootstrap keeps the words fixed.",
        ]),
        ("words", "Word mix", [
            "Each word's share of the concept's sampled occurrences per bin, stacked. A word "
            "is the allow rule that admits an occurrence's form, named by its word= option "
            "or as written, so that rules with one word= count together. Up to "
            f"{MAX_DISPLAY_SENSES} words, the rest as Other; the dashed line (right axis) is "
            "the number of sampled occurrences per bin. Its change points are found as for "
            "the usages.",
        ]),
        ("usages", "Usages", [
            "Usages are clusters of the occurrences' context vectors: ways the concept is "
            "used, rather than dictionary senses of its words. Each concept word's "
            "average is removed (so that a word replacing another is not a new usage), then "
            "each rule's remaining average within its word (so that a spelling with a rule of "
            "its own is not one either); inflected forms are not centered, since their endings "
            f"carry the construction. Each step removes n / (n + {CENTERING_PRIOR}) of a group's "
            "average, so that rare words and rules are centered in part. The vectors are "
            "partly whitened, and Leiden (CPM, resolution "
            f"{resolution:g} x the graph's density) clusters their mutual "
            f"nearest-neighbour graph. Up to {MAX_DISPLAY_SENSES} usages are shown, the rest "
            "as Other. Each usage lists the context words most typical of it against the rest "
            f"of the concept, in a random sample of at most {USAGE_WORD_SAMPLE:,} of the "
            "concept's occurrences and by the test of the drift ends (below), so that they "
            "describe the whole usage; its passages are those nearest its centre. The usage mix "
            "gives each usage's share per bin, stacked; usages hidden "
            "with the checkboxes are left out and the shares rescaled to those shown; the "
            "dashed line (right axis) is the number of sampled occurrences per bin. In the "
            f"per-usage charts, shares from fewer than {MIN_SHARE_SAMPLES} occurrences are "
            f"hollow dots off the line. Bands are {INTERVAL_LEVEL:.0%} intervals, the wider of "
            "a bootstrap over resampling units and a binomial interval. The score chips "
            "explain themselves on hover.",
        ]),
        ("comparison", "Comparison", [
            "Each usage's share of the sampled occurrences of each compared group, pooled "
            f"over the bins in which every group has at least {MIN_SHARE_SAMPLES} sampled "
            "occurrences, so that the groups are compared over the same bins. The usages are "
            f"the same for every group. Lines are {INTERVAL_LEVEL:.0%} intervals.",
        ]),
    ]
    if not categorical:
        parts += [
            ("changes", "Change points, episodes and one-bin events", [
                "A breakpoint starts a lasting change: the bins are split into periods of at "
                f"least {CHANGE_MIN_PERIOD_BINS} bins with one mix each, exactly (dynamic "
                "programming over a multinomial likelihood). A breakpoint of the whole mix "
                f"must pass a permutation test ({permutations:,} permutations of the bins "
                f"between resampling units) at {CHANGE_LEVEL:.0%} and shift at least "
                f"{CHANGE_MIN_SHIFT:.0%} of the "
                "occurrences (the share whose usage would have to change) at its lower "
                f"{CHANGE_LEVEL:.0%} bootstrap bound ({resamples:,} resamples of the units), "
                "since the observed shift between small "
                "samples is inflated by noise. Each usage or word also gets its own change "
                "points, by the same method on its share against the rest of the concept: "
                f"its share must change by Cohen's h of at least {SENSE_MIN_EFFECT:g} "
                "(h = |2 asin √p₁ - 2 asin √p₂|; 0.2 is a small effect, and a change in a "
                "rare usage counts more than the same change in a common one), against one "
                "permutation threshold for all usages together.",
                "An episode is a change that returns, as in the \"epidemic\" change-point model "
                f"(Levin and Kline 1985): a run of at least {CHANGE_MIN_PERIOD_BINS} bins "
                "unlike the equally long stretches just before and after it (where the series "
                "ends, down to half the run), which are closer to each other than to the run, "
                "and which no single bin carries alone. It passes the same tests, calibrated "
                f"on the same search; up to {CHANGE_MAX_EPISODES} per series. A one-bin event "
                f"stands out from the {CHANGE_EVENT_NEIGHBOURS} bins on each side by the same "
                "tests. Episodes and events are left out of the periods, so that breakpoints "
                "mark lasting changes.",
                "In the tables, breakpoints of the whole mix and of single usages within "
                f"{CHANGE_MIN_PERIOD_BINS} bins of each other are one row, as are overlapping "
                "episodes; each usage's change is its own, or the mix's largest changes where "
                "no usage has one. Hover a change for its effect and support: the share of "
                f"{resamples:,} bootstrap resamples of units that find a breakpoint "
                f"within {CHANGE_MIN_PERIOD_BINS} bins, or an episode overlapping by half.",
            ]),
            ("agreement", "Agreement between runs", [
                "A report can be run with several seeds (report.seeds). Each extra run "
                "draws its own sample and repeats the parts report.agreement names (by "
                "default all): the clustering and the usages' change points, the words', "
                "the frequency's, and the drift axes with their change points, so that what "
                "depends on chance shows. A "
                "usage recurs in another run when a usage there shares at least half of "
                "their occurrences (Jaccard, over the occurrences both runs sampled). A "
                "change recurs when the other run has one of the same kind in the same "
                f"series: a breakpoint within {CHANGE_MIN_PERIOD_BINS} bins, a one-bin event "
                "within one bin, or an episode overlapping by half; a usage's change counts "
                "only where the usage recurs. Robust: found in every run; likely: in at "
                "least 80%; borderline: in two or more; single: in this run only. Changes "
                "that most runs find but this one does not are listed under the table. A "
                "drift axis recurs in another run when one of its axes points nearly the "
                f"same way (absolute cosine at least {AXIS_MATCH}), and its changes count "
                "there, with the ends swapped for an axis that points the other way.",
            ]),
            ("drift", "Context drift", [
                "Directions along which the concept's contexts change, found from the data, "
                "whatever the change is about. The occurrences' vectors (each word form's "
                f"average removed) are averaged over {DRIFT_SPANS} spans of about equal "
                "occurrence counts, and the principal axes of the variation between the span "
                "averages are kept while each passes a permutation test that moves whole "
                f"resampling units between spans (at {CHANGE_LEVEL:.0%}; at most "
                f"{DRIFT_MAX_AXES}). Spread is the range of the span averages in standard "
                "deviations of the occurrences, with the permuted spread's 95% quantile as "
                "its noise level; share is the axis's part of the variation between spans. "
                "The axes hardly depend on the number of spans.",
                f"Each axis has a {MINUS_END} (-) and an {PLUS_END} (+) side, oriented so "
                f"that the later spans lie toward {PLUS_END}, whatever the axis's shape over "
                "time. Its chart splits every bin's occurrences at the median position, "
                f"{PLUS_END} below, with change points as above; faint bars have fewer than "
                f"{MIN_SHARE_SAMPLES} sampled occurrences. The path chart follows the span "
                "averages of all occurrences (grey) and of each usage on the axes, from "
                "light to dark; a usage skips spans with fewer than "
                f"{DRIFT_MIN_SENSE_OCCURRENCES} of its occurrences. Paths that move together "
                "mean the whole concept drifts; one that moves alone, a change within that "
                "usage.",
                "Each side is described from its occurrences farthest along the axis "
                f"relative to their own bin ({DRIFT_POLE_SHARE:.0%} of the sample, at most "
                f"{DRIFT_POLE_MAX:,}), so that what only differs between periods (spelling, "
                "OCR, the sources of the time) does not describe it. Context words are the "
                f"words around those occurrences most typical of that side (at most "
                f"{DRIFT_WORDS}; log-odds with an informative Dirichlet prior, z above 1.96), "
                f"each with up to {DRIFT_NEIGHBOURS} words found right before or after it in "
                f"at least {DRIFT_NEIGHBOUR_CONTEXTS} of that side's contexts, in brackets. "
                "For a concept of several words, the side lists its concept words with their "
                f"shares there and overall (the {DRIFT_CONCEPT_WORDS} largest, and any other "
                "with a context word of its own), each followed by "
                f"the context words that come with it in at least {DRIFT_MAIN_TARGET:.0%} "
                "of their contexts; the rest come with several concept words. Another "
                "mention of a concept word within the context counts as context. Hover a "
                "word for its z-score and counts. The "
                f"{DRIFT_EXAMPLES} passages come from different documents.",
            ]),
        ]
    return "\n".join([
        '<section class="legend methods">',
        "<h2>How to read this report</h2>",
        *(
            f'<h3 id="method-{key}">{html.escape(title)}</h3>'
            + "".join(f"<p>{html.escape(text)}</p>" for text in texts)
            for key, title, texts in parts
        ),
        "</section>",
    ])
