"""HTML rendering of sense inventories and their examples."""

from __future__ import annotations

import math
import re

from tracecc.inventory.changepoints import CHANGE_EVENT_NEIGHBOURS
from tracecc.inventory.drift import END_COLORS, MINUS_END, PLUS_END
from tracecc.inventory.model import (
    BOOTSTRAP_RESAMPLES,
    CHANGE_LEVEL,
    CHANGE_MIN_PERIOD_BINS,
    CHANGE_MIN_SHIFT,
    COMPARISON_OTHER,
    DRIFT_CONCEPT_WORDS,
    DRIFT_MAIN_TARGET,
    DRIFT_MAX_AXES,
    DRIFT_MIN_SENSE_OCCURRENCES,
    DRIFT_NEIGHBOUR_CONTEXTS,
    DRIFT_NEIGHBOURS,
    DRIFT_WORDS,
    EXAMPLE_SNIPPET_WIDTH,
    FREQUENCY_MIN_RATIO,
    INTERVAL_LEVEL,
    MAX_DISPLAY_SENSES,
    MIN_SHARE_SAMPLES,
    OTHER_SENSE_COLOR,
    RELATIVE_CPM_RESOLUTION,
    SENSE_MIN_EFFECT,
    VISIBLE_EXAMPLES,
    BinnedCommunitySummary,
    BinnedSenseInventory,
    Breakpoint,
    ChangePoints,
    CommunityExample,
    Drift,
    DriftWord,
    Episode,
    Frequency,
    SenseMix,
    SenseShift,
    WordMix,
)
from tracecc.inventory.scoring import score_band


def render_binned_sense_inventory_html(inventory: BinnedSenseInventory | None) -> str:
    if inventory is None:
        return ""
    change_score = inventory.change_score
    band = score_band(change_score.score)
    chips = [
        _metric_chip(
            "Score",
            f"{change_score.score:.4f} · {band.capitalize()}",
            "Ranking score: NMI(B;S) above the permutation null mean, times reliability. "
            "Zero when the concept is ineligible for ranking gates. Qualitative band: "
            "very low < 0.01, low < 0.05, medium < 0.15, high < 0.30, otherwise very high.",
        ),
        _metric_chip(
            "NMI(B;S)",
            f"{change_score.nmi_bin_sense:.4f}",
            "Normalized mutual information between axis bins and senses: how much "
            "knowing the bin of an occurrence tells you about its sense. Minor senses "
            "beyond the top 10 are aggregated into an 'other' bucket.",
        ),
        _metric_chip(
            "null z",
            f"{change_score.null_z:.2f}",
            "Standard deviations above the mean score of bin-shuffled permutation nulls.",
        ),
        _metric_chip(
            "reliability",
            f"{change_score.reliability:.2f}",
            "Product of coverage gates: effective documents, active bins, "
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
            "association type" if inventory.metadata_dtype == "category" else "change type",
            change_score.dominant_change_type,
            ("Category association: NMI above its group-label permutation null (z >= 2). "
             "Each fixed vector keeps the same label across all its categories. "
             "With zero null variance, the excess must exceed 0.01; descriptive only.")
            if inventory.metadata_dtype == "category" else
            "Axis diagnostic with the largest advantage over its bin-shuffle null "
            "(z >= 2), among supported senses (>= 5% of occurrences): early-late "
            "redistribution, sense emergence, or concentration in few bins. When null "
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
        f"Leiden inventory over {inventory.sampled_nodes:,} sampled "
        f"{'groups' if inventory.metadata_dtype == 'category' else 'occurrences'} "
        f"from {inventory.available_nodes:,} available "
        f"(cap {inventory.max_sample:,}, mutual k={inventory.realized_mutual_k}, "
        f"density {inventory.graph_density:.3f}, "
        f"CPM resolution {RELATIVE_CPM_RESOLUTION:g} x density, "
        f"{change_score.bins}). "
        + ("Groups can occur in several categories; the sampling cap applies to unique groups. "
           if inventory.metadata_dtype == "category" else "")
        + "Sense metrics use a Laplace-smoothed (alpha = 0.5) bin x sense table; "
        "senses beyond the top 10 aggregate into an 'other' bucket."
    )
    community_rows = "\n".join(
        _render_binned_community_row(community, categorical=inventory.metadata_dtype == "category")
        for community in inventory.communities[:MAX_DISPLAY_SENSES]
    )
    return "\n".join(
        [
            '<section class="senseInventory binnedSenseInventory">',
            _render_frequency(inventory.frequency),
            _render_word_mix(inventory.words),
            "<h4>Sense mix over the axis</h4>",
            '<div class="senseInventoryIntro">',
            f'<p class="inventorySampling">{html_escape(sampling_note)}</p>',
            '<div class="chipGrid">',
            *chips,
            "</div>",
            status,
            "</div>",
            _render_sense_toggles(inventory),
            '<div class="binnedSensePlot">',
            _render_sense_mix(inventory.sense_mix, inventory.change_points),
            f'<p class="plotCaption">Plotted: {html_escape(inventory.bucket_label)}.</p>',
            "</div>",
            _render_change_points(inventory.change_points, inventory.sense_mix),
            _render_comparison(inventory.sense_mix),
            # Below the sense toggles, which also filter its sense paths.
            _render_drift(inventory.drift),
            '<div class="binnedSenseClusters">',
            community_rows or '<p class="inventoryEmpty">No communities were detected.</p>',
            "</div>",
            "</section>",
        ]
    )


def _render_sense_toggles(inventory: BinnedSenseInventory) -> str:
    """Checkboxes that show or hide each sense in the charts and the lists below."""
    communities = inventory.communities[:MAX_DISPLAY_SENSES]
    if not communities:
        return ""
    unit = "groups" if inventory.metadata_dtype == "category" else "samples"
    boxes = [
        '<label class="senseToggle">'
        '<input type="checkbox" checked autocomplete="off" data-sense-toggle '
        f'value="{html_escape(c.label)}">'
        f'<span class="communityDot" style="background: {html_escape(c.color)}"></span>'
        f'{html_escape(c.label)} <span class="senseToggleShare">{c.share * 100:.1f}%</span>'
        "</label>"
        for c in communities
    ]
    charted = {label for label, _color in inventory.sense_mix.senses}
    if "Other" in charted:
        boxes.append(
            '<label class="senseToggle">'
            '<input type="checkbox" checked autocomplete="off" data-sense-toggle value="Other">'
            f'<span class="communityDot" style="background: {OTHER_SENSE_COLOR}"></span>'
            "Other</label>"
        )
    return "\n".join([
        f'<div class="senseToggles" title="Shares are of sampled {unit}.">',
        '<span class="senseTogglesLabel">Senses</span>',
        *boxes,
        '<button type="button" data-sense-all="1">All</button>',
        '<button type="button" data-sense-all="0">None</button>',
        "</div>",
    ])


def _render_comparison(mix: SenseMix) -> str:
    """A place for the comparison chart, drawn from the sense-mix data."""
    if not mix.groups:
        return ""
    caption = (
        "Each sense's share of the sampled occurrences of each group, pooled over the "
        f"bins in which every group has at least {MIN_SHARE_SAMPLES} sampled occurrences, "
        "so that the groups are compared over the same bins. Lines are "
        f"{INTERVAL_LEVEL:.0%} intervals, the wider of a bootstrap over resampling units "
        "and a binomial interval."
    )
    return "\n".join([
        '<div class="binnedSensePlot">',
        "<h4>Comparison</h4>",
        '<div class="senseComparison"></div>',
        f'<p class="plotCaption">{html_escape(caption)}</p>',
        "</div>",
    ])


def _render_change_points(
    found: ChangePoints | None, mix: SenseMix, item: str = "sense"
) -> str:
    """The mix's and each sense's (or word's) change points as one table of moments.

    Breakpoints within ``CHANGE_MIN_PERIOD_BINS`` bins of each other, of the mix
    or of single senses, are one moment: a row with each sense's own change and
    whether the whole mix has a breakpoint there. Event bins are listed below.
    """
    if found is None:
        return ""
    bins = mix.bin_labels
    colors = dict(mix.senses)

    def span(first: int, last: int) -> str:
        return bins[first] if first == last else f"{bins[first]} to {bins[last]}"

    def dot(sense: str) -> str:
        return (
            '<span class="communityDot" style="background: '
            f'{html_escape(colors.get(sense, OTHER_SENSE_COLOR))}"></span>'
        )

    def change(shift: SenseShift, note: str = "") -> str:
        arrow = "↑" if shift.after > shift.before else "↓"
        title = f' title="{html_escape(note)}"' if note else ""
        return (
            f"<span{title}>{dot(shift.sense)}{html_escape(shift.sense)} {arrow} "
            f"({shift.before:.0%} → {shift.after:.0%})</span>"
        )

    # (bin, mix breakpoint or None, sense breakpoint or None), in axis order.
    items = sorted(
        [(point.bin_index, point, None) for point in found.breakpoints]
        + [(point.bin_index, None, point) for sense in found.senses for point in sense.breakpoints],
        key=lambda entry: (entry[0], entry[1] is None),
    )
    moments: list[list[tuple[int, Breakpoint | None, Breakpoint | None]]] = []
    for entry in items:
        if moments and entry[0] - moments[-1][-1][0] <= CHANGE_MIN_PERIOD_BINS:
            moments[-1].append(entry)
        else:
            moments.append([entry])

    rows: list[tuple[int, str]] = []
    for moment in moments:
        years = sorted({bin_index for bin_index, _mix, _sense in moment})
        whole = [point for _bin, point, _sense in moment if point is not None]
        own = [point for _bin, _mix, point in moment if point is not None]
        changed = [
            change(shift, f"{bins[point.bin_index]}; h {point.shift:.2f} (at least "
                          f"{point.shift_low:.2f}); range {span(point.low, point.high)}, "
                          f"support {point.support:.0%}")
            for point in own for shift in point.senses
        ] or [change(shift) for point in whole for shift in point.senses]
        mixed = "; ".join(
            f'<span title="range {html_escape(span(point.low, point.high))}, support '
            f'{point.support:.0%}">{html_escape(bins[point.bin_index])}: shifts '
            f"{point.shift:.0%} (at least {point.shift_low:.0%})</span>"
            for point in whole
        ) or "no breakpoint"
        rows.append((years[0], (
            "<tr>"
            f"<td>{html_escape(span(years[0], years[-1]))}</td>"
            f"<td>{', '.join(changed)}</td>"
            f"<td>{mixed}</td>"
            "</tr>"
        )))
    # Episodes, of the mix or of single senses, that overlap are one row.
    spells = sorted(
        [(episode.first, episode.last, episode, None) for episode in found.episodes]
        + [(episode.first, episode.last, None, episode)
           for sense in found.senses for episode in sense.episodes],
        key=lambda entry: (entry[0], entry[2] is None),
    )
    grouped: list[list[tuple[int, int, Episode | None, Episode | None]]] = []
    for entry in spells:
        if grouped and entry[0] <= max(last for _first, last, _mix, _sense in grouped[-1]):
            grouped[-1].append(entry)
        else:
            grouped.append([entry])
    for group in grouped:
        first = min(entry[0] for entry in group)
        last = max(entry[1] for entry in group)
        whole = [episode for _first, _last, episode, _sense in group if episode is not None]
        own = [episode for _first, _last, _mix, episode in group if episode is not None]
        changed = [
            change(shift, f"{span(episode.first, episode.last)} against the same number of "
                          f"bins on each side; h {episode.shift:.2f} (at least "
                          f"{episode.shift_low:.2f}); support {episode.support:.0%}")
            for episode in own for shift in episode.senses
        ] or [change(shift) for episode in whole for shift in episode.senses]
        mixed = "; ".join(
            f'<span title="support {episode.support:.0%}">'
            f"{html_escape(span(episode.first, episode.last))}: shifts {episode.shift:.0%} "
            f"(at least {episode.shift_low:.0%})</span>"
            for episode in whole
        ) or "no episode"
        rows.append((first, (
            '<tr class="episodeRow">'
            f"<td>{html_escape(span(first, last))}, then back</td>"
            f"<td>{', '.join(changed)}</td>"
            f"<td>{mixed}</td>"
            "</tr>"
        )))
    rows = [row for _first, row in sorted(rows, key=lambda entry: entry[0])]
    # One line per event bin: each sense's own event once, or the mix's
    # largest changes where no sense has one.
    listed = []
    for bin_index in sorted(
        {event.bin_index for event in found.events}
        | {event.bin_index for sense in found.senses for event in sense.events}
    ):
        whole = [event for event in found.events if event.bin_index == bin_index]
        own = [event for sense in found.senses for event in sense.events
               if event.bin_index == bin_index]
        changed = [
            change(shift, f"h {event.shift:.2f} (at least {event.shift_low:.2f}) against the "
                          f"{CHANGE_EVENT_NEIGHBOURS} bins on each side")
            for event in own for shift in event.senses
        ] or [change(shift) for event in whole for shift in event.senses]
        note = "".join(
            f'; <span class="chartN">whole mix shifts {event.shift:.0%}</span>' for event in whole
        )
        listed.append(
            f"<li><strong>{html_escape(bins[bin_index])}</strong>: {', '.join(changed)}{note}</li>"
        )
    periods = " | ".join(html_escape(span(first, last)) for first, last in found.periods)
    method = (
        f"A row is a moment: breakpoints of the whole {item} mix or of single {item}s "
        f"within {CHANGE_MIN_PERIOD_BINS} bins of each other, or an episode (\"then back\"): "
        f"a run of at least {CHANGE_MIN_PERIOD_BINS} bins unlike the equally long stretches "
        "just before and after it, which are closer to each other than to the run, found by "
        "the same tests and calibrated on the same search; it is a change that returns, and "
        "is left out of the periods, so that breakpoints mark lasting changes. "
        f"Each {item}'s change is its "
        f"own breakpoint (its share against the rest of the concept), or, where no {item} "
        f"has one, the largest changes at the mix's breakpoint; hover for its effect, range "
        f"and support. The whole mix is segmented into periods of at least "
        f"{CHANGE_MIN_PERIOD_BINS} bins with one {item} mix, exactly (dynamic programming "
        "over a multinomial likelihood). A mix breakpoint must pass a permutation test of "
        f"the bins between resampling units at {CHANGE_LEVEL:.0%} and shift at least "
        f"{CHANGE_MIN_SHIFT:.0%} of the usage (the share of occurrences whose {item} would "
        f"have to change) at its lower {CHANGE_LEVEL:.0%} bootstrap bound. A single "
        f"{item}'s breakpoint, by the same method on its share, must change the share by "
        f"Cohen's h of at least {SENSE_MIN_EFFECT:g} (h = |2 asin √p₁ - 2 asin √p₂|; 0.2 is "
        f"a small effect, and a change in a rare {item} counts more than the same change in "
        f"a common one) and pass one permutation threshold for all {item}s together. Event "
        "bins stand out from the two bins on each side by the same tests and are left out "
        "of the segmentation, so that a one-bin spike is not a period. Range and support: "
        f"breakpoints within {CHANGE_MIN_PERIOD_BINS} bins in {BOOTSTRAP_RESAMPLES} "
        "bootstrap resamples of units."
    )
    return "\n".join([
        '<div class="changePoints">' if item == "sense"
        else f'<div class="changePoints {item}Changes">',
        "<h4>Change points</h4>" if item == "sense"
        else f"<h5>{item.capitalize()} change points</h5>",
        (
            '<table class="changeTable"><thead><tr><th>When</th>'
            f"<th>What changed</th><th>Whole {item} mix</th>"
            f"</tr></thead><tbody>{''.join(rows)}</tbody></table>"
            if rows else "<p>No breakpoint passes the tests.</p>"
        ),
        (
            '<p><strong>One-bin events:</strong></p><ul class="eventList">'
            + "".join(listed) + "</ul>"
            if listed else ""
        ),
        f'<p class="plotCaption"><strong>Mix periods:</strong> {periods}</p>',
        '<details class="plotCaption"><summary>How change points are found</summary>'
        f"<p>{html_escape(method)}</p></details>",
        "</div>",
    ])


def _render_word_mix(words: WordMix | None) -> str:
    """The word-mix chart and its change points; nothing for a one-word concept."""
    if words is None:
        return ""
    caption = (
        "Each word's share of the sampled occurrences per bin, stacked. A word is the "
        "allow rule that admits an occurrence's form, as written in the rules file or "
        "named by its word= option, so that rules with one word= count together; a "
        "rule with context= counts only for forms no other allow rule admits. Up to "
        f"{MAX_DISPLAY_SENSES} words, the rest as Other; the dashed line (right axis) is "
        "the number of sampled occurrences per bin."
    )
    return "\n".join([
        '<div class="binnedSensePlot">',
        "<h4>Word mix over the axis</h4>",
        _chart_data("wordMix", "data-word-mix", _mix_data(words.mix, words.change_points)),
        f'<p class="plotCaption">{html_escape(caption)}</p>',
        "</div>",
        _render_change_points(words.change_points, words.mix, "word"),
    ])


def _render_frequency(frequency: Frequency | None) -> str:
    """The frequency chart and its change points."""
    if frequency is None:
        return ""
    found = frequency.change_points
    bins = frequency.bin_labels

    def span(first: int, last: int) -> str:
        return bins[first] if first == last else f"{bins[first]} to {bins[last]}"

    def rates(shifts: tuple[SenseShift, ...]) -> str:
        return "; ".join(f"{shift.before:.2f} → {shift.after:.2f}" for shift in shifts)

    caption = (
        "Observations per million words of the documents in each bin, estimated from "
        "the sample (sampled observations over the bin's words times the sampled share). "
        "Words are runs of letters and digits in the scanned text; each exact-duplicate "
        "document counts once, but near-duplicate documents count separately while the "
        "concept counts each near-duplicate group once, so heavily reprinted text lowers "
        f"the rate. The band is a {INTERVAL_LEVEL:.0%} interval, the wider of a bootstrap "
        "over resampling units and the exact Poisson interval on the sampled count."
    )
    parts = [
        '<div class="binnedSensePlot">',
        "<h4>Frequency over the axis</h4>",
        _chart_data("frequencyChart", "data-frequency", {
            "bins": bins,
            "rates": frequency.rates,
            "low": frequency.low,
            "high": frequency.high,
            "occurrences": frequency.occurrences,
            "words": frequency.words,
            "categorical": frequency.categorical,
            "xTitle": frequency.x_title,
            "breakpoints": [] if found is None else [p.bin_index for p in found.breakpoints],
            "events": [] if found is None else [e.bin_index for e in found.events],
            "episodes": [] if found is None
            else [[episode.first, episode.last] for episode in found.episodes],
        }),
        f'<p class="plotCaption">{html_escape(caption)}</p>',
        "</div>",
    ]
    if found is not None:
        rows = [
            "<tr>"
            f"<td>{html_escape(bins[point.bin_index])}</td>"
            f"<td>{html_escape(span(point.low, point.high))}, {point.support:.0%}</td>"
            f"<td>x{math.exp(point.shift):.2f} (at least x{math.exp(point.shift_low):.2f})</td>"
            f"<td>{rates(point.senses)}</td>"
            "</tr>"
            for point in found.breakpoints
        ]
        events = [
            f"{html_escape(bins[event.bin_index])} (x{math.exp(event.shift):.2f}, at least "
            f"x{math.exp(event.shift_low):.2f}): {rates(event.senses)} per million words"
            for event in found.events
        ]
        episodes = [
            f"{html_escape(span(episode.first, episode.last))}, then back "
            f"(x{math.exp(episode.shift):.2f}, at least x{math.exp(episode.shift_low):.2f}): "
            f"{rates(episode.senses)} per million words"
            for episode in found.episodes
        ]
        periods = " | ".join(html_escape(span(first, last)) for first, last in found.periods)
        test = (
            "Periods of a stable rate, by the same method as the sense mix on two columns "
            "per bin (sampled occurrences and the rest of the bin's words). A breakpoint "
            f"must change the rate by a factor of at least {FREQUENCY_MIN_RATIO:g} at its "
            f"lower {CHANGE_LEVEL:.0%} bootstrap bound, given in brackets, and pass a "
            f"permutation test at {CHANGE_LEVEL:.0%} that places each resampling unit's "
            "occurrences in a random bin in proportion to the bins' words. The bootstrap "
            "keeps the words fixed. An episode is a run of at least "
            f"{CHANGE_MIN_PERIOD_BINS} bins whose rate differs from the equally long "
            "stretches just before and after it, which are closer to each other than to the "
            "run, by the same tests; it is left out of the periods."
        )
        parts += [
            '<div class="changePoints frequencyChanges">',
            "<h5>Frequency change points</h5>",
            (
                '<table class="changeTable"><thead><tr><th>Breakpoint</th>'
                "<th>Range, support</th><th>Rate ratio</th><th>Per million words</th>"
                f"</tr></thead><tbody>{''.join(rows)}</tbody></table>"
                if rows else "<p>No breakpoint passes both tests.</p>"
            ),
            (
                "<p><strong>Episodes:</strong> " + "; ".join(episodes) + "</p>"
                if episodes else ""
            ),
            (
                '<p><strong>One-bin events:</strong></p><ul class="eventList">'
                + "".join(f"<li>{event}</li>" for event in events) + "</ul>"
                if events else ""
            ),
            f'<p class="plotCaption"><strong>Periods:</strong> {periods}</p>',
            '<details class="plotCaption"><summary>How change points are found</summary>'
            f"<p>{html_escape(test)}</p></details>",
            "</div>",
        ]
    return "\n".join(parts)


def _render_drift(drift: Drift | None) -> str:
    """Each drift axis: its chart, change points, and the words and passages of its ends."""
    if drift is None:
        return ""
    spans = " | ".join(html_escape(label) for label in drift.spans)
    caption = (
        "Directions along which the concept's contexts change, found from the data: the "
        "occurrences' vectors (each word form centered, so that a word replacing another "
        f"is not a change) are averaged over {len(drift.spans)} spans of about equal "
        "occurrence counts, and the principal axes of the variation between the span "
        "averages are kept while each passes a permutation test that moves whole "
        f"resampling units between spans (at {CHANGE_LEVEL:.0%}, at most "
        f"{DRIFT_MAX_AXES} axes). Each axis has a {MINUS_END.lower()} (-) and an "
        f"{PLUS_END.lower()} (+) side, oriented so that the later spans lie toward "
        f"{PLUS_END.lower()}. Spread: the range of the span averages in standard deviations "
        "of the occurrences, with the permuted spread's 95% quantile as the noise level. "
        "Each axis's chart splits every bin's occurrences at the median position over all "
        f"bins, {PLUS_END.lower()} side below, with change points as for the sense mix; "
        "faint bars have fewer than "
        f"{MIN_SHARE_SAMPLES} sampled occurrences. Words and passages of each end come from the "
        "occurrences farthest toward it relative to their own bin, so that what only "
        "differs between periods (spelling, OCR, the periodicals of the time) does not "
        "describe the axis; words are the context words most typical of that end "
        f"(log-odds with an informative Dirichlet prior, z above 1.96, at most "
        f"{DRIFT_WORDS}), each with up to {DRIFT_NEIGHBOURS} words found right next to it in "
        f"at least {DRIFT_NEIGHBOUR_CONTEXTS} of that end's contexts; passages come from "
        "different documents."
    )
    parts = [
        '<div class="binnedSensePlot driftPlot">',
        "<h4>Context drift over the axis</h4>",
        f'<p class="plotCaption"><strong>Spans:</strong> {spans}</p>',
        _render_drift_paths(drift),
    ]
    if not drift.axes:
        parts.append("<p>No direction of change passes the permutation test.</p>")
    for number, axis in enumerate(drift.axes, start=1):
        found = axis.change_points
        bins = axis.mix.bin_labels
        data = _mix_data(axis.mix, found)
        data["title"] = f"Axis {number}: occurrences on each side of the median"
        averages = " | ".join(
            f"{html_escape(label)}: {value:+.2f}"
            for label, value in zip(drift.spans, axis.span_means, strict=True)
        )
        breaks = (
            "; ".join(
                f"{html_escape(bins[point.bin_index])} "
                f"({_end_share(point.senses):s}, support {point.support:.0%})"
                for point in found.breakpoints
            ) or "none"
        ) if found is not None else "none"
        spells = "; ".join(
            f"{html_escape(bins[episode.first])} to {html_escape(bins[episode.last])}, then "
            f"back ({_end_share(episode.senses):s}, support {episode.support:.0%})"
            for episode in (() if found is None else found.episodes)
        )
        parts += [
            f"<h5>Axis {number}</h5>",
            '<div class="chipGrid">',
            _metric_chip("spread", f"{axis.spread:.2f} SD (noise {axis.null_spread:.2f})",
                         "Range of the span averages along the axis, in standard deviations "
                         "of the occurrences; in brackets the 95% quantile when spans are "
                         "permuted between units."),
            _metric_chip("share", f"{axis.share:.0%}",
                         "The axis's part of all variation between the span averages."),
            "</div>",
            f'<p class="plotCaption"><strong>Span averages (SD):</strong> {averages}</p>',
            _chart_data("driftTrend", "data-drift", data),
            f"<p><strong>Breakpoints:</strong> {breaks}</p>",
            f"<p><strong>Episodes:</strong> {spells}</p>" if spells else "",
            '<div class="geometryExamplesGrid">',
            # The earlier (-) end first, so the cards read in axis order.
            *(
                _render_drift_end(label, color, words, examples, concept_words)
                for label, color, words, examples, concept_words in zip(
                    (MINUS_END, PLUS_END), END_COLORS[::-1],
                    axis.words[::-1], axis.examples[::-1],
                    axis.concept_words[::-1] or ((), ()), strict=True,
                )
            ),
            "</div>",
        ]
    parts += [f'<p class="plotCaption">{html_escape(caption)}</p>', "</div>"]
    return "\n".join(parts)


def _render_drift_paths(drift: Drift) -> str:
    """Each sense's span averages on the drift axes; the report script draws the chart."""
    if not drift.paths:
        return ""
    two = len(drift.axes) > 1
    data = {
        "spans": drift.spans,
        "paths": [
            {"label": path.label, "color": path.color, "points": path.points}
            for path in drift.paths
        ],
        "twoAxes": two,
        "all": drift.paths[0].label,
        "ends": [
            {"label": label, "color": color}
            for label, color in zip((MINUS_END, PLUS_END), END_COLORS[::-1], strict=True)
        ],
    }
    layout = (
        "Axis 1 across, Axis 2 up; each path runs from its first span (light, outlined) "
        "to its last (dark, outlined); each axis's ends are named in their colors"
        if two else "the spans across, Axis 1 up"
    )
    caption = (
        f"The span averages of all occurrences (grey) and of each sense on the context-drift "
        f"axes below, in standard deviations of the occurrences: {layout}. A sense skips "
        f"spans with fewer than {DRIFT_MIN_SENSE_OCCURRENCES} of its occurrences. Paths that "
        "move together mean the whole concept drifts; a path that moves alone is a change "
        "within that sense."
    )
    return "\n".join([
        "<h5>Senses on the drift axes</h5>",
        _chart_data("driftPaths", "data-drift-paths", data),
        f'<p class="plotCaption">{html_escape(caption)}</p>',
    ])


def _end_share(shifts: tuple[SenseShift, ...]) -> str:
    """The share past the median before and after a breakpoint."""
    for shift in shifts:
        if shift.sense == PLUS_END:
            return f"{PLUS_END.lower()} {shift.before:.0%} → {shift.after:.0%}"
    return ""


def _render_drift_end(
    label: str, color: str, words: tuple[DriftWord, ...],
    examples: tuple[CommunityExample, ...],
    concept_words: tuple[tuple[str, float, float], ...] = (),
) -> str:
    """One end's card: its typical context words, grouped by concept word, and passages.

    A context word goes under the concept word that carries at least
    ``DRIFT_MAIN_TARGET`` of its contexts, the rest under "several concept
    words"; a concept of one word lists its context words flat.
    """

    def listed_word(item: DriftWord) -> str:
        nearby = "/".join(neighbour for neighbour, _count in item.neighbours)
        counts = "".join(
            f"; next to {neighbour} {count}" for neighbour, count in item.neighbours
        )
        targets = ", ".join(f"{target} {count}" for target, count in item.targets)
        title = f"z = {item.z:.1f}; in {item.contexts} contexts{counts}" + (
            f"; with concept words: {targets}" if targets else ""
        )
        shown = f"{item.word} ({nearby})" if nearby else item.word
        return f'<span title="{html_escape(title)}">{html_escape(shown)}</span>'

    def main(item: DriftWord) -> str | None:
        if not item.targets or not item.contexts:
            return None
        target, count = item.targets[0]
        return target if count >= DRIFT_MAIN_TARGET * item.contexts else None

    if not words:
        listed = "<p>No context word passes the test.</p>"
    elif not concept_words:
        listed = f"<p>{', '.join(listed_word(item) for item in words)}</p>"
    else:
        groups = [
            (f"{html_escape(word)} {here:.0%} ({overall:.0%} overall)",
             [item for item in words if main(item) == word])
            for word, here, overall in concept_words[:DRIFT_CONCEPT_WORDS]
        ]
        shown = {word for word, _here, _overall in concept_words[:DRIFT_CONCEPT_WORDS]}
        groups += [(f"{html_escape(word)} {here:.0%} ({overall:.0%} overall)",
                    [item for item in words if main(item) == word])
                   for word, here, overall in concept_words[DRIFT_CONCEPT_WORDS:]
                   if any(main(item) == word for item in words)]
        shown |= {word for word, _here, _overall in concept_words}
        mixed = [item for item in words if main(item) not in shown]
        if mixed:
            groups.append(("with several concept words", mixed))
        listed = '<ul class="conceptWords">' + "".join(
            f"<li><strong>{title}</strong>"
            + (f"<div>{', '.join(listed_word(item) for item in items)}</div>" if items else "")
            + "</li>"
            for title, items in groups
        ) + "</ul>"
    passages = "".join(
        f'<div class="geometryEndpoint"><p>{_render_example(example)}</p></div>'
        for example in examples
    )
    return (
        '<div class="geometryExampleCard">'
        f'<strong><span class="communityDot" style="background: {color}"></span>'
        f"{html_escape(label)}</strong>"
        "<p><strong>Typical context words</strong> (with their usual neighbours)"
        + (", by the concept word they mostly come with:" if concept_words else ":")
        + f"</p>{listed}{passages}</div>"
    )


def _render_sense_mix(mix: SenseMix, change_points: ChangePoints | None = None) -> str:
    """The sense-mix data; the report script draws the charts from it."""
    return _chart_data("senseMix", "data-sense-mix", _mix_data(mix, change_points))


def _mix_data(mix: SenseMix, change_points: ChangePoints | None) -> dict[str, object]:
    """A mix's chart data: counts, intervals, comparison and change points."""
    return {
        "bins": mix.bin_labels,
        "senses": [{"label": label, "color": color} for label, color in mix.senses],
        "counts": mix.counts,
        "categorical": mix.categorical,
        "xTitle": mix.x_title,
        "groups": mix.groups,
        "groupCounts": mix.group_counts,
        "otherGroup": COMPARISON_OTHER,
        "minShareSamples": MIN_SHARE_SAMPLES,
        "low": mix.low,
        "high": mix.high,
        "comparison": None if mix.comparison is None else {
            "bins": mix.comparison.bins,
            "totals": mix.comparison.totals,
            "shares": mix.comparison.shares,
            "low": mix.comparison.low,
            "high": mix.comparison.high,
        },
        "breakpoints": [] if change_points is None
        else [point.bin_index for point in change_points.breakpoints],
        "events": [] if change_points is None
        else [event.bin_index for event in change_points.events],
        "episodes": [] if change_points is None
        else [[episode.first, episode.last] for episode in change_points.episodes],
        "senseChanges": {} if change_points is None else {
            sense.sense: {
                "breakpoints": [point.bin_index for point in sense.breakpoints],
                "events": [event.bin_index for event in sense.events],
                "episodes": [[episode.first, episode.last] for episode in sense.episodes],
            }
            for sense in change_points.senses
        },
    }


def _chart_data(class_name: str, attribute: str, data: object) -> str:
    import json

    encoded = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return f'<div class="{class_name}" {attribute}="{html_escape(encoded)}"></div>'


def _metric_chip(label: str, value: str, tooltip: str) -> str:
    return "\n".join(
        [
            f'<div class="chip" title="{html_escape(tooltip)}">',
            f'<span class="chipLabel">{html_escape(label)}</span>',
            f'<span class="chipValue">{html_escape(value)}</span>',
            "</div>",
        ]
    )


def _render_binned_community_row(
    community: BinnedCommunitySummary, *, categorical: bool = False,
) -> str:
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
            f'<div class="binnedSenseCluster" data-sense="{html_escape(community.label)}">',
            '<div class="inventoryCommunityHeader">',
            (
                '<strong class="inventoryCommunityLabel">'
                f'<span class="communityDot" '
                f'style="background: {html_escape(community.color)}"></span>'
                f"{html_escape(community.label)}</strong>"
            ),
            f'<span class="inventoryCommunitySize">{community.size:,} '
            f'{"groups" if categorical else "samples"}</span>',
            f'<span class="inventoryShare">{community.share * 100:.1f}%</span>',
            "</div>",
            (
                '<div class="inventoryBar inventoryBarCurrent">'
                f'<span style="width: {community.share * 100:.1f}%; '
                f'background: {html_escape(community.color)}"></span></div>'
            ),
            f'<div class="senseTrend" data-sense-trend="{html_escape(community.label)}"></div>',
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


def _render_example(example: CommunityExample) -> str:
    if example.highlight_start is not None and example.highlight_end is not None:
        snippet = _centered_snippet_at(
            example.context_text,
            example.highlight_start,
            example.highlight_end,
        )
    else:
        snippet = _centered_snippet(example.context_text, example.term)
    label = " · ".join([example.label, *example.fields])
    value = f'<span class="exampleTimestamp">{html_escape(label)}</span>'
    return f"{value}{snippet}"


def html_escape(value: str) -> str:
    import html

    return html.escape(value)
