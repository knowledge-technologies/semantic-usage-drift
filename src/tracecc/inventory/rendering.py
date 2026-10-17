"""HTML rendering of sense inventories and their examples."""

from __future__ import annotations

import math
import re

from tracecc.inventory.model import (
    BOOTSTRAP_RESAMPLES,
    CHANGE_LEVEL,
    CHANGE_MIN_PERIOD_BINS,
    CHANGE_MIN_SHIFT,
    COMPARISON_OTHER,
    DRIFT_MAX_AXES,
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
    ChangePoints,
    CommunityExample,
    Drift,
    Frequency,
    GeometryEndpointExample,
    GeometryProjection,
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
            _render_drift(inventory.drift),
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
            '<div class="binnedSensePlot geometryPcaPlot">',
            "<h4>Context geometry</h4>",
            _render_geometry(inventory.geometry),
            f'<p class="plotCaption">{html_escape(inventory.geometry_plot_caption)}</p>',
            "</div>",
            (
                _render_geometry_endpoint_examples(
                    inventory.geometry_examples, categorical=inventory.metadata_dtype == "category"
                )
                if inventory.geometry_examples else ""
            ),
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
    charted = {label for label, _color in inventory.geometry.senses}
    charted |= {label for label, _color in inventory.sense_mix.senses}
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
    """Periods, breakpoints and event bins as a table under a mix of senses or words."""
    if found is None:
        return ""
    bins = mix.bin_labels
    colors = dict(mix.senses)
    title = item.capitalize()

    def span(first: int, last: int) -> str:
        return bins[first] if first == last else f"{bins[first]} to {bins[last]}"

    def changes(shifts: tuple[SenseShift, ...]) -> str:
        return "; ".join(
            f'<span class="communityDot" style="background: '
            f'{html_escape(colors.get(shift.sense, OTHER_SENSE_COLOR))}"></span>'
            f"{html_escape(shift.sense)} {shift.before:.0%} → {shift.after:.0%}"
            for shift in shifts
        )

    periods = " | ".join(html_escape(span(first, last)) for first, last in found.periods)
    rows = [
        "<tr>"
        f"<td>{html_escape(bins[point.bin_index])}</td>"
        f"<td>{html_escape(span(point.low, point.high))}, {point.support:.0%}</td>"
        f"<td>{point.shift:.0%} (at least {point.shift_low:.0%})</td>"
        f"<td>{changes(point.senses)}</td>"
        "</tr>"
        for point in found.breakpoints
    ]
    events = [
        f"{html_escape(bins[event.bin_index])} ({event.shift:.0%} shifted, at least "
        f"{event.shift_low:.0%}, "
        f"{event.samples:,} sampled): {changes(event.senses)}"
        for event in found.events
    ]
    sense_rows = [
        "<tr>"
        f"<td>{changes(point.senses)}</td>"
        f"<td>{html_escape(bins[point.bin_index])}</td>"
        f"<td>{html_escape(span(point.low, point.high))}, {point.support:.0%}</td>"
        f"<td>{point.shift:.2f} (at least {point.shift_low:.2f})</td>"
        "</tr>"
        for sense in found.senses
        for point in sense.breakpoints
    ]
    sense_events = [
        f"{html_escape(bins[event.bin_index])} ({changes(event.senses)}, h {event.shift:.2f}, "
        f"at least {event.shift_low:.2f}, {event.samples:,} sampled)"
        for sense in found.senses
        for event in sense.events
    ]
    sense_caption = (
        f"Each {item}'s own change points, by the same method on its share against the "
        f"rest of the concept: a breakpoint must change the share by Cohen's h of at least "
        f"{SENSE_MIN_EFFECT:g} (h = |2 asin √p₁ - 2 asin √p₂|; 0.2 is a small effect, and a "
        f"change in a rare {item} counts more than the same change in a common one), and "
        f"pass one permutation threshold for all {item}s together. The shares change in "
        f"step, so one change can appear in several {item}s."
        + (" The per-sense charts mark them." if item == "sense" else "")
    )
    caption = (
        f"A period is a run of bins with one {item} mix; a breakpoint starts a new period. "
        "The segmentation is exact (dynamic programming over a multinomial likelihood) "
        f"with periods of at least {CHANGE_MIN_PERIOD_BINS} bins. A breakpoint must pass "
        f"a permutation test of the bins between resampling units at {CHANGE_LEVEL:.0%} and "
        f"shift at least {CHANGE_MIN_SHIFT:.0%} of the usage (the share of occurrences whose "
        f"{item} would have to change between the two periods) at its lower "
        f"{CHANGE_LEVEL:.0%} bootstrap bound, given in brackets. Event bins stand out from "
        "the two bins on each side by the same two tests and are left out of the "
        "segmentation, so that a one-bin spike is not a period. "
        f"Range and support: breakpoints within {CHANGE_MIN_PERIOD_BINS} bins "
        f"in {BOOTSTRAP_RESAMPLES} bootstrap resamples of units."
    )
    return "\n".join([
        '<div class="changePoints">' if item == "sense"
        else f'<div class="changePoints {item}Changes">',
        "<h4>Change points</h4>" if item == "sense" else f"<h5>{title} change points</h5>",
        f"<p><strong>Periods:</strong> {periods}</p>",
        (
            '<table class="changeTable"><thead><tr><th>Breakpoint</th>'
            f"<th>Range, support</th><th>Usage shifted</th><th>Largest changes</th>"
            f"</tr></thead><tbody>{''.join(rows)}</tbody></table>"
            if rows else "<p>No breakpoint passes both tests.</p>"
        ),
        (
            "<p><strong>Event bins:</strong></p><ul>"
            + "".join(f"<li>{event}</li>" for event in events) + "</ul>"
            if events else ""
        ),
        f'<p class="plotCaption">{html_escape(caption)}</p>',
        f"<h5>Change points by {item}</h5>",
        (
            f'<table class="changeTable"><thead><tr><th>{title}</th><th>Breakpoint</th>'
            "<th>Range, support</th><th>Effect (h)</th>"
            f"</tr></thead><tbody>{''.join(sense_rows)}</tbody></table>"
            if sense_rows else f"<p>No {item} has a breakpoint that passes both tests.</p>"
        ),
        (
            f"<p><strong>Event bins by {item}:</strong></p><ul>"
            + "".join(f"<li>{event}</li>" for event in sense_events) + "</ul>"
            if sense_events else ""
        ),
        f'<p class="plotCaption">{html_escape(sense_caption)}</p>',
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
        periods = " | ".join(html_escape(span(first, last)) for first, last in found.periods)
        test = (
            "Periods of a stable rate, by the same method as the sense mix on two columns "
            "per bin (sampled occurrences and the rest of the bin's words). A breakpoint "
            f"must change the rate by a factor of at least {FREQUENCY_MIN_RATIO:g} at its "
            f"lower {CHANGE_LEVEL:.0%} bootstrap bound, given in brackets, and pass a "
            f"permutation test at {CHANGE_LEVEL:.0%} that places each resampling unit's "
            "occurrences in a random bin in proportion to the bins' words. The bootstrap "
            "keeps the words fixed."
        )
        parts += [
            '<div class="changePoints frequencyChanges">',
            "<h5>Frequency change points</h5>",
            f"<p><strong>Periods:</strong> {periods}</p>",
            (
                '<table class="changeTable"><thead><tr><th>Breakpoint</th>'
                "<th>Range, support</th><th>Rate ratio</th><th>Per million words</th>"
                f"</tr></thead><tbody>{''.join(rows)}</tbody></table>"
                if rows else "<p>No breakpoint passes both tests.</p>"
            ),
            (
                "<p><strong>Event bins:</strong></p><ul>"
                + "".join(f"<li>{event}</li>" for event in events) + "</ul>"
                if events else ""
            ),
            f'<p class="plotCaption">{html_escape(test)}</p>',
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
        f"{DRIFT_MAX_AXES} axes). The + end is where the later spans lie. Spread: the "
        "range of the span averages in standard deviations of the occurrences, with "
        "the permuted spread's 95% quantile as the noise level. The chart gives each "
        "bin's share of occurrences past the median toward the + end, with change "
        "points as for the sense mix. Words and passages of each end come from the "
        "occurrences farthest toward it relative to their own bin, so that what only "
        "differs between periods (spelling, OCR, the periodicals of the time) does not "
        "describe the axis; words are the context words most typical of that end "
        "(log-odds with an informative Dirichlet prior, z above 1.96)."
    )
    parts = [
        '<div class="binnedSensePlot driftPlot">',
        "<h4>Context drift over the axis</h4>",
        f'<p class="plotCaption"><strong>Spans:</strong> {spans}</p>',
    ]
    if not drift.axes:
        parts.append("<p>No direction of change passes the permutation test.</p>")
    for number, axis in enumerate(drift.axes, start=1):
        found = axis.change_points
        bins = axis.mix.bin_labels
        data = _mix_data(axis.mix, found)
        data["title"] = f"Axis {number}: share past the median toward the + end"
        data["senseChanges"] = {"+ end": {
            "breakpoints": data["breakpoints"], "events": data["events"],
        }}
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
            '<div class="geometryExamplesGrid">',
            *(
                _render_drift_end(label, color, words, examples)
                for label, color, words, examples in zip(
                    ("+ end", "- end"), ("#c2410c", "#2563eb"), axis.words, axis.examples,
                    strict=True,
                )
            ),
            "</div>",
        ]
    parts += [f'<p class="plotCaption">{html_escape(caption)}</p>', "</div>"]
    return "\n".join(parts)


def _end_share(shifts: tuple[SenseShift, ...]) -> str:
    """The share past the median before and after a breakpoint."""
    for shift in shifts:
        if shift.sense == "+ end":
            return f"{shift.before:.0%} → {shift.after:.0%} toward +"
    return ""


def _render_drift_end(
    label: str, color: str, words: tuple[tuple[str, float], ...],
    examples: tuple[CommunityExample, ...],
) -> str:
    listed = ", ".join(
        f'<span title="z = {score:.1f}">{html_escape(word)}</span>' for word, score in words
    ) or "no word passes the test"
    passages = "".join(
        f'<div class="geometryEndpoint"><p>{_render_example(example)}</p></div>'
        for example in examples
    )
    return (
        '<div class="geometryExampleCard">'
        f'<strong><span class="communityDot" style="background: {color}"></span>'
        f"{html_escape(label)}</strong>"
        f"<p><strong>Typical context words:</strong> {listed}</p>"
        f"{passages}</div>"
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
        "senseChanges": {} if change_points is None else {
            sense.sense: {
                "breakpoints": [point.bin_index for point in sense.breakpoints],
                "events": [event.bin_index for event in sense.events],
            }
            for sense in change_points.senses
        },
    }


def _render_geometry(geometry: GeometryProjection) -> str:
    """The projection data; the report script draws the geometry chart from it."""
    return _chart_data(
        "senseGeometry",
        "data-geometry",
        {
            "senses": [{"label": label, "color": color} for label, color in geometry.senses],
            "points": geometry.points,
            "paths": [{"sense": sense, "points": points} for sense, points in geometry.paths],
            "bins": geometry.bin_labels,
            "periods": geometry.period_labels,
            "categorical": geometry.categorical,
            "titles": [geometry.left_title, geometry.right_title],
        },
    )


def _chart_data(class_name: str, attribute: str, data: object) -> str:
    import json

    encoded = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return f'<div class="{class_name}" {attribute}="{html_escape(encoded)}"></div>'


def _render_geometry_endpoint_examples(
    examples: list[GeometryEndpointExample], *, categorical: bool = False,
) -> str:
    by_frame: dict[str, list[GeometryEndpointExample]] = {}
    for item in examples:
        by_frame.setdefault(item.frame_label, []).append(item)
    cards = []
    for frame_label, endpoints in by_frame.items():
        endpoint_rows = []
        for item in endpoints:
            endpoint_rows.append(
                '<div class="geometryEndpoint">'
                f'<span class="geometryEndpointTitle">{html_escape(item.position)} '
                f'· {html_escape(item.bin_label)}</span>'
                f'<p>{_render_example(item.example)}</p>'
                '</div>'
            )
        cards.append(
            f'<div class="geometryExampleCard" data-sense="{html_escape(frame_label)}">'
            f'<strong><span class="communityDot" style="background: '
            f'{html_escape(endpoints[0].color)}"></span>{html_escape(frame_label)}</strong>'
            + "".join(endpoint_rows)
            + '</div>'
        )
    return "\n".join([
        '<div class="geometryExamples">',
        "<h5>Passages near category centroids</h5>" if categorical else
        "<h5>Passages at the path endpoints</h5>",
        '<p class="plotCaption">Each passage is a real occurrence nearest its '
        'frame average in its bin, in the full frame-processed embedding space.</p>',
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
