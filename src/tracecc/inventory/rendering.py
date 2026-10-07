"""HTML rendering of sense inventories and their examples."""

from __future__ import annotations

import re

from tracecc.inventory.model import (
    EXAMPLE_SNIPPET_WIDTH,
    MAX_DISPLAY_SENSES,
    VISIBLE_EXAMPLES,
    CommunityExample,
    GeometryEndpointExample,
    TimelineCommunitySummary,
    TimelineSenseInventory,
)
from tracecc.inventory.scoring import score_band


def render_timeline_sense_inventory_html(inventory: TimelineSenseInventory | None) -> str:
    if inventory is None:
        return ""
    change_score = inventory.change_score
    band = score_band(change_score.score)
    chips = [
        _metric_chip(
            "Score",
            f"{change_score.score:.4f} · {band.capitalize()}",
            "Ranking score: NMI(T;S) above the permutation null mean, times reliability. "
            "Zero when the concept is ineligible for ranking gates. Qualitative band: "
            "very low < 0.01, low < 0.05, medium < 0.15, high < 0.30, otherwise very high.",
        ),
        _metric_chip(
            "NMI(T;S)",
            f"{change_score.nmi_time_sense:.4f}",
            "Normalized mutual information between time bins and senses: how much "
            "knowing the time of an occurrence tells you about its sense. Minor senses "
            "beyond the top 10 are aggregated into an 'other' bucket.",
        ),
        _metric_chip(
            "null z",
            f"{change_score.null_z:.2f}",
            "Standard deviations above the mean score of time-shuffled permutation nulls.",
        ),
        _metric_chip(
            "reliability",
            f"{change_score.reliability:.2f}",
            "Product of coverage gates: effective documents, active time bins, "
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
            "change type",
            change_score.dominant_change_type,
            "Temporal diagnostic with the largest advantage over its time-shuffle null "
            "(z >= 2), among supported senses (>= 5% of occurrences): early-late "
            "redistribution, sense emergence, or temporal concentration. When null "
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
        f"Leiden inventory over {inventory.sampled_nodes:,} sampled occurrences "
        f"from {inventory.available_nodes:,} available "
        f"(cap {inventory.max_sample:,}, mutual k={inventory.realized_mutual_k}, "
        f"density {inventory.graph_density:.3f}, CPM resolution {inventory.resolution:g}, "
        f"{change_score.ranking_bin} bins). "
        "Sense metrics use a Laplace-smoothed (alpha = 0.5) time x sense table; "
        "senses beyond the top 10 aggregate into an 'other' bucket."
    )
    community_rows = "\n".join(
        _render_timeline_community_row(community)
        for community in inventory.communities[:MAX_DISPLAY_SENSES]
    )
    return "\n".join(
        [
            '<section class="senseInventory timelineSenseInventory">',
            "<h4>Whole-timeline sense mix</h4>",
            '<div class="senseInventoryIntro">',
            f'<p class="inventorySampling">{html_escape(sampling_note)}</p>',
            '<div class="chipGrid">',
            *chips,
            "</div>",
            status,
            "</div>",
            '<div class="timelineSensePlot">',
            (
                f'<img src="{inventory.plot_uri}" '
                f'alt="Whole-timeline sense mix for {html_escape(inventory.concept_id)}">'
            ),
            f'<p class="plotCaption">Plot smoothing: {html_escape(inventory.bucket_label)}.</p>',
            "</div>",
            '<div class="timelineSensePlot geometryPcaPlot">',
            "<h4>Context geometry</h4>",
            (
                f'<img src="{inventory.geometry_plot_uri}" '
                f'alt="PCA of contextual occurrences and yearly frame paths for '
                f'{html_escape(inventory.concept_id)}">'
            ),
            f'<p class="plotCaption">{html_escape(inventory.geometry_plot_caption)}</p>',
            "</div>",
            (
                _render_geometry_endpoint_examples(inventory.geometry_examples)
                if inventory.geometry_examples else ""
            ),
            '<div class="timelineSenseClusters">',
            community_rows or '<p class="inventoryEmpty">No communities were detected.</p>',
            "</div>",
            "</section>",
        ]
    )


def _render_geometry_endpoint_examples(examples: list[GeometryEndpointExample]) -> str:
    by_frame: dict[str, list[GeometryEndpointExample]] = {}
    for item in examples:
        by_frame.setdefault(item.frame_label, []).append(item)
    cards = []
    for frame_label, endpoints in by_frame.items():
        endpoint_rows = []
        for item in endpoints:
            language = f" · {html_escape(item.example.language)}" if item.example.language else ""
            endpoint_rows.append(
                '<div class="geometryEndpoint">'
                f'<span class="geometryEndpointTitle">{html_escape(item.position)} '
                f'· {item.year}{language}</span>'
                f'<p>{_render_example(item.example)}</p>'
                '</div>'
            )
        cards.append(
            '<div class="geometryExampleCard">'
            f'<strong><span class="communityDot" style="background: '
            f'{html_escape(endpoints[0].color)}"></span>{html_escape(frame_label)}</strong>'
            + "".join(endpoint_rows)
            + '</div>'
        )
    return "\n".join([
        '<div class="geometryExamples">',
        '<h5>Passages at the path endpoints</h5>',
        '<p class="plotCaption">Each passage is a real occurrence nearest its '
        'frame-year average in the full frame-processed embedding space.</p>',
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


def _render_timeline_community_row(community: TimelineCommunitySummary) -> str:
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
            '<div class="timelineSenseCluster">',
            '<div class="inventoryCommunityHeader">',
            (
                '<strong class="inventoryCommunityLabel">'
                f'<span class="communityDot" '
                f'style="background: {html_escape(community.color)}"></span>'
                f"{html_escape(community.label)}</strong>"
            ),
            f'<span class="inventoryCommunitySize">{community.size:,} samples</span>',
            f'<span class="inventoryShare">{community.share * 100:.1f}%</span>',
            "</div>",
            (
                '<div class="inventoryBar inventoryBarCurrent">'
                f'<span style="width: {community.share * 100:.1f}%; '
                f'background: {html_escape(community.color)}"></span></div>'
            ),
            '<div class="timelineSensePlot">',
            (
                f'<img src="{community.plot_uri}" '
                f'alt="Timeline for {html_escape(community.label)}">'
                if community.plot_uri
                else ""
            ),
            "</div>",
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
    timestamp = f'<span class="exampleTimestamp">{html_escape(example.timestamp)}</span>'
    return f"{timestamp}{snippet}"


def html_escape(value: str) -> str:
    import html

    return html.escape(value)
