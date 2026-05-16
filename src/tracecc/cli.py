"""Command line interface for tracecc."""

from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, cast

import pandas as pd
import typer

from tracecc.clean import clean_corpus_file
from tracecc.db import connect
from tracecc.ingest import ingest_corpus
from tracecc.sketch import DEFAULT_MIN_SUPPORT

DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_MAX_LENGTH = 128

app = typer.Typer(help="Diachronic concept change detection pipeline.")


@app.callback()
def main() -> None:
    """Run tracecc commands."""


@app.command()
def version() -> None:
    """Print the package version."""
    from tracecc import __version__

    typer.echo(__version__)


def resolve_support_thresholds(
    *,
    min_support: int | str | Sequence[int | str] | None,
    min_current_count: int | None,
    min_baseline_count: int | None,
) -> list[tuple[int, int, int]]:
    """Resolve support labels plus current/baseline thresholds."""
    if min_current_count is not None and min_current_count < 0:
        raise typer.BadParameter("min-current-count must be non-negative")
    if min_baseline_count is not None and min_baseline_count < 0:
        raise typer.BadParameter("min-baseline-count must be non-negative")
    if min_current_count is not None or min_baseline_count is not None:
        support = _parse_min_support_values(min_support)[0] if min_support is not None else 0
        current = support if min_current_count is None else min_current_count
        baseline = support if min_baseline_count is None else min_baseline_count
        label = current if current == baseline else 0
        return [(label, current, baseline)]
    return [(support, support, support) for support in _parse_min_support_values(min_support)]


def _parse_min_support_values(values: int | str | Sequence[int | str] | None) -> list[int]:
    raw_values: list[int | str]
    if values is None:
        raw_values = [DEFAULT_MIN_SUPPORT]
    elif isinstance(values, int | str):
        raw_values = [values]
    else:
        raw_values = list(values)

    parsed: list[int] = []
    for raw_value in raw_values:
        parts = str(raw_value).split(",")
        for part in parts:
            text = part.strip()
            if not text:
                continue
            try:
                support = int(text)
            except ValueError as error:
                raise typer.BadParameter("min-support values must be integers") from error
            if support < 0:
                raise typer.BadParameter("min-support must be non-negative")
            parsed.append(support)
    if not parsed:
        raise typer.BadParameter("min-support must contain at least one value")
    return parsed


@app.command()
def init_db(db: Annotated[Path, typer.Option("--db", help="DuckDB database path.")]) -> None:
    """Initialize an empty DuckDB database."""
    connection = connect(db)
    connection.close()
    typer.echo(f"Initialized {db}")


@app.command()
def clean_corpus(
    corpus: Annotated[Path, typer.Argument(help="Input CSV or Parquet corpus file.")],
    output: Annotated[Path, typer.Argument(help="Cleaned CSV or Parquet output file.")],
    text_col: Annotated[str, typer.Option("--text-col", help="Document text column.")] = "text",
    min_run_tokens: Annotated[
        int,
        typer.Option("--min-run-tokens", help="Minimum suspicious token run to delete."),
    ] = 3,
    clean_tolerance: Annotated[
        int,
        typer.Option("--clean-tolerance", help="Clean tokens allowed inside a suspicious run."),
    ] = 1,
    progress: Annotated[
        bool,
        typer.Option("--progress/--no-progress", help="Show progress bars."),
    ] = True,
) -> None:
    """Delete OCR image-artifact spans from a corpus before ingestion."""
    changed_rows, deleted_spans, deleted_chars = clean_corpus_file(
        corpus,
        output,
        text_col=text_col,
        min_run_tokens=min_run_tokens,
        clean_tolerance=clean_tolerance,
        show_progress=progress,
    )
    typer.echo(f"Wrote {output}")
    typer.echo(f"Changed {changed_rows} rows")
    typer.echo(f"Deleted {deleted_spans} spans / {deleted_chars} characters")


@app.command()
def ingest(
    corpus: Annotated[Path, typer.Argument(help="CSV or Parquet corpus file.")],
    db: Annotated[Path, typer.Option("--db", help="DuckDB database path.")],
    id_col: Annotated[str, typer.Option("--id-col", help="Document id column.")] = "document_id",
    text_col: Annotated[str, typer.Option("--text-col", help="Document text column.")] = "text",
    timestamp_col: Annotated[
        str,
        typer.Option("--timestamp-col", help="Timestamp column."),
    ] = "timestamp",
    metadata_cols: Annotated[
        str | None,
        typer.Option("--metadata-cols", help="Comma-separated metadata columns to preserve."),
    ] = None,
) -> None:
    """Ingest a CSV or Parquet corpus into DuckDB."""
    selected_metadata = (
        [column.strip() for column in metadata_cols.split(",") if column.strip()]
        if metadata_cols
        else None
    )
    connection = connect(db)
    try:
        count = ingest_corpus(
            connection,
            corpus,
            id_col=id_col,
            text_col=text_col,
            timestamp_col=timestamp_col,
            metadata_cols=selected_metadata,
        )
    finally:
        connection.close()
    typer.echo(f"Ingested {count} documents")


@app.command()
def segment_events(
    scores: Annotated[
        Path,
        typer.Argument(help="Raw drift score CSV or Parquet file."),
    ],
    out: Annotated[Path, typer.Option("--out", help="Segment output directory.")],
    concept_id: Annotated[
        str | None,
        typer.Option("--concept-id", help="Only segment one target concept."),
    ] = None,
    model: Annotated[
        str,
        typer.Option("--model", help="Ruptures cost model, e.g. l2 or rbf."),
    ] = "l2",
    penalty: Annotated[
        float | None,
        typer.Option("--penalty", help="Deprecated compatibility option; ignored."),
    ] = None,
    min_size: Annotated[
        int,
        typer.Option("--min-size", help="Minimum timeline points per segment."),
    ] = 2,
    jump: Annotated[
        int,
        typer.Option("--jump", help="Ruptures candidate subsampling step."),
    ] = 1,
    smooth: Annotated[
        int,
        typer.Option("--smooth", help="Rolling median width for the score signal."),
    ] = 1,
    event_stat: Annotated[
        str,
        typer.Option("--event-stat", help="Segment score used in event_scores: max, mean, median."),
    ] = "max",
) -> None:
    """Segment drift timelines into score-region diagnostic regimes."""
    from tracecc.reports import load_scores
    from tracecc.segments import segment_drift_timeline, write_segment_outputs

    segments, event_rows, candidate_rows = segment_drift_timeline(
        load_scores(scores),
        concept_id=concept_id,
        model=model,
        algorithm="pelt",
        penalty=penalty,
        n_bkps=None,
        min_size=min_size,
        jump=jump,
        smooth=smooth,
        event_stat=event_stat,
        include_candidates=True,
    )
    write_segment_outputs(
        segments=segments,
        events=event_rows,
        candidates=candidate_rows,
        out_dir=out,
    )
    typer.echo(f"Wrote {len(segments)} segments and {len(event_rows)} event rows to {out}")


@app.command()
def heatmap(
    scores: Annotated[
        Path,
        typer.Argument(help="Drift score CSV or Parquet file."),
    ],
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Output PNG path."),
    ] = None,
    top: Annotated[int, typer.Option("--top", help="Number of concepts to show.")] = 40,
    min_support: Annotated[
        int,
        typer.Option("--min-support", help="Minimum median right_count for a concept."),
    ] = 0,
) -> None:
    """Render a concept-by-time drift heatmap."""
    import re

    from tracecc.sketch import load_scores, parse_window_spec
    from tracecc.visualize import write_heatmap, write_heatmap_from_scores

    frame = load_scores(scores)
    if "scale" not in frame.columns:
        output_path = output or scores.with_name("drift_heatmap.png")
        written = write_heatmap(scores, output_path, top=top, min_support=min_support)
        typer.echo(f"Wrote {written}")
        return

    scale_values = cast(pd.Series, frame["scale"]).fillna("").astype(str)
    non_empty = cast(pd.Series, scale_values[scale_values.str.len() > 0])
    unique_scales = sorted(set(non_empty.tolist()))
    if len(unique_scales) <= 1:
        output_path = output or scores.with_name("drift_heatmap.png")
        written = write_heatmap(scores, output_path, top=top, min_support=min_support)
        typer.echo(f"Wrote {written}")
        return

    def _scale_sort_key(scale: str) -> tuple[float, str]:
        try:
            _label, delta = parse_window_spec(scale)
            return (delta.total_seconds(), scale)
        except ValueError:
            return (float("inf"), scale)

    def _slugify(text: str) -> str:
        slug = re.sub(r"[^0-9A-Za-z]+", "_", text).strip("_")
        return slug or "scale"

    base_output = output or scores.with_name("drift_heatmap.png")
    for scale in sorted(unique_scales, key=_scale_sort_key):
        scale_rows = cast(pd.DataFrame, frame[scale_values == scale])
        scale_output = base_output.with_name(
            f"{base_output.stem}_{_slugify(scale)}{base_output.suffix}"
        )
        written = write_heatmap_from_scores(
            scale_rows,
            scale_output,
            top=top,
            min_support=min_support,
            title=f"Concept Drift Scores ({scale})",
        )
        typer.echo(f"Wrote {written}")


@app.command()
def timeline(
    scores: Annotated[
        Path,
        typer.Argument(help="Drift score CSV or Parquet file."),
    ],
    concept_id: Annotated[str, typer.Argument(help="Concept id to plot.")],
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Output PNG path."),
    ] = None,
) -> None:
    """Render a single-concept drift timeline."""
    from tracecc.visualize import write_timeline

    output_path = output or scores.with_name(f"{concept_id}_timeline.png")
    written = write_timeline(scores, output_path, concept_id=concept_id)
    typer.echo(f"Wrote {written}")


@app.command()
def snippet_report(
    snippets: Annotated[
        Path,
        typer.Argument(help="Representative snippet CSV or Parquet file."),
    ],
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Output HTML path."),
    ] = None,
    db: Annotated[
        Path | None,
        typer.Option("--db", help="DuckDB database path for the sense inventory."),
    ] = None,
    concept_id: Annotated[
        str | None,
        typer.Option("--concept-id", help="Only render one target concept."),
    ] = None,
    top_periods: Annotated[
        int,
        typer.Option("--top-periods", help="Maximum periods to show per target."),
    ] = 3,
    period_selection: Annotated[
        str,
        typer.Option(
            "--period-selection",
            help="Period selection rule: top or auto. Auto uses a ranked-score elbow.",
        ),
    ] = "top",
    top_snippets: Annotated[
        int,
        typer.Option("--top-snippets", help="Snippets to show per side and period."),
    ] = 5,
    title: Annotated[
        str,
        typer.Option("--title", help="Report title."),
    ] = "High-Drift Representative Snippets",
    timeline_scores: Annotated[
        Path | None,
        typer.Option(
            "--timeline-scores",
            help="Raw drift score CSV or Parquet to embed shaded timelines.",
        ),
    ] = None,
) -> None:
    """Render a presentation-friendly representative snippet HTML report."""
    from tracecc.visualize import write_snippet_report

    output_path = output or snippets.with_name("snippet_report.html")
    written = write_snippet_report(
        snippets,
        output_path,
        db=db,
        concept_id=concept_id,
        top_periods=top_periods,
        period_selection=period_selection,
        top_snippets=top_snippets,
        title=title,
        timeline_scores=timeline_scores,
    )
    typer.echo(f"Wrote {written}")


@app.command()
def sense_report(
    db: Annotated[Path, typer.Option("--db", help="DuckDB database path.")],
    out: Annotated[Path, typer.Option("--out", help="Output HTML path.")],
    concept_id: Annotated[
        str | None,
        typer.Option("--concept-id", help="Only render one target concept."),
    ] = None,
    max_sample: Annotated[
        int,
        typer.Option("--max-sample", help="Maximum sampled document nodes per concept."),
    ] = 30000,
    context_words: Annotated[
        int,
        typer.Option("--context-words", help="Words of context on each side of the target."),
    ] = 10,
    ranking_bin: Annotated[
        str,
        typer.Option(
            "--ranking-bin",
            help="Shared calendar bin resolution for ranking: month, quarter, or year.",
        ),
    ] = "quarter",
    null_permutations: Annotated[
        int,
        typer.Option(
            "--null-permutations",
            help="Permutation count for bias-correcting the time/sense ranking score.",
        ),
    ] = 100,
    seed: Annotated[
        int,
        typer.Option("--seed", help="Random seed for timeline sampling."),
    ] = 13,
    title: Annotated[
        str,
        typer.Option("--title", help="Report title."),
    ] = "Whole-Timeline Sense Report",
) -> None:
    """Render a whole-timeline sense-cluster report from occurrence embeddings."""
    from tracecc.inventory import (
        render_timeline_sense_inventory_html,
        timeline_sense_inventory_for_concept,
    )

    if max_sample <= 0:
        raise typer.BadParameter("--max-sample must be positive")
    if context_words < 0:
        raise typer.BadParameter("--context-words must be non-negative")
    if ranking_bin not in {"month", "quarter", "year"}:
        raise typer.BadParameter("--ranking-bin must be one of: month, quarter, year")
    if null_permutations < 0:
        raise typer.BadParameter("--null-permutations must be non-negative")

    connection = connect(db)
    try:
        concepts = _document_embedding_concepts(connection)
        if concept_id is not None:
            concepts = [concept for concept in concepts if concept == concept_id]
        inventories = []
        for index, concept in enumerate(concepts, start=1):
            typer.echo(f"Building whole-timeline sense inventory {index} for {concept}...")
            inventory = timeline_sense_inventory_for_concept(
                connection,
                concept_id=concept,
                max_sample=max_sample,
                context_words=context_words,
                ranking_bin=ranking_bin,
                null_permutations=null_permutations,
                seed=seed,
            )
            if inventory is None:
                continue
            inventories.append(inventory)
        inventories.sort(
            key=lambda inventory: (
                -inventory.change_score.score,
                -inventory.change_score.nmi_time_sense,
                -inventory.available_nodes,
                inventory.concept_id,
            )
        )
        sections: list[str] = []
        for rank, inventory in enumerate(inventories, start=1):
            sections.append(
                "\n".join(
                    [
                        '<details class="target" open>',
                        (
                            "<summary>"
                            f"<h2>{rank}. {_html_escape(inventory.concept_id)}</h2>"
                            '<span class="targetSummaryMeta">'
                            f"score {inventory.change_score.score:.4f}; "
                            f"{inventory.available_nodes} occurrences</span>"
                            "</summary>"
                        ),
                        render_timeline_sense_inventory_html(inventory),
                        "</details>",
                    ]
                )
            )
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            _sense_report_html(
                title=title,
                concept_count=len(sections),
                sections=sections,
            ),
            encoding="utf-8",
        )
    finally:
        connection.close()
    typer.echo(f"Wrote {out}")


@app.command()
def suppress_duplicate_occurrences(
    db: Annotated[Path, typer.Option("--db", help="DuckDB database path.")],
    concept_id: Annotated[
        str | None,
        typer.Option("--concept-id", help="Only deduplicate one target concept."),
    ] = None,
    max_sample: Annotated[
        int,
        typer.Option("--max-sample", help="Maximum sampled occurrence embeddings per concept."),
    ] = 30000,
    passes: Annotated[
        int,
        typer.Option("--passes", help="Maximum sampled dedup passes per concept."),
    ] = 3,
    context_words: Annotated[
        int,
        typer.Option("--context-words", help="Words of context on each side of the target."),
    ] = 10,
    top_per_cluster: Annotated[
        int,
        typer.Option(
            "--top-per-cluster",
            help="Centroid-nearest occurrences to inspect before expanding a duplicate cluster.",
        ),
    ] = 100,
    min_cluster_size: Annotated[
        int,
        typer.Option("--min-cluster-size", help="Minimum cluster size considered for dedup."),
    ] = 20,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Print planned suppressions without updating the DB."),
    ] = False,
) -> None:
    """Mark near-duplicate occurrence embeddings as suppressed before report generation."""
    from tracecc.dedup import suppress_duplicate_occurrences as suppress_duplicates

    if max_sample <= 0:
        raise typer.BadParameter("--max-sample must be positive")
    if passes <= 0:
        raise typer.BadParameter("--passes must be positive")
    if context_words < 0:
        raise typer.BadParameter("--context-words must be non-negative")
    if top_per_cluster <= 0:
        raise typer.BadParameter("--top-per-cluster must be positive")
    if min_cluster_size <= 1:
        raise typer.BadParameter("--min-cluster-size must be greater than 1")

    connection = connect(db)
    try:
        result = suppress_duplicates(
            connection,
            concept_id=concept_id,
            max_sample=max_sample,
            passes=passes,
            context_words=context_words,
            top_per_cluster=top_per_cluster,
            min_cluster_size=min_cluster_size,
            dry_run=dry_run,
        )
    finally:
        connection.close()

    mode = "Would suppress" if dry_run else "Suppressed"
    typer.echo(
        f"{mode} {result.suppressed} duplicate occurrences "
        f"across {len(result.concepts)} concepts."
    )
    for concept in result.concepts:
        typer.echo(
            f"{concept.concept_id}: {concept.suppressed} "
            f"of {concept.sampled_nodes}/{concept.available_nodes} sampled occurrences "
            f"over {concept.passes_run} pass(es)"
        )


def _document_embedding_concepts(connection: object) -> list[str]:
    rows = connection.execute(  # type: ignore[attr-defined]
        """
        SELECT l.lemma
        FROM lemma_occurrence_embeddings e
        JOIN lemmas l USING (lemma_id)
        WHERE e.suppressed = false
        GROUP BY l.lemma
        ORDER BY COUNT(*) DESC, l.lemma
        """,
    ).fetchall()
    return [str(row[0]) for row in rows]


def _sense_report_html(
    *,
    title: str,
    concept_count: int,
    sections: list[str],
) -> str:
    from tracecc.visualize import _SNIPPET_REPORT_CSS

    body = sections or [
        (
            '<section class="legend"><h2>No Senses</h2>'
            "<p>No occurrence embeddings were available.</p></section>"
        )
    ]
    return "\n".join(
        [
            "<!doctype html>",
            '<html lang="en">',
            "<head>",
            '<meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width, initial-scale=1">',
            f"<title>{_html_escape(title)}</title>",
            "<style>",
            _SNIPPET_REPORT_CSS,
            "</style>",
            "</head>",
            "<body>",
            '<main class="page">',
            '<header class="hero">',
            f"<h1>{_html_escape(title)}</h1>",
            f"<p>{concept_count} concepts.</p>",
            "</header>",
            *body,
            "</main>",
            "</body>",
            "</html>",
        ]
    )


def _html_escape(value: object) -> str:
    import html

    return html.escape(str(value))


if __name__ == "__main__":
    app()
