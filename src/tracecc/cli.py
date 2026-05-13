"""Command line interface for tracecc."""

from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, cast

import pandas as pd
import typer

from tracecc.clean import clean_corpus_file
from tracecc.db import connect
from tracecc.ingest import ingest_corpus
from tracecc.sketch import (
    DEFAULT_MIN_SUPPORT,
    DEFAULT_MULTISCALE_WINDOWS,
)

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


def _parse_window_values(values: str | Sequence[str] | None) -> list[str]:
    raw_values: list[str]
    if values is None:
        raw_values = list(DEFAULT_MULTISCALE_WINDOWS)
    elif isinstance(values, str):
        raw_values = [values]
    else:
        raw_values = list(values)

    parsed: list[str] = []
    for raw_value in raw_values:
        parts = str(raw_value).split(",")
        for part in parts:
            text = part.strip()
            if text:
                parsed.append(text)
    if not parsed:
        raise typer.BadParameter("window must contain at least one value")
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
    embedding_run_id: Annotated[
        str | None,
        typer.Option(
            "--embedding-run-id",
            help="Document embedding run id. Defaults to the only run.",
        ),
    ] = None,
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
    """Render a whole-timeline sense-cluster report from document embeddings."""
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
        run_id = embedding_run_id or _single_embedding_run_id(connection)
        concepts = _document_embedding_concepts(connection, embedding_run_id=run_id)
        if concept_id is not None:
            concepts = [concept for concept in concepts if concept == concept_id]
        inventories = []
        for index, concept in enumerate(concepts, start=1):
            typer.echo(f"Building whole-timeline sense inventory {index} for {concept}...")
            inventory = timeline_sense_inventory_for_concept(
                connection,
                concept_id=concept,
                embedding_run_id=run_id,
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
                            f"{inventory.available_nodes} documents</span>"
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
                embedding_run_id=run_id,
                concept_count=len(sections),
                sections=sections,
            ),
            encoding="utf-8",
        )
    finally:
        connection.close()
    typer.echo(f"Wrote {out}")


def prefix_event_report(
    db: Annotated[Path, typer.Option("--db", help="DuckDB prefix database path.")],
    scores_dir: Annotated[
        Path,
        typer.Option("--scores-dir", help="Directory containing drift_scores_*.csv files."),
    ],
    out: Annotated[Path, typer.Option("--out", help="Output report directory.")],
    top_periods: Annotated[
        int,
        typer.Option("--top-periods", help="Maximum periods to show per target."),
    ] = 20,
    period_selection: Annotated[
        str,
        typer.Option("--period-selection", help="Period selection rule: top or auto."),
    ] = "auto",
    top_snippets: Annotated[
        int,
        typer.Option("--top-snippets", help="Snippets to show per side and period."),
    ] = 5,
    context_words: Annotated[
        int,
        typer.Option("--context-words", help="Words of context around each occurrence."),
    ] = 8,
    inventory_sample: Annotated[
        int,
        typer.Option("--inventory-sample", help="Maximum prefix-delta units per side inventory."),
    ] = 2000,
    inventory_seed: Annotated[
        int,
        typer.Option("--inventory-seed", help="Random seed for prefix-delta inventory sampling."),
    ] = 13,
    min_size: Annotated[
        int,
        typer.Option("--min-size", help="Minimum timeline points per peak segment."),
    ] = 2,
    smooth: Annotated[
        int,
        typer.Option("--smooth", help="Rolling median width for peak segmentation."),
    ] = 1,
    title: Annotated[
        str,
        typer.Option("--title", help="Report title."),
    ] = "Multilingual Prefix Drift Snippets",
) -> None:
    """Render a snippet-style event report from prefix drift outputs."""
    from tracecc.reports import load_scores
    from tracecc.segments import segment_drift_timeline, write_segment_outputs
    from tracecc.snippets import write_snippet_outputs
    from tracecc.visualize import write_snippet_report

    typer.echo(f"Loading prefix drift scores from {scores_dir}...")
    score_paths = sorted(scores_dir.glob("drift_scores_*.csv"))
    if not score_paths:
        raise typer.BadParameter(f"No drift_scores_*.csv files found in {scores_dir}")
    score_frames = [load_scores(path) for path in score_paths]
    scores = pd.concat(score_frames, ignore_index=True)

    typer.echo("Segmenting prefix drift peaks...")
    segments, events, candidates = segment_drift_timeline(
        scores,
        min_size=min_size,
        smooth=smooth,
        event_stat="max",
        include_candidates=True,
    )
    events = _attach_prefix_lemma_metadata(events, scores)
    typer.echo(
        f"Found {len(events)} event windows across "
        f"{scores['concept_id'].nunique()} concepts."
    )
    events_dir = out / "events"
    snippets_dir = out / "snippets"
    out.mkdir(parents=True, exist_ok=True)
    typer.echo(f"Writing event outputs to {events_dir}...")
    write_segment_outputs(
        segments=segments,
        events=events,
        candidates=candidates,
        out_dir=events_dir,
    )

    connection = connect(db)
    try:
        typer.echo("Sampling baseline/current snippets from indexed occurrences...")
        snippets = _prefix_event_snippets(
            connection,
            events,
            top=top_snippets,
            context_words=context_words,
        )
        embedding_run_id = _single_embedding_run_id(connection)
        inventory_count = {"value": 0}

        def inventory_renderer(period: pd.Series) -> tuple[str, None]:
            inventory_count["value"] += 1
            typer.echo(
                "Building prefix-delta sense inventory "
                f"{inventory_count['value']} for {period['concept_id']}..."
            )
            return (
                _prefix_delta_inventory_html(
                    connection,
                    period,
                    embedding_run_id=embedding_run_id,
                    context_words=context_words,
                    inventory_sample=inventory_sample,
                    inventory_seed=inventory_seed,
                ),
                None,
            )

        timeline_inventory_count = {"value": 0}

        def concept_renderer(concept_id: str) -> str:
            timeline_inventory_count["value"] += 1
            typer.echo(
                "Building whole-timeline sense inventory "
                f"{timeline_inventory_count['value']} for {concept_id}..."
            )
            return _prefix_timeline_inventory_html(
                connection,
                concept_id,
                embedding_run_id=embedding_run_id,
                context_words=context_words,
                max_sample=20000,
                seed=inventory_seed,
            )

        typer.echo(f"Writing snippets to {snippets_dir}...")
        write_snippet_outputs(snippets, snippets_dir)

        timeline_scores = out / "prefix_drift_scores.csv"
        scores.to_csv(timeline_scores, index=False)
        report_path = out / "snippet_report.html"
        typer.echo(f"Rendering HTML report to {report_path}...")
        write_snippet_report(
            snippets_dir / "snippets.csv",
            report_path,
            top_periods=top_periods,
            period_selection=period_selection,
            top_snippets=top_snippets,
            title=title,
            timeline_scores=timeline_scores,
            inventory_renderer=inventory_renderer,
            concept_renderer=concept_renderer,
        )
    finally:
        connection.close()
    typer.echo(f"Wrote {report_path}")


def _prefix_event_snippets(
    connection: object,
    events: pd.DataFrame,
    *,
    top: int,
    context_words: int,
) -> pd.DataFrame:
    """Sample baseline/current snippets for prefix drift events."""
    from tracecc.prefix_pipeline import sample_occurrence_contexts
    from tracecc.snippets import SNIPPET_COLUMNS

    rows: list[dict[str, object]] = []
    if events.empty:
        return pd.DataFrame(columns=SNIPPET_COLUMNS)
    for event in events.to_dict("records"):
        lemma_id = event.get("lemma_id")
        if pd.isna(lemma_id):
            lemma_id = _lemma_id_for_concept(connection, str(event["concept_id"]))
        if lemma_id is None:
            continue
        for side, start_key, end_key in [
            ("baseline", "comparison_start", "comparison_end"),
            ("current", "window_start", "window_end"),
        ]:
            contexts = sample_occurrence_contexts(
                connection,  # type: ignore[arg-type]
                lemma_id=int(lemma_id),
                start=pd.Timestamp(event[start_key]),
                end=pd.Timestamp(event[end_key]),
                limit=top,
                context_words=context_words,
            )
            for rank, context in enumerate(contexts.to_dict("records"), start=1):
                rows.append(
                    {
                        "concept_id": str(event["concept_id"]),
                        "window_start": event["window_start"],
                        "window_end": event["window_end"],
                        "comparison_start": event["comparison_start"],
                        "comparison_end": event["comparison_end"],
                        "scale": event.get("scale", ""),
                        "drift_score": event.get("score", 0.0),
                        "score": event.get("score", 0.0),
                        "source_window_count": event.get("source_window_count"),
                        "source_score_max": event.get("source_score_max"),
                        "source_score_mean": event.get("source_score_mean"),
                        "source_score_median": event.get("source_score_median"),
                        "source_score_prominence": event.get("source_score_prominence"),
                        "source_prominence_area": event.get("source_prominence_area"),
                        "apd_left_right": event.get("apd_left_right"),
                        "apd_right_right": event.get("apd_right_right"),
                        "side": side,
                        "occurrence_id": context["occurrence_id"],
                        "document_id": context["document_id"],
                        "timestamp": context["timestamp"],
                        "title": context.get("title", ""),
                        "media_name": context.get("media_name", ""),
                        "language": context.get("language", ""),
                        "term": context.get("matched_text", context["lemma"]),
                        "snippet": context["snippet"],
                        "display_snippet": context.get("display_snippet", context["snippet"]),
                        "contribution_score": event.get("score", 0.0),
                        "rank": rank,
                    }
                )
    return pd.DataFrame.from_records(rows, columns=SNIPPET_COLUMNS)


def _attach_prefix_lemma_metadata(events: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    """Restore prefix lemma metadata after score segmentation."""
    if events.empty or "concept_id" not in events.columns:
        return events
    metadata_columns = [
        column for column in ["concept_id", "lemma_id", "lemma"] if column in scores.columns
    ]
    if len(metadata_columns) <= 1:
        return events
    metadata = scores.loc[:, metadata_columns].drop_duplicates("concept_id")
    result = events.merge(metadata, on="concept_id", how="left")
    return cast(pd.DataFrame, result)


def _lemma_id_for_concept(connection: object, concept_id: str) -> int | None:
    row = connection.execute(  # type: ignore[attr-defined]
        "SELECT lemma_id FROM lemmas WHERE lemma = ?",
        [concept_id],
    ).fetchone()
    return None if row is None else int(row[0])


def _prefix_delta_inventory_html(
    connection: object,
    period: pd.Series,
    *,
    embedding_run_id: str,
    context_words: int,
    inventory_sample: int,
    inventory_seed: int,
) -> str:
    """Render a sense inventory over prefix-delta aggregate vectors."""
    import numpy as np

    from tracecc.inventory import (
        SenseInventory,
        SideMetadata,
        _cluster_occurrences,
        _rebalance_sampled_sides,
        _summarize_joint_communities,
        render_sense_inventory_html,
    )

    lemma_id = period.get("lemma_id")
    if pd.isna(lemma_id):
        lemma_id = _lemma_id_for_concept(connection, str(period["concept_id"]))
    if lemma_id is None:
        return ""
    baseline_start = pd.Timestamp(period["comparison_start"])
    baseline_end = pd.Timestamp(period["comparison_end"])
    current_start = pd.Timestamp(period["window_start"])
    current_end = pd.Timestamp(period["window_end"])
    baseline_available = _prefix_delta_unit_count(
        connection,
        embedding_run_id=embedding_run_id,
        lemma_id=int(lemma_id),
        start=baseline_start,
        end=baseline_end,
    )
    current_available = _prefix_delta_unit_count(
        connection,
        embedding_run_id=embedding_run_id,
        lemma_id=int(lemma_id),
        start=current_start,
        end=current_end,
    )
    if baseline_available == 0 or current_available == 0:
        return ""
    current_limit = min(max(1, inventory_sample), current_available)
    current = _prefix_delta_units(
        connection,
        embedding_run_id=embedding_run_id,
        lemma_id=int(lemma_id),
        start=current_start,
        end=current_end,
        side="current",
        context_words=context_words,
        limit=current_limit,
        seed=inventory_seed + 1,
    )
    if current.empty:
        return ""
    baseline_limit = min(len(current), baseline_available)
    baseline = _prefix_delta_units(
        connection,
        embedding_run_id=embedding_run_id,
        lemma_id=int(lemma_id),
        start=baseline_start,
        end=baseline_end,
        side="baseline",
        context_words=context_words,
        limit=baseline_limit,
        seed=inventory_seed,
    )
    if baseline.empty or current.empty:
        return ""
    baseline_meta = SideMetadata(
        side="baseline",
        original_start=baseline_start,
        original_end=baseline_end,
        expanded_start=baseline_start,
        expanded_end=baseline_end,
        original_nodes=baseline_available,
        expanded_nodes=baseline_available,
        target_nodes=baseline_limit,
        sampled_nodes=len(baseline),
    )
    current_meta = SideMetadata(
        side="current",
        original_start=current_start,
        original_end=current_end,
        expanded_start=current_start,
        expanded_end=current_end,
        original_nodes=current_available,
        expanded_nodes=current_available,
        target_nodes=current_limit,
        sampled_nodes=len(current),
    )
    baseline, baseline_meta, current, current_meta = _rebalance_sampled_sides(
        baseline_sampled=baseline,
        baseline_meta=baseline_meta,
        current_sampled=current,
        current_meta=current_meta,
        seed=inventory_seed,
    )
    if baseline.empty or current.empty or baseline_meta is None or current_meta is None:
        return ""
    joint = pd.concat([baseline, current], ignore_index=True)
    cluster = _cluster_occurrences(joint, mutual_k=20, tiny_fraction=0.02, seed=13)
    baseline_total = int((joint["side"] == "baseline").sum())
    current_total = int((joint["side"] == "current").sum())
    inventory = SenseInventory(
        concept_id=str(period["concept_id"]),
        baseline=baseline_meta,
        current=current_meta,
        communities=_summarize_joint_communities(
            joint,
            np.asarray(cluster.labels),
            baseline_total=baseline_total,
            current_total=current_total,
        ),
        sample_fraction=1.0,
        min_sample=0,
        max_sample=len(joint),
        mutual_k=20,
        realized_mutual_k=cluster.realized_mutual_k,
        graph_density=cluster.graph_density,
        tiny_fraction=0.02,
    )
    return render_sense_inventory_html(inventory)


def _prefix_delta_unit_count(
    connection: object,
    *,
    embedding_run_id: str,
    lemma_id: int,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> int:
    """Return available prefix-delta units for one interval."""
    start_day = pd.Timestamp(start).normalize()
    end_day = pd.Timestamp(end).normalize()
    if end_day <= start_day:
        end_day = start_day + pd.Timedelta(days=1)
    return int(
        connection.execute(  # type: ignore[attr-defined]
            """
            SELECT COUNT(*)
            FROM lemma_document_prefix
            WHERE embedding_run_id = ?
              AND lemma_id = ?
              AND day >= ?
              AND day < ?
            """,
            [embedding_run_id, lemma_id, start_day, end_day],
        ).fetchone()[0]
    )


def _prefix_delta_units(
    connection: object,
    *,
    embedding_run_id: str,
    lemma_id: int,
    start: pd.Timestamp,
    end: pd.Timestamp,
    side: str,
    context_words: int,
    limit: int,
    seed: int,
) -> pd.DataFrame:
    """Return stored-prefix delta units for one interval."""
    import numpy as np

    start_day = pd.Timestamp(start).normalize()
    end_day = pd.Timestamp(end).normalize()
    if end_day <= start_day:
        end_day = start_day + pd.Timedelta(days=1)
    window_count = _prefix_delta_unit_count(
        connection,
        embedding_run_id=embedding_run_id,
        lemma_id=lemma_id,
        start=start_day,
        end=end_day,
    )
    if window_count == 0:
        return pd.DataFrame(
            columns=[
                "side",
                "timestamp",
                "term",
                "context_text",
                "highlight_start",
                "highlight_end",
                "vector",
                "support",
            ]
        )
    sample_size = min(max(1, limit), window_count)
    if sample_size >= window_count:
        sampled_offsets = list(range(window_count))
    else:
        rng = np.random.default_rng(seed)
        sampled_offsets = sorted(
            int(value) for value in rng.choice(window_count, sample_size, replace=False)
        )
    rows = connection.execute(  # type: ignore[attr-defined]
        """
        WITH ordered AS (
            SELECT
                p.day,
                p.prefix_order,
                p.document_id,
                p.cum_n,
                p.cum_vector_sum,
                row_number() OVER (ORDER BY p.prefix_order) - 1 AS idx
            FROM lemma_document_prefix p
            WHERE p.embedding_run_id = ?
              AND p.lemma_id = ?
              AND p.day < ?
        ),
        window_start AS (
            SELECT MIN(idx) AS start_idx
            FROM ordered
            WHERE day >= ?
        ),
        sampled_offsets AS (
            SELECT UNNEST(?::BIGINT[]) AS offset_idx
        ),
        sampled AS (
            SELECT start_idx + offset_idx AS idx
            FROM sampled_offsets, window_start
            WHERE start_idx IS NOT NULL
        ),
        wanted AS (
            SELECT idx, true AS is_sampled FROM sampled
            UNION
            SELECT idx - 1 AS idx, false AS is_sampled
            FROM sampled
            WHERE idx > 0
        ),
        wanted_dedup AS (
            SELECT
                idx,
                bool_or(is_sampled) AS is_sampled
            FROM wanted
            GROUP BY idx
        )
        SELECT
            o.day,
            o.prefix_order,
            o.document_id,
            o.cum_n,
            o.cum_vector_sum,
            o.idx,
            w.is_sampled
        FROM ordered o
        JOIN wanted_dedup w USING (idx)
        ORDER BY o.idx
        """,
        [embedding_run_id, lemma_id, end_day, start_day, sampled_offsets],
    ).fetchall()
    rows_by_idx = {}
    sampled_abs_indices = []
    for day_value, prefix_order, document_id, cum_n, cum_sum, idx, is_sampled in rows:
        row_idx = int(idx)
        rows_by_idx[row_idx] = (
            pd.Timestamp(day_value).normalize(),
            int(prefix_order),
            str(document_id),
            int(cum_n),
            np.asarray(cum_sum, dtype=float),
        )
        if bool(is_sampled):
            sampled_abs_indices.append(row_idx)
    first_vector = next((row[4] for row in rows_by_idx.values()), np.zeros(0, dtype=float))
    sampled_abs_indices = sorted(sampled_abs_indices)
    examples_by_day = _prefix_delta_context_examples(
        connection,
        lemma_id=lemma_id,
        document_ids=[rows_by_idx[idx][2] for idx in sampled_abs_indices],
        context_words=context_words,
    )
    records: list[dict[str, object]] = []
    for idx in sampled_abs_indices:
        day, _prefix_order, document_id, cum_n, cum_sum = rows_by_idx[idx]
        if idx == 0:
            prev_n = 0
            prev_sum = np.zeros_like(cum_sum if cum_sum.size else first_vector)
        else:
            _prev_day, _prev_order, _prev_document_id, prev_n, prev_sum = rows_by_idx[idx - 1]
        delta_n = cum_n - prev_n
        if delta_n <= 0:
            continue
        delta_vector = cum_sum - prev_sum
        example = examples_by_day.get(document_id, {})
        records.append(
            {
                "side": side,
                "timestamp": day,
                "term": str(example.get("lemma", lemma_id)),
                "context_text": str(example.get("snippet", example.get("lemma", lemma_id))),
                "highlight_start": example.get("highlight_start"),
                "highlight_end": example.get("highlight_end"),
                "vector": delta_vector.tolist(),
                "support": delta_n,
            }
        )
    return pd.DataFrame.from_records(
        records,
        columns=[
            "side",
            "timestamp",
            "term",
            "context_text",
            "highlight_start",
            "highlight_end",
            "vector",
            "support",
        ],
    )


def _prefix_timeline_inventory_html(
    connection: object,
    concept_id: str,
    *,
    embedding_run_id: str,
    context_words: int,
    max_sample: int,
    seed: int,
) -> str:
    from tracecc.inventory import (
        build_timeline_sense_inventory,
        render_timeline_sense_inventory_html,
    )

    lemma_id = _lemma_id_for_concept(connection, concept_id)
    if lemma_id is None:
        return ""
    total_count = int(
        connection.execute(  # type: ignore[attr-defined]
            """
            SELECT COUNT(*)
            FROM lemma_document_prefix
            WHERE embedding_run_id = ?
              AND lemma_id = ?
            """,
            [embedding_run_id, lemma_id],
        ).fetchone()[0]
    )
    if total_count == 0:
        return ""
    sampled_orders = _timeline_sample_prefix_orders(
        connection,
        embedding_run_id=embedding_run_id,
        lemma_id=lemma_id,
        total_count=total_count,
        max_sample=max_sample,
        seed=seed,
    )
    units = _prefix_delta_units_for_orders(
        connection,
        embedding_run_id=embedding_run_id,
        lemma_id=lemma_id,
        prefix_orders=sampled_orders,
        context_words=context_words,
    )
    inventory = build_timeline_sense_inventory(
        units,
        concept_id=concept_id,
        available_nodes=total_count,
        max_sample=max_sample,
        seed=seed,
    )
    return render_timeline_sense_inventory_html(inventory)


def _timeline_sample_prefix_orders(
    connection: object,
    *,
    embedding_run_id: str,
    lemma_id: int,
    total_count: int,
    max_sample: int,
    seed: int,
) -> list[int]:
    import numpy as np

    if total_count <= max_sample:
        return [
            int(row[0])
            for row in connection.execute(  # type: ignore[attr-defined]
                """
                SELECT prefix_order
                FROM lemma_document_prefix
                WHERE embedding_run_id = ?
                  AND lemma_id = ?
                ORDER BY prefix_order
                """,
                [embedding_run_id, lemma_id],
            ).fetchall()
        ]

    day_counts = connection.execute(  # type: ignore[attr-defined]
        """
        SELECT day, COUNT(*) AS count
        FROM lemma_document_prefix
        WHERE embedding_run_id = ?
          AND lemma_id = ?
        GROUP BY day
        ORDER BY day
        """,
        [embedding_run_id, lemma_id],
    ).fetchdf()
    if day_counts.empty:
        return []
    rng = np.random.default_rng(seed)
    days = [pd.Timestamp(value).date() for value in day_counts["day"]]
    if len(days) > max_sample:
        day_indices = sorted(rng.choice(len(days), size=max_sample, replace=False).tolist())
        selected_days = [days[int(index)] for index in day_indices]
        per_day_quota = 1
    else:
        selected_days = days
        per_day_quota = max(1, max_sample // len(selected_days))
    day_frame = pd.DataFrame({"day": selected_days})
    connection.register("_tracecc_timeline_sample_days", day_frame)  # type: ignore[attr-defined]
    try:
        candidates = connection.execute(  # type: ignore[attr-defined]
            """
            SELECT p.day, p.prefix_order
            FROM lemma_document_prefix p
            JOIN _tracecc_timeline_sample_days d
              ON p.day = CAST(d.day AS DATE)
            WHERE p.embedding_run_id = ?
              AND p.lemma_id = ?
            ORDER BY p.day, p.prefix_order
            """,
            [embedding_run_id, lemma_id],
        ).fetchdf()
    finally:
        connection.unregister("_tracecc_timeline_sample_days")  # type: ignore[attr-defined]
    sampled: list[int] = []
    for _day, group in candidates.groupby("day", sort=True):
        orders = [int(value) for value in group["prefix_order"].tolist()]
        quota = min(per_day_quota, len(orders), max_sample - len(sampled))
        if quota <= 0:
            break
        if quota >= len(orders):
            sampled.extend(orders)
        else:
            sampled.extend(
                sorted(int(value) for value in rng.choice(orders, size=quota, replace=False))
            )
    return sorted(sampled[:max_sample])


def _prefix_delta_units_for_orders(
    connection: object,
    *,
    embedding_run_id: str,
    lemma_id: int,
    prefix_orders: Sequence[int],
    context_words: int,
) -> pd.DataFrame:
    import numpy as np

    if not prefix_orders:
        return pd.DataFrame(
            columns=[
                "timestamp",
                "term",
                "context_text",
                "highlight_start",
                "highlight_end",
                "vector",
                "support",
            ]
        )
    order_frame = pd.DataFrame({"prefix_order": sorted({int(value) for value in prefix_orders})})
    connection.register("_tracecc_timeline_prefix_orders", order_frame)  # type: ignore[attr-defined]
    try:
        rows = connection.execute(  # type: ignore[attr-defined]
            """
            WITH wanted AS (
                SELECT prefix_order, true AS is_sampled
                FROM _tracecc_timeline_prefix_orders
                UNION
                SELECT prefix_order - 1 AS prefix_order, false AS is_sampled
                FROM _tracecc_timeline_prefix_orders
                WHERE prefix_order > 0
            ),
            wanted_dedup AS (
                SELECT prefix_order, bool_or(is_sampled) AS is_sampled
                FROM wanted
                GROUP BY prefix_order
            )
            SELECT
                p.day,
                p.prefix_order,
                p.document_id,
                p.cum_n,
                p.cum_vector_sum,
                w.is_sampled
            FROM lemma_document_prefix p
            JOIN wanted_dedup w USING (prefix_order)
            WHERE p.embedding_run_id = ?
              AND p.lemma_id = ?
            ORDER BY p.prefix_order
            """,
            [embedding_run_id, lemma_id],
        ).fetchall()
    finally:
        connection.unregister("_tracecc_timeline_prefix_orders")  # type: ignore[attr-defined]

    rows_by_order: dict[int, tuple[pd.Timestamp, str, int, np.ndarray]] = {}
    sampled_orders: list[int] = []
    for day_value, prefix_order, document_id, cum_n, cum_sum, is_sampled in rows:
        order = int(prefix_order)
        rows_by_order[order] = (
            pd.Timestamp(day_value).normalize(),
            str(document_id),
            int(cum_n),
            np.asarray(cum_sum, dtype=float),
        )
        if bool(is_sampled):
            sampled_orders.append(order)
    examples = _prefix_delta_context_examples(
        connection,
        lemma_id=lemma_id,
        document_ids=[rows_by_order[order][1] for order in sampled_orders],
        context_words=context_words,
    )
    records: list[dict[str, object]] = []
    for order in sorted(sampled_orders):
        day, document_id, cum_n, cum_sum = rows_by_order[order]
        if order == 0:
            prev_n = 0
            prev_sum = np.zeros_like(cum_sum)
        else:
            _prev_day, _prev_document_id, prev_n, prev_sum = rows_by_order[order - 1]
        delta_n = cum_n - prev_n
        if delta_n <= 0:
            continue
        example = examples.get(document_id, {})
        records.append(
            {
                "timestamp": day,
                "term": str(example.get("lemma", lemma_id)),
                "context_text": str(example.get("snippet", example.get("lemma", lemma_id))),
                "highlight_start": example.get("highlight_start"),
                "highlight_end": example.get("highlight_end"),
                "vector": (cum_sum - prev_sum).tolist(),
                "support": delta_n,
            }
        )
    return pd.DataFrame.from_records(records)


def _prefix_delta_context_examples(
    connection: object,
    *,
    lemma_id: int,
    document_ids: Sequence[str],
    context_words: int,
) -> dict[str, dict[str, str]]:
    """Return one display context for each sampled prefix document."""
    if not document_ids:
        return {}
    from tracecc.text import TextSpan, context_slice

    unique_document_ids = sorted({str(document_id) for document_id in document_ids})
    document_frame = pd.DataFrame({"document_id": unique_document_ids})
    document_frame["document_id"] = document_frame["document_id"].astype(str).astype(object)
    connection.register("_tracecc_prefix_delta_documents", document_frame)  # type: ignore[attr-defined]
    try:
        rows = connection.execute(  # type: ignore[attr-defined]
            """
            WITH ranked AS (
                SELECT
                    o.document_id,
                    l.lemma,
                    substring(d.text, o.char_start + 1, o.char_end - o.char_start) AS matched_text,
                    d.text,
                    o.char_start,
                    o.char_end,
                    row_number() OVER (
                        PARTITION BY o.document_id
                        ORDER BY o.timestamp, o.occurrence_id
                    ) AS rn
                FROM word_occurrences o
                JOIN lemmas l USING (lemma_id)
                JOIN documents d USING (document_id)
                JOIN _tracecc_prefix_delta_documents w USING (document_id)
                WHERE o.lemma_id = ?
            )
            SELECT document_id, lemma, matched_text, text, char_start, char_end
            FROM ranked
            WHERE rn = 1
            ORDER BY document_id
            """,
            [lemma_id],
        ).fetchall()
    finally:
        connection.unregister("_tracecc_prefix_delta_documents")  # type: ignore[attr-defined]

    examples: dict[str, dict[str, object]] = {}
    for document_id, lemma, matched_text, text, char_start, char_end in rows:
        slice_ = context_slice(
            str(text),
            TextSpan(int(char_start), int(char_end)),
            token_radius=context_words,
        )
        term = (
            str(matched_text)
            if matched_text is not None and str(matched_text)
            else str(lemma)
        )
        examples[str(document_id)] = {
            "lemma": term,
            "snippet": slice_.text,
            "highlight_start": str(slice_.target_span.start),
            "highlight_end": str(slice_.target_span.end),
        }
    return examples


def prefix_report(
    db: Annotated[Path, typer.Option("--db", help="DuckDB prefix database path.")],
    out: Annotated[Path, typer.Option("--out", help="Output report directory.")],
    windows: Annotated[
        str,
        typer.Option("--windows", help="Comma-separated adjacent drift windows."),
    ] = "3M,1Y,5Y",
    prefix_dim: Annotated[
        int,
        typer.Option("--prefix-dim", help="Prefix vector dimension."),
    ] = 32,
    min_support: Annotated[
        int,
        typer.Option("--min-support", help="Minimum support per compared window."),
    ] = 1,
    heatmap_top: Annotated[
        int,
        typer.Option("--heatmap-top", help="Number of concepts to show in heatmaps."),
    ] = 30,
    heatmap_min_support: Annotated[
        int,
        typer.Option("--heatmap-min-support", help="Minimum heatmap median support."),
    ] = 1,
) -> None:
    """Export prefix AUC rankings, heatmaps, and a compact HTML report."""
    import html

    from tracecc.prefix_pipeline import (
        export_prefix_auc_frame,
        heatmap_scores_for_analysis,
        parse_window_spec,
    )
    from tracecc.visualize import write_heatmap_from_scores

    parsed_windows = _parse_window_values(windows)
    out.mkdir(parents=True, exist_ok=True)
    connection = connect(db)
    try:
        embedding_run_id = _single_embedding_run_id(connection)
        auc = export_prefix_auc_frame(
            connection,
            embedding_run_id=embedding_run_id,
            windows=parsed_windows,
            dimension=prefix_dim,
            min_support=min_support,
        )
        ranking = _prefix_auc_ranking(auc)
        auc_path = out / "auc_by_window.csv"
        ranking_path = out / "auc_ranking.csv"
        auc.to_csv(auc_path, index=False)
        ranking.to_csv(ranking_path, index=False)
        typer.echo(f"Wrote {auc_path}")
        typer.echo(f"Wrote {ranking_path}")

        heatmaps: list[Path] = []
        for window in parsed_windows:
            window_label, _delta = parse_window_spec(window)
            analysis_run_id = f"{embedding_run_id}-{window_label}-adjacent"
            scores = heatmap_scores_for_analysis(
                connection,
                analysis_run_id=analysis_run_id,
                top=heatmap_top,
            )
            if scores.empty:
                typer.echo(f"No heatmap scores for {analysis_run_id}")
                continue
            scores = scores.copy()
            scores["concept_id"] = scores["lemma"].astype(str)
            scores_path = out / f"drift_scores_{window_label}.csv"
            scores.to_csv(scores_path, index=False)
            heatmap_path = out / f"drift_heatmap_{window_label}.png"
            write_heatmap_from_scores(
                scores,
                heatmap_path,
                top=heatmap_top,
                min_support=heatmap_min_support,
                title=f"Prefix Drift ({window_label})",
            )
            heatmaps.append(heatmap_path)
            typer.echo(f"Wrote {scores_path}")
            typer.echo(f"Wrote {heatmap_path}")
    finally:
        connection.close()

    report_path = out / "heatmap-report.html"
    _write_prefix_report_html(
        report_path,
        ranking=ranking,
        heatmaps=heatmaps,
        html_module=html,
    )
    typer.echo(f"Wrote {report_path}")


def _single_embedding_run_id(connection: object) -> str:
    """Return the only document embedding run id in the DB."""
    rows = connection.execute(  # type: ignore[attr-defined]
        """
        SELECT DISTINCT embedding_run_id
        FROM lemma_document_embeddings
        ORDER BY embedding_run_id
        """
    ).fetchall()
    if not rows:
        raise typer.BadParameter("DB contains no lemma_document_embeddings embedding run")
    if len(rows) > 1:
        run_ids = ", ".join(str(row[0]) for row in rows)
        raise typer.BadParameter(f"DB contains multiple embedding runs: {run_ids}")
    return str(rows[0][0])


def _document_embedding_concepts(connection: object, *, embedding_run_id: str) -> list[str]:
    rows = connection.execute(  # type: ignore[attr-defined]
        """
        SELECT l.lemma
        FROM lemma_document_embeddings e
        JOIN lemmas l USING (lemma_id)
        WHERE e.embedding_run_id = ?
        GROUP BY l.lemma
        ORDER BY COUNT(*) DESC, l.lemma
        """,
        [embedding_run_id],
    ).fetchall()
    return [str(row[0]) for row in rows]


def _sense_report_html(
    *,
    title: str,
    embedding_run_id: str,
    concept_count: int,
    sections: list[str],
) -> str:
    from tracecc.visualize import _SNIPPET_REPORT_CSS

    body = sections or [
        (
            '<section class="legend"><h2>No Senses</h2>'
            "<p>No document embeddings were available.</p></section>"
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
            f"<p>{concept_count} concepts, embedding run {_html_escape(embedding_run_id)}.</p>",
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


def _prefix_auc_ranking(auc: pd.DataFrame) -> pd.DataFrame:
    """Return AUC rows sorted by total AUC across exported windows."""
    if auc.empty:
        return auc
    result = auc.copy()
    auc_columns = [column for column in result.columns if column.startswith("auc_")]
    max_columns = [column for column in result.columns if column.startswith("max_score_")]
    support_columns = [column for column in result.columns if column.startswith("support_")]
    result["auc_total"] = result[auc_columns].fillna(0.0).sum(axis=1)
    result["max_score_overall"] = result[max_columns].fillna(0.0).max(axis=1)
    result["support_total"] = result[support_columns].fillna(0).sum(axis=1).astype(int)
    return result.sort_values(
        ["auc_total", "max_score_overall", "lemma"],
        ascending=[False, False, True],
    ).reset_index(drop=True)


def _write_prefix_report_html(
    output: Path,
    *,
    ranking: pd.DataFrame,
    heatmaps: list[Path],
    html_module: object,
) -> None:
    """Write a compact HTML report for prefix AUC rankings and heatmaps."""
    escape = html_module.escape  # type: ignore[attr-defined]
    columns = [
        column
        for column in ranking.columns
        if column == "lemma" or column.startswith(("auc_", "max_score_", "support_"))
    ]
    header = "".join(f"<th>{escape(column)}</th>" for column in columns)
    rows = []
    for row in ranking.loc[:, columns].itertuples(index=False, name=None):
        cells = []
        for value in row:
            text = f"{value:.6g}" if isinstance(value, float) else str(value)
            cells.append(f"<td>{escape(text)}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    heatmap_html = "\n".join(
        f'<section><h2>{escape(path.stem)}</h2>'
        f'<img src="{escape(path.name)}" alt="{escape(path.stem)}"></section>'
        for path in heatmaps
    )
    output.write_text(
        f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Prefix Drift Report</title>
  <style>
    body {{ font-family: sans-serif; margin: 2rem; color: #202124; }}
    table {{ border-collapse: collapse; margin: 1rem 0 2rem; }}
    th, td {{ border: 1px solid #d0d7de; padding: 0.35rem 0.55rem; text-align: right; }}
    th:first-child, td:first-child {{ text-align: left; }}
    th {{ background: #f6f8fa; }}
    img {{ max-width: 100%; height: auto; border: 1px solid #d0d7de; }}
  </style>
</head>
<body>
  <h1>Prefix Drift Report</h1>
  <h2>AUC Ranking</h2>
  <table>
    <thead><tr>{header}</tr></thead>
    <tbody>{''.join(rows)}</tbody>
  </table>
  {heatmap_html}
</body>
</html>
""",
        encoding="utf-8",
    )


if __name__ == "__main__":
    app()
