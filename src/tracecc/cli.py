"""Command line interface for tracecc."""

from collections.abc import Sequence
from pathlib import Path
from typing import Annotated

import typer

from tracecc.clean import clean_corpus_file
from tracecc.db import connect
from tracecc.ingest import ingest_corpus
from tracecc.progress import StageProgress
from tracecc.sketch import (
    DEFAULT_MIN_SUPPORTS,
    DEFAULT_MOM_GROUPS,
    DEFAULT_PROTOTYPE_PRECISION,
    DEFAULT_RACE_BITS,
    DEFAULT_RACE_ROWS,
    DEFAULT_RACE_VECTOR_DIM,
    DEFAULT_SKETCH_METHOD,
)
from tracecc.targets import load_targets, materialize_occurrences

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
        raw_values = list(DEFAULT_MIN_SUPPORTS)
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
def targets(
    target_file: Annotated[Path, typer.Argument(help="CSV or Parquet target file.")],
    db: Annotated[Path, typer.Option("--db", help="DuckDB database path.")],
    context_tokens: Annotated[
        int,
        typer.Option("--context-tokens", help="Token radius to store around each occurrence."),
    ] = 64,
    progress: Annotated[
        bool,
        typer.Option("--progress/--no-progress", help="Show occurrence matching progress bars."),
    ] = True,
) -> None:
    """Load targets and materialize exact occurrences."""
    connection = connect(db)
    try:
        target_count = load_targets(connection, target_file)
        occurrence_count = materialize_occurrences(
            connection,
            context_tokens=context_tokens,
            show_progress=progress,
        )
    finally:
        connection.close()
    typer.echo(f"Loaded {target_count} targets")
    typer.echo(f"Materialized {occurrence_count} occurrences")


@app.command()
def embed(
    db: Annotated[Path, typer.Option("--db", help="DuckDB database path.")],
    model: Annotated[str, typer.Option("--model", help="Hugging Face model name.")] = DEFAULT_MODEL,
    context_tokens: Annotated[
        int,
        typer.Option("--context-tokens", help="Token radius to embed around each occurrence."),
    ] = 64,
    batch_size: Annotated[int, typer.Option("--batch-size", help="Embedding batch size.")] = 16,
    device: Annotated[str | None, typer.Option("--device", help="Torch device override.")] = None,
    local_files_only: Annotated[
        bool,
        typer.Option("--local-files-only", help="Only use locally cached Hugging Face files."),
    ] = False,
    max_length: Annotated[
        int,
        typer.Option("--max-length", help="Maximum tokenizer sequence length."),
    ] = DEFAULT_MAX_LENGTH,
    progress: Annotated[
        bool,
        typer.Option("--progress/--no-progress", help="Show progress bars."),
    ] = True,
) -> None:
    """Embed target spans using a transformer final hidden layer."""
    from tracecc.embeddings import embed_occurrences

    connection = connect(db)
    try:
        count = embed_occurrences(
            connection,
            model_name=model,
            context_tokens=context_tokens,
            batch_size=batch_size,
            device=device,
            local_files_only=local_files_only,
            max_length=max_length,
            show_progress=progress,
        )
    finally:
        connection.close()
    typer.echo(f"Embedded {count} occurrences")


@app.command()
def sketch(
    db: Annotated[Path, typer.Option("--db", help="DuckDB database path.")],
    method: Annotated[
        str,
        typer.Option("--method", help="Sketch method: prototype or race."),
    ] = DEFAULT_SKETCH_METHOD,
    rows: Annotated[
        int,
        typer.Option("--rows", "--num-tables", help="Number of dense RACE rows for --method race."),
    ] = DEFAULT_RACE_ROWS,
    bits: Annotated[
        int,
        typer.Option("--bits", "--num-bits", help="SRP bits concatenated per row."),
    ] = DEFAULT_RACE_BITS,
    vector_dim: Annotated[
        int,
        typer.Option("--vector-dim", help="Embedding prefix dimensions used for sketching."),
    ] = DEFAULT_RACE_VECTOR_DIM,
    seed: Annotated[int, typer.Option("--seed", help="Deterministic sketch seed.")] = 13,
    precision: Annotated[
        str,
        typer.Option("--precision", help="Prototype precision: float16, bfloat16, or float32."),
    ] = DEFAULT_PROTOTYPE_PRECISION,
    progress: Annotated[
        bool,
        typer.Option("--progress/--no-progress", help="Show sketch progress bars."),
    ] = True,
) -> None:
    """Build per-day sketches from vectors."""
    from tracecc.sketch import build_prototype_sketches, build_sketches

    normalized_method = method.lower()
    connection = connect(db)
    try:
        if normalized_method == "prototype":
            count = build_prototype_sketches(
                connection,
                vector_dim=vector_dim,
                precision=precision,
                show_progress=progress,
            )
        elif normalized_method == "race":
            count = build_sketches(
                connection,
                num_rows=rows,
                num_bits=bits,
                vector_dim=vector_dim,
                seed=seed,
                show_progress=progress,
            )
        else:
            raise typer.BadParameter("method must be prototype or race")
    finally:
        connection.close()
    typer.echo(f"Stored {count} {method} sketch rows")


@app.command()
def detect(
    db: Annotated[Path, typer.Option("--db", help="DuckDB database path.")],
    method: Annotated[
        str,
        typer.Option("--method", help="Sketch method: prototype or race."),
    ] = DEFAULT_SKETCH_METHOD,
    window: Annotated[str, typer.Option("--window", help="Rolling comparison window.")] = "7D",
    min_support: Annotated[
        list[str] | None,
        typer.Option(
            "--min-support",
            help="Occurrence support scale(s), comma-separated or repeated.",
        ),
    ] = None,
    min_current_count: Annotated[
        int | None,
        typer.Option(
            "--min-current-count",
            help="Grow the current window until it reaches this occurrence count.",
        ),
    ] = None,
    min_baseline_count: Annotated[
        int | None,
        typer.Option(
            "--min-baseline-count",
            help="Skip scores until the baseline sketch reaches this occurrence count.",
        ),
    ] = None,
    window_step: Annotated[
        str,
        typer.Option("--window-step", help="Increment for support-aware window growth."),
    ] = "10D",
    max_window: Annotated[
        str | None,
        typer.Option("--max-window", help="Maximum support-aware current window size."),
    ] = None,
    out: Annotated[Path, typer.Option("--out", help="Report output directory.")] = Path("reports"),
    rows: Annotated[
        int,
        typer.Option("--rows", "--num-tables", help="Number of dense RACE rows for --method race."),
    ] = DEFAULT_RACE_ROWS,
    bits: Annotated[
        int,
        typer.Option("--bits", "--num-bits", help="SRP bits concatenated per row."),
    ] = DEFAULT_RACE_BITS,
    vector_dim: Annotated[
        int,
        typer.Option("--vector-dim", help="Embedding prefix dimensions used for sketching."),
    ] = DEFAULT_RACE_VECTOR_DIM,
    mom_groups: Annotated[
        int,
        typer.Option("--mom-groups", help="Median-of-means row groups for --method race."),
    ] = DEFAULT_MOM_GROUPS,
    seed: Annotated[int, typer.Option("--seed", help="Deterministic sketch seed.")] = 13,
    precision: Annotated[
        str,
        typer.Option("--precision", help="Prototype precision: float16, bfloat16, or float32."),
    ] = DEFAULT_PROTOTYPE_PRECISION,
    baseline: Annotated[
        str,
        typer.Option(
            "--baseline",
            help="Drift baseline: expanding-previous or adjacent. 'previous' is an alias.",
        ),
    ] = "adjacent",
    progress: Annotated[
        bool,
        typer.Option("--progress/--no-progress", help="Show detection progress bars."),
    ] = True,
) -> None:
    """Detect drift by comparing rolling windows to a temporal baseline."""
    from tracecc.sketch import detect_drift, detect_prototype_drift

    normalized_method = method.lower()
    support_runs = resolve_support_thresholds(
        min_support=min_support,
        min_current_count=min_current_count,
        min_baseline_count=min_baseline_count,
    )
    connection = connect(db)
    try:
        if normalized_method == "prototype":
            if len(support_runs) == 1 and (
                min_current_count is not None or min_baseline_count is not None
            ):
                _support, current_support, baseline_support = support_runs[0]
                scores = detect_prototype_drift(
                    connection,
                    window=window,
                    vector_dim=vector_dim,
                    precision=precision,
                    out_dir=out,
                    baseline=baseline,
                    show_progress=progress,
                    min_current_count=current_support,
                    min_baseline_count=baseline_support,
                    window_step=window_step,
                    max_window=max_window,
                )
            else:
                scores = detect_prototype_drift(
                    connection,
                    window=window,
                    vector_dim=vector_dim,
                    precision=precision,
                    out_dir=out,
                    baseline=baseline,
                    show_progress=progress,
                    min_supports=[support for support, _current, _baseline in support_runs],
                    window_step=window_step,
                    max_window=max_window,
                )
        elif normalized_method == "race":
            if len(support_runs) == 1 and (
                min_current_count is not None or min_baseline_count is not None
            ):
                _support, current_support, baseline_support = support_runs[0]
                scores = detect_drift(
                    connection,
                    window=window,
                    num_rows=rows,
                    num_bits=bits,
                    vector_dim=vector_dim,
                    mom_groups=mom_groups,
                    seed=seed,
                    out_dir=out,
                    baseline=baseline,
                    show_progress=progress,
                    min_current_count=current_support,
                    min_baseline_count=baseline_support,
                    window_step=window_step,
                    max_window=max_window,
                )
            else:
                scores = detect_drift(
                    connection,
                    window=window,
                    num_rows=rows,
                    num_bits=bits,
                    vector_dim=vector_dim,
                    mom_groups=mom_groups,
                    seed=seed,
                    out_dir=out,
                    baseline=baseline,
                    show_progress=progress,
                    min_supports=[support for support, _current, _baseline in support_runs],
                    window_step=window_step,
                    max_window=max_window,
                )
        else:
            raise typer.BadParameter("method must be prototype or race")
    finally:
        connection.close()
    typer.echo(f"Wrote {len(scores)} drift scores to {out}")


@app.command()
def events(
    scores: Annotated[
        Path,
        typer.Argument(help="Raw drift score CSV or Parquet file."),
    ],
    db: Annotated[Path, typer.Option("--db", help="DuckDB database path.")],
    out: Annotated[Path, typer.Option("--out", help="Event output directory.")],
    method: Annotated[
        str,
        typer.Option(
            "--method",
            help="Sketch method used for event localization: prototype or race.",
        ),
    ] = DEFAULT_SKETCH_METHOD,
    resolver: Annotated[
        str,
        typer.Option(
            "--resolver",
            help="Event resolver: prototype-segments, alarm-boundary, or multiscale-ruptures.",
        ),
    ] = "alarm-boundary",
    merge_days: Annotated[
        str,
        typer.Option("--merge-days", help="Merge candidate windows with nearby midpoints."),
    ] = "90D",
    min_overlap: Annotated[
        float,
        typer.Option("--min-overlap", help="Merge candidate windows with this overlap ratio."),
    ] = 0.25,
    search_step: Annotated[
        str,
        typer.Option("--search-step", help="Candidate split step inside each event cluster."),
    ] = "1D",
    window: Annotated[
        str,
        typer.Option("--window", help="Initial left/right support window around split."),
    ] = "7D",
    window_step: Annotated[
        str,
        typer.Option("--window-step", help="Support-aware window growth step."),
    ] = "7D",
    max_window: Annotated[
        str | None,
        typer.Option("--max-window", help="Maximum support-aware side window size."),
    ] = None,
    min_support: Annotated[
        int,
        typer.Option(
            "--min-support",
            help="Reference occurrence support used by the source drift timeline.",
        ),
    ] = 10,
    boundary_min_support: Annotated[
        int,
        typer.Option(
            "--boundary-min-support",
            help="Minimum local occurrence support for boundary localization.",
        ),
    ] = 1,
    event_min_support: Annotated[
        int,
        typer.Option(
            "--event-min-support",
            help="Minimum occurrence support required in the final resolved event.",
        ),
    ] = 1,
    boundary_mad_multiplier: Annotated[
        float,
        typer.Option(
            "--boundary-mad-multiplier",
            help="MAD multiplier for credible event boundaries.",
        ),
    ] = 3.0,
    boundary_lookback: Annotated[
        str | None,
        typer.Option("--boundary-lookback", help="Maximum lookback for event starts."),
    ] = None,
    boundary_lookahead: Annotated[
        str | None,
        typer.Option("--boundary-lookahead", help="Maximum lookahead for event ends."),
    ] = None,
    open_ended: Annotated[
        bool,
        typer.Option(
            "--open-ended/--no-open-ended",
            help="Emit events without a credible end as open-ended.",
        ),
    ] = True,
    rows: Annotated[
        int,
        typer.Option("--rows", "--num-tables", help="Number of dense RACE rows for --method race."),
    ] = DEFAULT_RACE_ROWS,
    bits: Annotated[
        int,
        typer.Option("--bits", "--num-bits", help="SRP bits concatenated per row."),
    ] = DEFAULT_RACE_BITS,
    vector_dim: Annotated[
        int,
        typer.Option("--vector-dim", help="Embedding prefix dimensions used for sketching."),
    ] = DEFAULT_RACE_VECTOR_DIM,
    mom_groups: Annotated[
        int,
        typer.Option("--mom-groups", help="Median-of-means row groups for --method race."),
    ] = DEFAULT_MOM_GROUPS,
    seed: Annotated[int, typer.Option("--seed", help="Deterministic sketch seed.")] = 13,
    precision: Annotated[
        str,
        typer.Option("--precision", help="Prototype precision: float16, bfloat16, or float32."),
    ] = DEFAULT_PROTOTYPE_PRECISION,
    progress: Annotated[
        bool,
        typer.Option("--progress/--no-progress", help="Show event resolution progress."),
    ] = True,
) -> None:
    """Resolve overlapping high-drift windows into localized events."""
    from tracecc.reports import load_scores
    from tracecc.sketch import resolve_drift_events

    connection = connect(db)
    try:
        event_rows = resolve_drift_events(
            connection,
            load_scores(scores),
            method=method,
            resolver=resolver,
            merge_days=merge_days,
            min_overlap=min_overlap,
            search_step=search_step,
            window=window,
            window_step=window_step,
            max_window=max_window,
            min_support=min_support,
            boundary_min_support=boundary_min_support,
            event_min_support=event_min_support,
            boundary_mad_multiplier=boundary_mad_multiplier,
            boundary_lookback=boundary_lookback,
            boundary_lookahead=boundary_lookahead,
            open_ended=open_ended,
            num_rows=rows,
            num_bits=bits,
            vector_dim=vector_dim,
            mom_groups=mom_groups,
            seed=seed,
            precision=precision,
            out_dir=out,
            show_progress=progress,
        )
    finally:
        connection.close()
    typer.echo(f"Wrote {len(event_rows)} resolved events to {out}")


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
    algorithm: Annotated[
        str,
        typer.Option("--algorithm", help="Segmentation algorithm: pelt or binseg."),
    ] = "pelt",
    penalty: Annotated[
        float | None,
        typer.Option("--penalty", help="PELT penalty. Defaults to a variance-based heuristic."),
    ] = None,
    n_bkps: Annotated[
        int | None,
        typer.Option("--n-bkps", help="Fixed number of changepoints; uses Binseg when set."),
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
    event_onset_ratio: Annotated[
        float | None,
        typer.Option(
            "--event-onset-ratio",
            help="Expand event starts into contiguous preceding points above this threshold ratio.",
        ),
    ] = None,
    evidence_mode: Annotated[
        str,
        typer.Option(
            "--evidence-mode",
            help="Current evidence interval: anchor, alarm-anchors, peak-day, or peak-row.",
        ),
    ] = "anchor",
) -> None:
    """Segment drift timelines into contiguous regimes with ruptures."""
    from tracecc.reports import load_scores
    from tracecc.segments import segment_drift_timeline, write_segment_outputs

    segments, event_rows = segment_drift_timeline(
        load_scores(scores),
        concept_id=concept_id,
        model=model,
        algorithm=algorithm,
        penalty=penalty,
        n_bkps=n_bkps,
        min_size=min_size,
        jump=jump,
        smooth=smooth,
        event_stat=event_stat,
        event_onset_ratio=event_onset_ratio,
        evidence_mode=evidence_mode,
    )
    write_segment_outputs(segments=segments, events=event_rows, out_dir=out)
    typer.echo(f"Wrote {len(segments)} segments and {len(event_rows)} event rows to {out}")


@app.command()
def snippets(
    db: Annotated[Path, typer.Option("--db", help="DuckDB database path.")],
    periods: Annotated[
        Path,
        typer.Option("--periods", help="Event score CSV or Parquet file."),
    ],
    out: Annotated[Path, typer.Option("--out", help="Snippet output directory.")],
    method: Annotated[
        str,
        typer.Option("--method", help="Sketch method: prototype or race."),
    ] = DEFAULT_SKETCH_METHOD,
    top: Annotated[int, typer.Option("--top", help="Snippets to keep per period.")] = 5,
    context_words: Annotated[
        int,
        typer.Option("--context-words", help="Words to show on each side of the target."),
    ] = 3,
    rows: Annotated[
        int,
        typer.Option("--rows", "--num-tables", help="Number of dense RACE rows for --method race."),
    ] = DEFAULT_RACE_ROWS,
    bits: Annotated[
        int,
        typer.Option("--bits", "--num-bits", help="SRP bits concatenated per row."),
    ] = DEFAULT_RACE_BITS,
    vector_dim: Annotated[
        int,
        typer.Option("--vector-dim", help="Embedding prefix dimensions used for sketching."),
    ] = DEFAULT_RACE_VECTOR_DIM,
    mom_groups: Annotated[
        int,
        typer.Option("--mom-groups", help="Median-of-means row groups for --method race."),
    ] = DEFAULT_MOM_GROUPS,
    seed: Annotated[int, typer.Option("--seed", help="Deterministic sketch seed.")] = 13,
    precision: Annotated[
        str,
        typer.Option("--precision", help="Prototype precision: float16, bfloat16, or float32."),
    ] = DEFAULT_PROTOTYPE_PRECISION,
    progress: Annotated[
        bool,
        typer.Option("--progress/--no-progress", help="Show snippet extraction progress."),
    ] = True,
) -> None:
    """Extract representative target-centered snippets for event periods."""
    from tracecc.reports import load_scores
    from tracecc.snippets import extract_evidence_snippets, write_snippet_outputs

    normalized_method = method.lower()
    connection = connect(db)
    try:
        snippet_rows = extract_evidence_snippets(
            connection,
            load_scores(periods),
            top=top,
            context_words=context_words,
            num_rows=rows,
            num_bits=bits,
            vector_dim=vector_dim,
            mom_groups=mom_groups,
            seed=seed,
            method=normalized_method,
            precision=precision,
            show_progress=progress,
        )
    finally:
        connection.close()
    write_snippet_outputs(snippet_rows, out)
    typer.echo(f"Wrote {len(snippet_rows)} snippets to {out}")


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
    from tracecc.visualize import write_heatmap

    output_path = output or scores.with_name("drift_heatmap.png")
    written = write_heatmap(scores, output_path, top=top, min_support=min_support)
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
def run(
    corpus: Annotated[Path, typer.Argument(help="CSV or Parquet corpus file.")],
    target_file: Annotated[Path, typer.Argument(help="CSV or Parquet target file.")],
    db: Annotated[Path, typer.Option("--db", help="DuckDB database path.")] = Path("trace.duckdb"),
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
    model: Annotated[str, typer.Option("--model", help="Hugging Face model name.")] = DEFAULT_MODEL,
    context_tokens: Annotated[
        int,
        typer.Option("--context-tokens", help="Token radius for matching and embeddings."),
    ] = 64,
    batch_size: Annotated[int, typer.Option("--batch-size", help="Embedding batch size.")] = 16,
    device: Annotated[str | None, typer.Option("--device", help="Torch device override.")] = None,
    local_files_only: Annotated[
        bool,
        typer.Option("--local-files-only", help="Only use locally cached Hugging Face files."),
    ] = False,
    max_length: Annotated[
        int,
        typer.Option("--max-length", help="Maximum tokenizer sequence length."),
    ] = DEFAULT_MAX_LENGTH,
    method: Annotated[
        str,
        typer.Option("--method", help="Sketch method: prototype or race."),
    ] = DEFAULT_SKETCH_METHOD,
    rows: Annotated[
        int,
        typer.Option("--rows", "--num-tables", help="Number of dense RACE rows for --method race."),
    ] = DEFAULT_RACE_ROWS,
    bits: Annotated[
        int,
        typer.Option("--bits", "--num-bits", help="SRP bits concatenated per row."),
    ] = DEFAULT_RACE_BITS,
    vector_dim: Annotated[
        int,
        typer.Option("--vector-dim", help="Embedding prefix dimensions used for sketching."),
    ] = DEFAULT_RACE_VECTOR_DIM,
    mom_groups: Annotated[
        int,
        typer.Option("--mom-groups", help="Median-of-means row groups for --method race."),
    ] = DEFAULT_MOM_GROUPS,
    seed: Annotated[int, typer.Option("--seed", help="Deterministic sketch seed.")] = 13,
    precision: Annotated[
        str,
        typer.Option("--precision", help="Prototype precision: float16, bfloat16, or float32."),
    ] = DEFAULT_PROTOTYPE_PRECISION,
    window: Annotated[str, typer.Option("--window", help="Rolling comparison window.")] = "7D",
    min_support: Annotated[
        list[str] | None,
        typer.Option(
            "--min-support",
            help="Occurrence support scale(s), comma-separated or repeated.",
        ),
    ] = None,
    min_current_count: Annotated[
        int | None,
        typer.Option(
            "--min-current-count",
            help="Grow the current window until it reaches this occurrence count.",
        ),
    ] = None,
    min_baseline_count: Annotated[
        int | None,
        typer.Option(
            "--min-baseline-count",
            help="Skip scores until the baseline sketch reaches this occurrence count.",
        ),
    ] = None,
    window_step: Annotated[
        str,
        typer.Option("--window-step", help="Increment for support-aware window growth."),
    ] = "10D",
    max_window: Annotated[
        str | None,
        typer.Option("--max-window", help="Maximum support-aware current window size."),
    ] = None,
    baseline: Annotated[
        str,
        typer.Option(
            "--baseline",
            help="Drift baseline: expanding-previous or adjacent. 'previous' is an alias.",
        ),
    ] = "adjacent",
    out: Annotated[Path, typer.Option("--out", help="Report output directory.")] = Path("reports"),
    progress: Annotated[
        bool,
        typer.Option("--progress/--no-progress", help="Show stage and embedding progress bars."),
    ] = True,
) -> None:
    """Run the phase-one batch pipeline from corpus files to drift reports."""
    from tracecc.embeddings import embed_occurrences
    from tracecc.sketch import (
        build_prototype_sketches,
        build_sketches,
        detect_drift,
        detect_prototype_drift,
    )

    selected_metadata = (
        [column.strip() for column in metadata_cols.split(",") if column.strip()]
        if metadata_cols
        else None
    )
    support_runs = resolve_support_thresholds(
        min_support=min_support,
        min_current_count=min_current_count,
        min_baseline_count=min_baseline_count,
    )
    normalized_method = method.lower()
    connection = connect(db)
    stage_progress = StageProgress(enabled=progress, total=6, desc="Pipeline")
    try:
        document_count = ingest_corpus(
            connection,
            corpus,
            id_col=id_col,
            text_col=text_col,
            timestamp_col=timestamp_col,
            metadata_cols=selected_metadata,
        )
        stage_progress.update()
        target_count = load_targets(connection, target_file)
        stage_progress.update()
        occurrence_count = materialize_occurrences(
            connection,
            context_tokens=context_tokens,
            show_progress=progress,
        )
        stage_progress.update()
        vector_count = embed_occurrences(
            connection,
            model_name=model,
            context_tokens=context_tokens,
            batch_size=batch_size,
            device=device,
            local_files_only=local_files_only,
            max_length=max_length,
            show_progress=progress,
        )
        stage_progress.update()
        if normalized_method == "prototype":
            sketch_count = build_prototype_sketches(
                connection,
                vector_dim=vector_dim,
                precision=precision,
                show_progress=progress,
            )
        elif normalized_method == "race":
            sketch_count = build_sketches(
                connection,
                num_rows=rows,
                num_bits=bits,
                vector_dim=vector_dim,
                seed=seed,
                show_progress=progress,
            )
        else:
            raise typer.BadParameter("method must be prototype or race")
        stage_progress.update()
        if normalized_method == "prototype":
            if len(support_runs) == 1 and (
                min_current_count is not None or min_baseline_count is not None
            ):
                _support, current_support, baseline_support = support_runs[0]
                scores = detect_prototype_drift(
                    connection,
                    window=window,
                    vector_dim=vector_dim,
                    precision=precision,
                    out_dir=out,
                    baseline=baseline,
                    show_progress=progress,
                    min_current_count=current_support,
                    min_baseline_count=baseline_support,
                    window_step=window_step,
                    max_window=max_window,
                )
            else:
                scores = detect_prototype_drift(
                    connection,
                    window=window,
                    vector_dim=vector_dim,
                    precision=precision,
                    out_dir=out,
                    baseline=baseline,
                    show_progress=progress,
                    min_supports=[support for support, _current, _baseline in support_runs],
                    window_step=window_step,
                    max_window=max_window,
                )
        else:
            if len(support_runs) == 1 and (
                min_current_count is not None or min_baseline_count is not None
            ):
                _support, current_support, baseline_support = support_runs[0]
                scores = detect_drift(
                    connection,
                    window=window,
                    num_rows=rows,
                    num_bits=bits,
                    vector_dim=vector_dim,
                    mom_groups=mom_groups,
                    seed=seed,
                    out_dir=out,
                    baseline=baseline,
                    show_progress=progress,
                    min_current_count=current_support,
                    min_baseline_count=baseline_support,
                    window_step=window_step,
                    max_window=max_window,
                )
            else:
                scores = detect_drift(
                    connection,
                    window=window,
                    num_rows=rows,
                    num_bits=bits,
                    vector_dim=vector_dim,
                    mom_groups=mom_groups,
                    seed=seed,
                    out_dir=out,
                    baseline=baseline,
                    show_progress=progress,
                    min_supports=[support for support, _current, _baseline in support_runs],
                    window_step=window_step,
                    max_window=max_window,
                )
        stage_progress.update()
    finally:
        stage_progress.close()
        connection.close()

    typer.echo(f"Ingested {document_count} documents")
    typer.echo(f"Loaded {target_count} targets")
    typer.echo(f"Materialized {occurrence_count} occurrences")
    typer.echo(f"Embedded {vector_count} occurrences")
    typer.echo(f"Stored {sketch_count} sketch rows")
    typer.echo(f"Wrote {len(scores)} drift scores to {out}")


if __name__ == "__main__":
    app()
