"""Command line interface for tracecc."""

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from tracecc.clean import clean_corpus_file
from tracecc.db import connect, one_row
from tracecc.ingest import IngestError, ingest_corpus

if TYPE_CHECKING:
    from tracecc.axis import Axis, Bins, ReportFilter
    from tracecc.inventory.model import BinnedSenseInventory
    from tracecc.report_data import ReportSetting
    from tracecc.rules import TargetRuleSet

DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_MAX_LENGTH = 128
INDEX_STATE_STEP = "word-index"
EMBEDDING_STATE_STEP = "occurrence-embedding"

EMBEDDING_DTYPES = ("float32", "float16", "bfloat16")

app = typer.Typer(help="Multilingual contextual-sense analysis pipeline.")


class StepError(Exception):
    """A pipeline step failed; the message is shown to the user."""


def _run_step(step: Callable[..., object], *args: object, **kwargs: object) -> object:
    """Run a step function, turning a StepError into a clean exit with status 1."""
    try:
        return step(*args, **kwargs)
    except StepError as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(1) from error


@app.callback()
def main() -> None:
    """Run tracecc commands."""


@app.command()
def version() -> None:
    """Print the package version."""
    from tracecc import __version__

    typer.echo(__version__)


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
    corpus: Annotated[
        list[Path], typer.Argument(help="CSV, Parquet or JSON corpus files, in import order.")
    ],
    db: Annotated[Path, typer.Option("--db", help="DuckDB database path.")],
    id_col: Annotated[str, typer.Option("--id-col", help="Document id column.")] = "document_id",
    text_col: Annotated[str, typer.Option("--text-col", help="Document text column.")] = "text",
    title_col: Annotated[
        str | None,
        typer.Option("--title-col", help="Optional document title column (model input)."),
    ] = None,
    metadata_cols: Annotated[
        str | None,
        typer.Option(
            "--metadata-cols",
            help="Comma-separated metadata columns to keep "
            "(default: all but the ID, title and text).",
        ),
    ] = None,
    restart: Annotated[
        bool,
        typer.Option(
            "--restart",
            help="Discard an unfinished import of other inputs and start a new one.",
        ),
    ] = False,
) -> None:
    """Ingest corpus files into DuckDB as one resumable import.

    Every column but the ID, title and text is kept as metadata under its
    original name; dates are interpreted only when a report is prepared.
    """
    selected_metadata = (
        [column.strip() for column in metadata_cols.split(",") if column.strip()]
        if metadata_cols
        else None
    )
    _run_step(
        ingest_files,
        corpus,
        db,
        id_col=id_col,
        text_col=text_col,
        title_col=title_col,
        metadata_cols=selected_metadata,
        restart=restart,
    )


def ingest_files(
    corpus: Sequence[Path],
    db: Path,
    *,
    id_col: str = "document_id",
    text_col: str = "text",
    title_col: str | None = None,
    metadata_cols: list[str] | None = None,
    restart: bool = False,
) -> None:
    """Ingest corpus files as one import; a no-op when the same inputs are complete."""
    connection = connect(db)
    try:
        result = ingest_corpus(
            connection,
            list(corpus),
            id_col=id_col,
            text_col=text_col,
            title_col=title_col,
            metadata_cols=metadata_cols,
            restart=restart,
        )
    except IngestError as error:
        raise StepError(str(error)) from error
    finally:
        connection.close()
    if result.already_complete:
        typer.echo(f"Import {result.import_id} of these inputs is already complete")
    else:
        resumed = " (resumed)" if result.resumed else ""
        typer.echo(f"Ingested {result.documents} documents in import {result.import_id}{resumed}")
        if result.forgotten:
            typer.echo(
                f"Forgot the occurrences of {result.forgotten} updated documents; "
                "the next index run rescans them"
            )


@app.command()
def index(
    db: Annotated[Path, typer.Option("--db", help="DuckDB database path.")],
    targets: Annotated[Path, typer.Option("--targets", help="Target rule file.")],
    index_workers: Annotated[
        int,
        typer.Option(
            "--index-workers",
            help="Indexing workers; 1 runs in the main process and avoids copying bodies.",
        ),
    ] = 1,
    check_config: Annotated[
        bool,
        typer.Option("--check-config", help="Only report whether the stored index is current."),
    ] = False,
    progress: Annotated[
        bool,
        typer.Option("--progress/--no-progress", help="Show progress bars."),
    ] = True,
) -> None:
    """Index target occurrences of exact-duplicate representatives and store the rules."""
    if index_workers <= 0:
        raise typer.BadParameter("--index-workers must be positive")
    if check_config:
        from tracecc.pipeline_state import step_state_status
        from tracecc.rules import load_target_rules

        connection = connect(db)
        try:
            status = step_state_status(
                connection,
                step_name=INDEX_STATE_STEP,
                config=_index_config(load_target_rules(targets)),
            )
        finally:
            connection.close()
        typer.echo(f"index config: {status}")
        return
    index_database(db, targets, index_workers=index_workers, show_progress=progress)


def _index_config(rule_set: "TargetRuleSet") -> dict[str, object]:
    from tracecc.rules import target_rules_config

    return {"target_rules": target_rules_config(rule_set), "language": None}


def index_database(
    db: Path, targets: Path, *, index_workers: int = 1, show_progress: bool = True
) -> int:
    """Index new target occurrences with a rule file and store the rules."""
    from tracecc.indexing import run_occurrence_indexing_pipeline
    from tracecc.pipeline_state import record_step_state
    from tracecc.rules import load_target_rules

    rule_set = load_target_rules(targets)
    connection = connect(db)
    try:
        result = run_occurrence_indexing_pipeline(
            connection,
            rule_set,
            index_workers=index_workers,
            show_progress=show_progress,
        )
        record_step_state(connection, step_name=INDEX_STATE_STEP, config=_index_config(rule_set))
    finally:
        connection.close()
    typer.echo(f"Indexed {result.indexed_occurrences} new occurrences")
    return result.indexed_occurrences


@app.command()
def embed(
    db: Annotated[Path, typer.Option("--db", help="DuckDB database path.")],
    model: Annotated[
        str, typer.Option("--model", help="Local model path or name.")
    ] = DEFAULT_MODEL,
    embedding_dim: Annotated[
        int, typer.Option("--embedding-dim", help="Stored vector dimension.")
    ] = 32,
    context_radius: Annotated[
        int,
        typer.Option("--context-radius", help="Window stride in model tokens."),
    ] = 64,
    batch_size: Annotated[int, typer.Option("--batch-size", help="Encoding batch size.")] = 16,
    embedding_devices: Annotated[
        str,
        typer.Option(
            "--embedding-devices",
            help="Comma-separated CUDA device ordinals; several run multi-GPU embedding. "
            "Use visible ordinals after CUDA_VISIBLE_DEVICES remapping, e.g. 0,1,2.",
        ),
    ] = "",
    embedding_dtype: Annotated[
        str,
        typer.Option("--embedding-dtype", help="float32, float16 or bfloat16."),
    ] = "float32",
    rebuild_embeddings: Annotated[
        bool,
        typer.Option(
            "--rebuild-embeddings",
            help="Re-encode all representatives even when the settings are unchanged.",
        ),
    ] = False,
    check_config: Annotated[
        bool,
        typer.Option("--check-config", help="Only report whether stored vectors are current."),
    ] = False,
    progress: Annotated[
        bool,
        typer.Option("--progress/--no-progress", help="Show progress bars."),
    ] = True,
) -> None:
    """Embed concept representatives that do not have a vector yet."""
    if embedding_dtype not in EMBEDDING_DTYPES:
        raise typer.BadParameter("--embedding-dtype must be float32, float16 or bfloat16")
    if check_config:
        from tracecc.pipeline_state import step_state_status

        config = embedding_config(
            model=model,
            embedding_dim=embedding_dim,
            context_radius=context_radius,
            embedding_dtype=embedding_dtype,
        )
        connection = connect(db)
        try:
            status = step_state_status(
                connection,
                step_name=EMBEDDING_STATE_STEP,
                config=config,
                ignored_keys=("embedding_devices",),
            )
        finally:
            connection.close()
        typer.echo(f"embedding config: {status}")
        return
    _run_step(
        embed_database,
        db,
        model=model,
        embedding_dim=embedding_dim,
        context_radius=context_radius,
        embedding_dtype=embedding_dtype,
        batch_size=batch_size,
        embedding_devices=embedding_devices,
        rebuild_embeddings=rebuild_embeddings,
        show_progress=progress,
    )


def embed_database(
    db: Path,
    *,
    model: str = DEFAULT_MODEL,
    embedding_dim: int = 32,
    context_radius: int = 64,
    embedding_dtype: str = "float32",
    batch_size: int = 16,
    embedding_devices: str = "",
    rebuild_embeddings: bool = False,
    show_progress: bool = True,
) -> int:
    """Embed concept representatives that do not have a vector yet."""
    from tracecc.pipeline_state import record_step_state
    from tracecc.resolution import ResolutionError, load_concept_rules

    config = embedding_config(
        model=model,
        embedding_dim=embedding_dim,
        context_radius=context_radius,
        embedding_dtype=embedding_dtype,
    )
    devices = embedding_device_names(embedding_devices)
    connection = connect(db)
    try:
        occurrences = one_row(connection.execute("SELECT count(*) FROM occurrence_spans"))[0]
        if not occurrences:
            raise StepError("no occurrences are indexed; run tracecc index first")
        try:
            load_concept_rules(connection)
        except ResolutionError as error:
            raise StepError(str(error)) from error
        if len(devices) > 1:
            from tracecc.occurrence_pipeline import embed_word_occurrences_multi_gpu

            connection.close()
            embedded = embed_word_occurrences_multi_gpu(
                str(db),
                model_name=model,
                devices=devices,
                dtype=embedding_dtype,
                dimension=embedding_dim,
                context_tokens=context_radius,
                batch_size=batch_size,
                show_progress=show_progress,
                embedding_config=config,
                force=rebuild_embeddings,
            )
            connection = connect(db)
        else:
            from tracecc.embeddings import TransformerSpanEmbedder
            from tracecc.occurrence_pipeline import embed_word_occurrences

            embedder = TransformerSpanEmbedder(
                model,
                device=devices[0] if devices else None,
                local_files_only=True,
                dtype=embedding_dtype,
            )
            embedded = embed_word_occurrences(
                connection,
                embedder,
                model_name=model,
                dimension=embedding_dim,
                context_tokens=context_radius,
                batch_size=batch_size,
                show_progress=show_progress,
                embedding_config=config,
                force=rebuild_embeddings,
            )
        record_step_state(connection, step_name=EMBEDDING_STATE_STEP, config=config)
    finally:
        connection.close()
    typer.echo(f"Embedded {embedded} occurrences")
    return embedded


def embedding_config(
    *, model: str, embedding_dim: int, context_radius: int, embedding_dtype: str
) -> dict[str, object]:
    """Settings that decide whether stored vectors can be reused."""
    from tracecc.occurrence_pipeline import TITLE_PREFIX_MAX_TOKENS

    return {
        "model": model,
        "embedding_dim": embedding_dim,
        "window_max_tokens": DEFAULT_MAX_LENGTH,
        "window_stride_tokens": context_radius,
        "boundary_title_tokens": TITLE_PREFIX_MAX_TOKENS,
        "window_boundaries": "single-regex-whitespace-aligned",
        "window_assignment": "nearest_target_center",
        "embedding_dtype": embedding_dtype,
    }


def embedding_device_names(value: str) -> list[str]:
    """Parse a comma-separated device list; bare ordinals become CUDA devices."""
    devices = [device.strip() for device in value.split(",") if device.strip()]
    return [
        device if device.startswith("cuda") or device == "cpu" else f"cuda:{device}"
        for device in devices
    ]


@app.command()
def sense_report(
    db: Annotated[Path, typer.Option("--db", help="DuckDB database path.")],
    out: Annotated[Path, typer.Option("--out", help="Output HTML path.")],
    concept_id: Annotated[
        str | None,
        typer.Option("--concept", help="Only render one target concept."),
    ] = None,
    max_sample: Annotated[
        int,
        typer.Option("--max-sample", help="Maximum sampled document nodes per concept."),
    ] = 50000,
    context_words: Annotated[
        int,
        typer.Option("--context-words", help="Words of context on each side of the target."),
    ] = 10,
    bins: Annotated[
        str | None,
        typer.Option(
            "--bins",
            help="Analysis bins. Dates: a size such as 1M, 3M (default), 6M, 1Y or 2Y, "
            "counted from a fixed calendar epoch; year-only dates need whole-year bins. "
            "Corpus order (no --axis): a count of equal-width bins (default 20). "
            "Categories: omit --bins.",
        ),
    ] = None,
    null_permutations: Annotated[
        int,
        typer.Option(
            "--null-permutations",
            help="Permutation count for bias-correcting the axis/usage ranking score.",
        ),
    ] = 100,
    seed: Annotated[
        int,
        typer.Option("--seed", help="Random seed for observation sampling."),
    ] = 13,
    seeds: Annotated[
        int,
        typer.Option(
            "--seeds",
            help="Runs with different seeds (seed, seed + 100, ...). With more than one, "
            "each usage and change says in how many runs it recurs, and changes most "
            "runs find but the first does not are listed; each extra run repeats the "
            "sampling, clustering and change points.",
        ),
    ] = 1,
    agreement: Annotated[
        str | None,
        typer.Option(
            "--agreement",
            help="What the runs with other seeds compare, comma-separated: usages, words, "
            "frequency, drift (default: all). The other runs compute only these; without "
            "usages they skip the clustering, the slowest part.",
        ),
    ] = None,
    resolution: Annotated[
        float | None,
        typer.Option(
            "--resolution",
            help="Leiden CPM resolution as a multiple of the kNN graph's edge density; "
            "higher splits concepts into more usages. Default: the built-in value, shown "
            "in the report's settings.",
        ),
    ] = None,
    change_permutations: Annotated[
        int | None,
        typer.Option(
            "--change-permutations",
            help="Permutations of each change-point and drift test. Fewer run faster, but "
            "verdicts near the threshold then flip between seeds. Default: the built-in "
            "value, shown in the report's settings.",
        ),
    ] = None,
    bootstrap_resamples: Annotated[
        int | None,
        typer.Option(
            "--bootstrap-resamples",
            help="Bootstrap resamples of the intervals, effect bounds and support. Fewer "
            "run faster but make the bounds noisier. Default: the built-in value, shown "
            "in the report's settings.",
        ),
    ] = None,
    title: Annotated[
        str,
        typer.Option("--title", help="Report title."),
    ] = "Usage Report",
    targets: Annotated[
        Path | None,
        typer.Option(
            "--targets",
            help="Resolve concepts with these rules instead of the ones stored at indexing.",
        ),
    ] = None,
    show_fields: Annotated[
        list[str] | None,
        typer.Option(
            "--show-field",
            help="Metadata JSON path whose value labels each example, for example "
            "'$.media_name'; repeatable. Nothing is shown by default.",
        ),
    ] = None,
    axis: Annotated[
        str | None,
        typer.Option(
            "--axis",
            help="Report axis PATH[:dtype]: a metadata JSON path such as '$.published', "
            "with dtype date or category detected from its values or forced with "
            "':date' or ':category'. Default: no axis, corpus order (ingestion position).",
        ),
    ] = None,
    categories: Annotated[
        str | None,
        typer.Option("--categories", help="Category display order, comma-separated; "
                     "list every value passing the filters exactly once. Category axes only."),
    ] = None,
    filters: Annotated[
        list[str] | None,
        typer.Option(
            "--filter",
            help="Equality filter 'PATH=V1,V2' on document metadata; values are OR-ed, "
            "repeated filters AND-ed. A group counts if any qualifying member passes.",
        ),
    ] = None,
    comparison: Annotated[
        str | None,
        typer.Option(
            "--comparison",
            help="Compare usage shares between metadata values 'PATH=V1,V2' and all other "
            "documents, on the same clusters. Date axes and corpus order only.",
        ),
    ] = None,
    resample_by: Annotated[
        str | None,
        typer.Option(
            "--resample-by",
            help="Metadata JSON path of the independent unit, such as '$.issue_id', that "
            "permutation tests and bootstrap intervals resample. Default: the document.",
        ),
    ] = None,
) -> None:
    """Render a sense-cluster report over the report axis from occurrence embeddings."""
    from tracecc.axis import parse_axis, parse_bins, parse_filter

    try:
        check_report_options(
            max_sample=max_sample,
            context_words=context_words,
            null_permutations=null_permutations,
            resolution=resolution,
            change_permutations=change_permutations,
            bootstrap_resamples=bootstrap_resamples,
            seeds=seeds,
            agreement=None if agreement is None else agreement.split(","),
        )
        report_axis = None if axis is None else parse_axis(axis)
        report_filters = [parse_filter(value) for value in filters or []]
        report_comparison = None if comparison is None else parse_filter(comparison)
        if resample_by is not None and not resample_by.startswith("$"):
            raise ValueError("--resample-by must be a JSON path such as '$.issue_id'")
        report_bins = None if bins is None else parse_bins(bins)
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error
    _run_step(
        write_sense_report,
        db,
        out,
        axis=report_axis,
        bins=report_bins,
        filters=report_filters,
        comparison=report_comparison,
        categories=[] if categories is None else [v.strip() for v in categories.split(",")],
        concept=concept_id,
        max_sample=max_sample,
        context_words=context_words,
        null_permutations=null_permutations,
        seed=seed,
        seeds=seeds,
        agreement=None if agreement is None else [part.strip() for part in agreement.split(",")],
        resolution=resolution,
        change_permutations=change_permutations,
        bootstrap_resamples=bootstrap_resamples,
        title=title,
        targets=targets,
        show_fields=show_fields or [],
        resample_by=resample_by,
    )


def check_report_options(
    *, max_sample: int, context_words: int, null_permutations: int, resolution: float | None,
    change_permutations: int | None = None, bootstrap_resamples: int | None = None,
    seeds: int = 1,
    agreement: Sequence[str] | None = None,
) -> None:
    """Raise ValueError for report settings out of range."""
    if max_sample <= 0:
        raise ValueError("--max-sample must be positive")
    if context_words < 0:
        raise ValueError("--context-words must be non-negative")
    if null_permutations < 0:
        raise ValueError("--null-permutations must be non-negative")
    if resolution is not None and resolution <= 0:
        raise ValueError("--resolution must be positive")
    if change_permutations is not None and change_permutations < 1:
        raise ValueError("--change-permutations must be at least 1")
    if bootstrap_resamples is not None and bootstrap_resamples < 1:
        raise ValueError("--bootstrap-resamples must be at least 1")
    if seeds < 1:
        raise ValueError("--seeds must be at least 1")
    if agreement is not None:
        from tracecc.inventory.agreement import AGREEMENT_PARTS

        unknown = [part for part in agreement if part.strip() not in AGREEMENT_PARTS]
        if unknown or not agreement:
            raise ValueError(
                f"--agreement takes {', '.join(AGREEMENT_PARTS)}, not {', '.join(unknown)}"
                if unknown else "--agreement needs at least one part"
            )


def write_sense_report(
    db: Path,
    out: Path,
    *,
    axis: "Axis | None" = None,
    bins: "Bins | None" = None,
    filters: "Sequence[ReportFilter]" = (),
    comparison: "ReportFilter | None" = None,
    categories: Sequence[str] = (),
    concept: str | None = None,
    max_sample: int = 50000,
    context_words: int = 10,
    null_permutations: int = 100,
    seed: int = 13,
    seeds: int = 1,
    agreement: Sequence[str] | None = None,
    resolution: float | None = None,
    change_permutations: int | None = None,
    bootstrap_resamples: int | None = None,
    title: str = "Usage Report",
    targets: Path | None = None,
    show_fields: Sequence[str] = (),
    resample_by: str | None = None,
) -> None:
    """Render the sense-cluster report; ``targets`` resolves concepts with those rules."""
    from tracecc.dedup import GroupingRequiredError
    from tracecc.export import assignments_path, write_assignments
    from tracecc.inventory.agreement import AGREEMENT_PARTS
    from tracecc.inventory.binned import binned_sense_inventory_for_concept
    from tracecc.inventory.model import (
        BOOTSTRAP_RESAMPLES,
        CHANGE_PERMUTATIONS,
        COMPARISON_OTHER,
        RELATIVE_CPM_RESOLUTION,
    )
    from tracecc.inventory.rendering import render_binned_sense_inventory_html
    from tracecc.inventory.scoring import score_band
    from tracecc.report_data import (
        MissingVectorsError,
        ReportAxisError,
        ReportSetting,
        bin_word_counts,
        dataset_counts,
        metadata_fields,
        observed_concepts,
        prepare_report_inputs,
    )
    from tracecc.report_rules import concept_rules_html, shared_rules_html
    from tracecc.resolution import (
        FormEvaluator,
        ResolutionError,
        ensure_concept_occurrences,
        load_concept_rules,
    )

    if resolution is None:
        resolution = RELATIVE_CPM_RESOLUTION
    if change_permutations is None:
        change_permutations = CHANGE_PERMUTATIONS
    if bootstrap_resamples is None:
        bootstrap_resamples = BOOTSTRAP_RESAMPLES
    if agreement is None:
        agreement = AGREEMENT_PARTS
    agreement = [part for part in AGREEMENT_PARTS if part in agreement]

    connection = connect(db, read_only=True)
    try:
        try:
            rule_set, language = load_concept_rules(connection)
            if targets is not None:
                from tracecc.rules import load_target_rules

                rule_set = load_target_rules(targets)
                ensure_concept_occurrences(connection, rule_set=rule_set)
            inputs = prepare_report_inputs(
                connection,
                axis=axis,
                concepts=None if concept is None else [concept],
                bins=bins,
                filters=filters,
                categories=categories,
            )
        except (GroupingRequiredError, ReportAxisError, ResolutionError) as error:
            raise StepError(str(error)) from error
        except MissingVectorsError as error:
            raise StepError(
                f"{error}. Index and embed occurrences with "
                + ("these --targets" if targets is not None else "the stored rules")
                + " before rendering the report."
            ) from error
        if comparison is not None and inputs.metadata_dtype == "category":
            raise StepError(
                "A comparison needs a date axis or corpus order; on a category axis, "
                "make the compared field the axis instead"
            )
        summary = inputs.settings()
        summary.append(ReportSetting(
            "Resampling unit", f"{resample_by or 'the document'}; permutation tests, "
            "bootstrap intervals and change-point support resample these units, so that "
            "occurrences of one unit are not counted as independent evidence",
        ))
        if comparison is not None:
            summary.append(ReportSetting(
                "Comparison", f"{comparison.spec}; each group of near-duplicates belongs to "
                f"the value of its axis source, and any other value counts as "
                f"\"{COMPARISON_OTHER}\". The clusters are the same for every group",
            ))
        summary = _with_options(
            summary,
            fields=metadata_fields(connection),
            dtype=inputs.metadata_dtype,
            comparison=comparison is not None,
            concept=concept,
            targets=targets,
            show_fields=show_fields,
            max_sample=max_sample,
            context_words=context_words,
            null_permutations=null_permutations,
            seed=seed,
            seeds=seeds,
            agreement=agreement,
            resolution=resolution,
            change_permutations=change_permutations,
            bootstrap_resamples=bootstrap_resamples,
        )
        for setting in summary:
            typer.echo(setting.line)
        concepts = observed_concepts(connection, inputs)
        evaluator = FormEvaluator(rule_set.rules, language=language)
        typer.echo("Counting words per bin...")
        words = bin_word_counts(connection, inputs)
        inventories = []
        for index, concept in enumerate(concepts, start=1):
            typer.echo(f"Building usage inventory {index} for {concept}...")
            inventory = binned_sense_inventory_for_concept(
                connection,
                inputs,
                concept_id=concept,
                max_sample=max_sample,
                context_words=context_words,
                null_permutations=null_permutations,
                seed=seed,
                resolution=resolution,
                change_permutations=change_permutations,
                bootstrap_resamples=bootstrap_resamples,
                seeds=seeds,
                agreement=agreement,
                show_fields=list(show_fields),
                comparison=comparison,
                resample_by=resample_by,
                evaluator=evaluator,
                words=words,
            )
            if inventory is None:
                continue
            inventories.append(inventory)
        inventories.sort(
            key=lambda inventory: (
                -inventory.change_score.score,
                -inventory.change_score.nmi_bin_sense,
                -inventory.available_nodes,
                inventory.concept_id,
            )
        )
        sections: list[str] = []
        tabs: list[tuple[str, str]] = []
        overview_rows: list[str] = []
        top_score = max((inventory.change_score.score for inventory in inventories), default=0.0)
        for rank, inventory in enumerate(inventories, start=1):
            anchor = inventory.concept_id
            eligible = inventory.change_score.eligible
            pill_class = "pillEligible" if eligible else "pillIneligible"
            pill_text = "ranking eligible" if eligible else "not ranked"
            row_pill_text = "eligible" if eligible else "not ranked"
            band = score_band(inventory.change_score.score).capitalize()
            counted = "groups" if inventory.metadata_dtype == "category" else "occurrences"
            tabs.append((anchor, f"{rank}. {inventory.concept_id}"))
            sections.append(
                "\n".join(
                    [
                        f'<section class="tab target" id="{_html_escape(anchor)}">',
                        (
                            '<header class="targetHeader">'
                            f'<span class="targetRank">{rank}</span>'
                            f"<h2>{_html_escape(inventory.concept_id)}</h2>"
                            '<span class="targetSummaryMeta">'
                            '<span class="pill pillScore">'
                            f"score {inventory.change_score.score:.4f} · {band}</span>"
                            f'<span class="pill {pill_class}">{pill_text}</span>'
                            f'<span class="targetOccurrences">'
                            f"{inventory.available_nodes:,} {counted}"
                            "</span>"
                            "</span>"
                            "</header>"
                        ),
                        concept_rules_html(
                            rule_set.rules, inventory.concept_id, inventory.rule_counts
                        ),
                        render_binned_sense_inventory_html(inventory),
                        "</section>",
                    ]
                )
            )
            overview_rows.append(
                "\n".join(
                    [
                        "<tr>",
                        f'<td class="overviewRank">{rank}</td>',
                        (
                            "<td>"
                            f'<a href="#{_html_escape(anchor)}">'
                            f"{_html_escape(inventory.concept_id)}</a>"
                            "</td>"
                        ),
                        (
                            '<td class="overviewScoreCell">'
                            '<div class="overviewBar"><span style="width: '
                            f"{_score_bar_percent(inventory.change_score.score, top_score):.1f}%"
                            f'"></span></div>'
                            '<span class="overviewScoreValue">'
                            f"{inventory.change_score.score:.4f} · {band}</span>"
                            "</td>"
                        ),
                        (
                            '<td class="overviewOccurrences">'
                            f"{inventory.available_nodes:,}</td>"
                        ),
                        f'<td class="overviewOccurrences">{_drift_cell(inventory)}</td>',
                        (
                            "<td>"
                            f'<span class="pill {pill_class}">{row_pill_text}</span>'
                            "</td>"
                        ),
                        "</tr>",
                    ]
                )
            )
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            _sense_report_html(
                title=title,
                concept_count=len(sections),
                hero_meta=_hero_meta(
                    db=db,
                    axis=inputs.axis_values.axis_spec,
                    bins=inputs.axis_values.bin_description,
                    max_sample=max_sample,
                    null_permutations=null_permutations,
                    seed=seed,
                ),
                overview_rows=overview_rows,
                sections=sections,
                resolution=resolution,
                change_permutations=change_permutations,
                bootstrap_resamples=bootstrap_resamples,
                tabs=tabs,
                shared_rules=shared_rules_html(rule_set.rules),
                dataset=dataset_counts(connection, inputs, sum(words.values())),
                settings=summary,
                categorical=inputs.metadata_dtype == "category",
                assignments=assignments_path(out).name,
                show_fields=show_fields,
            ),
            encoding="utf-8",
        )
        write_assignments(
            assignments_path(out), connection,
            [(inventory.concept_id, *row) for inventory in inventories
             for row in inventory.assigned],
            {
                "report": {
                    "db": str(db.resolve()), "title": title,
                    "axis": None if axis is None else axis.spec,
                    "bins": None if bins is None else bins.spec,
                    "filters": [item.spec for item in filters],
                    "categories": list(categories),
                    "targets": None if targets is None else str(targets.resolve()),
                    "rule_hashes": dict(rule_set.file_hashes) if targets is not None else {},
                    "show_fields": list(show_fields), "max_sample": max_sample,
                    "seed": seed, "seeds": seeds, "agreement": list(agreement),
                    "resolution": resolution,
                    "change_permutations": change_permutations,
                    "bootstrap_resamples": bootstrap_resamples,
                },
                "usages": {
                    inventory.concept_id: [
                        {"label": community.label, "size": community.size,
                         "recurs": community.recurs or inventory.runs}
                        for community in inventory.communities
                    ]
                    for inventory in inventories
                },
            },
        )
    finally:
        connection.close()
    typer.echo(f"Wrote {out} and {assignments_path(out).name}")


@app.command()
def export(
    spec: Annotated[Path, typer.Argument(help="Selection JSON, as the report's Export dialog "
                                         "saves it.")],
    out: Annotated[Path | None, typer.Option(
        "--out", help="Output file (default: the selection's name, in the current directory)."
    )] = None,
    db: Annotated[Path | None, typer.Option(
        "--db", help="Database to export from (default: the report's)."
    )] = None,
) -> None:
    """Export the occurrences a selection names, with passages, from the report's database."""

    from tracecc.export import ExportError, export_selection

    try:
        selection = json.loads(spec.read_text(encoding="utf-8"))
        result = export_selection(selection, base=spec.resolve().parent, db=db)
    except (ExportError, OSError, ValueError) as error:
        raise typer.BadParameter(str(error)) from error
    target = out or Path(result.filename)
    target.write_bytes(result.content)
    typer.echo(f"Wrote {result.rows:,} occurrences to {target}")


@app.command()
def serve(
    report: Annotated[Path, typer.Argument(help="Report page to serve.")],
    port: Annotated[int, typer.Option("--port", help="Port on 127.0.0.1.")] = 8765,
    db: Annotated[Path | None, typer.Option(
        "--db", help="Database to export from (default: the report's)."
    )] = None,
) -> None:
    """Serve a report locally, so that its Export dialog downloads selections directly."""
    from urllib.parse import quote

    from tracecc.serve import report_server

    if not report.exists():
        raise typer.BadParameter(f"{report} does not exist")
    server = report_server(report, port=port, db=db)
    typer.echo(f"Open http://127.0.0.1:{server.server_address[1]}/{quote(report.name)}"
               " (Ctrl+C stops)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


@app.command()
def run(
    run_file: Annotated[Path, typer.Argument(help="TOML run file describing the analysis.")],
    machine_file: Annotated[
        Path | None,
        typer.Option(
            "--machine",
            help="TOML machine file with devices, batch_size, index_workers and "
            "duckdb_threads (default: the CLI defaults below).",
        ),
    ] = None,
    devices: Annotated[
        str | None,
        typer.Option(
            "--devices",
            help="Embedding devices, as tracecc embed --embedding-devices "
            "(comma-separated CUDA ordinals; default: the first available device). "
            "Overrides the machine file.",
        ),
    ] = None,
    index_workers: Annotated[
        int | None,
        typer.Option(
            "--index-workers", help="Indexing workers (default 1). Overrides the machine file."
        ),
    ] = None,
    batch_size: Annotated[
        int | None,
        typer.Option(
            "--batch-size", help="Embedding batch size (default 16). Overrides the machine file."
        ),
    ] = None,
    progress: Annotated[
        bool,
        typer.Option("--progress/--no-progress", help="Show progress bars."),
    ] = True,
) -> None:
    """Prepare, ingest, index, embed and report as a run file describes.

    Every step skips work that is already done, and the report is always written.
    """
    from dataclasses import replace

    from tracecc.runfile import Machine, load_machine_file, load_run_file, run_analysis

    if index_workers is not None and index_workers <= 0:
        raise typer.BadParameter("--index-workers must be positive")
    if batch_size is not None and batch_size <= 0:
        raise typer.BadParameter("--batch-size must be positive")
    spec = _run_step(load_run_file, run_file)
    machine = Machine() if machine_file is None else _run_step(load_machine_file, machine_file)
    overrides = {"devices": devices, "index_workers": index_workers, "batch_size": batch_size}
    machine = replace(machine, **{k: v for k, v in overrides.items() if v is not None})
    _run_step(run_analysis, spec, machine, show_progress=progress)


def _score_bar_percent(score: float, top_score: float) -> float:
    if top_score <= 0.0:
        return 0.0
    return max(0.0, min(100.0, 100.0 * score / top_score))


def _hero_meta(
    *,
    db: Path,
    axis: str,
    bins: str,
    max_sample: int,
    null_permutations: int,
    seed: int,
) -> str:
    from datetime import datetime

    generated = datetime.now().strftime("%Y-%m-%d %H:%M")
    return " · ".join(
        [
            f"generated {generated}",
            f"database {db.name}",
            f"axis {axis}",
            bins,
            f"sample cap {max_sample:,}",
            f"{null_permutations} permutations",
            f"seed {seed}",
        ]
    )


def _drift_cell(inventory: "BinnedSenseInventory") -> str:
    """The first drift axis's spread and noise level, for the overview table."""
    drift = inventory.drift
    if drift is None:
        return "-"
    if not drift.axes:
        return "none"
    first = drift.axes[0]
    return f"{first.spread:.2f} ({first.null_spread:.2f})"


def _sense_report_html(
    *,
    title: str,
    concept_count: int,
    hero_meta: str,
    overview_rows: list[str],
    sections: list[str],
    tabs: Sequence[tuple[str, str]] = (),
    shared_rules: str = "",
    dataset: Sequence[tuple[str, int, str]] = (),
    settings: "Sequence[ReportSetting]" = (),
    categorical: bool = False,
    resolution: float,
    change_permutations: int,
    bootstrap_resamples: int,
    assignments: str = "",
    show_fields: Sequence[str] = (),
) -> str:
    """The report page: an overview tab and one tab per concept (``tabs``: id, label).

    ``assignments`` names the report's assignments file, which exports select from,
    and ``show_fields`` the metadata paths an export can select by.

    The report script shows the tab named by the URL's fragment, so each tab has
    its own link; without a script every tab shows, one after another.
    """
    from tracecc.report_methods import methods_html
    from tracecc.report_styles import REPORT_CSS

    body = sections or [
        (
            '<section class="legend"><h2>No Senses</h2>'
            "<p>No occurrence embeddings were available.</p></section>"
        )
    ]
    overview = ""
    if overview_rows:
        overview = "\n".join(
            [
                '<section class="overview">',
                "<table>",
                "<thead>",
                "<tr><th>#</th><th>Concept</th>"
                f"<th>{'Association score' if categorical else 'Change score'}</th>"
                f"<th>{'Groups' if categorical else 'Occurrences'}</th>"
                '<th title="Spread of the span averages along the first context-drift '
                'axis, in standard deviations; noise level in brackets">Context drift</th>'
                "<th>Ranking</th></tr>",
                "</thead>",
                "<tbody>",
                *overview_rows,
                "</tbody>",
                "</table>",
                "</section>",
            ]
        )
    return "\n".join(
        [
            "<!doctype html>",
            '<html lang="en">',
            "<head>",
            '<meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width, initial-scale=1">',
            f"<title>{_html_escape(title)}</title>",
            "<style>",
            REPORT_CSS,
            "</style>",
            "</head>",
            f'<body data-assignments="{_html_escape(assignments)}" '
            f'data-show-fields="{_html_escape(json.dumps(list(show_fields)))}">',
            '<main class="page">',
            '<header class="hero">',
            f"<h1>{_html_escape(title)}</h1>",
            f"<p>{concept_count} concepts.</p>",
            f'<p class="heroMeta">{_html_escape(hero_meta)}</p>',
            "</header>",
            '<nav class="tabs">',
            '<a href="#overview">Overview</a>',
            *(
                f'<a href="#{_html_escape(anchor)}">{_html_escape(label)}</a>'
                for anchor, label in tabs
            ),
            "</nav>",
            '<section class="tab" id="overview">',
            _dataset_html(dataset),
            _settings_html(settings),
            overview,
            shared_rules,
            methods_html(categorical, resolution, change_permutations, bootstrap_resamples),
            "</section>",
            *body,
            "</main>",
            f"<script>{_report_asset('d3.v7.min.js')}</script>",
            f"<script>{_report_asset('report.js')}</script>",
            "</body>",
            "</html>",
        ]
    )


def _report_asset(name: str) -> str:
    """A script from report_assets, inlined so a report works offline.

    d3.v7.min.js is vendored d3 (ISC licence, report_assets/d3.LICENSE);
    report.js draws the charts and handles the sense checkboxes.
    """
    from importlib.resources import files

    return (files("tracecc") / "report_assets" / name).read_text(encoding="utf-8")


def _with_options(
    settings: "list[ReportSetting]",
    *,
    fields: Sequence[str],
    dtype: str | None,
    comparison: bool,
    concept: str | None,
    targets: Path | None,
    show_fields: Sequence[str],
    max_sample: int,
    context_words: int,
    null_permutations: int,
    seed: int,
    seeds: int,
    agreement: Sequence[str],
    resolution: float,
    change_permutations: int,
    bootstrap_resamples: int,
) -> "list[ReportSetting]":
    """The settings with their other options, and the choices the settings omit.

    Each option names its command-line flag and its key in a run file's
    [report] (or [index]) table.
    """
    from dataclasses import replace

    from tracecc.report_data import ReportSetting

    listed = ", ".join(fields) or "none found"

    def how(flag: str, key: str, text: str) -> str:
        return f"{flag} (run file: {key}): {text}"

    bins = {
        "date": "1M, 3M, 6M, 1Y or 2Y, counted from a fixed calendar epoch",
        "category": "one bin per category; order them with --categories",
        None: "a number of equal-width bins over the positions (default 20)",
    }[dtype]
    options = {
        "Axis": how("--axis", "report.axis", f"a metadata field with :date or :category "
                    f"({listed}); none for corpus order"),
        "Bins": how("--bins", "report.bins", bins),
        "Filters": how("--filter", "report.filters", "PATH=V1,V2 on any field, repeatable; "
                       "values are OR-ed and filters AND-ed"),
        "Resampling unit": how("--resample-by", "report.resample_by",
                               f"the document (default) or a field ({listed})"),
        "Comparison": how("--comparison", "report.comparison",
                          "PATH=V1,V2: these values against all others, on any field"),
    }
    result = [replace(setting, options=options.get(setting.label, "")) for setting in settings]
    extra = [] if comparison else [
        ReportSetting("Comparison", "none", options=options["Comparison"])
    ]
    extra += [
        ReportSetting("Concepts", concept or "all", options=how(
            "--concept", "report.concept", "one concept by its id")),
        ReportSetting("Rules", str(targets) if targets else "the rules stored at indexing",
                      options=how("--targets", "index.rules", "another rules file; word= "
                                  "names and comments need no reindexing")),
        ReportSetting("Example labels", ", ".join(show_fields) or "none", options=how(
            "--show-field", "report.show_fields", f"any fields ({listed})")),
        ReportSetting("Sample cap", f"{max_sample:,} occurrences per concept", options=how(
            "--max-sample", "report.max_sample", "any number; more is slower and steadier")),
        ReportSetting("Context words", f"{context_words} on each side", options=how(
            "--context-words", "report.context_words", "any number")),
        ReportSetting("Permutations", f"{null_permutations} for the ranking score",
                      options=how("--null-permutations", "report.null_permutations",
                                  "any number; 0 skips the test")),
        ReportSetting("Seed", str(seed), options=how(
            "--seed", "report.seed", "any integer; changes the sample and resamples")),
        ReportSetting("Runs", (
            f"{seeds}, with seeds {', '.join(str(seed + 100 * run) for run in range(seeds))}"
            if seeds > 1 else "one"
        ), options=how(
            "--seeds", "report.seeds", "a number of runs with different seeds; each usage "
            "and change then says in how many it recurs, and each run adds the time of "
            "sampling, clustering and change points")),
        ReportSetting("Agreement", (
            ", ".join(agreement) if seeds > 1 else "none (one run)"
        ), options=how(
            "--agreement", "report.agreement", "any of usages, words, frequency, drift; "
            "the other runs compute only these, and without usages skip the clustering")),
        ReportSetting("Resolution", f"{resolution:g} x the graph's edge density", options=how(
            "--resolution", "report.resolution", "any positive number; higher splits "
            "concepts into more, smaller usages")),
        ReportSetting("Change tests", f"{change_permutations:,} permutations, "
                      f"{bootstrap_resamples:,} bootstrap resamples", options=how(
            "--change-permutations, --bootstrap-resamples",
            "report.change_permutations, report.bootstrap_resamples",
            "any positive numbers; fewer run faster, but verdicts near the threshold "
            "then depend on the seed")),
    ]
    return result + extra


def _dataset_html(rows: Sequence[tuple[str, int, str]]) -> str:
    """The dataset's counts, as a table on the overview."""
    if not rows:
        return ""
    body = "".join(
        f'<tr><td>{_html_escape(label)}</td><td class="datasetCount">{count:,}</td>'
        f'<td class="datasetNote">{_html_escape(note)}</td></tr>'
        for label, count, note in rows
    )
    return (
        '<section class="legend dataset"><h2>Dataset</h2>'
        f'<table class="changeTable"><tbody>{body}</tbody></table></section>'
    )


def _settings_html(settings: "Sequence[ReportSetting]") -> str:
    """The report settings as a table; warnings stand above it.

    Settings with the same label share a row as a list, and example documents
    are listed under their setting.
    """
    import re

    if not settings:
        return ""
    warnings = "".join(
        f'<p class="reportWarning">Warning: {_html_escape(setting.text)}.</p>'
        for setting in settings if setting.label == "Warning"
    )
    rows: list[tuple[str, list[ReportSetting]]] = []
    for setting in settings:
        if setting.label == "Warning":
            continue
        if rows and rows[-1][0] == setting.label:
            rows[-1][1].append(setting)
        else:
            rows.append((setting.label, [setting]))

    def value(setting: "ReportSetting") -> str:
        examples = (
            '<ul class="settingExamples">'
            + "".join(
                f'<li title="{_html_escape(title)}"><code>{_html_escape(example)}</code></li>'
                if title else f"<li><code>{_html_escape(example)}</code></li>"
                for example, title in zip(
                    setting.examples,
                    (*setting.example_titles, *[""] * len(setting.examples)),
                    strict=False,
                )
            )
            + "</ul>"
        ) if setting.examples else ""
        lead = ("by concept and value (hover for documents):" if setting.example_titles
                else "for example:") if setting.examples else ""
        # Capitalize a leading plain word ("none" -> "None"), not an id or a path.
        plain = re.match(r"[a-z]+(?=[\s,;:]|$)", setting.text)
        text = setting.text[:1].upper() + setting.text[1:] if plain else setting.text
        return f"{_html_escape(text)}{'; ' + lead if lead else ''}{examples}"

    body = "".join(
        f"<tr><th>{_html_escape(label)}</th><td>"
        + (value(items[0]) if len(items) == 1 else
           "<ul>" + "".join(f"<li>{value(item)}</li>" for item in items) + "</ul>")
        + f'</td><td class="settingOptions">{_html_escape(items[0].options)}</td></tr>'
        for label, items in rows
    )
    return (
        f'{warnings}<section class="legend settings"><h2>Report settings</h2>'
        '<table class="settingsTable"><thead><tr><th>Setting</th><th>This report</th>'
        f'<th>Other options</th></tr></thead><tbody>{body}</tbody></table></section>'
    )


def _html_escape(value: object) -> str:
    import html

    return html.escape(str(value))


if __name__ == "__main__":
    app()
