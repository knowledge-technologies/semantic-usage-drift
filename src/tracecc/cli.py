"""Command line interface for tracecc."""

from pathlib import Path
from typing import Annotated

import typer

from tracecc.clean import clean_corpus_file
from tracecc.db import SCHEMA_VERSION, connect
from tracecc.ingest import ingest_corpus

DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_MAX_LENGTH = 128

app = typer.Typer(help="Multilingual contextual-sense analysis pipeline.")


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
def migrate_db(db: Annotated[Path, typer.Option("--db", help="DuckDB database path.")]) -> None:
    """Apply pending additive database schema migrations."""
    connection = connect(db)
    connection.close()
    typer.echo(f"Migrated {db} to schema version {SCHEMA_VERSION}")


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
    from tracecc.report_styles import REPORT_CSS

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
            REPORT_CSS,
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
