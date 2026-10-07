"""Command line interface for tracecc."""

from pathlib import Path
from typing import Annotated

import typer

from tracecc.clean import clean_corpus_file
from tracecc.db import connect, warn_if_import_incomplete
from tracecc.ingest import IngestError, ingest_corpus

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
    timestamp_col: Annotated[
        str,
        typer.Option("--timestamp-col", help="Timestamp column."),
    ] = "timestamp",
    metadata_cols: Annotated[
        str | None,
        typer.Option(
            "--metadata-cols",
            help="Comma-separated metadata columns to keep (default: all but the text).",
        ),
    ] = None,
    restart: Annotated[
        bool,
        typer.Option(
            "--restart",
            help="Abandon an unfinished import of other inputs and start a new one.",
        ),
    ] = False,
) -> None:
    """Ingest corpus files into DuckDB as one resumable import."""
    selected_metadata = (
        [column.strip() for column in metadata_cols.split(",") if column.strip()]
        if metadata_cols
        else None
    )
    connection = connect(db)
    try:
        result = ingest_corpus(
            connection,
            corpus,
            id_col=id_col,
            text_col=text_col,
            timestamp_col=timestamp_col,
            metadata_cols=selected_metadata,
            restart=restart,
        )
    except IngestError as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(1) from error
    finally:
        connection.close()
    if result.already_complete:
        typer.echo(f"Import {result.import_id} of these inputs is already complete")
    else:
        resumed = " (resumed)" if result.resumed else ""
        typer.echo(f"Ingested {result.documents} documents in import {result.import_id}{resumed}")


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
    ] = 50000,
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
    targets: Annotated[
        Path | None,
        typer.Option(
            "--targets",
            help="Resolve concepts with these rules instead of the ones stored at indexing.",
        ),
    ] = None,
) -> None:
    """Render a whole-timeline sense-cluster report from occurrence embeddings."""
    from tracecc.inventory.rendering import render_timeline_sense_inventory_html
    from tracecc.inventory.scoring import score_band
    from tracecc.inventory.timeline import timeline_sense_inventory_for_concept

    if max_sample <= 0:
        raise typer.BadParameter("--max-sample must be positive")
    if context_words < 0:
        raise typer.BadParameter("--context-words must be non-negative")
    if ranking_bin not in {"month", "quarter", "year"}:
        raise typer.BadParameter("--ranking-bin must be one of: month, quarter, year")
    if null_permutations < 0:
        raise typer.BadParameter("--null-permutations must be non-negative")

    from tracecc.resolution import ensure_concept_occurrences, missing_representative_vectors

    connection = connect(db)
    try:
        warn_if_import_incomplete(connection)
        if targets is not None:
            from tracecc.rules import load_target_rules

            ensure_concept_occurrences(connection, rule_set=load_target_rules(targets))
        else:
            ensure_concept_occurrences(connection)
        missing = missing_representative_vectors(connection)
        if concept_id is not None:
            missing = {key: value for key, value in missing.items() if key == concept_id}
        if missing:
            listed = ", ".join(f"{key} ({value:,})" for key, value in list(missing.items())[:10])
            more = f" and {len(missing) - 10} more" if len(missing) > 10 else ""
            typer.echo(
                f"{sum(missing.values()):,} representative occurrence(s) have no vector: "
                f"{listed}{more}. Index and embed occurrences with "
                + ("these --targets" if targets is not None else "the stored rules")
                + " before rendering the report.",
                err=True,
            )
            raise typer.Exit(1)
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
        overview_rows: list[str] = []
        top_score = max((inventory.change_score.score for inventory in inventories), default=0.0)
        for rank, inventory in enumerate(inventories, start=1):
            anchor = f"concept-{rank}"
            eligible = inventory.change_score.eligible
            pill_class = "pillEligible" if eligible else "pillIneligible"
            pill_text = "ranking eligible" if eligible else "not ranked"
            row_pill_text = "eligible" if eligible else "not ranked"
            band = score_band(inventory.change_score.score).capitalize()
            sections.append(
                "\n".join(
                    [
                        f'<details class="target" id="{anchor}" open>',
                        (
                            "<summary>"
                            f'<span class="targetRank">{rank}</span>'
                            f"<h2>{_html_escape(inventory.concept_id)}</h2>"
                            '<span class="targetSummaryMeta">'
                            '<span class="pill pillScore">'
                            f"score {inventory.change_score.score:.4f} · {band}</span>"
                            f'<span class="pill {pill_class}">{pill_text}</span>'
                            f'<span class="targetOccurrences">'
                            f"{inventory.available_nodes:,} occurrences</span>"
                            "</span>"
                            "</summary>"
                        ),
                        render_timeline_sense_inventory_html(inventory),
                        "</details>",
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
                            f'<a href="#{anchor}">{_html_escape(inventory.concept_id)}</a>'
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
                    ranking_bin=ranking_bin,
                    max_sample=max_sample,
                    null_permutations=null_permutations,
                    seed=seed,
                ),
                overview_rows=overview_rows,
                sections=sections,
            ),
            encoding="utf-8",
        )
    finally:
        connection.close()
    typer.echo(f"Wrote {out}")


def _document_embedding_concepts(connection: object) -> list[str]:
    """List resolved concepts that have embedded representatives, most frequent first."""
    from tracecc.resolution import CONCEPT_OCCURRENCES, ensure_concept_occurrences

    ensure_concept_occurrences(connection)  # type: ignore[arg-type]
    rows = connection.execute(  # type: ignore[attr-defined]
        f"""
        SELECT c.concept_id
        FROM {CONCEPT_OCCURRENCES} c
        JOIN occurrence_embeddings e USING (occurrence_id)
        WHERE c.representative
        GROUP BY c.concept_id
        ORDER BY COUNT(*) DESC, c.concept_id
        """,
    ).fetchall()
    return [str(row[0]) for row in rows]


def _score_bar_percent(score: float, top_score: float) -> float:
    if top_score <= 0.0:
        return 0.0
    return max(0.0, min(100.0, 100.0 * score / top_score))


def _hero_meta(
    *,
    db: Path,
    ranking_bin: str,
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
            f"{ranking_bin} bins",
            f"sample cap {max_sample:,}",
            f"{null_permutations} permutations",
            f"seed {seed}",
        ]
    )


def _sense_report_html(
    *,
    title: str,
    concept_count: int,
    hero_meta: str,
    overview_rows: list[str],
    sections: list[str],
) -> str:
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
                "<tr><th>#</th><th>Concept</th><th>Change score</th>"
                "<th>Occurrences</th><th>Ranking</th></tr>",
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
            "<body>",
            '<main class="page">',
            '<header class="hero">',
            f"<h1>{_html_escape(title)}</h1>",
            f"<p>{concept_count} concepts.</p>",
            f'<p class="heroMeta">{_html_escape(hero_meta)}</p>',
            "</header>",
            overview,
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
