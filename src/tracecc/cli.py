"""Command line interface for tracecc."""

from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(help="Diachronic concept change detection pipeline.")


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
    """Placeholder command used until ingestion is implemented."""
    typer.echo(f"Database path: {db}")
