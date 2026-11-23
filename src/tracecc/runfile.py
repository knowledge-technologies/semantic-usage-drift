"""TOML run files: one file describes an analysis, and ``tracecc run`` runs it.

Paths in a run file are used as written, so relative paths are relative to the
current working directory (normally the repository root), not to the file.

A machine file (``--machine``) holds the settings that change how fast a run
goes on one machine, never its results: embedding devices, batch size, index
workers and DuckDB threads.
"""

import dataclasses
import os
import shlex
import subprocess
import tomllib
import types
import typing
from dataclasses import MISSING, dataclass, field
from pathlib import Path
from typing import Any

import typer

from tracecc.axis import parse_axis, parse_bins, parse_filter
from tracecc.cli import (
    DEFAULT_MODEL,
    EMBEDDING_DTYPES,
    StepError,
    embed_database,
    index_database,
    ingest_files,
    write_sense_report,
)
from tracecc.inventory.agreement import AGREEMENT_PARTS


class RunFileError(StepError):
    """A run or machine file is missing, malformed or has an invalid setting."""


# Each section is a dataclass whose fields are exactly the allowed keys; a
# field without a default is required.
@dataclass(frozen=True)
class Dataset:
    file: Path
    prepare: list[str] | None = None
    id_col: str = "document_id"
    text_col: str = "text"
    title_col: str | None = None


@dataclass(frozen=True)
class Index:
    rules: Path


@dataclass(frozen=True)
class Embed:
    model: str = DEFAULT_MODEL
    dtype: str = "float32"
    context_radius: int = 64


@dataclass(frozen=True)
class Report:
    out: Path
    axis: str | None = None
    bins: str | None = None
    show_fields: list[str] = field(default_factory=list)
    filters: list[str] = field(default_factory=list)
    comparison: str | None = None
    resample_by: str | None = None
    categories: list[str] = field(default_factory=list)
    concept: str | None = None
    max_sample: int = 50000
    context_words: int = 10
    null_permutations: int = 100
    seed: int = 13
    seeds: int = 1
    agreement: list[str] = field(default_factory=lambda: list(AGREEMENT_PARTS))
    resolution: float | None = None
    change_permutations: int | None = None
    bootstrap_resamples: int | None = None
    title: str = "Sense Report"


@dataclass(frozen=True)
class Machine:
    devices: str = ""
    batch_size: int = 16
    index_workers: int = 1
    duckdb_threads: int | None = None


@dataclass(frozen=True)
class RunFile:
    path: Path
    database: Path
    dataset: Dataset
    index: Index
    embed: Embed
    report: Report

    @property
    def prepare(self) -> list[str] | None:
        """The prepare argv with ``{file}`` replaced by ``dataset.file``."""
        if self.dataset.prepare is None:
            return None
        return [part.replace("{file}", str(self.dataset.file)) for part in self.dataset.prepare]


SECTIONS = {"dataset": Dataset, "index": Index, "embed": Embed, "report": Report}
KIND_NAMES = {
    str: "a string", Path: "a string", int: "an integer", float: "a number",
    list: "a list of strings",
}


def _kind(annotation: Any) -> type:
    """The value kind of a field: str, Path, int, float or list (of strings)."""
    union = isinstance(annotation, types.UnionType)
    for arg in typing.get_args(annotation) if union else (annotation,):
        origin = typing.get_origin(arg) or arg
        if origin in KIND_NAMES:
            return origin
    raise TypeError(annotation)


def _valid(value: object, kind: type) -> bool:
    if kind is list:
        return isinstance(value, list) and all(isinstance(item, str) for item in value)
    if kind is int:
        return isinstance(value, int) and not isinstance(value, bool)
    if kind is float:
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return isinstance(value, str)


def _section(path: Path, name: str, table: dict[str, Any], cls: type) -> Any:
    fields = {item.name: item for item in dataclasses.fields(cls)}
    values: dict[str, Any] = {}
    for key, value in table.items():
        if key not in fields:
            raise RunFileError(f"{path}: unknown key {name}.{key}")
        kind = _kind(fields[key].type)
        if not _valid(value, kind):
            raise RunFileError(f"{path}: {name}.{key} must be {KIND_NAMES[kind]}")
        values[key] = Path(value) if kind is Path else float(value) if kind is float else value
    for key, item in fields.items():
        required = item.default is MISSING and item.default_factory is MISSING
        if required and key not in values:
            raise RunFileError(f"{path}: missing required key {name}.{key}")
    return cls(**values)


def _read_toml(path: Path, what: str) -> dict[str, Any]:
    try:
        with path.open("rb") as handle:
            return tomllib.load(handle)
    except FileNotFoundError as error:
        raise RunFileError(f"{what} not found: {path}") from error
    except tomllib.TOMLDecodeError as error:
        raise RunFileError(f"{path}: invalid TOML: {error}") from error


def load_machine_file(path: Path) -> Machine:
    """Read and strictly validate a machine file (top-level keys only)."""
    machine = _section(path, "machine", _read_toml(path, "machine file"), Machine)
    for key in ("batch_size", "index_workers", "duckdb_threads"):
        value = getattr(machine, key)
        if value is not None and value <= 0:
            raise RunFileError(f"{path}: machine.{key} must be positive")
    return machine


def load_run_file(path: Path) -> RunFile:
    """Read and strictly validate a run file; errors name the offending key."""
    data = _read_toml(path, "run file")
    for key, value in data.items():
        if key != "database" and key not in SECTIONS:
            raise RunFileError(f"{path}: unknown key {key}")
        if key in SECTIONS and not isinstance(value, dict):
            raise RunFileError(f"{path}: {key} must be a table ([{key}])")
    if "database" not in data:
        raise RunFileError(f"{path}: missing required key database")
    if not isinstance(data["database"], str):
        raise RunFileError(f"{path}: database must be a string")
    sections = {
        name: _section(path, name, data.get(name, {}), cls) for name, cls in SECTIONS.items()
    }
    run = RunFile(path=path, database=Path(data["database"]), **sections)
    if run.dataset.prepare == []:
        raise RunFileError(f"{path}: dataset.prepare must not be empty")
    if run.embed.dtype not in EMBEDDING_DTYPES:
        raise RunFileError(f"{path}: embed.dtype must be one of {', '.join(EMBEDDING_DTYPES)}")
    # Check the report settings now rather than after a long embedding run.
    report = run.report
    for key, minimum in (
        ("max_sample", 1), ("context_words", 0), ("null_permutations", 0), ("seeds", 1),
    ):
        if getattr(report, key) < minimum:
            raise RunFileError(f"{path}: report.{key} must be at least {minimum}")
    if report.resolution is not None and report.resolution <= 0:
        raise RunFileError(f"{path}: report.resolution must be positive")
    unknown = [part for part in report.agreement if part not in AGREEMENT_PARTS]
    if unknown or not report.agreement:
        raise RunFileError(
            f"{path}: report.agreement takes {', '.join(AGREEMENT_PARTS)}"
            + (f", not {', '.join(unknown)}" if unknown else "; it must name at least one")
        )
    for key in ("change_permutations", "bootstrap_resamples"):
        if getattr(report, key) is not None and getattr(report, key) < 1:
            raise RunFileError(f"{path}: report.{key} must be at least 1")
    for key, parse in (("axis", parse_axis), ("bins", parse_bins)):
        try:
            if getattr(report, key) is not None:
                parse(getattr(report, key))
        except ValueError as error:
            raise RunFileError(f"{path}: report.{key}: {error}") from error
    for value in report.filters:
        try:
            parse_filter(value)
        except ValueError as error:
            raise RunFileError(f"{path}: report.filters: {error}") from error
    if report.resample_by is not None and not report.resample_by.startswith("$"):
        raise RunFileError(
            f"{path}: report.resample_by must be a JSON path such as '$.issue_id'"
        )
    if report.comparison is not None:
        try:
            parse_filter(report.comparison)
        except ValueError as error:
            raise RunFileError(f"{path}: report.comparison: {error}") from error
    return run


def _report_axis(report: Report) -> dict[str, Any]:
    return {
        "axis": None if report.axis is None else parse_axis(report.axis),
        "bins": None if report.bins is None else parse_bins(report.bins),
        "filters": [parse_filter(value) for value in report.filters],
        "comparison": None if report.comparison is None else parse_filter(report.comparison),
    }


def run_analysis(
    run: RunFile,
    machine: Machine | None = None,
    *,
    show_progress: bool = True,
) -> None:
    """Prepare, ingest, index, embed and report; each step skips work already done."""
    machine = Machine() if machine is None else machine
    if machine.duckdb_threads is not None:
        os.environ["TRACECC_DUCKDB_THREADS"] = str(machine.duckdb_threads)
    database, file = run.database, run.dataset.file
    prepare = run.prepare
    if prepare is None:
        typer.echo("[1/5] prepare: skipped (no dataset.prepare)")
    elif file.exists() or database.exists():
        typer.echo(f"[1/5] prepare: skipped ({file if file.exists() else database} exists)")
    else:
        typer.echo(f"[1/5] prepare: {shlex.join(prepare)}")
        try:
            status = subprocess.run(prepare, check=False).returncode
        except OSError as error:
            raise StepError(f"prepare could not start: {error}") from error
        if status != 0:
            raise StepError(f"prepare exited with status {status}")
        if not file.exists():
            raise StepError(f"prepare finished but did not write {file}")

    if file.exists():
        typer.echo(f"[2/5] ingest: {file} -> {database}")
        database.parent.mkdir(parents=True, exist_ok=True)
        ingest_files(
            [file],
            database,
            id_col=run.dataset.id_col,
            text_col=run.dataset.text_col,
            title_col=run.dataset.title_col,
        )
    elif database.exists():
        typer.echo(f"[2/5] ingest: skipped ({file} is missing; using the existing {database})")
    else:
        raise StepError(
            f"neither {file} nor {database} exists, and {run.path} has no dataset.prepare"
        )

    typer.echo(f"[3/5] index: {run.index.rules}")
    index_database(
        database, run.index.rules, index_workers=machine.index_workers, show_progress=show_progress
    )

    typer.echo(f"[4/5] embed: {run.embed.model}")
    embed_database(
        database,
        model=run.embed.model,
        context_radius=run.embed.context_radius,
        embedding_dtype=run.embed.dtype,
        batch_size=machine.batch_size,
        embedding_devices=machine.devices,
        show_progress=show_progress,
    )

    report = run.report
    typer.echo(f"[5/5] report: {report.out}")
    write_sense_report(
        database,
        report.out,
        **_report_axis(report),
        categories=report.categories,
        concept=report.concept,
        max_sample=report.max_sample,
        context_words=report.context_words,
        null_permutations=report.null_permutations,
        seed=report.seed,
        seeds=report.seeds,
        agreement=report.agreement,
        resolution=report.resolution,
        change_permutations=report.change_permutations,
        bootstrap_resamples=report.bootstrap_resamples,
        title=report.title,
        targets=run.index.rules,
        show_fields=report.show_fields,
        resample_by=report.resample_by,
    )
