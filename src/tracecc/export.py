"""Export of a report's occurrences: the assignments file and selections from it.

A report run writes, next to its page, ``<page>.assignments.parquet``: each
sampled occurrence's concept, usage, concept word and position on each drift
axis (``drift_axis_1``, ...; in standard deviations, "+" towards the later
contexts), the only things the database cannot reconstruct. Its metadata holds
the report's settings, the usages with how many runs find them, the hashes of
the rule files and a digest of the assigned occurrences' spans, so that an export
refuses rules or a database that changed since the report.

A selection (``spec``) names the assignments file and narrows it to concepts,
a range of bins, usages, concept words (``words`` kept, or ``exclude_words``
left out) and metadata values. ``export_selection``
joins it with the database: bins and axis values as the report had them,
metadata fields, and each occurrence's passage, split around the match.
"""

from __future__ import annotations

import io
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from tracecc.db import connect, one_row

ASSIGNMENTS_SUFFIX = ".assignments.parquet"
METADATA_KEY = b"tracecc"
FORMATS = {
    "csv": ("csv", "text/csv; charset=utf-8"),
    "json": ("json", "application/json"),
    "jsonl": ("jsonl", "application/x-ndjson"),
    "parquet": ("parquet", "application/vnd.apache.parquet"),
}
DEFAULT_CONTEXT_WORDS = 30


class ExportError(Exception):
    """A selection that cannot be exported, with the reason."""


@dataclass(frozen=True)
class Export:
    content: bytes
    filename: str
    media_type: str
    rows: int


def assignments_path(report: Path) -> Path:
    """The assignments file of a report page."""
    return report.with_name(report.stem + ASSIGNMENTS_SUFFIX)


def write_assignments(
    path: Path,
    connection: duckdb.DuckDBPyConnection,
    rows: Sequence[tuple[str, int, str, str, Sequence[float]]],
    metadata: Mapping[str, Any],
) -> None:
    """Write (concept, occurrence ID, usage, word, drift positions) rows with ``metadata``.

    A concept with fewer drift axes than the most of any has nulls for the rest.
    """
    axes = max((len(row[4]) for row in rows), default=0)
    table = pa.table({
        "concept_id": pa.array([row[0] for row in rows], pa.string()).dictionary_encode(),
        "occurrence_id": pa.array([row[1] for row in rows], pa.int64()),
        "usage": pa.array([row[2] for row in rows], pa.string()).dictionary_encode(),
        "word": pa.array([row[3] for row in rows], pa.string()).dictionary_encode(),
        **{
            f"drift_axis_{k + 1}": pa.array(
                [row[4][k] if k < len(row[4]) else None for row in rows], pa.float64(),
            )
            for k in range(axes)
        },
    })
    digest = spans_digest(connection, table.column("occurrence_id").to_pylist())
    table = table.replace_schema_metadata({
        METADATA_KEY: json.dumps({**metadata, "spans_digest": digest}).encode("utf-8"),
    })
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path, compression="zstd")


def read_assignments(path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """The assignments and the report's metadata."""
    if not path.exists():
        raise ExportError(f"{path} does not exist; rerun the report to write it")
    table = pq.read_table(path)
    raw = (table.schema.metadata or {}).get(METADATA_KEY)
    if raw is None:
        raise ExportError(f"{path} is not a TRACE assignments file")
    frame = table.to_pandas()
    for column in ("concept_id", "usage", "word"):
        frame[column] = frame[column].astype(str)
    return frame, json.loads(raw)


def spans_digest(connection: duckdb.DuckDBPyConnection, occurrence_ids: Sequence[int]) -> str:
    """A digest of the spans behind ``occurrence_ids``, to tell a renumbered database."""
    connection.register("_tracecc_digest_ids", pd.DataFrame(
        {"occurrence_id": sorted(set(occurrence_ids))}, dtype="int64",
    ))
    try:
        row = one_row(connection.execute(
            """
            SELECT count(*), md5(coalesce(string_agg(
                concat_ws(':', occurrence_id, document_id, char_start, char_end), ','
                ORDER BY occurrence_id), ''))
            FROM occurrence_spans JOIN _tracecc_digest_ids USING (occurrence_id)
            """
        ))
    finally:
        connection.unregister("_tracecc_digest_ids")
    return f"{row[0]}:{row[1]}"


def export_selection(
    spec: Mapping[str, Any], *, base: Path, db: Path | None = None,
) -> Export:
    """The occurrences ``spec`` selects, in its format.

    ``base`` is the directory a relative ``assignments`` path in the spec is
    read from; ``db`` replaces the database the report was written from.
    """
    from tracecc.axis import parse_axis, parse_filter
    from tracecc.report_data import occurrence_context_examples, prepare_report_inputs
    from tracecc.resolution import ensure_concept_occurrences
    from tracecc.rules import load_target_rules

    form = str(spec.get("format", "csv"))
    if form not in FORMATS:
        raise ExportError(f"format must be one of {', '.join(FORMATS)}, not {form!r}")
    if "assignments" not in spec:
        raise ExportError("the selection names no assignments file")
    path = base / str(spec["assignments"])
    assigned, metadata = read_assignments(path)
    report = metadata["report"]
    known = sorted(set(assigned["concept_id"]))
    concepts = [str(concept) for concept in spec.get("concepts") or known]
    unknown = sorted(set(concepts) - set(known))
    if unknown:
        raise ExportError(f"the report has no concept {', '.join(unknown)}")
    database = db or Path(report["db"])
    if not database.exists():
        raise ExportError(f"{database} does not exist; name the report's database with --db")

    connection = connect(database, read_only=True)
    try:
        if spans_digest(connection, assigned["occurrence_id"].tolist()) != metadata[
            "spans_digest"
        ]:
            raise ExportError(
                f"the occurrences in {database} changed since the report was written; "
                "rerun the report to export from this database"
            )
        if report.get("targets"):
            rule_set = load_target_rules(Path(report["targets"]))
            if dict(rule_set.file_hashes) != report["rule_hashes"]:
                raise ExportError(
                    f"the rules in {report['targets']} changed since the report was "
                    "written; rerun the report to export with them"
                )
            ensure_concept_occurrences(connection, rule_set=rule_set)
        inputs = prepare_report_inputs(
            connection,
            axis=None if report["axis"] is None else parse_axis(report["axis"]),
            concepts=concepts,
            bins=report["bins"],
            filters=[parse_filter(value) for value in report["filters"]],
            categories=report["categories"],
        )
        rows = _selected(connection, inputs.observations, assigned, concepts, spec)
        context_words = int(spec.get("context_words", DEFAULT_CONTEXT_WORDS))
        passages: dict[str, dict[str, object]] = {}
        for concept in concepts:
            ids = rows.loc[rows["concept_id"] == concept, "occurrence_id"].astype(str).tolist()
            passages |= occurrence_context_examples(
                connection, concept_id=concept, occurrence_ids=ids, context_words=context_words,
            )
    finally:
        connection.close()

    split = [_split(passages.get(key)) for key in rows["occurrence_id"].astype(str)]
    rows["left"] = [left for left, _match, _right in split]
    rows["match"] = [match for _left, match, _right in split]
    rows["right"] = [right for _left, _match, right in split]
    return _encoded(rows, form, spec, metadata, path)


def _selected(
    connection: duckdb.DuckDBPyConnection,
    observations: str,
    assigned: pd.DataFrame,
    concepts: Sequence[str],
    spec: Mapping[str, Any],
) -> pd.DataFrame:
    """The selected observations with usage, word, bin, axis value, drift positions and
    metadata fields."""
    usages = spec.get("usages") or {}
    if not isinstance(usages, Mapping):
        usages = {concept: usages for concept in concepts}
    words = [str(word) for word in spec.get("words") or []]
    fields: Mapping[str, Sequence[str]] = spec.get("fields") or {}
    shown = list(dict.fromkeys([*spec.get("columns", []), *fields]))
    wanted = assigned[assigned["concept_id"].isin(concepts)].copy()
    for concept, labels in usages.items():
        if labels:
            wanted = wanted[(wanted["concept_id"] != concept) | wanted["usage"].isin(labels)]
    if words:
        wanted = wanted[wanted["word"].isin(words)]
    excluded = [str(word) for word in spec.get("exclude_words") or []]
    if excluded:
        wanted = wanted[~wanted["word"].isin(excluded)]
    connection.register("_tracecc_export_assigned", wanted)
    try:
        bins = connection.execute(
            f"SELECT DISTINCT bin, bin_label FROM {observations} WHERE bin IS NOT NULL "
            "ORDER BY bin"
        ).fetchall()
        first, last = _bin_range(bins, spec.get("bins"))
        conditions = ["o.bin BETWEEN $first AND $last"]
        parameters: dict[str, Any] = {"first": first, "last": last, "paths": shown}
        for index, (field, values) in enumerate(fields.items()):
            if values:
                conditions.append(
                    f"json_extract_string(d.metadata, $field_{index}) IN "
                    f"(SELECT unnest($values_{index}::TEXT[]))"
                )
                parameters |= {f"field_{index}": field, f"values_{index}": list(values)}
        frame = connection.execute(
            f"""
            SELECT o.concept_id, a.usage, a.word, o.bin_label AS bin,
                   o.axis_raw AS axis_value,
                   a.* EXCLUDE (concept_id, occurrence_id, usage, word),
                   o.embedding_document_id AS document_id,
                   o.embedding_occurrence_id AS occurrence_id,
                   [json_extract_string(d.metadata, path) FOR path IN $paths::TEXT[]]
                       AS field_values
            FROM {observations} o
            JOIN _tracecc_export_assigned a
              ON a.concept_id = o.concept_id AND a.occurrence_id = o.embedding_occurrence_id
            JOIN documents d ON d.document_id = o.embedding_document_id
            WHERE {" AND ".join(conditions)}
            ORDER BY o.concept_id, o.bin, o.axis_position, o.embedding_occurrence_id
            """,
            parameters,
        ).fetchdf()
    finally:
        connection.unregister("_tracecc_export_assigned")
    for index, path in enumerate(shown):
        frame[_column_name(path)] = [values[index] for values in frame["field_values"]]
    return frame.drop(columns="field_values")


def _split(passage: Mapping[str, object] | None) -> tuple[str, str, str]:
    """A passage as the text before the match, the match and the text after it."""
    if passage is None:
        return "", "", ""
    text = str(passage["context_text"])
    start, end = int(passage["highlight_start"]), int(passage["highlight_end"])
    return text[:start], text[start:end], text[end:]


def _bin_range(bins: Sequence[tuple[int, str]], selected: Any) -> tuple[int, int]:
    """The first and last bin of a ``[first label, last label]`` selection, all by default."""
    if not bins:
        return 0, -1
    if not selected:
        return bins[0][0], bins[-1][0]
    index = {str(label): number for number, label in bins}
    missing = [str(label) for label in selected if str(label) not in index]
    if missing or len(selected) != 2:
        raise ExportError(
            f"bins must be a first and a last bin label of the report, not {list(selected)}"
        )
    first, last = sorted(index[str(label)] for label in selected)
    return first, last


def _column_name(path: str) -> str:
    return path[2:] if path.startswith("$.") else path


def _encoded(
    rows: pd.DataFrame, form: str, spec: Mapping[str, Any], metadata: Mapping[str, Any],
    path: Path,
) -> Export:
    extension, media_type = FORMATS[form]
    provenance = {"selection": dict(spec), "report": metadata["report"],
                  "assignments": path.name}
    if form == "csv":
        content = rows.to_csv(index=False).encode("utf-8-sig")
    elif form == "jsonl":
        content = rows.to_json(orient="records", lines=True, force_ascii=False).encode("utf-8")
    elif form == "json":
        records = json.loads(rows.to_json(orient="records", force_ascii=False))
        content = json.dumps({"export": provenance, "rows": records}, ensure_ascii=False,
                             indent=1).encode("utf-8")
    else:
        table = pa.Table.from_pandas(rows, preserve_index=False)
        table = table.replace_schema_metadata(
            {METADATA_KEY: json.dumps(provenance).encode("utf-8")}
        )
        buffer = io.BytesIO()
        pq.write_table(table, buffer, compression="zstd")
        content = buffer.getvalue()
    concepts = spec.get("concepts") or ["all"]
    bins = spec.get("bins") or []
    name = "-".join([path.name.removesuffix(ASSIGNMENTS_SUFFIX), *concepts[:3], *map(str, bins)])
    return Export(content, f"{re.sub(r'[^\w.-]+', '_', name)}.{extension}", media_type,
                  len(rows))
