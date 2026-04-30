#!/usr/bin/env python3
"""Build a TRACE-native HTML report for the Slovene 1997 vs 2018 word-usage data."""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path
import re

import duckdb
import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tracecc.db import connect  # noqa: E402
from tracecc.embeddings import embed_occurrences  # noqa: E402
from tracecc.ingest import ingest_corpus  # noqa: E402
from tracecc.progress import progress_iter  # noqa: E402
from tracecc.sketch import (  # noqa: E402
    DEFAULT_PROTOTYPE_PRECISION,
    DEFAULT_VECTOR_DIM,
    build_prototype_sketches,
    prototype_metrics,
    quantized_normalized_prefix,
)
from tracecc.snippets import extract_evidence_snippets, write_snippet_outputs  # noqa: E402
from tracecc.targets import load_targets, materialize_occurrences  # noqa: E402
from tracecc.text import TextSpan  # noqa: E402
from tracecc.visualize import write_snippet_report  # noqa: E402

YEAR_COLUMNS = {"1997": "sentence 1997", "2018": "sentence 2018"}
WORD_RE = re.compile(r"\w+", flags=re.UNICODE)
DEFAULT_LOCAL_MODEL = ROOT / "model" / "focus-v3-pyramid-06-08-s16-nopsl"
DEFAULT_OUT_DIR = ROOT / "slovene-demo" / "reports" / "trace_word_usage_report"


@dataclass(frozen=True)
class Match:
    row_id: object
    lemma: str
    year: str
    sentence: str
    span: TextSpan
    matched_form: str
    similarity: float


@dataclass(frozen=True)
class UnresolvedMatch:
    row_id: object
    lemma: str
    year: str
    sentence: str
    best_form: str | None
    best_similarity: float


def main() -> None:
    args = parse_args()
    usage = pd.read_csv(args.usage, sep="\t")
    validate_inputs(usage)

    matches, unresolved = collect_matches(
        usage,
        threshold=args.fuzzy_threshold,
        progress=args.progress,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)

    corpus_path = args.out_dir / "corpus.csv"
    targets_path = args.out_dir / "targets.csv"
    matches_path = args.out_dir / "resolved_matches.tsv"
    unresolved_path = args.out_dir / "unresolved_matches.tsv"
    db_path = args.out_dir / "trace.duckdb"
    periods_path = args.out_dir / "full_year_scores.csv"
    snippets_dir = args.out_dir / "snippets"
    summary_path = args.out_dir / "summary.txt"
    report_path = args.out_dir / "snippet_report.html"

    corpus, targets = build_trace_inputs(matches)
    corpus.to_csv(corpus_path, index=False, quoting=csv.QUOTE_MINIMAL)
    targets.to_csv(targets_path, index=False, quoting=csv.QUOTE_MINIMAL)
    write_match_audit(matches, matches_path)
    write_unresolved_audit(unresolved, unresolved_path)

    if args.prepare_only:
        summary_path.write_text(
            summarize_preparation(corpus=corpus, targets=targets, unresolved=unresolved),
            encoding="utf-8",
        )
        print(f"Wrote {corpus_path}")
        print(f"Wrote {targets_path}")
        print(f"Wrote {matches_path}")
        print(f"Wrote {unresolved_path}")
        print(f"Wrote {summary_path}")
        return

    run_trace_pipeline(
        db_path=db_path,
        corpus=corpus_path,
        targets=targets_path,
        model=args.model,
        context_tokens=args.context_tokens,
        batch_size=args.batch_size,
        device=args.device,
        local_files_only=args.local_files_only,
        max_length=args.max_length,
        vector_dim=args.vector_dim,
        precision=args.precision,
        progress=args.progress,
    )

    connection = connect(db_path)
    try:
        periods = build_full_year_periods(
            connection,
            vector_dim=args.vector_dim,
            precision=args.precision,
            min_occurrences=args.min_occurrences,
        )
        periods.to_csv(periods_path, index=False)
        if periods.empty:
            raise SystemExit(
                "No concepts met the minimum occurrence threshold in both 1997 and 2018."
            )
        snippets = extract_evidence_snippets(
            connection,
            periods,
            top=args.top_snippets,
            context_words=args.context_words,
            vector_dim=args.vector_dim,
            precision=args.precision,
            show_progress=args.progress,
        )
    finally:
        connection.close()

    write_snippet_outputs(snippets, snippets_dir)
    write_snippet_report(
        snippets_dir / "snippets.csv",
        report_path,
        db=db_path,
        top_periods=1,
        top_snippets=args.top_snippets,
        title="TRACE Slovene Word-Usage Report: 1997 vs 2018",
        timeline_scores=periods_path,
    )
    summary_path.write_text(
        summarize_run(
            corpus=corpus,
            targets=targets,
            periods=periods,
            snippets=snippets,
            unresolved=unresolved,
            report_path=report_path,
        ),
        encoding="utf-8",
    )

    print(f"Wrote {corpus_path}")
    print(f"Wrote {targets_path}")
    print(f"Wrote {matches_path}")
    print(f"Wrote {unresolved_path}")
    print(f"Wrote {db_path}")
    print(f"Wrote {periods_path}")
    print(f"Wrote {snippets_dir / 'snippets.csv'}")
    print(f"Wrote {report_path}")
    print(f"Wrote {summary_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--usage",
        type=Path,
        default=ROOT / "data" / "word_usage_annotations_1997_2018.tsv",
        help="TSV with word, sentence 1997, and sentence 2018 columns.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Directory for generated TRACE inputs, database, and report outputs.",
    )
    parser.add_argument(
        "--model",
        default=str(DEFAULT_LOCAL_MODEL),
        help="Local or Hugging Face model path/id for target embeddings.",
    )
    parser.add_argument("--context-tokens", type=int, default=64)
    parser.add_argument("--context-words", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--vector-dim", type=int, default=DEFAULT_VECTOR_DIM)
    parser.add_argument("--precision", default=DEFAULT_PROTOTYPE_PRECISION)
    parser.add_argument("--top-snippets", type=int, default=5)
    parser.add_argument("--min-occurrences", type=int, default=5)
    parser.add_argument(
        "--fuzzy-threshold",
        type=float,
        default=0.55,
        help="Minimum RapidFuzz QRatio score for fallback lemma/form matching.",
    )
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--progress", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def validate_inputs(usage: pd.DataFrame) -> None:
    required = {"id", "word", *YEAR_COLUMNS.values()}
    missing = sorted(required.difference(usage.columns))
    if missing:
        raise ValueError(f"usage file is missing columns: {', '.join(missing)}")


def collect_matches(
    usage: pd.DataFrame,
    *,
    threshold: float,
    progress: bool,
) -> tuple[list[Match], list[UnresolvedMatch]]:
    rows = usage.to_dict(orient="records")
    matches: list[Match] = []
    unresolved: list[UnresolvedMatch] = []
    for row in progress_iter(
        rows,
        enabled=progress,
        total=len(rows),
        desc="Fuzzy matching",
        unit="rows",
    ):
        row_dict = dict(row)
        lemma = str(row_dict["word"]).strip()
        for year, column in YEAR_COLUMNS.items():
            sentence = str(row_dict[column])
            resolved = find_target_match(sentence, lemma, threshold=threshold)
            if resolved is None:
                best_match, best_similarity = best_fuzzy_token(sentence, lemma)
                unresolved.append(
                    UnresolvedMatch(
                        row_id=row_dict["id"],
                        lemma=lemma,
                        year=year,
                        sentence=sentence,
                        best_form=best_match.group() if best_match is not None else None,
                        best_similarity=best_similarity,
                    )
                )
                continue
            span, form, similarity = resolved
            matches.append(
                Match(
                    row_id=row_dict["id"],
                    lemma=lemma,
                    year=year,
                    sentence=sentence,
                    span=span,
                    matched_form=form,
                    similarity=similarity,
                )
            )
    return matches, unresolved


def find_target_match(
    sentence: str,
    lemma: str,
    *,
    threshold: float,
) -> tuple[TextSpan, str, float] | None:
    lemma_lower = lemma.lower()
    words = list(WORD_RE.finditer(sentence))
    for match in words:
        if match.group().lower() == lemma_lower:
            start, end = match.span()
            return TextSpan(start, end), match.group(), 1.0

    best_match, best_similarity = best_fuzzy_token(sentence, lemma)
    if best_match is None or best_similarity < threshold:
        return None
    start, end = best_match.span()
    return TextSpan(start, end), best_match.group(), best_similarity


def best_fuzzy_token(sentence: str, lemma: str) -> tuple[re.Match[str] | None, float]:
    words = list(WORD_RE.finditer(sentence))
    if not words:
        return None, 0.0
    choices = [match.group() for match in words]
    result = process.extractOne(
        lemma,
        choices,
        scorer=fuzz.QRatio,
        processor=lambda text: text.lower().strip(),
    )
    if result is None:
        return None, 0.0
    _best_word, score, index = result
    return words[index], float(score) / 100.0


def build_trace_inputs(matches: list[Match]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, object]] = []
    counts_by_year: dict[str, int] = {year: 0 for year in YEAR_COLUMNS}
    totals_by_year: dict[str, int] = {year: 0 for year in YEAR_COLUMNS}
    for match in matches:
        totals_by_year[match.year] += 1

    for match in matches:
        ordinal = counts_by_year[match.year]
        counts_by_year[match.year] += 1
        text = replace_span_with_marker(match.sentence, match.span, marker_for_lemma(match.lemma))
        rows.append(
            {
                "document_id": f"{match.row_id}:{match.year}",
                "timestamp": synthetic_timestamp(
                    year=int(match.year),
                    ordinal=ordinal,
                    total=totals_by_year[match.year],
                ).strftime("%Y-%m-%d"),
                "text": text,
                "lemma": match.lemma,
                "source_year": match.year,
                "matched_form": match.matched_form,
                "similarity": match.similarity,
                "row_id": match.row_id,
            }
        )

    corpus = pd.DataFrame.from_records(rows).sort_values(["timestamp", "document_id"]).reset_index(
        drop=True
    )
    targets = (
        pd.DataFrame(
            [{"concept_id": lemma, "term": marker_for_lemma(lemma)} for lemma in sorted({m.lemma for m in matches})]
        )
        .sort_values("concept_id")
        .reset_index(drop=True)
    )
    return corpus, targets


def marker_for_lemma(lemma: str) -> str:
    return f"__tracecc_{lemma}__"


def replace_span_with_marker(text: str, span: TextSpan, marker: str) -> str:
    return f"{text[: span.start]}{marker}{text[span.end :]}"


def synthetic_timestamp(*, year: int, ordinal: int, total: int) -> pd.Timestamp:
    start = pd.Timestamp(f"{year}-01-01")
    if total <= 1:
        return start
    day_offset = int(round((ordinal * 364) / max(total - 1, 1)))
    return start + pd.Timedelta(days=day_offset)


def write_match_audit(matches: list[Match], output_path: Path) -> None:
    pd.DataFrame.from_records(
        [
            {
                "row_id": match.row_id,
                "word": match.lemma,
                "year": match.year,
                "matched_form": match.matched_form,
                "similarity": match.similarity,
                "char_start": match.span.start,
                "char_end": match.span.end,
                "sentence": match.sentence,
            }
            for match in matches
        ]
    ).to_csv(output_path, sep="\t", index=False)


def write_unresolved_audit(unresolved: list[UnresolvedMatch], output_path: Path) -> None:
    pd.DataFrame.from_records(
        [
            {
                "row_id": row.row_id,
                "word": row.lemma,
                "year": row.year,
                "best_form": row.best_form,
                "best_similarity": row.best_similarity,
                "sentence": row.sentence,
            }
            for row in unresolved
        ]
    ).to_csv(output_path, sep="\t", index=False)


def run_trace_pipeline(
    *,
    db_path: Path,
    corpus: Path,
    targets: Path,
    model: str,
    context_tokens: int,
    batch_size: int,
    device: str | None,
    local_files_only: bool,
    max_length: int,
    vector_dim: int,
    precision: str,
    progress: bool,
) -> None:
    connection = connect(db_path)
    try:
        ingest_corpus(
            connection,
            corpus,
            id_col="document_id",
            text_col="text",
            timestamp_col="timestamp",
            metadata_cols=["lemma", "source_year", "matched_form", "similarity", "row_id"],
        )
        load_targets(connection, targets)
        materialize_occurrences(connection, context_tokens=context_tokens, show_progress=progress)
        embed_occurrences(
            connection,
            model_name=model,
            context_tokens=context_tokens,
            batch_size=batch_size,
            device=device,
            local_files_only=local_files_only,
            max_length=max_length,
            show_progress=progress,
        )
        build_prototype_sketches(
            connection,
            vector_dim=vector_dim,
            precision=precision,
            show_progress=progress,
        )
    finally:
        connection.close()


def build_full_year_periods(
    connection: duckdb.DuckDBPyConnection,
    *,
    vector_dim: int,
    precision: str,
    min_occurrences: int,
) -> pd.DataFrame:
    rows = connection.execute(
        """
        SELECT concept_id, CAST(timestamp AS DATE) AS temporal_unit, vector
        FROM vectors
        ORDER BY concept_id, temporal_unit
        """
    ).fetchall()
    concept_year_sums: dict[tuple[str, int], np.ndarray] = {}
    concept_year_counts: dict[tuple[str, int], int] = {}
    for concept_id, temporal_unit, vector in rows:
        year = pd.Timestamp(temporal_unit).year
        if year not in {1997, 2018}:
            continue
        key = (str(concept_id), year)
        concept_year_sums.setdefault(key, np.zeros(vector_dim, dtype=np.float32))
        concept_year_sums[key] += quantized_normalized_prefix(
            vector,
            vector_dim=vector_dim,
            precision=precision,
        )
        concept_year_counts[key] = concept_year_counts.get(key, 0) + 1

    records: list[dict[str, object]] = []
    concepts = sorted({concept_id for concept_id, _year in concept_year_sums})
    for concept_id in concepts:
        left_n = concept_year_counts.get((concept_id, 1997), 0)
        right_n = concept_year_counts.get((concept_id, 2018), 0)
        if left_n < min_occurrences or right_n < min_occurrences:
            continue
        metrics = prototype_metrics(
            concept_year_sums[(concept_id, 1997)],
            concept_year_sums[(concept_id, 2018)],
            left_n=left_n,
            right_n=right_n,
        )
        records.append(
            {
                "concept_id": concept_id,
                "window_start": "2018-01-01",
                "window_end": "2019-01-01",
                "comparison_start": "1997-01-01",
                "comparison_end": "1998-01-01",
                "scale": "1997-2018",
                "score": float(metrics["score"]),
                "drift_score": float(metrics["score"]),
                "source_window_count": 1,
                "source_score_max": float(metrics["score"]),
                "source_score_mean": float(metrics["score"]),
                "source_score_median": float(metrics["score"]),
                "source_score_prominence": float(metrics["score"]),
                "left_count": left_n,
                "right_count": right_n,
                "apd_left_right": float(metrics["apd_left_right"]),
                "apd_right_right": float(metrics["apd_right_right"]),
            }
        )
    if not records:
        return pd.DataFrame(
            columns=[
                "concept_id",
                "window_start",
                "window_end",
                "comparison_start",
                "comparison_end",
                "scale",
                "score",
                "drift_score",
                "source_window_count",
                "source_score_max",
                "source_score_mean",
                "source_score_median",
                "source_score_prominence",
                "left_count",
                "right_count",
                "apd_left_right",
                "apd_right_right",
            ]
        )
    return pd.DataFrame.from_records(records).sort_values(
        ["score", "concept_id"], ascending=[False, True]
    ).reset_index(drop=True)


def summarize_preparation(
    *,
    corpus: pd.DataFrame,
    targets: pd.DataFrame,
    unresolved: list[UnresolvedMatch],
) -> str:
    return "\n".join(
        [
            "TRACE Slovene preparation complete",
            f"documents: {len(corpus)}",
            f"targets: {len(targets)}",
            f"unresolved_matches: {len(unresolved)}",
            "baseline_period: 1997-01-01 to 1998-01-01",
            "current_period: 2018-01-01 to 2019-01-01",
        ]
    )


def summarize_run(
    *,
    corpus: pd.DataFrame,
    targets: pd.DataFrame,
    periods: pd.DataFrame,
    snippets: pd.DataFrame,
    unresolved: list[UnresolvedMatch],
    report_path: Path,
) -> str:
    return "\n".join(
        [
            "TRACE Slovene word-usage report",
            f"documents: {len(corpus)}",
            f"targets: {len(targets)}",
            f"scored_concepts: {len(periods)}",
            f"snippet_rows: {len(snippets)}",
            f"unresolved_matches: {len(unresolved)}",
            "baseline_period: 1997-01-01 to 1998-01-01",
            "current_period: 2018-01-01 to 2019-01-01",
            f"report: {report_path}",
        ]
    )


if __name__ == "__main__":
    main()
