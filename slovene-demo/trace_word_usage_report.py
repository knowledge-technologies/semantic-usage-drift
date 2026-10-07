#!/usr/bin/env python3
"""Compare contextual senses in the Slovene 1997/2018 word-usage dataset."""

from __future__ import annotations

import argparse
import csv
import html
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from rapidfuzz import fuzz, process

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tracecc.db import connect  # noqa: E402
from tracecc.embeddings import TransformerSpanEmbedder  # noqa: E402
from tracecc.indexing import run_occurrence_indexing_pipeline  # noqa: E402
from tracecc.ingest import ingest_corpus  # noqa: E402
from tracecc.inventory.manual import ManualSenseAnalysis, analyze_manual_selection  # noqa: E402
from tracecc.occurrence_pipeline import (  # noqa: E402
    DEFAULT_EMBEDDING_DIM,
    embed_word_occurrences,
)
from tracecc.progress import progress_iter  # noqa: E402
from tracecc.resolution import CONCEPT_OCCURRENCES, ensure_concept_occurrences  # noqa: E402
from tracecc.rules import rules_from_lines  # noqa: E402
from tracecc.text import TextSpan  # noqa: E402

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
    rules_path = args.out_dir / "target_rules.txt"
    matches_path = args.out_dir / "resolved_matches.tsv"
    unresolved_path = args.out_dir / "unresolved_matches.tsv"
    summary_path = args.out_dir / "summary.txt"
    report_path = args.out_dir / "sense_report.html"
    db_path = args.out_dir / "trace.duckdb"

    corpus, rule_lines = build_trace_inputs(matches)
    corpus.to_csv(corpus_path, index=False, quoting=csv.QUOTE_MINIMAL)
    rules_path.write_text("\n".join(rule_lines) + "\n", encoding="utf-8")
    write_match_audit(matches, matches_path)
    write_unresolved_audit(unresolved, unresolved_path)

    if args.prepare_only:
        analyses: list[ManualSenseAnalysis] = []
    else:
        run_occurrence_pipeline(
            db_path=db_path,
            corpus_path=corpus_path,
            rule_lines=rule_lines,
            model=args.model,
            context_tokens=args.context_tokens,
            batch_size=args.batch_size,
            device=args.device,
            local_files_only=args.local_files_only,
            max_length=args.max_length,
            embedding_dim=args.embedding_dim,
            progress=args.progress,
        )
        analyses = build_comparisons(
            db_path,
            min_occurrences=args.min_occurrences,
            top_snippets=args.top_snippets,
            context_words=args.context_words,
        )
        report_path.write_text(render_report(analyses), encoding="utf-8")

    summary_path.write_text(
        summarize(
            corpus=corpus,
            target_count=len(rule_lines) - 1,
            unresolved=unresolved,
            analyses=analyses,
            report_path=None if args.prepare_only else report_path,
        ),
        encoding="utf-8",
    )
    print(f"Wrote {corpus_path}")
    print(f"Wrote {rules_path}")
    print(f"Wrote {matches_path}")
    print(f"Wrote {unresolved_path}")
    if not args.prepare_only:
        print(f"Wrote {db_path}")
        print(f"Wrote {report_path}")
    print(f"Wrote {summary_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--usage",
        type=Path,
        default=ROOT / "data" / "word_usage_annotations_1997_2018.tsv",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--model", default=str(DEFAULT_LOCAL_MODEL))
    parser.add_argument("--context-tokens", type=int, default=64)
    parser.add_argument("--context-words", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--embedding-dim", type=int, default=DEFAULT_EMBEDDING_DIM)
    parser.add_argument("--top-snippets", type=int, default=5)
    parser.add_argument("--min-occurrences", type=int, default=5)
    parser.add_argument("--fuzzy-threshold", type=float, default=0.55)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--progress", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def validate_inputs(usage: pd.DataFrame) -> None:
    missing = sorted({"id", "word", *YEAR_COLUMNS.values()}.difference(usage.columns))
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
                best_match, similarity = best_fuzzy_token(sentence, lemma)
                unresolved.append(
                    UnresolvedMatch(
                        row_id=row_dict["id"],
                        lemma=lemma,
                        year=year,
                        sentence=sentence,
                        best_form=best_match.group() if best_match else None,
                        best_similarity=similarity,
                    )
                )
                continue
            span, form, similarity = resolved
            matches.append(
                Match(row_dict["id"], lemma, year, sentence, span, form, similarity)
            )
    return matches, unresolved


def find_target_match(
    sentence: str,
    lemma: str,
    *,
    threshold: float,
) -> tuple[TextSpan, str, float] | None:
    for match in WORD_RE.finditer(sentence):
        if match.group().casefold() == lemma.casefold():
            return TextSpan(*match.span()), match.group(), 1.0
    best_match, similarity = best_fuzzy_token(sentence, lemma)
    if best_match is None or similarity < threshold:
        return None
    return TextSpan(*best_match.span()), best_match.group(), similarity


def best_fuzzy_token(sentence: str, lemma: str) -> tuple[re.Match[str] | None, float]:
    words = list(WORD_RE.finditer(sentence))
    if not words:
        return None, 0.0
    result = process.extractOne(
        lemma,
        [match.group() for match in words],
        scorer=fuzz.QRatio,
        processor=lambda text: text.casefold().strip(),
    )
    if result is None:
        return None, 0.0
    _word, score, index = result
    return words[index], float(score) / 100.0


def build_trace_inputs(matches: list[Match]) -> tuple[pd.DataFrame, list[str]]:
    totals = {year: sum(match.year == year for match in matches) for year in YEAR_COLUMNS}
    ordinals = {year: 0 for year in YEAR_COLUMNS}
    records: list[dict[str, object]] = []
    for match in matches:
        ordinal = ordinals[match.year]
        ordinals[match.year] += 1
        records.append(
            {
                "document_id": f"{match.row_id}:{match.year}",
                "timestamp": synthetic_timestamp(
                    year=int(match.year), ordinal=ordinal, total=totals[match.year]
                ).strftime("%Y-%m-%d"),
                "text": replace_span_with_marker(
                    match.sentence,
                    match.span,
                    marker_for_lemma(match.lemma),
                ),
                "lemma": match.lemma,
                "source_year": match.year,
                "matched_form": match.matched_form,
                "similarity": match.similarity,
                "row_id": match.row_id,
            }
        )
    corpus = pd.DataFrame.from_records(records).sort_values(
        ["timestamp", "document_id"]
    ).reset_index(drop=True)
    rules = [
        "-*",
        *[
            f"+{marker_for_lemma(lemma)}:concept={lemma}"
            for lemma in sorted({match.lemma for match in matches})
        ],
    ]
    return corpus, rules


def marker_for_lemma(lemma: str) -> str:
    return f"__tracecc_{lemma}__"


def replace_span_with_marker(text: str, span: TextSpan, marker: str) -> str:
    return f"{text[:span.start]}{marker}{text[span.end:]}"


def synthetic_timestamp(*, year: int, ordinal: int, total: int) -> pd.Timestamp:
    start = pd.Timestamp(f"{year}-01-01")
    if total <= 1:
        return start
    return start + pd.Timedelta(days=round((ordinal * 364) / (total - 1)))


def run_occurrence_pipeline(
    *,
    db_path: Path,
    corpus_path: Path,
    rule_lines: list[str],
    model: str,
    context_tokens: int,
    batch_size: int,
    device: str | None,
    local_files_only: bool,
    max_length: int,
    embedding_dim: int,
    progress: bool,
) -> None:
    connection = connect(db_path)
    try:
        ingest_corpus(
            connection,
            corpus_path,
            id_col="document_id",
            text_col="text",
            timestamp_col="timestamp",
            metadata_cols=["lemma", "source_year", "matched_form", "similarity", "row_id"],
        )
        run_occurrence_indexing_pipeline(connection, rules_from_lines(rule_lines))
        embedder = TransformerSpanEmbedder(
            model,
            device=device,
            local_files_only=local_files_only,
            max_length=max_length,
        )
        embed_word_occurrences(
            connection,
            embedder,
            model_name=model,
            dimension=embedding_dim,
            context_tokens=context_tokens,
            batch_size=batch_size,
            show_progress=progress,
        )
    finally:
        connection.close()


def build_comparisons(
    db_path: Path,
    *,
    min_occurrences: int,
    top_snippets: int,
    context_words: int,
) -> list[ManualSenseAnalysis]:
    connection = connect(db_path)
    try:
        ensure_concept_occurrences(connection)
        lemmas = connection.execute(
            f"""
            SELECT c.concept_id
            FROM {CONCEPT_OCCURRENCES} c
            JOIN occurrence_embeddings e USING (occurrence_id)
            WHERE c.representative
            GROUP BY c.concept_id
            HAVING count(*) FILTER (WHERE year(c.timestamp) = 1997) >= ?
               AND count(*) FILTER (WHERE year(c.timestamp) = 2018) >= ?
            ORDER BY c.concept_id
            """,
            [min_occurrences, min_occurrences],
        ).fetchall()
        return [
            analyze_manual_selection(
                connection,
                concept_id=str(lemma),
                baseline_periods=[{"start_date": "1997-01-01", "end_date": "1997-12-31"}],
                current_periods=[{"start_date": "2018-01-01", "end_date": "2018-12-31"}],
                sample_fraction=1.0,
                min_sample=1,
                max_sample=100_000,
                snippet_top=top_snippets,
                snippet_context_words=context_words,
            )
            for (lemma,) in lemmas
        ]
    finally:
        connection.close()


def render_report(analyses: list[ManualSenseAnalysis]) -> str:
    sections = []
    for analysis in analyses:
        communities = "".join(
            "<li>Sense "
            f"{html.escape(community.label)}: {community.baseline_size} → "
            f"{community.current_size} occurrences</li>"
            for community in analysis.communities
        )
        snippets = "".join(
            f"<li><strong>{html.escape(str(row.side))}</strong> "
            f"({html.escape(str(row.timestamp))}): {html.escape(str(row.snippet))}</li>"
            for row in analysis.snippets.itertuples(index=False)
        )
        sections.append(
            f"<section><h2>{html.escape(analysis.concept_id)}</h2>"
            f"<p>{analysis.baseline.occurrence_count} occurrences in 1997; "
            f"{analysis.current.occurrence_count} in 2018.</p>"
            f"<ul>{communities}</ul><h3>Distinctive contexts</h3><ul>{snippets}</ul></section>"
        )
    body = "".join(sections) or "<p>No words met the occurrence threshold in both years.</p>"
    return (
        "<!doctype html><html lang='en'><meta charset='utf-8'>"
        "<title>TRACE Slovene Word-Usage Report</title>"
        "<style>body{font:16px system-ui;max-width:960px;margin:2rem auto;padding:0 1rem}"
        "section{border-top:1px solid #ddd;margin-top:2rem}</style>"
        f"<body><h1>Slovene Word Usage: 1997 vs 2018</h1>{body}</body></html>"
    )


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


def write_unresolved_audit(rows: list[UnresolvedMatch], output_path: Path) -> None:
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
            for row in rows
        ]
    ).to_csv(output_path, sep="\t", index=False)


def summarize(
    *,
    corpus: pd.DataFrame,
    target_count: int,
    unresolved: list[UnresolvedMatch],
    analyses: list[ManualSenseAnalysis],
    report_path: Path | None,
) -> str:
    lines = [
        "TRACE Slovene word-usage preparation",
        f"documents: {len(corpus)}",
        f"targets: {target_count}",
        f"unresolved_matches: {len(unresolved)}",
        f"compared_words: {len(analyses)}",
        "baseline_period: 1997",
        "current_period: 2018",
    ]
    if report_path is not None:
        lines.append(f"report: {report_path}")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
