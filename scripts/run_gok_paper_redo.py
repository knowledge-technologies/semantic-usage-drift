"""Run tracecc paper-inspired experiments on local GOK corpora."""

from __future__ import annotations

import argparse
import csv
import html
import re
import subprocess
import sys
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pandas as pd

from tracecc.text import normalize_for_match

WORD_RE = re.compile(r"[^\W\d_]+(?:['\u2019\u02bc-][^\W\d_]+)?", re.UNICODE)
ARABIC_DIACRITICS_RE = re.compile(r"[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed]")

Language = Literal["english", "greek", "arabic"]


@dataclass(frozen=True)
class GokCorpusSpec:
    """Location and language label for one GOK corpus."""

    corpus_id: str
    language: Language
    root: Path


@dataclass(frozen=True)
class TargetSeed:
    """A target form to discover in a corpus."""

    concept_id: str
    term: str


@dataclass(frozen=True)
class GokExperiment:
    """A tracecc experiment over one GOK corpus and one target family."""

    experiment_id: str
    title: str
    corpus_id: str
    seeds: tuple[TargetSeed, ...]


@dataclass(frozen=True)
class PreparedExperiment:
    """Prepared file paths for one experiment."""

    experiment: GokExperiment
    corpus_csv: Path
    targets_csv: Path
    target_counts_csv: Path
    out_dir: Path
    db_path: Path


def default_corpus_specs(corpus_base: Path) -> dict[str, GokCorpusSpec]:
    """Return the default English, Greek, and Arabic GOK corpus locations."""
    return {
        "english": GokCorpusSpec("english", "english", corpus_base / "gok"),
        "greek": GokCorpusSpec("greek", "greek", corpus_base / "gok-gr"),
        "arabic": GokCorpusSpec("arabic", "arabic", corpus_base / "gok-ar"),
    }


def default_experiments() -> tuple[GokExperiment, ...]:
    """Return paper-inspired experiments for the local GOK corpora."""
    return (
        GokExperiment(
            experiment_id="medical_semiotics_english",
            title="Medical Semiotics: English Sign and Symptom",
            corpus_id="english",
            seeds=(
                TargetSeed("sign", "sign"),
                TargetSeed("sign", "signs"),
                TargetSeed("symptom", "symptom"),
                TargetSeed("symptom", "symptoms"),
            ),
        ),
        GokExperiment(
            experiment_id="medical_semiotics_greek",
            title="Medical Semiotics: Greek Semeion",
            corpus_id="greek",
            seeds=(
                TargetSeed("semeion", "σημεῖον"),
                TargetSeed("semeion", "σημεῖα"),
                TargetSeed("semeion", "σημείων"),
                TargetSeed("semeion", "σημείοις"),
                TargetSeed("semeion", "σημείου"),
                TargetSeed("semeion", "σημείῳ"),
            ),
        ),
        GokExperiment(
            experiment_id="citizen_greek",
            title="Citizen Vocabulary: Greek Polites",
            corpus_id="greek",
            seeds=(
                TargetSeed("polites", "πολίτης"),
                TargetSeed("polites", "πολίτην"),
                TargetSeed("polites", "πολῖται"),
                TargetSeed("polites", "πολίτας"),
                TargetSeed("polites", "πολιτῶν"),
                TargetSeed("polites", "πολίταις"),
                TargetSeed("polites", "πολίτου"),
                TargetSeed("polites", "πολῖτις"),
            ),
        ),
        GokExperiment(
            experiment_id="citizen_arabic",
            title="Citizen Vocabulary: Arabic Muwatin and Madina",
            corpus_id="arabic",
            seeds=(
                TargetSeed("muwatin", "مواطن"),
                TargetSeed("muwatin", "المواطن"),
                TargetSeed("muwatin", "مواطنا"),
                TargetSeed("muwatin", "مواطنون"),
                TargetSeed("muwatin", "المواطنون"),
                TargetSeed("muwatin", "مواطنين"),
                TargetSeed("muwatin", "المواطنين"),
                TargetSeed("madina", "مدينة"),
                TargetSeed("madina", "المدينة"),
                TargetSeed("madina", "مدني"),
                TargetSeed("madina", "المدني"),
                TargetSeed("madina", "مدنية"),
                TargetSeed("madina", "المدنية"),
            ),
        ),
    )


def write_gok_corpus_csv(spec: GokCorpusSpec, output_path: Path) -> pd.DataFrame:
    """Parse a GOK XML corpus and write a tracecc-ready CSV file."""
    frame = gok_corpus_frame(spec)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False)
    return frame


def gok_corpus_frame(spec: GokCorpusSpec) -> pd.DataFrame:
    """Return GOK documents with tracecc corpus columns and metadata."""
    text_dir = spec.root / "text"
    header_dir = spec.root / "headers"
    if not text_dir.is_dir():
        raise FileNotFoundError(text_dir)
    if not header_dir.is_dir():
        raise FileNotFoundError(header_dir)

    records: list[dict[str, object]] = []
    for text_path in sorted(text_dir.glob("*.xml")):
        header_path = header_dir / f"{text_path.stem}.hed"
        if not header_path.exists():
            continue
        header = parse_gok_header(header_path)
        year = publication_year_from_header(header)
        text = xml_text(text_path)
        if year is None or not text:
            continue
        records.append(
            {
                "document_id": f"{spec.corpus_id}:{text_path.stem}",
                "timestamp": f"{year:04d}-01-01",
                "text": text,
                "source_file": str(text_path),
                "language": header.get("language") or spec.language,
                "collection_title": header.get("collection_title"),
                "title": header.get("title"),
                "author": header.get("author"),
                "editor": header.get("editor"),
                "subcorpusid": header.get("subcorpusid"),
            }
        )

    if not records:
        raise ValueError(f"No usable GOK documents found under {spec.root}")
    return pd.DataFrame.from_records(records)


def parse_gok_header(path: Path) -> dict[str, str | None]:
    """Extract stable metadata from one GOK header XML file."""
    root = ET.parse(path).getroot()
    document = root.find(".//document")
    section = root.find(".//section")
    metadata: dict[str, str | None] = {
        "filename": document.attrib.get("filename") if document is not None else path.stem,
        "format": document.attrib.get("format") if document is not None else None,
        "subcorpusid": document.attrib.get("subcorpusid") if document is not None else None,
        "collection_title": text_of(document, "collection_title"),
        "editor": text_of(document, "editor"),
        "place_publication": text_of(document, "place_publication"),
        "publication_date": None,
        "authorship_date": None,
        "language": None,
        "title": None,
        "author": None,
    }
    if section is not None:
        metadata.update(
            {
                "publication_date": section.attrib.get("publication_date"),
                "authorship_date": section.attrib.get("authorship_date"),
                "language": section.attrib.get("language"),
                "title": text_of(section, "title"),
                "author": text_of(section.find("author"), "name"),
            }
        )
    return metadata


def text_of(element: ET.Element[str] | None, child_name: str) -> str | None:
    """Return normalized child text or None."""
    if element is None:
        return None
    child = element.find(child_name)
    if child is None:
        return None
    value = " ".join(" ".join(child.itertext()).split())
    return value or None


def publication_year_from_header(header: dict[str, str | None]) -> int | None:
    """Extract a publication year, preferring explicit publication metadata."""
    for key in ["publication_date", "authorship_date"]:
        year = parse_year(header.get(key))
        if year is not None:
            return year
    return None


def parse_year(value: str | None) -> int | None:
    """Return the first CE year found in a metadata value."""
    if not value:
        return None
    match = re.search(r"\b(1[0-9]\d{2}|20\d{2})\b", value)
    if match is None:
        return None
    return int(match.group(1))


def xml_text(path: Path) -> str:
    """Return flattened text from a GOK XML text file."""
    root = ET.parse(path).getroot()
    return " ".join(" ".join(root.itertext()).split())


def discover_target_forms(
    corpus: pd.DataFrame,
    seeds: tuple[TargetSeed, ...],
    *,
    language: Language,
    min_count: int = 2,
) -> pd.DataFrame:
    """Find observed corpus forms matching normalized seed terms."""
    if min_count < 1:
        raise ValueError("min_count must be at least 1")

    seed_keys: dict[str, set[str]] = defaultdict(set)
    for seed in seeds:
        seed_keys[seed.concept_id].add(normalize_for_language(seed.term, language))

    counters: dict[str, Counter[str]] = {concept: Counter() for concept in seed_keys}
    for text in corpus["text"].astype(str):
        for token in word_tokens(text):
            token_key = normalize_for_language(token, language)
            for concept_id, keys in seed_keys.items():
                if token_key in keys:
                    counters[concept_id][token] += 1

    records: list[dict[str, object]] = []
    for concept_id, counter in counters.items():
        for term, count in counter.most_common():
            if count >= min_count:
                records.append(
                    {
                        "concept_id": concept_id,
                        "term": term,
                        "count": count,
                        "normalized_term": normalize_for_language(term, language),
                    }
                )
    return pd.DataFrame.from_records(
        records,
        columns=["concept_id", "term", "count", "normalized_term"],
    )


def write_targets_from_counts(counts: pd.DataFrame, output_path: Path) -> pd.DataFrame:
    """Write tracecc target CSV rows from discovered target counts."""
    frame = counts.copy()
    frame["_tracecc_match_term"] = [normalize_for_match(term) for term in frame["term"]]
    frame = frame.sort_values(
        ["concept_id", "_tracecc_match_term", "count"],
        ascending=[True, True, False],
    )
    targets = frame.drop_duplicates(["concept_id", "_tracecc_match_term"])
    targets = targets.loc[:, ["concept_id", "term"]].sort_values(["concept_id", "term"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    targets.to_csv(output_path, index=False)
    return targets


def write_target_counts(counts: pd.DataFrame, output_path: Path) -> None:
    """Write discovered target counts for auditability."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    counts.to_csv(output_path, index=False)


def word_tokens(text: str) -> list[str]:
    """Return Unicode letter tokens from text."""
    return [match.group(0) for match in WORD_RE.finditer(text)]


def normalize_for_language(text: str, language: Language) -> str:
    """Normalize a target/token for language-aware discovery counts."""
    if language == "greek":
        return normalize_greek(text)
    if language == "arabic":
        return normalize_arabic(text)
    return unicodedata.normalize("NFKC", text).casefold()


def normalize_greek(text: str) -> str:
    """Normalize Greek by casefolding and stripping combining marks."""
    normalized = unicodedata.normalize("NFKD", text).casefold()
    return "".join(character for character in normalized if not unicodedata.combining(character))


def normalize_arabic(text: str) -> str:
    """Normalize Arabic spelling variants for target discovery."""
    normalized = unicodedata.normalize("NFKC", text)
    normalized = ARABIC_DIACRITICS_RE.sub("", normalized)
    normalized = normalized.replace("\u0640", "")
    replacements = str.maketrans(
        {
            "\u0623": "\u0627",
            "\u0625": "\u0627",
            "\u0622": "\u0627",
            "\u0671": "\u0627",
            "\u0649": "\u064a",
            "\u0626": "\u064a",
            "\u0624": "\u0648",
            "\u0629": "\u0647",
        }
    )
    return normalized.translate(replacements).casefold()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--corpus-base",
        type=Path,
        default=Path("/home/marko/work/medical-history/corpora"),
        help="Directory containing gok, gok-gr, and gok-ar.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("reports/gok_paper_redo"),
        help="Output directory for inputs, databases, plots, and reports.",
    )
    parser.add_argument(
        "--case",
        choices=["all", "medical", "citizen"],
        default="all",
        help="Experiment family to run.",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Only build corpus/target CSVs and summaries; do not embed or detect drift.",
    )
    parser.add_argument(
        "--skip-pipeline",
        action="store_true",
        help="Skip tracecc run and regenerate visual reports from existing scores.",
    )
    parser.add_argument("--target-min-count", type=int, default=2)
    parser.add_argument("--context-tokens", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--vector-dim", type=int, default=32)
    parser.add_argument("--window", default="365D")
    parser.add_argument("--window-step", default="365D")
    parser.add_argument("--max-window", default="3650D")
    parser.add_argument("--min-support", type=int, default=10)
    parser.add_argument("--fallback-min-support", type=int, default=3)
    parser.add_argument("--device", default=None, help="Optional torch device, e.g. cpu or cuda.")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    corpora = default_corpus_specs(args.corpus_base)
    experiments = selected_experiments(default_experiments(), case=args.case)
    prepared = prepare_experiments(args, corpora, experiments)
    write_summary(args, prepared)

    if not args.prepare_only:
        for item in prepared:
            if not args.skip_pipeline:
                run_trace_pipeline(args, item, min_support=args.min_support)
                if score_count(item.out_dir / "drift_scores.csv") == 0:
                    run_detect(args, item, min_support=args.fallback_min_support)
            run_visualizations(item)
            run_collocates(item)

    write_index(args.out_dir, prepared)
    print(f"Wrote GOK paper redo outputs to {args.out_dir}")


def selected_experiments(
    experiments: tuple[GokExperiment, ...],
    *,
    case: str,
) -> tuple[GokExperiment, ...]:
    """Filter experiments by paper family."""
    if case == "all":
        return experiments
    return tuple(
        experiment for experiment in experiments if experiment.experiment_id.startswith(case)
    )


def prepare_experiments(
    args: argparse.Namespace,
    corpora: dict[str, GokCorpusSpec],
    experiments: tuple[GokExperiment, ...],
) -> list[PreparedExperiment]:
    """Build corpus and target files for each requested experiment."""
    corpus_frames: dict[str, pd.DataFrame] = {}
    prepared: list[PreparedExperiment] = []
    for experiment in experiments:
        spec = corpora[experiment.corpus_id]
        corpus_dir = args.out_dir / "_corpora"
        corpus_csv = corpus_dir / f"{spec.corpus_id}.csv"
        if spec.corpus_id not in corpus_frames:
            frame = write_gok_corpus_csv(spec, corpus_csv)
            corpus_frames[spec.corpus_id] = frame
            print(f"Wrote {len(frame)} {spec.corpus_id} documents to {corpus_csv}")
        else:
            frame = corpus_frames[spec.corpus_id]

        out_dir = args.out_dir / experiment.experiment_id
        targets_csv = out_dir / "targets.csv"
        target_counts_csv = out_dir / "target_counts.csv"
        counts = discover_target_forms(
            frame,
            experiment.seeds,
            language=spec.language,
            min_count=args.target_min_count,
        )
        write_target_counts(counts, target_counts_csv)
        targets = write_targets_from_counts(counts, targets_csv)
        print(
            f"Wrote {len(targets)} targets for {experiment.experiment_id} "
            f"from {len(counts)} counted forms"
        )
        prepared.append(
            PreparedExperiment(
                experiment=experiment,
                corpus_csv=corpus_csv,
                targets_csv=targets_csv,
                target_counts_csv=target_counts_csv,
                out_dir=out_dir,
                db_path=out_dir / "trace.duckdb",
            )
        )
    return prepared


def run_trace_pipeline(
    args: argparse.Namespace,
    item: PreparedExperiment,
    *,
    min_support: int,
) -> None:
    """Run the full tracecc batch pipeline for one prepared experiment."""
    command = [
        sys.executable,
        "-m",
        "tracecc.cli",
        "run",
        str(item.corpus_csv),
        str(item.targets_csv),
        "--db",
        str(item.db_path),
        "--id-col",
        "document_id",
        "--text-col",
        "text",
        "--timestamp-col",
        "timestamp",
        "--metadata-cols",
        "source_file,language,collection_title,title,author,editor,subcorpusid",
        "--context-tokens",
        str(args.context_tokens),
        "--max-length",
        str(args.max_length),
        "--batch-size",
        str(args.batch_size),
        "--vector-dim",
        str(args.vector_dim),
        "--window",
        args.window,
        "--min-support",
        str(min_support),
        "--window-step",
        args.window_step,
        "--max-window",
        args.max_window,
        "--baseline",
        "adjacent",
        "--out",
        str(item.out_dir),
        "--progress",
    ]
    if args.device:
        command.extend(["--device", args.device])
    if args.local_files_only:
        command.append("--local-files-only")
    run(command)


def run_detect(args: argparse.Namespace, item: PreparedExperiment, *, min_support: int) -> None:
    """Rerun only support-aware drift detection with a lower support threshold."""
    command = [
        sys.executable,
        "-m",
        "tracecc.cli",
        "detect",
        "--db",
        str(item.db_path),
        "--window",
        args.window,
        "--min-support",
        str(min_support),
        "--window-step",
        args.window_step,
        "--max-window",
        args.max_window,
        "--baseline",
        "adjacent",
        "--out",
        str(item.out_dir),
        "--vector-dim",
        str(args.vector_dim),
        "--progress",
    ]
    run(command)


def run_visualizations(item: PreparedExperiment) -> None:
    """Render heatmap and per-target timelines for one experiment."""
    scores_csv = item.out_dir / "drift_scores.csv"
    if not scores_csv.exists() or score_count(scores_csv) == 0:
        print(f"Skipping visualizations for {item.experiment.experiment_id}: no scores")
        return
    run(
        [
            sys.executable,
            "-m",
            "tracecc.cli",
            "heatmap",
            str(scores_csv),
            "--output",
            str(item.out_dir / "drift_heatmap.png"),
            "--top",
            "40",
            "--min-support",
            "1",
        ]
    )
    timelines_dir = item.out_dir / "timelines"
    timelines_dir.mkdir(parents=True, exist_ok=True)
    concepts = sorted(set(row["concept_id"] for row in csv.DictReader(scores_csv.open())))
    for concept_id in concepts:
        run(
            [
                sys.executable,
                "-m",
                "tracecc.cli",
                "timeline",
                str(scores_csv),
                concept_id,
                "--output",
                str(timelines_dir / f"{concept_id}_timeline.png"),
            ]
        )


def run_collocates(item: PreparedExperiment) -> None:
    """Extract high-drift collocates and render the HTML report."""
    scores_csv = item.out_dir / "drift_scores.csv"
    if not scores_csv.exists() or score_count(scores_csv) == 0:
        print(f"Skipping collocates for {item.experiment.experiment_id}: no scores")
        return
    collocate_dir = item.out_dir / "collocates"
    run(
        [
            sys.executable,
            "-m",
            "tracecc.cli",
            "collocates",
            "--db",
            str(item.db_path),
            "--scores",
            str(scores_csv),
            "--out",
            str(collocate_dir),
            "--percentile",
            "0.95",
            "--top",
            "50",
            "--min-count",
            "2",
            "--progress",
        ]
    )
    collocate_csv = collocate_dir / "collocates.csv"
    if not collocate_csv.exists() or collocate_csv.stat().st_size == 0:
        return
    run(
        [
            sys.executable,
            "-m",
            "tracecc.cli",
            "collocate-report",
            str(collocate_csv),
            "--output",
            str(collocate_dir / "collocate_report.html"),
            "--top-periods",
            "3",
            "--top-collocates",
            "12",
            "--title",
            item.experiment.title,
        ]
    )


def score_count(path: Path) -> int:
    """Return the number of score rows in a CSV file."""
    if not path.exists():
        return 0
    with path.open(encoding="utf-8") as handle:
        return max(sum(1 for _ in handle) - 1, 0)


def write_summary(args: argparse.Namespace, prepared: list[PreparedExperiment]) -> None:
    """Write a compact run summary with parameters and target counts."""
    lines = [
        "# GOK Paper Redo",
        "",
        "This is a tracecc reinterpretation, not an exact replication of the article tables.",
        "",
        "Sources:",
        "- https://www.nature.com/articles/s41599-020-0511-7",
        "- https://www.nature.com/articles/s41599-019-0376-9",
        "",
        "Parameters:",
        f"- target_min_count: {args.target_min_count}",
        f"- context_tokens: {args.context_tokens}",
        f"- max_length: {args.max_length}",
        f"- vector_dim: {args.vector_dim}",
        f"- window: {args.window}",
        f"- window_step: {args.window_step}",
        f"- max_window: {args.max_window}",
        f"- min_support: {args.min_support}",
        "",
        "Experiments:",
    ]
    for item in prepared:
        count_rows = pd.read_csv(item.target_counts_csv)
        target_rows = pd.read_csv(item.targets_csv)
        lines.extend(
            [
                f"- {item.experiment.experiment_id}: {item.experiment.title}",
                f"  - targets: {len(target_rows)}",
                f"  - counted_forms: {len(count_rows)}",
                f"  - target_counts: {item.target_counts_csv}",
            ]
        )
    (args.out_dir / "run_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_index(out_dir: Path, prepared: list[PreparedExperiment]) -> None:
    """Write a simple HTML index linking generated reports."""
    rows: list[str] = []
    for item in prepared:
        links = []
        for path, label in [
            (item.out_dir / "target_counts.csv", "target counts"),
            (item.out_dir / "drift_scores.csv", "drift scores"),
            (item.out_dir / "drift_heatmap.png", "heatmap"),
            (item.out_dir / "collocates" / "collocate_report.html", "collocates"),
        ]:
            if path.exists():
                href = html.escape(path.relative_to(out_dir).as_posix())
                links.append(f'<a href="{href}">{label}</a>')
        rows.append(
            "<li>"
            f"<strong>{html.escape(item.experiment.title)}</strong>: "
            f"{' | '.join(links) if links else 'prepared'}"
            "</li>"
        )
    page = "\n".join(
        [
            "<!doctype html>",
            '<html lang="en">',
            '<head><meta charset="utf-8"><title>GOK Paper Redo</title></head>',
            "<body>",
            "<h1>GOK Paper Redo</h1>",
            '<p><a href="run_summary.md">Run summary</a></p>',
            "<ul>",
            *rows,
            "</ul>",
            "</body>",
            "</html>",
        ]
    )
    (out_dir / "index.html").write_text(page, encoding="utf-8")


def run(command: list[str]) -> None:
    """Print and execute a subprocess command."""
    print("+", " ".join(command))
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
