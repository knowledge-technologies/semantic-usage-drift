"""Run TRACE on the GOK medical-history corpus targets."""

from __future__ import annotations

import argparse
import csv
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

TARGET_TERMS = ["medicine", "patient", "stress", "illness", "epidemic"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--corpus-root",
        type=Path,
        default=Path("/home/marko/work/medical-history/corpora/gok"),
        help="GOK corpus root containing headers/ and text/.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("reports/gok_medical_history"),
        help="Directory for generated inputs, database, reports, and plots.",
    )
    parser.add_argument("--context-tokens", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--vector-dim", type=int, default=32)
    parser.add_argument("--window", default="365D", help="Initial comparison window.")
    parser.add_argument("--window-step", default="365D", help="Adaptive window growth step.")
    parser.add_argument("--max-window", default="3650D", help="Maximum adaptive window size.")
    parser.add_argument("--min-support", type=int, default=10)
    parser.add_argument("--device", default=None, help="Optional torch device, e.g. cpu or cuda.")
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Use only locally cached Hugging Face model files.",
    )
    parser.add_argument(
        "--skip-pipeline",
        action="store_true",
        help="Only regenerate visualizations from an existing drift_scores.csv.",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    corpus_csv = args.out_dir / "corpus.csv"
    targets_csv = args.out_dir / "targets.csv"
    db_path = args.out_dir / "trace.duckdb"
    timelines_dir = args.out_dir / "timelines"

    if not args.skip_pipeline:
        build_corpus_csv(args.corpus_root, corpus_csv)
        build_targets_csv(targets_csv)
        run_trace_pipeline(args, corpus_csv, targets_csv, db_path)

    scores_csv = args.out_dir / "drift_scores.csv"
    if not scores_csv.exists():
        raise SystemExit(f"Missing {scores_csv}; run without --skip-pipeline first.")
    run_visualizations(scores_csv, args.out_dir, timelines_dir)


def build_corpus_csv(corpus_root: Path, output_path: Path) -> None:
    text_dir = corpus_root / "text"
    header_dir = corpus_root / "headers"
    if not text_dir.is_dir():
        raise FileNotFoundError(text_dir)
    if not header_dir.is_dir():
        raise FileNotFoundError(header_dir)

    records: list[dict[str, str]] = []
    for text_path in sorted(text_dir.glob("*.xml")):
        header_path = header_dir / f"{text_path.stem}.hed"
        if not header_path.exists():
            continue
        year = publication_year(header_path)
        if year is None:
            continue
        text = xml_text(text_path)
        if not text:
            continue
        records.append(
            {
                "document_id": text_path.stem,
                "timestamp": f"{year}-01-01",
                "text": text,
                "source_file": str(text_path),
            }
        )

    if not records:
        raise ValueError(f"No usable documents found under {corpus_root}")

    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["document_id", "timestamp", "text", "source_file"],
        )
        writer.writeheader()
        writer.writerows(records)
    print(f"Wrote {len(records)} documents to {output_path}")


def build_targets_csv(output_path: Path) -> None:
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["concept_id", "term"])
        writer.writeheader()
        for term in TARGET_TERMS:
            writer.writerow({"concept_id": term, "term": term})
    print(f"Wrote {len(TARGET_TERMS)} targets to {output_path}")


def run_trace_pipeline(
    args: argparse.Namespace, corpus_csv: Path, targets_csv: Path, db_path: Path
) -> None:
    command = [
        sys.executable,
        "-m",
        "tracecc.cli",
        "run",
        str(corpus_csv),
        str(targets_csv),
        "--db",
        str(db_path),
        "--id-col",
        "document_id",
        "--text-col",
        "text",
        "--timestamp-col",
        "timestamp",
        "--metadata-cols",
        "source_file",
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
        str(args.min_support),
        "--window-step",
        args.window_step,
        "--max-window",
        args.max_window,
        "--baseline",
        "adjacent",
        "--out",
        str(args.out_dir),
        "--progress",
    ]
    if args.device:
        command.extend(["--device", args.device])
    if args.local_files_only:
        command.append("--local-files-only")
    run(command)


def run_visualizations(scores_csv: Path, out_dir: Path, timelines_dir: Path) -> None:
    run(
        [
            sys.executable,
            "-m",
            "tracecc.cli",
            "heatmap",
            str(scores_csv),
            "--output",
            str(out_dir / "drift_heatmap.png"),
            "--top",
            "40",
            "--min-support",
            "1",
        ]
    )

    timelines_dir.mkdir(parents=True, exist_ok=True)
    concepts = sorted(
        row["concept_id"] for row in csv.DictReader(scores_csv.open(encoding="utf-8"))
    )
    for concept_id in sorted(set(concepts)):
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


def publication_year(header_path: Path) -> int | None:
    root = ET.parse(header_path).getroot()
    sections = root.findall(".//section")
    for section in sections:
        for attribute in ["publication_date", "authorship_date"]:
            value = section.attrib.get(attribute)
            year = parse_year(value)
            if year is not None:
                return year
    return parse_year(" ".join(root.itertext()))


def parse_year(value: str | None) -> int | None:
    if not value:
        return None
    match = re.search(r"\b(1[5-9]\d{2}|20\d{2})\b", value)
    if not match:
        return None
    return int(match.group(1))


def xml_text(path: Path) -> str:
    root = ET.parse(path).getroot()
    return " ".join(" ".join(root.itertext()).split())


def run(command: list[str]) -> None:
    print("+", " ".join(command))
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
