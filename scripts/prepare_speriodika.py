"""Turn the sPeriodika XML (one <text> per newspaper issue) into Parquet for tracecc ingest.

Each good-quality <p> paragraph becomes one document: ``id`` is the paragraph
ID, ``text`` is rebuilt from its tokens (``<g/>`` marks "no space before the
next token"), and the issue's attributes become metadata columns.
Low-quality OCR paragraphs and empty paragraphs are dropped.

The file is read line by line: in this vertical XML every tag and every token
sits on its own line, so no XML parser or whole-file tree is needed.

``tracecc run runs/speriodika-poverty.toml`` runs this script when needed;
the result can also be ingested directly:
    tracecc ingest data/speriodika.parquet --db data/speriodika.duckdb \
        --id-col id --text-col text
"""

from __future__ import annotations

import argparse
import html
import itertools
import re
import time
from collections.abc import Iterator
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

DEFAULT_INPUT = Path("data/speriodika-fixed.xml")
DEFAULT_OUTPUT = Path("data/speriodika.parquet")
BATCH_ROWS = 100_000

ISSUE_ATTRIBUTES = (
    "periodical", "publisher", "title", "issue", "volume", "date", "year", "source",
)
SCHEMA = pa.schema(
    [("id", pa.string()), ("text", pa.string()), ("issue_id", pa.string())]
    + [(name, pa.string()) for name in ISSUE_ATTRIBUTES]
    + [("image", pa.string())]
)
_ATTRIBUTE = re.compile(r'([\w.]+)="([^"]*)"')


def _attributes(tag_line: str) -> dict[str, str]:
    return {key: html.unescape(value) for key, value in _ATTRIBUTE.findall(tag_line)}


def iter_paragraphs(lines: Iterator[str]) -> Iterator[dict[str, str]]:
    """Yield one record per good-quality, non-empty paragraph."""
    issue: dict[str, str] = {}
    paragraph: dict[str, str] | None = None
    words: list[str] = []
    glue = False
    for raw in lines:
        line = raw.rstrip("\n")
        if not line:
            continue
        if line.startswith("<"):
            if line.startswith("<g/>"):
                glue = True
            elif line.startswith("<text "):
                issue = _attributes(line)
            elif line.startswith("<p "):
                attributes = _attributes(line)
                paragraph = attributes if attributes.get("quality") == "good" else None
                words, glue = [], False
            elif line.startswith("</p>"):
                if paragraph is not None and words:
                    record = {
                        "id": paragraph["id"],
                        "text": "".join(words).strip(),
                        "issue_id": issue.get("id", ""),
                        **{name: issue.get(name, "") for name in ISSUE_ATTRIBUTES},
                        "image": paragraph.get("image", ""),
                    }
                    if record["text"]:
                        yield record
                paragraph = None
            elif line.startswith("<s ") and words:
                # A sentence boundary is a space unless <g/> said otherwise.
                glue = False
            # Other tags (<TEI>, </s>, <name ...>, </name>, </text>) carry no text.
            continue
        if paragraph is None:
            continue
        word = line.split("\t", 1)[0]
        if "&" in word:
            word = html.unescape(word)
        words.append(word if glue or not words else " " + word)
        glue = False


def write_parquet(records: Iterator[dict[str, str]], output: Path) -> int:
    """Write records to Parquet in batches; return the row count."""
    output.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    batch: list[dict[str, str]] = []
    with pq.ParquetWriter(output, SCHEMA, compression="zstd") as writer:
        for record in records:
            batch.append(record)
            if len(batch) >= BATCH_ROWS:
                writer.write_table(pa.Table.from_pylist(batch, schema=SCHEMA))
                written += len(batch)
                batch = []
        if batch:
            writer.write_table(pa.Table.from_pylist(batch, schema=SCHEMA))
            written += len(batch)
    return written


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--limit", type=int, default=None, help="Stop after this many paragraphs (for testing)."
    )
    return parser.parse_args()


def main() -> None:
    """Convert the XML and report the row count."""
    args = parse_args()
    started = time.perf_counter()
    with args.input.open(encoding="utf-8") as handle:
        records = iter_paragraphs(handle)
        if args.limit is not None:
            records = itertools.islice(records, args.limit)
        rows = write_parquet(records, args.output)
    print(f"Wrote {rows:,} paragraphs to {args.output} in {time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()
