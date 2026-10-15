"""Turn the social services news articles (EMMA, 2010-2023) into Parquet for tracecc ingest.

Each article becomes one document: ``uuid`` is its ID, ``title`` and ``body``
its text, and ``date`` (the local publication day), ``media`` and ``page``
its metadata. The source stores publication times in UTC, at 23:00 or 22:00
for the next local day, so ``date`` is the day in Europe/Ljubljana. ``page``
comes from the index file, which lists the same articles.

``tracecc run runs/social-services-poverty.toml`` runs this script when needed.
"""

from __future__ import annotations

import argparse
import unicodedata
from pathlib import Path

import pandas as pd

DEFAULT_SOURCE = Path.home() / "work/emma/data"
DEFAULT_OUTPUT = Path("data/social-services.parquet")
ARTICLES = "social_services-2.0.cvs"
INDEX = "social_services_idx-2.0.cvs"


def clean(text: object) -> str:
    """NFC text without soft hyphens or non-breaking spaces."""
    value = unicodedata.normalize("NFC", "" if pd.isna(text) else str(text))
    return value.replace("\u00ad", "").replace("\u00a0", " ")


def prepare(source: Path, output: Path) -> int:
    articles = pd.read_csv(source / ARTICLES, index_col=0, dtype=str)
    pages = pd.read_csv(source / INDEX, index_col=0, dtype=str)[["uuid", "page"]]
    if articles["uuid"].duplicated().any():
        raise ValueError("duplicate article uuids")
    frame = articles.merge(pages, on="uuid", how="left", validate="one_to_one")
    published = pd.to_datetime(frame["published"], utc=True)
    frame = pd.DataFrame({
        "uuid": frame["uuid"],
        "title": frame["title"].map(clean),
        "body": frame["body"].map(clean),
        "date": published.dt.tz_convert("Europe/Ljubljana").dt.strftime("%Y-%m-%d"),
        "media": frame["media"],
        "media_type": frame["media_type"],
        "page": frame["page"],
    })
    frame = frame[frame["body"].str.strip() != ""]
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(output, index=False)
    return len(frame)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE,
                        help="directory with the social_services CSV files")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    count = prepare(args.source, args.output)
    print(f"Wrote {count:,} articles to {args.output}")


if __name__ == "__main__":
    main()
