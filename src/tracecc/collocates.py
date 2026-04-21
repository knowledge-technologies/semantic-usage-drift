"""Collocate extraction for high-drift target periods."""

from __future__ import annotations

import math
import re
from bisect import bisect_left
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import duckdb
import pandas as pd

from tracecc.progress import progress_iter, progress_message

WORD_RE = re.compile(r"[^\W\d_]+(?:['-][^\W\d_]+)?", re.UNICODE)
MIN_COLLOCATE_TOKEN_LENGTH = 3

DEFAULT_STOPWORDS = frozenset(
    {
        "a",
        "about",
        "above",
        "after",
        "again",
        "against",
        "all",
        "also",
        "am",
        "an",
        "and",
        "any",
        "are",
        "art",
        "as",
        "at",
        "be",
        "because",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "don",
        "doing",
        "down",
        "each",
        "few",
        "for",
        "from",
        "further",
        "had",
        "has",
        "have",
        "having",
        "he",
        "here",
        "her",
        "hers",
        "herself",
        "him",
        "himself",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "itself",
        "just",
        "me",
        "more",
        "most",
        "my",
        "myself",
        "no",
        "nor",
        "not",
        "now",
        "of",
        "off",
        "on",
        "once",
        "only",
        "or",
        "other",
        "our",
        "ours",
        "ourselves",
        "out",
        "over",
        "own",
        "same",
        "say",
        "said",
        "says",
        "shall",
        "she",
        "should",
        "so",
        "some",
        "such",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "themselves",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "too",
        "under",
        "until",
        "up",
        "us",
        "very",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        "yours",
        "yourself",
        "yourselves",
    }
)

COLLOCATE_COLUMNS = [
    "concept_id",
    "window_start",
    "window_end",
    "comparison_start",
    "comparison_end",
    "drift_score",
    "collocate",
    "current_count",
    "baseline_count",
    "current_rate",
    "baseline_rate",
    "log_ratio",
    "keyness",
]

OPTIONAL_PERIOD_COLUMNS = [
    "anchor_start",
    "anchor_end",
    "evidence_start",
    "evidence_end",
    "support_start",
    "support_end",
    "comparison_anchor_start",
    "comparison_anchor_end",
    "evidence_mode",
]


def load_scores(path: Path) -> pd.DataFrame:
    """Load drift scores from CSV or Parquet."""
    scores = pd.read_parquet(path) if path.suffix.lower() == ".parquet" else pd.read_csv(path)
    for column in ["window_start", "window_end", "comparison_start", "comparison_end"]:
        scores[column] = pd.to_datetime(scores[column])
    return scores


def high_drift_periods(scores: pd.DataFrame, *, percentile: float = 0.95) -> pd.DataFrame:
    """Return rows with score above the per-concept percentile threshold."""
    if not 0.0 < percentile < 1.0:
        raise ValueError("percentile must be between 0 and 1")
    if scores.empty:
        return scores.copy()
    thresholds = scores.groupby("concept_id")["score"].transform(
        lambda series: series.quantile(percentile)
    )
    return cast(
        pd.DataFrame,
        scores[scores["score"] > thresholds].copy(),
    )


def normalize_collocate_periods(scores: pd.DataFrame) -> pd.DataFrame:
    """Normalize score periods so comparison is baseline and window is current."""
    frame = scores.copy()
    if "method" not in frame.columns or frame.empty:
        return frame
    adjacent = cast(pd.Series, frame["method"].astype(str).str.endswith("_adjacent"))
    if not bool(adjacent.any()):
        return frame
    window_start = frame.loc[adjacent, "window_start"].copy()
    window_end = frame.loc[adjacent, "window_end"].copy()
    frame.loc[adjacent, "window_start"] = frame.loc[adjacent, "comparison_start"]
    frame.loc[adjacent, "window_end"] = frame.loc[adjacent, "comparison_end"]
    frame.loc[adjacent, "comparison_start"] = window_start
    frame.loc[adjacent, "comparison_end"] = window_end
    return frame


def tokenize(text: str, *, stopwords: frozenset[str] = DEFAULT_STOPWORDS) -> list[str]:
    """Tokenize context text into lowercase word collocates."""
    tokens = [match.group(0).casefold() for match in WORD_RE.finditer(text)]
    return [
        token
        for token in tokens
        if len(token) >= MIN_COLLOCATE_TOKEN_LENGTH and token not in stopwords
    ]


def target_tokens(term: str) -> set[str]:
    """Return tokens that should be excluded for a target surface form."""
    return set(tokenize(term, stopwords=frozenset()))


def collocate_counts(
    contexts: pd.DataFrame,
    *,
    target_terms: set[str],
    stopwords: frozenset[str],
) -> Counter[str]:
    """Count collocates from occurrence context rows."""
    excluded = set()
    for term in target_terms:
        excluded.update(target_tokens(term))
    counts: Counter[str] = Counter()
    for (context_text,) in contexts[["context_text"]].itertuples(index=False, name=None):
        for token in tokenize(str(context_text), stopwords=stopwords):
            if token not in excluded:
                counts[token] += 1
    return counts


class CollocatePrefixIndex:
    """Prefix-summed collocate counters for fast repeated interval counts."""

    def __init__(
        self,
        contexts: pd.DataFrame,
        *,
        target_terms: set[str],
        stopwords: frozenset[str],
    ) -> None:
        excluded = set()
        for term in target_terms:
            excluded.update(target_tokens(term))

        by_timestamp: dict[pd.Timestamp, Counter[str]] = {}
        for timestamp, context_text in contexts[["timestamp", "context_text"]].itertuples(
            index=False,
            name=None,
        ):
            key = cast(pd.Timestamp, pd.Timestamp(timestamp))
            counts = by_timestamp.setdefault(key, Counter())
            for token in tokenize(str(context_text), stopwords=stopwords):
                if token not in excluded:
                    counts[token] += 1

        self.timestamps = sorted(by_timestamp)
        self.prefixes: list[Counter[str]] = []
        cumulative: Counter[str] = Counter()
        for timestamp in self.timestamps:
            cumulative.update(by_timestamp[timestamp])
            self.prefixes.append(cumulative.copy())

    def interval_counts(self, *, start: pd.Timestamp, end: pd.Timestamp) -> Counter[str]:
        """Return collocate counts for [start, end)."""
        end_prefix = self._prefix_before(end)
        if not end_prefix:
            return Counter()
        start_prefix = self._prefix_before(start)
        if not start_prefix:
            return end_prefix.copy()
        return end_prefix - start_prefix

    def _prefix_before(self, timestamp: pd.Timestamp) -> Counter[str]:
        index = bisect_left(self.timestamps, timestamp) - 1
        if index < 0:
            return Counter()
        return self.prefixes[index]


def keyness_records(
    *,
    current: Counter[str],
    baseline: Counter[str],
    min_count: int,
    top: int,
) -> list[dict[str, object]]:
    """Rank collocates by signed log-likelihood keyness."""
    current_total = sum(current.values())
    baseline_total = sum(baseline.values())
    if current_total == 0 or baseline_total == 0:
        return []

    rows: list[dict[str, object]] = []
    vocabulary = set(current).union(baseline)
    for token in vocabulary:
        current_count = current.get(token, 0)
        baseline_count = baseline.get(token, 0)
        if max(current_count, baseline_count) < min_count:
            continue
        current_rate = current_count / current_total
        baseline_rate = baseline_count / baseline_total
        if current_rate == baseline_rate:
            continue
        keyness = signed_log_likelihood(
            current_count,
            current_total - current_count,
            baseline_count,
            baseline_total - baseline_count,
        )
        log_ratio = math.log2((current_rate + 1e-12) / (baseline_rate + 1e-12))
        rows.append(
            {
                "collocate": token,
                "current_count": current_count,
                "baseline_count": baseline_count,
                "current_rate": current_rate,
                "baseline_rate": baseline_rate,
                "log_ratio": log_ratio,
                "keyness": keyness,
            }
        )

    current_rows = [row for row in rows if float(cast(Any, row["keyness"])) > 0.0]
    baseline_rows = [row for row in rows if float(cast(Any, row["keyness"])) < 0.0]
    current_rows.sort(key=collocate_sort_key, reverse=True)
    baseline_rows.sort(key=collocate_sort_key, reverse=True)
    return [*baseline_rows[:top], *current_rows[:top]]


def collocate_sort_key(row: dict[str, object]) -> tuple[float, int]:
    """Sort collocates by difference strength and then raw support."""
    return (
        abs(float(cast(Any, row["keyness"]))),
        max(
            int(cast(Any, row["current_count"])),
            int(cast(Any, row["baseline_count"])),
        ),
    )


def signed_log_likelihood(k11: int, k12: int, k21: int, k22: int) -> float:
    """Return signed G-test log-likelihood for a 2x2 count table."""
    total = k11 + k12 + k21 + k22
    row1 = k11 + k12
    row2 = k21 + k22
    col1 = k11 + k21
    col2 = k12 + k22

    expected = [
        (row1 * col1) / total,
        (row1 * col2) / total,
        (row2 * col1) / total,
        (row2 * col2) / total,
    ]
    observed = [k11, k12, k21, k22]
    g2 = 0.0
    for obs, exp in zip(observed, expected, strict=True):
        if obs > 0 and exp > 0:
            g2 += 2.0 * obs * math.log(obs / exp)
    sign = 1.0 if (k11 / row1) >= (k21 / row2) else -1.0
    return sign * g2


def extract_collocates(
    connection: duckdb.DuckDBPyConnection,
    scores: pd.DataFrame,
    *,
    percentile: float = 0.95,
    top: int = 50,
    min_count: int = 2,
    use_stopwords: bool = True,
    show_progress: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract collocate rows for high-drift periods."""
    periods = normalize_collocate_periods(high_drift_periods(scores, percentile=percentile))
    if periods.empty:
        return periods, pd.DataFrame(columns=COLLOCATE_COLUMNS)

    targets = connection.execute("SELECT concept_id, term FROM targets").fetchdf()
    terms_by_concept = {
        str(concept_id): set(group["term"].astype(str).tolist())
        for concept_id, group in targets.groupby("concept_id")
    }
    stopwords = DEFAULT_STOPWORDS if use_stopwords else frozenset()
    records: list[dict[str, object]] = []

    concept_groups = list(periods.groupby("concept_id"))
    for concept_id_value, concept_periods in progress_iter(
        concept_groups,
        enabled=show_progress,
        total=len(concept_groups),
        desc="Collocates",
        unit="target",
    ):
        concept_id = str(concept_id_value)
        progress_message(f"Loading contexts for {concept_id}...", enabled=show_progress)
        context_start = min(
            concept_periods["comparison_start"].min(),
            concept_periods["window_start"].min(),
        )
        context_end = max(
            concept_periods["comparison_end"].max(),
            concept_periods["window_end"].max(),
        )
        contexts = occurrence_contexts(
            connection,
            concept_id=concept_id,
            start=context_start,
            end=context_end,
        )
        if contexts.empty:
            continue
        contexts["timestamp"] = pd.to_datetime(contexts["timestamp"])

        target_terms = terms_by_concept.get(concept_id, {concept_id})
        progress_message(f"Indexing collocates for {concept_id}...", enabled=show_progress)
        counts_index = CollocatePrefixIndex(
            contexts,
            target_terms=target_terms,
            stopwords=stopwords,
        )
        counts_cache: dict[tuple[pd.Timestamp, pd.Timestamp], Counter[str]] = {}

        for period in dataframe_records(concept_periods):
            window_start = as_timestamp(period["window_start"])
            window_end = as_timestamp(period["window_end"])
            comparison_start = as_timestamp(period["comparison_start"])
            comparison_end = as_timestamp(period["comparison_end"])
            current_counts = interval_collocate_counts(
                counts_index,
                start=window_start,
                end=window_end,
                cache=counts_cache,
            )
            baseline_counts = interval_collocate_counts(
                counts_index,
                start=comparison_start,
                end=comparison_end,
                cache=counts_cache,
            )
            if not current_counts or not baseline_counts:
                continue

            for row in keyness_records(
                current=current_counts,
                baseline=baseline_counts,
                min_count=min_count,
                top=top,
            ):
                record = {
                    "concept_id": concept_id,
                    "window_start": window_start,
                    "window_end": window_end,
                    "comparison_start": comparison_start,
                    "comparison_end": comparison_end,
                    "drift_score": period["score"],
                    **row,
                }
                for column in OPTIONAL_PERIOD_COLUMNS:
                    if column in period:
                        record[column] = period[column]
                records.append(record)

    extra_columns = [
        column for column in OPTIONAL_PERIOD_COLUMNS if any(column in record for record in records)
    ]
    return periods, pd.DataFrame.from_records(records, columns=[*COLLOCATE_COLUMNS, *extra_columns])


def dataframe_records(frame: pd.DataFrame) -> Iterator[dict[str, object]]:
    """Yield rows as dictionaries without relying on pandas' dynamic row objects."""
    columns = [str(column) for column in frame.columns]
    for values in frame.itertuples(index=False, name=None):
        yield dict(zip(columns, values, strict=True))


def as_timestamp(value: object) -> pd.Timestamp:
    """Normalize a dataframe cell into a concrete pandas timestamp."""
    return cast(pd.Timestamp, pd.Timestamp(cast(Any, value)))


def occurrence_contexts(
    connection: duckdb.DuckDBPyConnection,
    *,
    concept_id: str,
    start: object,
    end: object,
) -> pd.DataFrame:
    """Load occurrence contexts for one concept and half-open time period."""
    return connection.execute(
        """
        SELECT context_text, term, timestamp
        FROM occurrences
        WHERE concept_id = ?
          AND timestamp >= ?
          AND timestamp < ?
        """,
        [concept_id, start, end],
    ).fetchdf()


def interval_collocate_counts(
    counts_index: CollocatePrefixIndex,
    *,
    start: pd.Timestamp,
    end: pd.Timestamp,
    cache: dict[tuple[pd.Timestamp, pd.Timestamp], Counter[str]],
) -> Counter[str]:
    """Count collocates for a single interval, caching repeated interval requests."""
    key = (start, end)
    if key not in cache:
        cache[key] = counts_index.interval_counts(start=start, end=end)
    return cache[key]


def write_collocate_outputs(
    *,
    periods: pd.DataFrame,
    collocates: pd.DataFrame,
    out_dir: Path,
) -> None:
    """Write collocate reports to disk."""
    out_dir.mkdir(parents=True, exist_ok=True)
    periods.to_csv(out_dir / "high_drift_periods.csv", index=False)
    collocates.to_csv(out_dir / "collocates.csv", index=False)
    collocates.to_parquet(out_dir / "collocates.parquet", index=False)
    by_target = out_dir / "by_target"
    by_target.mkdir(exist_ok=True)
    for concept_id, rows in collocates.groupby("concept_id"):
        rows.to_csv(by_target / f"{concept_id}.csv", index=False)
