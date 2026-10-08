"""Fast, pre-embedding OCR near-duplicate detection."""

from __future__ import annotations

import re
import unicodedata
from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from itertools import pairwise

import duckdb
import numpy as np
import pandas as pd
import xxhash
from rapidfuzz import fuzz

from tracecc.pipeline_state import load_step_state, record_step_state
from tracecc.text import WORD_PATTERN, TextSpan, context_slice

CONTEXT_WORDS = 10
HASHES_PER_FEATURE = 6
SIGNATURE_BYTES = 24
MAX_HASH16 = (1 << 16) - 1
_HASH_OFFSETS = np.asarray(
    [(0x9E3779B97F4A7C15 * (index + 1)) & ((1 << 64) - 1)
     for index in range(HASHES_PER_FEATURE)],
    dtype=np.uint64,
)[:, None]
RAPIDFUZZ_THRESHOLD = 80.0
GROUPS_STEP = "occurrence-groups"
DEDUP_CONFIG: dict[str, object] = {
    # Version 2: ingestion-position order, signatures stored for every span,
    # lazy grouping with an append fast path.
    "grouping_version": 2,
    "context_words": CONTEXT_WORDS,
    "normalization": "nfkc-soft-hyphen-line-dehyphenate-unicode-alnum-v1",
    "left_right": True,
    "token_bigram_hashes_per_side": HASHES_PER_FEATURE,
    "character_fivegram_hashes_per_side": HASHES_PER_FEATURE,
    "stored_hash_bits": 16,
    "feature_hash": "xxh64-splitmix64-v1",
    "candidate_rule": "strict-3-either-side-or-loose-2-both-sides",
    "rapidfuzz_threshold": RAPIDFUZZ_THRESHOLD,
    "canonical_order": [
        "position",
        "char_start",
        "char_end",
        "occurrence_id",
    ],
}


@dataclass(frozen=True)
class OccurrenceForDedup:
    occurrence_id: int
    document_id: str
    char_start: int
    char_end: int
    text: str
    context_span: TextSpan | None = None


@dataclass(frozen=True)
class ClassifiedOccurrence:
    row: OccurrenceForDedup
    left_minhash: bytes | None
    right_minhash: bytes | None
    duplicate_of: int | None


def iter_occurrence_contexts(
    connection: duckdb.DuckDBPyConnection, table: str = "occurrence_spans"
) -> Iterator[OccurrenceForDedup]:
    """Yield dedup context windows in canonical order, reading each body once.

    ``table`` needs occurrence_id, document_id, char_start and char_end.
    Documents are read in ingestion order (position).
    """
    cursor = connection.execute(
        f"""
        WITH grouped AS (
            SELECT document_id,
                   list(struct_pack(
                       occurrence_id := occurrence_id,
                       char_start := char_start, char_end := char_end
                   ) ORDER BY char_start, char_end, occurrence_id) AS occurrences
            FROM {table}
            GROUP BY document_id
        )
        SELECT g.document_id, d.body, g.occurrences
        FROM grouped g JOIN documents d USING (document_id)
        ORDER BY d.position
        """
    )
    return _iter_document_contexts(cursor)


def _iter_document_contexts(
    cursor: duckdb.DuckDBPyConnection,
) -> Iterator[OccurrenceForDedup]:
    """Turn (document, body, occurrences) rows into context windows."""
    while documents := cursor.fetchmany(1000):
        for document in documents:
            document_id, body, occurrences = document
            starts: list[int] = []
            ends: list[int] = []
            for token in WORD_PATTERN.finditer(body):
                starts.append(token.start())
                ends.append(token.end())
            for occurrence in occurrences:
                char_start, char_end = occurrence["char_start"], occurrence["char_end"]
                first = bisect_right(ends, char_start)
                stop = bisect_left(starts, char_end)
                if not starts:
                    window_start, window_end = 0, len(body)
                elif first >= stop:
                    window_start = max(char_start - 256, 0)
                    window_end = min(char_end + 256, len(body))
                else:
                    window_start = starts[max(first - CONTEXT_WORDS, 0)]
                    window_end = ends[min(stop + CONTEXT_WORDS, len(ends)) - 1]
                yield OccurrenceForDedup(
                    occurrence_id=occurrence["occurrence_id"],
                    document_id=document_id,
                    char_start=char_start,
                    char_end=char_end,
                    text=body[window_start:window_end],
                    context_span=TextSpan(char_start - window_start, char_end - window_start),
                )


class GroupingRequiredError(RuntimeError):
    """Raised when spans need grouping but the connection cannot write."""


@dataclass(frozen=True)
class GroupingResult:
    grouped_spans: int
    groups: int
    append_only: bool


Signature = tuple[int, ...]


def _contexts_and_signatures(text: str, span: TextSpan) -> tuple[str, Signature, Signature]:
    """The normalized context and the left and right signatures of one span."""
    left = normalize_ocr_side(text[: span.start])
    right = normalize_ocr_side(text[span.end :])
    return f"{left} target {right}".strip(), side_signature(left), side_signature(right)


def _row_context(row: OccurrenceForDedup) -> tuple[str, TextSpan]:
    if row.context_span is not None:
        return row.text, row.context_span
    sliced = context_slice(
        row.text, TextSpan(row.char_start, row.char_end), token_radius=CONTEXT_WORDS
    )
    return sliced.text, sliced.target_span


def _unpack_signature(packed: bytes) -> Signature:
    return tuple(int(value) for value in np.frombuffer(packed, dtype="<u2"))


class _Grouper:
    """Classify spans in canonical order against earlier anchors (group heads).

    A span joins the earliest anchor whose signatures shortlist it and whose
    normalized context passes the fuzzy check; otherwise it becomes an anchor.
    Matching only looks backward, so classifying new spans against stored
    anchors gives the same result as classifying everything again.
    """

    def __init__(self) -> None:
        self.sidecar: dict[tuple[int, int, int, int, int], list[int]] = defaultdict(list)
        self.signatures: dict[int, tuple[Signature, Signature]] = {}
        self.rank: dict[int, int] = {}

    def add_anchor(self, occurrence_id: int, rank: int, left: Signature, right: Signature) -> None:
        self.signatures[occurrence_id] = (left, right)
        self.rank[occurrence_id] = rank
        _index_signature(self.sidecar, occurrence_id, left, right)

    def candidates(
        self,
        left: Signature,
        right: Signature,
        *,
        sidecar: dict[tuple[int, int, int, int, int], list[int]] | None = None,
        signatures: dict[int, tuple[Signature, Signature]] | None = None,
    ) -> set[int]:
        sidecar = self.sidecar if sidecar is None else sidecar
        signatures = self.signatures if signatures is None else signatures
        found: set[int] = set()
        for family in range(2):
            loose = [
                {
                    candidate
                    for key in _loose_keys(signature, side=side, family=family)
                    for candidate in sidecar.get(key, ())
                }
                for side, signature in enumerate((left, right))
            ]
            both = loose[0] & loose[1]
            for candidate in loose[0] | loose[1]:
                candidate_left, candidate_right = signatures[candidate]
                if (candidate in both
                    or _strict_match(left, candidate_left, family)
                    or _strict_match(right, candidate_right, family)):
                    found.add(candidate)
        return found

    def classify(
        self,
        occurrence_id: int,
        rank: int,
        left: Signature,
        right: Signature,
        text_of: Callable[[int], str],
    ) -> int | None:
        """Return the anchor the span duplicates, or None after making it an anchor."""
        candidates = self.candidates(left, right)
        if candidates:
            normalized = text_of(occurrence_id)
            verified = [
                candidate for candidate in candidates
                if _verified_score(normalized, text_of(candidate)) >= RAPIDFUZZ_THRESHOLD
            ]
            if verified:
                return min(verified, key=self.rank.__getitem__)
        self.add_anchor(occurrence_id, rank, left, right)
        return None


def _index_signature(
    sidecar: dict[tuple[int, int, int, int, int], list[int]],
    occurrence_id: int,
    left: Signature,
    right: Signature,
) -> None:
    for side, signature in enumerate((left, right)):
        for family in range(2):
            for key in _loose_keys(signature, side=side, family=family):
                sidecar[key].append(occurrence_id)


def classify_occurrences(rows: Iterable[OccurrenceForDedup]) -> list[ClassifiedOccurrence]:
    """Classify rows given in canonical order, computing every context in memory."""
    grouper = _Grouper()
    texts: dict[int, str] = {}
    result: list[ClassifiedOccurrence] = []
    for rank, row in enumerate(rows):
        normalized, left, right = _contexts_and_signatures(*_row_context(row))
        texts[row.occurrence_id] = normalized
        anchor = grouper.classify(row.occurrence_id, rank, left, right, texts.__getitem__)
        result.append(
            ClassifiedOccurrence(row, pack_signature(left), pack_signature(right), anchor)
        )
    return result


_CANONICAL_KEY = "[d.position, o.char_start, o.char_end, o.occurrence_id]"


def ensure_grouped(connection: duckdb.DuckDBPyConnection) -> GroupingResult | None:
    """Group ungrouped spans before they are used; regroup all after a recipe change.

    Spans without a ``near_duplicate_id`` are the signal that grouping is needed.
    Grouping runs in its own transaction (or the caller's), so a failure leaves
    the spans ungrouped and the next run retries. A read-only connection that
    would need to group raises ``GroupingRequiredError`` instead of using stale
    groups. Returns None when nothing needed grouping.
    """
    stored = load_step_state(connection, step_name=GROUPS_STEP)
    recipe_changed = stored is None or stored.config != DEDUP_CONFIG
    ungrouped = int(
        connection.execute(
            "SELECT count(*) FROM occurrence_spans WHERE near_duplicate_id IS NULL"
        ).fetchone()[0]
    )
    if not ungrouped and not (recipe_changed and _span_count(connection)):
        if recipe_changed and _writable(connection):
            record_step_state(connection, step_name=GROUPS_STEP, config=DEDUP_CONFIG)
        return None
    if not _writable(connection):
        reason = "the grouping recipe changed" if recipe_changed else (
            f"{ungrouped:,} occurrence span(s) are ungrouped"
        )
        raise GroupingRequiredError(
            f"Near-duplicate groups are out of date ({reason}); run tracecc index or "
            "tracecc embed on a writable database first"
        )
    owns_transaction = _begin(connection)
    try:
        if recipe_changed:
            # Signatures depend on the recipe, so all of them are recomputed.
            connection.execute(
                """
                UPDATE occurrence_spans
                SET near_duplicate_id = NULL, left_minhash = NULL, right_minhash = NULL
                """
            )
        result = group_occurrences(connection)
        record_step_state(connection, step_name=GROUPS_STEP, config=DEDUP_CONFIG)
    except BaseException:
        if owns_transaction:
            connection.execute("ROLLBACK")
        raise
    if owns_transaction:
        connection.execute("COMMIT")
    return result


def _span_count(connection: duckdb.DuckDBPyConnection) -> int:
    return int(connection.execute("SELECT count(*) FROM occurrence_spans").fetchone()[0])


def _writable(connection: duckdb.DuckDBPyConnection) -> bool:
    row = connection.execute(
        "SELECT readonly FROM duckdb_databases() WHERE database_name = current_database()"
    ).fetchone()
    return row is None or not bool(row[0])


def _begin(connection: duckdb.DuckDBPyConnection) -> bool:
    """Start a transaction unless the caller already holds one."""
    try:
        connection.execute("BEGIN TRANSACTION")
    except duckdb.TransactionException:
        return False
    return True


def group_occurrences(
    connection: duckdb.DuckDBPyConnection, *, chunk_rows: int = 20_000
) -> GroupingResult:
    """Assign ungrouped spans to near-duplicate groups. The caller owns the transaction.

    A group is labelled with its first member's occurrence ID. Grouping
    ignores the matched word, so OCR or inflection variants of a reprinted
    context share a group. Signatures are computed once per span and stored;
    document text is read only to compute missing signatures and for the fuzzy
    check of shortlisted pairs. When every ungrouped span comes after every
    grouped one in canonical order (an append), only the new spans are
    classified, against the stored anchors; otherwise all spans are regrouped
    from their stored signatures.
    """
    texts = _store_missing_signatures(connection)
    grouper = _Grouper()
    append_only = _is_append(connection)
    if append_only:
        anchors = connection.execute(
            f"""
            SELECT o.occurrence_id, o.left_minhash, o.right_minhash
            FROM occurrence_spans o JOIN documents d USING (document_id)
            WHERE o.near_duplicate_id = o.occurrence_id
            ORDER BY {_CANONICAL_KEY}
            """
        ).fetchall()
        for rank, (occurrence_id, left, right) in enumerate(anchors):
            grouper.add_anchor(
                int(occurrence_id), rank, _unpack_signature(left), _unpack_signature(right)
            )
        selection = "o.near_duplicate_id IS NULL"
        first_rank = len(anchors)
    else:
        connection.execute("UPDATE occurrence_spans SET near_duplicate_id = NULL")
        selection = "true"
        first_rank = 0
    connection.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _tracecc_grouping_order AS
        SELECT row_number() OVER (ORDER BY {_CANONICAL_KEY}) - 1 + ? AS rank,
               o.occurrence_id, o.left_minhash, o.right_minhash
        FROM occurrence_spans o JOIN documents d USING (document_id)
        WHERE {selection}
        ORDER BY rank
        """,
        [first_rank],
    )
    total = int(
        connection.execute("SELECT count(*) FROM _tracecc_grouping_order").fetchone()[0]
    )
    for start in range(first_rank, first_rank + total, chunk_rows):
        rows = [
            (int(occurrence_id), int(rank), _unpack_signature(left), _unpack_signature(right))
            for rank, occurrence_id, left, right in connection.execute(
                """
                SELECT rank, occurrence_id, left_minhash, right_minhash
                FROM _tracecc_grouping_order WHERE rank >= ? AND rank < ? ORDER BY rank
                """,
                [start, start + chunk_rows],
            ).fetchall()
        ]
        _load_candidate_texts(connection, grouper, rows, texts)
        labels = []
        for occurrence_id, rank, left, right in rows:
            anchor = grouper.classify(occurrence_id, rank, left, right, texts.__getitem__)
            labels.append((occurrence_id, occurrence_id if anchor is None else anchor))
        # Only anchors' contexts can be needed again.
        for occurrence_id, label in labels:
            if label != occurrence_id:
                texts.pop(occurrence_id, None)
        frame = pd.DataFrame.from_records(labels, columns=["occurrence_id", "near_duplicate_id"])
        connection.register("_tracecc_occurrence_groups", frame)
        try:
            connection.execute(
                """
                UPDATE occurrence_spans o SET near_duplicate_id = g.near_duplicate_id
                FROM _tracecc_occurrence_groups g
                WHERE o.occurrence_id = g.occurrence_id
                """
            )
        finally:
            connection.unregister("_tracecc_occurrence_groups")
    connection.execute("DROP TABLE _tracecc_grouping_order")
    groups = int(
        connection.execute(
            "SELECT count(*) FROM occurrence_spans WHERE near_duplicate_id = occurrence_id"
        ).fetchone()[0]
    )
    return GroupingResult(total, groups, append_only)


def _is_append(connection: duckdb.DuckDBPyConnection) -> bool:
    """Whether every ungrouped span comes after every grouped span in canonical order."""
    last_grouped, first_ungrouped = connection.execute(
        f"""
        SELECT max({_CANONICAL_KEY}) FILTER (WHERE o.near_duplicate_id IS NOT NULL),
               min({_CANONICAL_KEY}) FILTER (WHERE o.near_duplicate_id IS NULL)
        FROM occurrence_spans o JOIN documents d USING (document_id)
        """
    ).fetchone()
    return last_grouped is not None and (
        first_ungrouped is None or list(last_grouped) < list(first_ungrouped)
    )


def _store_missing_signatures(connection: duckdb.DuckDBPyConnection) -> dict[int, str]:
    """Compute and store signatures of spans that have none; return their contexts."""
    connection.execute(
        """
        CREATE OR REPLACE TEMP TABLE _tracecc_unsigned_spans AS
        SELECT occurrence_id, document_id, char_start, char_end
        FROM occurrence_spans WHERE left_minhash IS NULL OR right_minhash IS NULL
        """
    )
    texts: dict[int, str] = {}
    records: list[tuple[int, bytes, bytes]] = []
    for row in iter_occurrence_contexts(connection, "_tracecc_unsigned_spans"):
        normalized, left, right = _contexts_and_signatures(*_row_context(row))
        texts[row.occurrence_id] = normalized
        records.append((row.occurrence_id, pack_signature(left), pack_signature(right)))
    connection.execute("DROP TABLE _tracecc_unsigned_spans")
    if records:
        frame = pd.DataFrame.from_records(
            records, columns=["occurrence_id", "left_minhash", "right_minhash"]
        )
        connection.register("_tracecc_span_signatures", frame)
        try:
            connection.execute(
                """
                UPDATE occurrence_spans o
                SET left_minhash = s.left_minhash, right_minhash = s.right_minhash
                FROM _tracecc_span_signatures s
                WHERE o.occurrence_id = s.occurrence_id
                """
            )
        finally:
            connection.unregister("_tracecc_span_signatures")
    return texts


def _load_candidate_texts(
    connection: duckdb.DuckDBPyConnection,
    grouper: _Grouper,
    rows: list[tuple[int, int, Signature, Signature]],
    texts: dict[int, str],
) -> None:
    """Load the contexts the fuzzy check of this chunk can need, and no others.

    Every earlier span of the chunk is treated as a possible anchor, so the
    shortlist is a superset of what classification will compare.
    """
    sidecar: dict[tuple[int, int, int, int, int], list[int]] = defaultdict(list)
    signatures: dict[int, tuple[Signature, Signature]] = {}
    needed: set[int] = set()
    for occurrence_id, _rank, left, right in rows:
        shortlisted = grouper.candidates(left, right) | grouper.candidates(
            left, right, sidecar=sidecar, signatures=signatures
        )
        if shortlisted:
            needed.add(occurrence_id)
            needed.update(shortlisted)
        signatures[occurrence_id] = (left, right)
        _index_signature(sidecar, occurrence_id, left, right)
    missing = sorted(needed - texts.keys())
    if not missing:
        return
    connection.register(
        "_tracecc_text_spans_ids", pd.DataFrame({"occurrence_id": missing})
    )
    try:
        connection.execute(
            """
            CREATE OR REPLACE TEMP TABLE _tracecc_text_spans AS
            SELECT o.occurrence_id, o.document_id, o.char_start, o.char_end
            FROM occurrence_spans o SEMI JOIN _tracecc_text_spans_ids i USING (occurrence_id)
            """
        )
    finally:
        connection.unregister("_tracecc_text_spans_ids")
    for row in list(iter_occurrence_contexts(connection, "_tracecc_text_spans")):
        texts[row.occurrence_id] = _contexts_and_signatures(*_row_context(row))[0]
    connection.execute("DROP TABLE _tracecc_text_spans")


def normalize_ocr_side(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).replace("\u00ad", "")
    normalized = re.sub(r"-\s*\n\s*", "", normalized).casefold()
    normalized = "".join(
        character if unicodedata.category(character)[:1] in {"L", "N"} else " "
        for character in normalized
    )
    return re.sub(r"\s+", " ", normalized).strip()


def side_signature(text: str) -> tuple[int, ...]:
    return _feature_signature(_token_bigrams(text)) + _feature_signature(_fivegrams(text))


def pack_signature(signature: tuple[int, ...]) -> bytes:
    packed = np.asarray(signature, dtype="<u2").tobytes()
    if len(packed) != SIGNATURE_BYTES:
        raise RuntimeError("invalid packed MinHash signature length")
    return packed


def _token_bigrams(text: str) -> set[str]:
    tokens = text.split()
    return set(tokens) if len(tokens) < 2 else {
        f"w\x1f{left}\x1f{right}" for left, right in pairwise(tokens)
    }


def _fivegrams(text: str) -> set[str]:
    if len(text) < 5:
        return {f"c\x1f{text}"} if text else set()
    return {f"c\x1f{text[index:index + 5]}" for index in range(len(text) - 4)}


def _feature_signature(features: Iterable[str]) -> tuple[int, ...]:
    values = set(features)
    if not values:
        return (MAX_HASH16,) * HASHES_PER_FEATURE
    base = np.fromiter(
        (xxhash.xxh64_intdigest(value) for value in values),
        dtype=np.uint64,
        count=len(values),
    )
    # Mix each stream before taking its minimum: offsets alone would leave
    # the rankings strongly correlated. uint64 wraps modulo 2**64.
    # SplitMix64 mixer: https://prng.di.unimi.it/splitmix64.c (public domain).
    hashes = base[None, :] + _HASH_OFFSETS
    hashes ^= hashes >> 30
    hashes *= np.uint64(0xBF58476D1CE4E5B9)
    hashes ^= hashes >> 27
    hashes *= np.uint64(0x94D049BB133111EB)
    hashes ^= hashes >> 31
    return tuple(int(value) & MAX_HASH16 for value in hashes.min(axis=1))


def _loose_keys(
    signature: tuple[int, ...], *, side: int, family: int
) -> Iterable[tuple[int, int, int, int, int]]:
    start = family * HASHES_PER_FEATURE
    for band in range(HASHES_PER_FEATURE // 2):
        offset = start + band * 2
        first, second = signature[offset : offset + 2]
        if (first, second) != (MAX_HASH16, MAX_HASH16):
            yield side, family, band, first, second


def _strict_match(left: tuple[int, ...], right: tuple[int, ...], family: int) -> bool:
    start = family * HASHES_PER_FEATURE
    for band in range(HASHES_PER_FEATURE // 3):
        offset = start + band * 3
        values = left[offset : offset + 3]
        if values != (MAX_HASH16,) * 3 and values == right[offset : offset + 3]:
            return True
    return False


def _verified_score(left: str, right: str) -> float:
    if left == right:
        return 100.0
    total = len(left) + len(right)
    maximum = 100.0 if total == 0 else 200.0 * min(len(left), len(right)) / total
    if maximum < RAPIDFUZZ_THRESHOLD:
        return 0.0
    return float(fuzz.ratio(left, right, score_cutoff=RAPIDFUZZ_THRESHOLD))
