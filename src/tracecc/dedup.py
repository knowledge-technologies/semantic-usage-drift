"""Fast, pre-embedding OCR near-duplicate detection."""

from __future__ import annotations

import re
import unicodedata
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
            for occurrence in occurrences:
                char_start, char_end = occurrence["char_start"], occurrence["char_end"]
                window_start, window_end = context_window(body, char_start, char_end)
                yield OccurrenceForDedup(
                    occurrence_id=occurrence["occurrence_id"],
                    document_id=document_id,
                    char_start=char_start,
                    char_end=char_end,
                    text=body[window_start:window_end],
                    context_span=TextSpan(char_start - window_start, char_end - window_start),
                )


_NON_SPACE = re.compile(r"\S")
_LAST_NON_SPACE = re.compile(r"\S(?=\s*\Z)")
_FIRST_RADIUS = 512


def context_window(body: str, char_start: int, char_end: int) -> tuple[int, int]:
    """The dedup context of a span: CONTEXT_WORDS whitespace tokens on each side.

    Equivalent to tokenizing the whole body, but scans only the neighbourhood
    of the span, widening it until enough complete tokens are found. A span
    covering no token gets 256 characters on each side, and a body without
    tokens is its own context.
    """
    if _NON_SPACE.search(body, char_start, char_end) is None:
        if _NON_SPACE.search(body) is None:
            return 0, len(body)
        return max(char_start - 256, 0), min(char_end + 256, len(body))
    radius = _FIRST_RADIUS
    while True:
        start = max(0, char_start - radius)
        before = [match.span() for match in WORD_PATTERN.finditer(body, start, char_start)]
        # A token running into the span is not before it; one cut by the
        # search start is incomplete.
        if before and before[-1][1] == char_start and _NON_SPACE.match(body, char_start):
            before.pop()
        if before and start > 0 and before[0][0] == start and _NON_SPACE.match(body, start - 1):
            before.pop(0)
        if len(before) >= CONTEXT_WORDS or start == 0:
            break
        radius *= 4
    if len(before) >= CONTEXT_WORDS:
        window_start = before[-CONTEXT_WORDS][0]
    elif before:
        window_start = before[0][0]
    else:
        window_start = _NON_SPACE.search(body).start()
    radius = _FIRST_RADIUS
    while True:
        end = min(len(body), char_end + radius)
        after = [match.span() for match in WORD_PATTERN.finditer(body, char_end, end)]
        if after and after[0][0] == char_end and char_end > 0 and _NON_SPACE.match(
            body, char_end - 1
        ):
            after.pop(0)
        if after and end < len(body) and after[-1][1] == end and _NON_SPACE.match(body, end):
            after.pop()
        if len(after) >= CONTEXT_WORDS or end == len(body):
            break
        radius *= 4
    if len(after) >= CONTEXT_WORDS:
        window_end = after[CONTEXT_WORDS - 1][1]
    elif after:
        window_end = after[-1][1]
    else:
        window_end = _LAST_NON_SPACE.search(body).end()
    return window_start, window_end


class GroupingRequiredError(RuntimeError):
    """Raised when spans need grouping but the connection cannot write."""


@dataclass(frozen=True)
class GroupingResult:
    grouped_spans: int
    groups: int
    append_only: bool


Signature = tuple[int, ...]


def _normalized_context(text: str, span: TextSpan) -> str:
    """The normalized context the fuzzy check compares; signatures are not needed."""
    left = normalize_ocr_side(text[: span.start])
    right = normalize_ocr_side(text[span.end :])
    return f"{left} target {right}".strip()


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


Sidecar = dict[int, list[int]]
# Loose band keys of one span, per (side, family): left/0, left/1, right/0, right/1.
SpanKeys = tuple[list[int], ...]


def _span_keys(left: Signature, right: Signature) -> SpanKeys:
    return tuple(
        _loose_keys(signature, side=side, family=family)
        for side, signature in enumerate((left, right))
        for family in range(2)
    )


def _shortlist(
    left: Signature,
    right: Signature,
    keys: SpanKeys,
    sidecar: Sidecar,
    signatures: dict[int, tuple[Signature, Signature]],
) -> set[int]:
    """Earlier spans in ``sidecar`` whose signatures make them candidates."""
    found: set[int] = set()
    if not sidecar:
        return found
    for family in range(2):
        left_hits = {c for key in keys[family] for c in sidecar.get(key, ())}
        right_hits = {c for key in keys[2 + family] for c in sidecar.get(key, ())}
        if not left_hits and not right_hits:
            continue
        both = left_hits & right_hits
        found |= both
        for candidate in (left_hits | right_hits) - both - found:
            candidate_left, candidate_right = signatures[candidate]
            if _strict_match(left, candidate_left, family) or _strict_match(
                right, candidate_right, family
            ):
                found.add(candidate)
    return found


def _index_keys(sidecar: Sidecar, occurrence_id: int, keys: SpanKeys) -> None:
    for side_keys in keys:
        for key in side_keys:
            sidecar[key].append(occurrence_id)


class _Grouper:
    """Classify spans in canonical order against earlier anchors (group heads).

    A span joins the earliest anchor whose signatures shortlist it and whose
    normalized context passes the fuzzy check; otherwise it becomes an anchor.
    Matching only looks backward, so classifying new spans against stored
    anchors gives the same result as classifying everything again.
    """

    def __init__(self) -> None:
        self.sidecar: Sidecar = defaultdict(list)
        self.signatures: dict[int, tuple[Signature, Signature]] = {}
        self.rank: dict[int, int] = {}

    def add_anchor(
        self,
        occurrence_id: int,
        rank: int,
        left: Signature,
        right: Signature,
        keys: SpanKeys | None = None,
    ) -> None:
        keys = _span_keys(left, right) if keys is None else keys
        self.signatures[occurrence_id] = (left, right)
        self.rank[occurrence_id] = rank
        _index_keys(self.sidecar, occurrence_id, keys)

    def shortlist(self, left: Signature, right: Signature, keys: SpanKeys) -> set[int]:
        return _shortlist(left, right, keys, self.sidecar, self.signatures)

    def classify(
        self,
        occurrence_id: int,
        rank: int,
        left: Signature,
        right: Signature,
        text_of: Callable[[int], str],
        *,
        keys: SpanKeys | None = None,
        shortlisted: tuple[set[int], set[int]] | None = None,
    ) -> int | None:
        """Return the anchor the span duplicates, or None after making it an anchor.

        ``shortlisted`` is the span's precomputed shortlist: among the anchors
        before its chunk, and among the earlier spans of its chunk, of which
        only those that became anchors count.
        """
        keys = _span_keys(left, right) if keys is None else keys
        if shortlisted is None:
            candidates = self.shortlist(left, right, keys)
        else:
            earlier, within = shortlisted
            candidates = earlier | {span for span in within if span in self.rank}
        if candidates:
            normalized = text_of(occurrence_id)
            verified = [
                candidate for candidate in candidates
                if _verified_score(normalized, text_of(candidate)) >= RAPIDFUZZ_THRESHOLD
            ]
            if verified:
                return min(verified, key=self.rank.__getitem__)
        self.add_anchor(occurrence_id, rank, left, right, keys)
        return None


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
        shortlists = _shortlist_chunk(connection, grouper, rows, texts)
        labels = []
        for (occurrence_id, rank, left, right), (keys, earlier, within) in zip(
            rows, shortlists, strict=True
        ):
            anchor = grouper.classify(
                occurrence_id,
                rank,
                left,
                right,
                texts.__getitem__,
                keys=keys,
                shortlisted=(earlier, within),
            )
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


def _shortlist_chunk(
    connection: duckdb.DuckDBPyConnection,
    grouper: _Grouper,
    rows: list[tuple[int, int, Signature, Signature]],
    texts: dict[int, str],
) -> list[tuple[SpanKeys, set[int], set[int]]]:
    """Shortlist a chunk against earlier anchors and load the contexts it can need.

    Returns each span's band keys, its shortlist among the anchors that
    precede the chunk, and its shortlist among the chunk's earlier spans, any
    of which may become an anchor. The loaded contexts cover both.
    """
    sidecar: Sidecar = defaultdict(list)
    signatures: dict[int, tuple[Signature, Signature]] = {}
    needed: set[int] = set()
    shortlists: list[tuple[SpanKeys, set[int], set[int]]] = []
    for occurrence_id, _rank, left, right in rows:
        keys = _span_keys(left, right)
        earlier = grouper.shortlist(left, right, keys)
        within = _shortlist(left, right, keys, sidecar, signatures)
        if earlier or within:
            needed.add(occurrence_id)
            needed.update(earlier)
            needed.update(within)
        shortlists.append((keys, earlier, within))
        signatures[occurrence_id] = (left, right)
        _index_keys(sidecar, occurrence_id, keys)
    missing = sorted(needed - texts.keys())
    if not missing:
        return shortlists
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
        texts[row.occurrence_id] = _normalized_context(*_row_context(row))
    connection.execute("DROP TABLE _tracecc_text_spans")
    return shortlists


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


def _loose_keys(signature: tuple[int, ...], *, side: int, family: int) -> list[int]:
    """Paired two-value bands, packed with their side, family and band into one int."""
    start = family * HASHES_PER_FEATURE
    prefix = (side * 2 + family) * (HASHES_PER_FEATURE // 2)
    keys = []
    for band in range(HASHES_PER_FEATURE // 2):
        offset = start + band * 2
        first, second = signature[offset], signature[offset + 1]
        if first != MAX_HASH16 or second != MAX_HASH16:
            keys.append(((prefix + band) << 32) | (first << 16) | second)
    return keys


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
