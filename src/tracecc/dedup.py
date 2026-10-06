"""Fast, pre-embedding OCR near-duplicate detection."""

from __future__ import annotations

import re
import unicodedata
from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from itertools import pairwise

import duckdb
import numpy as np
import pandas as pd
import xxhash
from rapidfuzz import fuzz

from tracecc.pipeline_state import record_step_state, stable_config_hash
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
DEDUP_CONFIG: dict[str, object] = {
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
        "timestamp",
        "document_id",
        "char_start",
        "char_end",
        "occurrence_row_id",
    ],
}


@dataclass(frozen=True)
class DeduplicationResult:
    occurrences: int
    canonical: int
    duplicates: int
    affected_concepts: int


@dataclass(frozen=True)
class OccurrenceForDedup:
    occurrence_row_id: int
    lemma_id: int
    document_id: str
    timestamp: object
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


def create_occurrence_staging_table(connection: duckdb.DuckDBPyConnection) -> None:
    connection.execute(
        """
        CREATE OR REPLACE TEMP TABLE _tracecc_occurrence_staging (
            lemma_id BIGINT NOT NULL,
            document_id TEXT NOT NULL,
            char_start INTEGER NOT NULL,
            char_end INTEGER NOT NULL,
            timestamp TIMESTAMP NOT NULL
        )
        """
    )


def stage_occurrences(
    connection: duckdb.DuckDBPyConnection,
    records: list[dict[str, object]],
) -> int:
    """Append newly extracted occurrences to the current transaction's staging table."""
    if not records:
        return 0
    frame = pd.DataFrame.from_records(records)
    frame["document_id"] = frame["document_id"].astype(str).astype(object)
    connection.register("_tracecc_occurrence_batch", frame)
    try:
        connection.execute(
            """
            INSERT INTO _tracecc_occurrence_staging
            SELECT lemma_id, document_id, char_start, char_end, timestamp
            FROM _tracecc_occurrence_batch
            """
        )
    finally:
        connection.unregister("_tracecc_occurrence_batch")
    return len(records)


def reconcile_staged_occurrences(
    connection: duckdb.DuckDBPyConnection,
    *,
    replace_concept_ids: Sequence[int] = (),
) -> DeduplicationResult:
    """Classify affected concepts; the caller owns the write transaction."""
    connection.execute(
        "CREATE OR REPLACE TEMP TABLE _tracecc_replaced_concepts AS "
        "SELECT unnest(?::BIGINT[]) AS lemma_id",
        [list(replace_concept_ids)],
    )
    connection.execute(
        """
        CREATE OR REPLACE TEMP TABLE _tracecc_reconciled_occurrences AS
        WITH added AS (
            SELECT
                coalesce(o.occurrence_row_id, nextval('occurrence_row_id_sequence'))
                    AS occurrence_row_id,
                s.lemma_id, s.document_id, s.char_start, s.char_end, s.timestamp
            FROM _tracecc_occurrence_staging s
            LEFT JOIN word_occurrences o
              ON o.lemma_id = s.lemma_id
             AND o.document_id = s.document_id
             AND o.char_start = s.char_start
             AND o.char_end = s.char_end
            ORDER BY s.timestamp, s.document_id, s.lemma_id, s.char_start, s.char_end
        )
        SELECT occurrence_row_id, lemma_id, document_id, char_start, char_end, timestamp
        FROM word_occurrences
        WHERE document_id NOT IN (
            SELECT document_id FROM documents WHERE occurrences_indexed = false
        )
        AND lemma_id NOT IN (SELECT lemma_id FROM _tracecc_replaced_concepts)
        UNION ALL
        SELECT * FROM added
        """
    )
    total = int(connection.execute(
        "SELECT count(*) FROM _tracecc_reconciled_occurrences"
    ).fetchone()[0])
    existing_concepts = _concept_ids(connection, "word_occurrences")
    staged_concepts = _concept_ids(connection, "_tracecc_reconciled_occurrences")
    concept_names = {
        int(lemma_id): str(lemma)
        for lemma_id, lemma in connection.execute(
            "SELECT lemma_id, lemma FROM lemmas"
        ).fetchall()
    }
    changed_concepts = {
        int(row[0])
        for row in connection.execute(
            """
            SELECT lemma_id FROM _tracecc_occurrence_staging
            UNION
            SELECT lemma_id FROM _tracecc_replaced_concepts
            UNION
            SELECT o.lemma_id
            FROM word_occurrences o
            JOIN documents d USING (document_id)
            WHERE d.occurrences_indexed = false
            UNION
            SELECT duplicate.lemma_id
            FROM word_occurrences duplicate
            LEFT JOIN word_occurrences canonical
              ON canonical.occurrence_row_id = duplicate.duplicate_of
            WHERE duplicate.duplicate_of IS NOT NULL
              AND canonical.occurrence_row_id IS NULL
            """
        ).fetchall()
    }
    config_hash = stable_config_hash(DEDUP_CONFIG)
    states = {
        str(name): str(value)
        for name, value in connection.execute(
            "SELECT step_name, config_hash FROM pipeline_step_state WHERE step_name LIKE 'dedup:%'"
        ).fetchall()
    }
    changed_concepts.update(
        lemma_id
        for lemma_id in staged_concepts
        if states.get(f"dedup:{concept_names[lemma_id]}") != config_hash
    )

    classified: list[ClassifiedOccurrence] = []
    for lemma_id in sorted(changed_concepts & staged_concepts):
        classified.extend(classify_occurrences(_iter_concept_occurrences(connection, lemma_id)))

    if changed_concepts:
        changed = pd.DataFrame({"lemma_id": sorted(changed_concepts)})
        connection.register("_tracecc_changed_concepts", changed)
        try:
            connection.execute(
                "DELETE FROM word_occurrences WHERE lemma_id IN "
                "(SELECT lemma_id FROM _tracecc_changed_concepts)"
            )
        finally:
            connection.unregister("_tracecc_changed_concepts")

    if classified:
        frame = pd.DataFrame.from_records([
            {
                "occurrence_row_id": item.row.occurrence_row_id,
                "lemma_id": item.row.lemma_id,
                "document_id": item.row.document_id,
                "char_start": item.row.char_start,
                "char_end": item.row.char_end,
                "timestamp": item.row.timestamp,
                "left_minhash": item.left_minhash,
                "right_minhash": item.right_minhash,
                "duplicate_of": item.duplicate_of,
            }
            for item in classified
        ])
        connection.register("_tracecc_classified_occurrences", frame)
        try:
            connection.execute(
                """
                INSERT INTO word_occurrences (
                    occurrence_row_id, lemma_id, document_id, char_start, char_end,
                    timestamp, left_minhash, right_minhash, duplicate_of
                ) SELECT occurrence_row_id, lemma_id, document_id, char_start, char_end,
                         timestamp, left_minhash, right_minhash, duplicate_of
                  FROM _tracecc_classified_occurrences
                """
            )
        finally:
            connection.unregister("_tracecc_classified_occurrences")

    # Existing vectors survive only when the same row remains canonical.
    connection.execute(
        """
        DELETE FROM lemma_occurrence_embeddings e
        WHERE NOT EXISTS (
            SELECT 1 FROM word_occurrences o
            WHERE o.occurrence_row_id = e.occurrence_row_id
              AND o.duplicate_of IS NULL
        )
        """
    )
    for lemma_id in sorted(changed_concepts & staged_concepts):
        record_step_state(
            connection,
            step_name=f"dedup:{concept_names[lemma_id]}",
            config=DEDUP_CONFIG,
        )
    for lemma_id in sorted(existing_concepts - staged_concepts):
        connection.execute(
            "DELETE FROM pipeline_step_state WHERE step_name = ?",
            [f"dedup:{concept_names[lemma_id]}"],
        )

    connection.execute(
        "UPDATE documents SET occurrences_indexed = true WHERE occurrences_indexed = false"
    )

    invalid_references = int(connection.execute(
        """
        SELECT count(*)
        FROM word_occurrences duplicate
        LEFT JOIN word_occurrences canonical
          ON canonical.occurrence_row_id = duplicate.duplicate_of
        WHERE duplicate.duplicate_of IS NOT NULL
          AND (canonical.occurrence_row_id IS NULL
               OR canonical.duplicate_of IS NOT NULL
               OR canonical.lemma_id <> duplicate.lemma_id
               OR canonical.timestamp > duplicate.timestamp
               OR (canonical.timestamp = duplicate.timestamp
                   AND canonical.document_id > duplicate.document_id))
        """
    ).fetchone()[0])
    duplicate_embeddings = int(connection.execute(
        """
        SELECT count(*)
        FROM lemma_occurrence_embeddings e
        JOIN word_occurrences o USING (occurrence_row_id)
        WHERE o.duplicate_of IS NOT NULL
        """
    ).fetchone()[0])
    if invalid_references or duplicate_embeddings:
        raise RuntimeError("occurrence deduplication validation failed")

    canonical = int(connection.execute(
        "SELECT count(*) FROM word_occurrences WHERE duplicate_of IS NULL"
    ).fetchone()[0])
    duplicates = int(connection.execute(
        "SELECT count(*) FROM word_occurrences WHERE duplicate_of IS NOT NULL"
    ).fetchone()[0])
    return DeduplicationResult(total, canonical, duplicates, len(changed_concepts))


def _iter_concept_occurrences(
    connection: duckdb.DuckDBPyConnection, lemma_id: int
) -> Iterator[OccurrenceForDedup]:
    """Read bodies in bounded batches and retain occurrence-sized context windows."""
    cursor = connection.execute(
        """
        WITH grouped AS (
            SELECT document_id, timestamp,
                   list(struct_pack(
                       occurrence_row_id := occurrence_row_id,
                       char_start := char_start, char_end := char_end
                   ) ORDER BY char_start, char_end, occurrence_row_id) AS occurrences
            FROM _tracecc_reconciled_occurrences
            WHERE lemma_id = ?
            GROUP BY document_id, timestamp
        )
        SELECT g.document_id, g.timestamp, d.body, g.occurrences
        FROM grouped g JOIN documents d USING (document_id)
        ORDER BY g.timestamp, g.document_id
        """,
        [lemma_id],
    )
    return _iter_document_contexts(cursor, lemma_id=lemma_id)


def _iter_document_contexts(
    cursor: duckdb.DuckDBPyConnection, *, lemma_id: int
) -> Iterator[OccurrenceForDedup]:
    """Turn (document, timestamp, body, occurrences) rows into context windows."""
    while documents := cursor.fetchmany(1000):
        for document in documents:
            document_id, timestamp, body, occurrences = document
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
                    occurrence_row_id=occurrence["occurrence_row_id"],
                    lemma_id=lemma_id,
                    document_id=document_id,
                    timestamp=timestamp,
                    char_start=char_start,
                    char_end=char_end,
                    text=body[window_start:window_end],
                    context_span=TextSpan(char_start - window_start, char_end - window_start),
                )


def group_occurrences(connection: duckdb.DuckDBPyConnection) -> int:
    """Assign every concept-free occurrence to a near-duplicate group.

    A group is identified by its oldest member's id. Grouping ignores the matched
    word, so OCR or inflection variants of a reprinted context share a group.
    Returns the number of groups. The caller owns the write transaction.
    """
    cursor = connection.execute(
        """
        WITH grouped AS (
            SELECT document_id, timestamp,
                   list(struct_pack(
                       occurrence_row_id := occurrence_id,
                       char_start := char_start, char_end := char_end
                   ) ORDER BY char_start, char_end, occurrence_id) AS occurrences
            FROM occurrence_spans
            GROUP BY document_id, timestamp
        )
        SELECT g.document_id, g.timestamp, d.body, g.occurrences
        FROM grouped g JOIN documents d USING (document_id)
        ORDER BY g.timestamp, g.document_id
        """
    )
    classified = classify_occurrences(_iter_document_contexts(cursor, lemma_id=0))
    if not classified:
        return 0
    frame = pd.DataFrame.from_records([
        {
            "occurrence_id": item.row.occurrence_row_id,
            "group_id": (
                item.duplicate_of if item.duplicate_of is not None
                else item.row.occurrence_row_id
            ),
            "left_minhash": item.left_minhash,
            "right_minhash": item.right_minhash,
        }
        for item in classified
    ])
    connection.register("_tracecc_occurrence_groups", frame)
    try:
        connection.execute(
            """
            UPDATE occurrence_spans o
            SET group_id = g.group_id,
                left_minhash = g.left_minhash,
                right_minhash = g.right_minhash
            FROM _tracecc_occurrence_groups g
            WHERE o.occurrence_id = g.occurrence_id
            """
        )
    finally:
        connection.unregister("_tracecc_occurrence_groups")
    return int(frame["group_id"].nunique())


def classify_occurrences(rows: Iterable[OccurrenceForDedup]) -> list[ClassifiedOccurrence]:
    """Classify timestamp-ordered rows against canonical rows only."""
    sidecar: dict[tuple[int, int, int, int, int], list[int]] = defaultdict(list)
    signatures: dict[int, tuple[tuple[int, ...], tuple[int, ...]]] = {}
    texts: dict[int, str] = {}
    ids: dict[int, int] = {}
    result: list[ClassifiedOccurrence] = []
    for index, row in enumerate(rows):
        if row.context_span is None:
            sliced = context_slice(
                row.text, TextSpan(row.char_start, row.char_end), token_radius=CONTEXT_WORDS
            )
            text, span = sliced.text, sliced.target_span
        else:
            text, span = row.text, row.context_span
        left = normalize_ocr_side(text[: span.start])
        right = normalize_ocr_side(text[span.end :])
        normalized = f"{left} target {right}".strip()
        left_signature, right_signature = side_signature(left), side_signature(right)
        loose: dict[tuple[int, int], set[int]] = {}
        for side, signature in enumerate((left_signature, right_signature)):
            for family in range(2):
                matches: set[int] = set()
                for key in _loose_keys(signature, side=side, family=family):
                    matches.update(sidecar.get(key, ()))
                loose[(side, family)] = matches
        candidates: set[int] = set()
        for family in range(2):
            left_candidates, right_candidates = loose[(0, family)], loose[(1, family)]
            for candidate in left_candidates | right_candidates:
                candidate_left, candidate_right = signatures[candidate]
                if (candidate in left_candidates & right_candidates
                    or _strict_match(left_signature, candidate_left, family)
                    or _strict_match(right_signature, candidate_right, family)):
                    candidates.add(candidate)
        verified = [candidate for candidate in candidates
                    if _verified_score(normalized, texts[candidate]) >= RAPIDFUZZ_THRESHOLD]
        if verified:
            canonical = min(verified)
            result.append(ClassifiedOccurrence(row, None, None, ids[canonical]))
            continue
        signatures[index] = (left_signature, right_signature)
        texts[index], ids[index] = normalized, row.occurrence_row_id
        result.append(ClassifiedOccurrence(
            row, pack_signature(left_signature), pack_signature(right_signature), None
        ))
        for side, signature in enumerate((left_signature, right_signature)):
            for family in range(2):
                for key in _loose_keys(signature, side=side, family=family):
                    sidecar[key].append(index)
    return result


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


def _concept_ids(connection: duckdb.DuckDBPyConnection, table: str) -> set[int]:
    return {int(row[0]) for row in connection.execute(
        f"SELECT DISTINCT lemma_id FROM {table}"
    ).fetchall()}
