"""Fast, pre-embedding OCR near-duplicate detection."""

from __future__ import annotations

import os
import re
import unicodedata
import warnings
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import pairwise

import duckdb
import numpy as np
import pyarrow as pa
import xxhash
from rapidfuzz import fuzz
from rapidfuzz.process import cpdist
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from tracecc.db import one_row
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
# The recipe the stored span signatures were computed with (set at scan time).
SIGNATURES_STEP = "occurrence-signatures"
DEDUP_CONFIG: dict[str, object] = {
    # Version 4: connected components over verified pairs, signatures stored
    # with every span at scan time, lazy incremental grouping, and the fuzzy
    # check over the normalized window including the matched word.
    "grouping_version": 4,
    "fuzzy_text": "normalized-window-with-target",
    "assignment": "connected-components",
    "context_words": CONTEXT_WORDS,
    "normalization": "nfkc-soft-hyphen-line-dehyphenate-unicode-alnum-v1",
    "left_right": True,
    "token_bigram_hashes_per_side": HASHES_PER_FEATURE,
    "character_fivegram_hashes_per_side": HASHES_PER_FEATURE,
    "stored_hash_bits": 16,
    "feature_hash": "xxh64-splitmix64-v1",
    "candidate_rule": "strict-3-either-side-or-loose-2-both-sides",
    "rapidfuzz_threshold": RAPIDFUZZ_THRESHOLD,
    "label_order": [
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


def iter_occurrence_contexts(
    connection: duckdb.DuckDBPyConnection, table: str = "occurrence_spans"
) -> Iterator[OccurrenceForDedup]:
    """Yield dedup context windows in canonical order, reading each body once.

    ``table`` needs occurrence_id, document_id, char_start and char_end.
    Documents are read in ingestion order (position).
    """
    cursor = connection.execute(_document_rows_sql(table))
    return _iter_document_contexts(cursor)


def _document_rows_sql(table: str, positions: tuple[int, int] | None = None) -> str:
    # A position range lets DuckDB skip the bodies of other documents.
    within = (
        "" if positions is None
        else f"WHERE d.position BETWEEN {int(positions[0])} AND {int(positions[1])}"
    )
    return f"""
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
        {within}
        ORDER BY d.position
    """


def _iter_document_contexts(
    cursor: duckdb.DuckDBPyConnection,
) -> Iterator[OccurrenceForDedup]:
    """Turn (document, body, occurrences) rows into context windows."""
    while documents := cursor.fetchmany(1000):
        yield from _document_contexts(documents)


def _document_contexts(documents: Iterable[tuple]) -> Iterator[OccurrenceForDedup]:
    """Context windows of fetched (document, body, occurrences) rows."""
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
    incremental: bool
    candidate_pairs: int
    verified_pairs: int
    largest_groups: tuple[int, ...]


@dataclass(frozen=True)
class SpanSignature:
    """What grouping stores per span: band words per side and a context hash."""

    left: list[int]
    right: list[int]
    context_hash: bytes


def span_signature(body: str, char_start: int, char_end: int) -> SpanSignature:
    """Signatures of one span, computed from its document's text.

    Each side's signature (six token-bigram and six character-fivegram 16-bit
    MinHashes) is stored as six 32-bit words, each one loose band of two
    hashes; the matched word is excluded. The context hash identifies spans
    whose normalized sides and window are identical, so they have the same
    signatures and pass the fuzzy check with each other; they are linked
    without one.
    """
    window_start, window_end = context_window(body, char_start, char_end)
    return _context_signature(
        body[window_start:window_end],
        TextSpan(char_start - window_start, char_end - window_start),
    )


def _context_signature(text: str, span: TextSpan) -> SpanSignature:
    left = normalize_ocr_side(text[: span.start])
    right = normalize_ocr_side(text[span.end :])
    return SpanSignature(
        _words(side_signature(left)),
        _words(side_signature(right)),
        xxhash.xxh3_128_digest(
            "\x1f".join((left, right, normalize_ocr_side(text))).encode("utf-8")
        ),
    )


def _words(signature: tuple[int, ...]) -> list[int]:
    return [int(word) for word in np.frombuffer(pack_signature(signature), dtype="<u4")]


def normalized_context(row: OccurrenceForDedup) -> str:
    """The context window the fuzzy check compares: as it appears in the text,
    matched word included, with the OCR normalization applied to all of it."""
    text = row.text
    if row.context_span is None:
        text = context_slice(
            row.text, TextSpan(row.char_start, row.char_end), token_radius=CONTEXT_WORDS
        ).text
    return normalize_ocr_side(text)


_CANONICAL_KEY = "[d.position, o.char_start, o.char_end, o.occurrence_id]"
EMPTY_BAND = (1 << 32) - 1
LARGE_GROUP_WARNING = 10_000
VERIFY_CHUNK = 200_000


def ensure_grouped(
    connection: duckdb.DuckDBPyConnection,
    *,
    warn_above: int = LARGE_GROUP_WARNING,
    caller_owns_transaction: bool = False,
) -> GroupingResult | None:
    """Group ungrouped spans before they are used; regroup all after a recipe change.

    Spans without a ``near_duplicate_id`` are the signal that grouping is needed.
    Grouping starts and manages its own transaction by default. Callers already
    inside a transaction must pass ``caller_owns_transaction=True`` and are
    responsible for committing or rolling back, including on failure. A failure
    in a grouping-owned transaction leaves spans ungrouped for the next retry.
    A read-only connection that
    would need to group raises ``GroupingRequiredError`` instead of using stale
    groups. Groups larger than ``warn_above`` spans are reported with a
    warning. Returns None when nothing needed grouping.
    """
    stored = load_step_state(connection, step_name=GROUPS_STEP)
    signed = load_step_state(connection, step_name=SIGNATURES_STEP)
    signatures_changed = signed is not None and signed.config != DEDUP_CONFIG
    recipe_changed = stored is None or stored.config != DEDUP_CONFIG or signatures_changed
    ungrouped = int(
        one_row(connection.execute(
            "SELECT count(*) FROM occurrence_spans WHERE near_duplicate_id IS NULL"
        ))[0]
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
    owns_transaction = not caller_owns_transaction
    if owns_transaction:
        connection.execute("BEGIN TRANSACTION")
    try:
        if recipe_changed:
            connection.execute("UPDATE occurrence_spans SET near_duplicate_id = NULL")
        if signatures_changed:
            # Signatures computed with another recipe are all recomputed.
            connection.execute(
                """
                UPDATE occurrence_spans
                SET left_minhash = NULL, right_minhash = NULL, context_hash = NULL
                """
            )
        result = group_occurrences(connection)
        record_step_state(connection, step_name=GROUPS_STEP, config=DEDUP_CONFIG)
        record_step_state(connection, step_name=SIGNATURES_STEP, config=DEDUP_CONFIG)
    except BaseException:
        if owns_transaction:
            connection.execute("ROLLBACK")
        raise
    if owns_transaction:
        connection.execute("COMMIT")
    if result.largest_groups and result.largest_groups[0] > warn_above:
        sizes = ", ".join(f"{size:,}" for size in result.largest_groups)
        warnings.warn(
            f"Near-duplicate grouping produced very large groups ({sizes} spans); "
            "chains through boilerplate may be joining unrelated passages",
            stacklevel=2,
        )
    return result


def _span_count(connection: duckdb.DuckDBPyConnection) -> int:
    return int(one_row(connection.execute("SELECT count(*) FROM occurrence_spans"))[0])


def _writable(connection: duckdb.DuckDBPyConnection) -> bool:
    row = one_row(connection.execute(
        "SELECT readonly FROM duckdb_databases() WHERE database_name = current_database()"
    ))
    return row is None or not bool(row[0])


def group_occurrences(connection: duckdb.DuckDBPyConnection) -> GroupingResult:
    """Link ungrouped spans into near-duplicate groups. The caller owns the transaction.

    Groups are connected components over verified pairs: two spans are linked
    when their signatures shortlist them and their normalized contexts pass
    the fuzzy check, and a group is everything linked directly or through other
    spans, whatever the ingestion order. Each group is labelled with its
    earliest span by position, offsets and occurrence ID. Grouping ignores the
    matched word, so OCR or inflection variants of a reprinted context share a
    group.

    Three separate stages run over the database: candidate pairs from a
    self-join on the stored band words (spans with identical contexts are
    collapsed first and linked directly), a parallel fuzzy check of every
    candidate pair, and connected components. Only pairs involving an
    ungrouped span are generated; every already grouped group acts as one
    node, so new spans can join or merge existing groups. Ungrouped spans are
    new spans, or the remaining members of groups that lost spans, which are
    thereby recomputed.
    """
    _store_missing_signatures(connection)
    incremental = bool(
        one_row(connection.execute(
            "SELECT count(*) FROM occurrence_spans WHERE near_duplicate_id IS NOT NULL"
        ))[0]
    )
    grouped = int(
        one_row(connection.execute(
            "SELECT count(*) FROM occurrence_spans WHERE near_duplicate_id IS NULL"
        ))[0]
    )
    candidates = _candidate_pairs(connection)
    verified = _verify_pairs(connection)
    _link_components(connection)
    for table in (
        "_tracecc_context_classes", "_tracecc_query_classes", "_tracecc_candidate_pairs",
        "_tracecc_verified_pairs",
    ):
        connection.execute(f"DROP TABLE IF EXISTS {table}")
    groups = int(
        one_row(connection.execute(
            "SELECT count(*) FROM occurrence_spans WHERE near_duplicate_id = occurrence_id"
        ))[0]
    )
    largest = tuple(
        int(row[0])
        for row in connection.execute(
            """
            SELECT count(*) AS size FROM occurrence_spans
            GROUP BY near_duplicate_id ORDER BY size DESC LIMIT 5
            """
        ).fetchall()
    )
    return GroupingResult(grouped, groups, incremental, candidates, verified, largest)


def _keys_sql(classes: str, cases: list[tuple[int, str]]) -> str:
    """One (span, tag, key) row per non-NULL case for the representatives in ``classes``."""
    when = " ".join(f"WHEN t.tag = {tag} THEN {expression}" for tag, expression in cases)
    return f"""
        SELECT span, tag, key FROM (
            SELECT o.occurrence_id AS span, t.tag, CASE {when} END AS key
            FROM occurrence_spans o
            JOIN {classes} c ON c.representative = o.occurrence_id,
            range({len(cases)}) t(tag)
        )
        WHERE key IS NOT NULL
    """


def _word(column: str, index: int, prefix: str = "o") -> str:
    """The 1-based ``index``-th band word of a signature column, as UBIGINT."""
    return f"{prefix}.{column}[{index}]::UBIGINT"


def _both_sides_keys() -> list[tuple[int, str]]:
    """A left and a right loose band of the same family, combined into one key.

    Two spans share such a key exactly when a loose band matches on both
    sides in that family. Bands made only of empty hashes are skipped.
    """
    cases = []
    for family in range(2):
        for i in range(3):
            for j in range(3):
                left = _word("left_minhash", 3 * family + i + 1)
                right = _word("right_minhash", 3 * family + j + 1)
                cases.append(
                    (
                        len(cases),
                        f"CASE WHEN {left} <> {EMPTY_BAND} AND {right} <> {EMPTY_BAND} "
                        f"THEN ({left} << 32) | {right} END",
                    )
                )
    return cases


def _strict_keys() -> list[tuple[int, str]]:
    """Strict three-hash bands (two per side and family), packed into 48 bits."""
    cases = []
    for column in ("left_minhash", "right_minhash"):
        for family in range(2):
            w0, w1, w2 = (_word(column, 3 * family + index) for index in (1, 2, 3))
            cases.append(
                (
                    len(cases),
                    f"CASE WHEN NOT ({w0} = {EMPTY_BAND} AND ({w1} & 65535) = 65535) "
                    f"THEN ({w0} << 16) | ({w1} & 65535) END",
                )
            )
            cases.append(
                (
                    len(cases),
                    f"CASE WHEN NOT (({w1} >> 16) = 65535 AND {w2} = {EMPTY_BAND}) "
                    f"THEN (({w1} >> 16) << 32) | {w2} END",
                )
            )
    return cases


def _loose_hit_sql(family: int) -> str:
    """Whether spans a and b share a non-empty loose band of ``family`` on either side."""
    return " OR ".join(
        f"({_word(column, 3 * family + index, 'x')} = {_word(column, 3 * family + index, 'y')}"
        f" AND {_word(column, 3 * family + index, 'x')} <> {EMPTY_BAND})"
        for column in ("left_minhash", "right_minhash")
        for index in (1, 2, 3)
    )


def _pairs_on_keys(connection: duckdb.DuckDBPyConnection, keys_sql: str, name: str) -> None:
    """Pairs of (query, any) representatives sharing a key, with the bit mask of tags."""
    connection.execute(
        "CREATE OR REPLACE TEMP TABLE _tracecc_keys AS "
        + keys_sql.format(classes="_tracecc_context_classes")
    )
    connection.execute(
        """
        CREATE OR REPLACE TEMP TABLE _tracecc_query_keys AS
        SELECT k.* FROM _tracecc_keys k
        SEMI JOIN _tracecc_query_classes q ON q.representative = k.span
        """
    )
    connection.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE {name} AS
        SELECT least(q.span, t.span) AS a, greatest(q.span, t.span) AS b,
               bit_or((1::INTEGER) << q.tag) AS mask
        FROM _tracecc_query_keys q
        JOIN _tracecc_keys t ON t.tag = q.tag AND t.key = q.key AND t.span <> q.span
        GROUP BY ALL
        """
    )
    connection.execute("DROP TABLE _tracecc_keys")
    connection.execute("DROP TABLE _tracecc_query_keys")


def _candidate_pairs(connection: duckdb.DuckDBPyConnection) -> int:
    """Stage 1: shortlisted pairs of context classes, at least one of them ungrouped.

    Spans with the same context hash form a class represented by its earliest
    span; only representatives are compared. A pair is shortlisted, per
    signature family, when a loose two-hash band matches on both sides, or on
    one side together with a strict three-hash band on either side. Both
    clauses are equality joins: the first on keys combining a left and a right
    loose band, the second on strict bands, with the loose match then checked
    on the (few) strict pairs. Pairs sharing a single loose band, which can
    never qualify, are never formed.
    """
    connection.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _tracecc_context_classes AS
        SELECT o.context_hash, arg_min(o.occurrence_id, {_CANONICAL_KEY}) AS representative,
               bool_or(o.near_duplicate_id IS NULL) AS has_ungrouped
        FROM occurrence_spans o JOIN documents d USING (document_id)
        GROUP BY o.context_hash
        """
    )
    connection.execute(
        """
        CREATE OR REPLACE TEMP TABLE _tracecc_query_classes AS
        SELECT representative FROM _tracecc_context_classes WHERE has_ungrouped
        """
    )
    both_sides = _keys_sql("{classes}", _both_sides_keys())
    strict = _keys_sql("{classes}", _strict_keys())
    _pairs_on_keys(connection, both_sides, "_tracecc_both_side_pairs")
    _pairs_on_keys(connection, strict, "_tracecc_strict_pairs")
    # Strict tags 0-3 are left bands (family 0: tags 0-1, family 1: tags 2-3), 4-7 right.
    strict_family = [f"((mask & {(3 << (2 * family)) | (3 << (4 + 2 * family))}) <> 0)"
                     for family in range(2)]
    connection.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _tracecc_candidate_pairs AS
        SELECT row_number() OVER () AS pair, a, b FROM (
            SELECT a, b FROM _tracecc_both_side_pairs
            UNION
            SELECT s.a, s.b FROM _tracecc_strict_pairs s
            JOIN occurrence_spans x ON x.occurrence_id = s.a
            JOIN occurrence_spans y ON y.occurrence_id = s.b
            WHERE {" OR ".join(
                f"({strict_family[family]} AND ({_loose_hit_sql(family)}))"
                for family in range(2)
            )}
        )
        """
    )
    connection.execute("DROP TABLE _tracecc_both_side_pairs")
    connection.execute("DROP TABLE _tracecc_strict_pairs")
    return int(
        one_row(connection.execute("SELECT count(*) FROM _tracecc_candidate_pairs"))[0]
    )


def _verify_pairs(connection: duckdb.DuckDBPyConnection) -> int:
    """Stage 2: fuzzy-check every candidate pair in parallel; keep those that pass.

    Text is read only for spans in candidate pairs, document by document.
    """
    connection.execute(
        "CREATE OR REPLACE TEMP TABLE _tracecc_verified_pairs (a BIGINT, b BIGINT)"
    )
    total = int(
        one_row(connection.execute("SELECT count(*) FROM _tracecc_candidate_pairs"))[0]
    )
    if not total:
        return 0
    connection.execute(
        """
        CREATE OR REPLACE TEMP TABLE _tracecc_pair_spans AS
        SELECT o.occurrence_id, o.document_id, o.char_start, o.char_end
        FROM occurrence_spans o
        WHERE o.occurrence_id IN (
            SELECT a FROM _tracecc_candidate_pairs UNION SELECT b FROM _tracecc_candidate_pairs
        )
        """
    )
    connection.execute(
        "CREATE OR REPLACE TEMP TABLE _tracecc_pair_contexts (occurrence_id BIGINT, context TEXT)"
    )
    for contexts in _map_documents(connection, "_tracecc_pair_spans", _contexts_task):
        occurrence_ids, texts = zip(*contexts, strict=True) if contexts else ((), ())
        connection.register(
            "_tracecc_context_batch",
            pa.table(
                {
                    "occurrence_id": pa.array(occurrence_ids, pa.int64()),
                    "context": pa.array(texts, pa.string()),
                }
            ),
        )
        try:
            connection.execute(
                "INSERT INTO _tracecc_pair_contexts SELECT * FROM _tracecc_context_batch"
            )
        finally:
            connection.unregister("_tracecc_context_batch")
    for start in range(1, total + 1, VERIFY_CHUNK):
        a, b, left, right = connection.execute(
            """
            SELECT p.a, p.b, ca.context, cb.context
            FROM _tracecc_candidate_pairs p
            JOIN _tracecc_pair_contexts ca ON ca.occurrence_id = p.a
            JOIN _tracecc_pair_contexts cb ON cb.occurrence_id = p.b
            WHERE p.pair >= ? AND p.pair < ?
            """,
            [start, start + VERIFY_CHUNK],
        ).fetchnumpy().values()
        scores = cpdist(
            left.tolist(), right.tolist(), scorer=fuzz.ratio,
            score_cutoff=RAPIDFUZZ_THRESHOLD, workers=-1,
        )
        keep = scores >= RAPIDFUZZ_THRESHOLD
        if keep.any():
            connection.register(
                "_tracecc_verified_batch",
                pa.table({"a": np.asarray(a)[keep], "b": np.asarray(b)[keep]}),
            )
            try:
                connection.execute(
                    "INSERT INTO _tracecc_verified_pairs SELECT * FROM _tracecc_verified_batch"
                )
            finally:
                connection.unregister("_tracecc_verified_batch")
    connection.execute("DROP TABLE _tracecc_pair_spans")
    connection.execute("DROP TABLE _tracecc_pair_contexts")
    return int(
        one_row(connection.execute("SELECT count(*) FROM _tracecc_verified_pairs"))[0]
    )


def _link_components(connection: duckdb.DuckDBPyConnection) -> None:
    """Stage 3: connected components over verified pairs; label each with its earliest span.

    Nodes are the ungrouped spans and the existing groups (one node each,
    named by its label, the group's earliest span). Links are the verified
    pairs and each span's link to its context class representative.
    Replaceable: it only reads ``_tracecc_verified_pairs``.
    """
    node = (
        "CASE WHEN o.near_duplicate_id IS NULL THEN o.occurrence_id "
        "ELSE o.near_duplicate_id END"
    )
    connection.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _tracecc_links AS
        WITH raw AS (
            SELECT a AS x, b AS y FROM _tracecc_verified_pairs
            UNION ALL
            SELECT o.occurrence_id, c.representative
            FROM occurrence_spans o
            JOIN _tracecc_context_classes c USING (context_hash)
            WHERE c.has_ungrouped AND o.occurrence_id <> c.representative
        )
        SELECT {node.replace("o.", "ox.")} AS x, {node.replace("o.", "oy.")} AS y
        FROM raw
        JOIN occurrence_spans ox ON ox.occurrence_id = raw.x
        JOIN occurrence_spans oy ON oy.occurrence_id = raw.y
        """
    )
    connection.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _tracecc_nodes AS
        WITH ids AS (
            SELECT occurrence_id AS id FROM occurrence_spans WHERE near_duplicate_id IS NULL
            UNION SELECT x FROM _tracecc_links
            UNION SELECT y FROM _tracecc_links
        )
        SELECT row_number() OVER (ORDER BY {_CANONICAL_KEY}) - 1 AS rank, ids.id
        FROM ids
        JOIN occurrence_spans o ON o.occurrence_id = ids.id
        JOIN documents d USING (document_id)
        """
    )
    ids = connection.execute("SELECT id FROM _tracecc_nodes ORDER BY rank").fetchnumpy()["id"]
    ids = np.asarray(ids, dtype=np.int64)
    edges = connection.execute(
        """
        SELECT nx.rank AS x, ny.rank AS y
        FROM _tracecc_links l
        JOIN _tracecc_nodes nx ON nx.id = l.x
        JOIN _tracecc_nodes ny ON ny.id = l.y
        """
    ).fetchnumpy()
    x = np.asarray(edges["x"], dtype=np.int64)
    y = np.asarray(edges["y"], dtype=np.int64)
    count = len(ids)
    graph = coo_matrix(
        (np.ones(len(x), dtype=np.int8), (x, y)), shape=(count, count)
    ).tocsr()
    # Self-links (a span and its group's label) are harmless here; filtering
    # them in SQL tempts the optimizer into a cross join.
    _components, labels = connected_components(graph, directed=False)
    # Nodes are in canonical order, so a component's first node is its earliest.
    _unique, first = np.unique(labels, return_index=True)
    label_ids = ids[first[labels]]
    connection.register("_tracecc_assignment", pa.table({"id": ids, "label": label_ids}))
    try:
        # Existing groups that merged take the merged group's label.
        connection.execute(
            """
            UPDATE occurrence_spans o SET near_duplicate_id = a.label
            FROM _tracecc_assignment a
            WHERE o.near_duplicate_id = a.id AND a.label <> a.id
            """
        )
        connection.execute(
            """
            UPDATE occurrence_spans o SET near_duplicate_id = a.label
            FROM _tracecc_assignment a
            WHERE o.occurrence_id = a.id AND o.near_duplicate_id IS NULL
            """
        )
    finally:
        connection.unregister("_tracecc_assignment")
    connection.execute("DROP TABLE _tracecc_links")
    connection.execute("DROP TABLE _tracecc_nodes")


def _store_missing_signatures(connection: duckdb.DuckDBPyConnection) -> int:
    """Compute and store signatures of spans that have none (after a recipe change).

    Scanning stores signatures with each span, so this reads text only when the
    recipe changed.
    """
    connection.execute(
        """
        CREATE OR REPLACE TEMP TABLE _tracecc_unsigned_spans AS
        SELECT occurrence_id, document_id, char_start, char_end
        FROM occurrence_spans
        WHERE left_minhash IS NULL OR right_minhash IS NULL OR context_hash IS NULL
        """
    )
    count = 0
    for records in _map_documents(connection, "_tracecc_unsigned_spans", _signatures_task):
        store_signatures(connection, records)
        count += len(records)
    connection.execute("DROP TABLE _tracecc_unsigned_spans")
    return count


GROUPING_WORKERS = min(8, os.cpu_count() or 1)
_PARALLEL_SPANS = 20_000


def _contexts_task(documents: list[tuple]) -> list[tuple[int, str]]:
    return [(row.occurrence_id, normalized_context(row)) for row in _document_contexts(documents)]


def _signatures_task(documents: list[tuple]) -> list[tuple[int, list[int], list[int], bytes]]:
    records = []
    for row in _document_contexts(documents):
        signature = _context_signature(row.text, row.context_span)
        records.append((row.occurrence_id, signature.left, signature.right, signature.context_hash))
    return records


def document_rows(
    connection: duckdb.DuckDBPyConnection,
    table: str,
    positions: tuple[int, int] | None = None,
) -> list[tuple]:
    """(document, body, occurrences) rows for the spans in ``table``, in position order.

    ``positions`` optionally bounds the documents' positions (inclusive).
    """
    return connection.execute(_document_rows_sql(table, positions)).fetchall()


def _map_documents(
    connection: duckdb.DuckDBPyConnection,
    table: str,
    task: Callable[[list[tuple]], list],
    *,
    documents: int = 2_000,
) -> Iterator[list]:
    """Apply ``task`` to the documents of the spans in ``table``, chunk by chunk.

    Bodies are read a bounded number of documents at a time. Large inputs are
    processed by a pool of worker processes while the next chunks are read;
    each chunk is fully read before results are yielded, so the caller may
    write on the same connection between results.
    """
    connection.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _tracecc_chunked_spans AS
        SELECT s.*, d.position,
               (dense_rank() OVER (ORDER BY d.position) - 1) // {int(documents)} AS chunk
        FROM {table} s JOIN documents d USING (document_id)
        """
    )
    spans = int(
        one_row(connection.execute("SELECT count(*) FROM _tracecc_chunked_spans"))[0]
    )
    bounds = connection.execute(
        """
        SELECT chunk, min(position), max(position) FROM _tracecc_chunked_spans
        GROUP BY chunk ORDER BY chunk
        """
    ).fetchall()

    def chunks() -> Iterator[list[tuple]]:
        for chunk, first, last in bounds:
            yield document_rows(
                connection,
                f"""(
                    SELECT occurrence_id, document_id, char_start, char_end
                    FROM _tracecc_chunked_spans WHERE chunk = {int(chunk)}
                ) AS chunk""",
                (first, last),
            )

    try:
        if GROUPING_WORKERS == 1 or spans < _PARALLEL_SPANS:
            for rows in chunks():
                yield task(rows)
            return
        with ProcessPoolExecutor(max_workers=GROUPING_WORKERS) as executor:
            pending: deque = deque()
            for rows in chunks():
                pending.append(executor.submit(task, rows))
                if len(pending) >= 2 * GROUPING_WORKERS:
                    yield pending.popleft().result()
            while pending:
                yield pending.popleft().result()
    finally:
        connection.execute("DROP TABLE IF EXISTS _tracecc_chunked_spans")


def store_signatures(
    connection: duckdb.DuckDBPyConnection,
    records: list[tuple[int, list[int], list[int], bytes]],
) -> None:
    """Write (occurrence_id, left words, right words, context hash) to spans."""
    if not records:
        return
    occurrence_ids, left, right, hashes = zip(*records, strict=True)
    connection.register(
        "_tracecc_span_signatures",
        pa.table(
            {
                "occurrence_id": pa.array(occurrence_ids, pa.int64()),
                "left_minhash": pa.array(left, pa.list_(pa.uint32())),
                "right_minhash": pa.array(right, pa.list_(pa.uint32())),
                "context_hash": pa.array(hashes, pa.binary()),
            }
        ),
    )
    try:
        connection.execute(
            """
            UPDATE occurrence_spans o
            SET left_minhash = s.left_minhash, right_minhash = s.right_minhash,
                context_hash = s.context_hash
            FROM _tracecc_span_signatures s
            WHERE o.occurrence_id = s.occurrence_id
            """
        )
    finally:
        connection.unregister("_tracecc_span_signatures")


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
        (xxhash.xxh64_intdigest(value.encode("utf-8")) for value in values),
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
