# CLI and database

[Semantic Usage Drift](../README.md)

Run `tracecc --help` to list commands or `tracecc COMMAND --help` for options. These examples show individual operations.

```bash
tracecc init-db --db trace.duckdb
tracecc clean-corpus raw.parquet cleaned.parquet --text-col body
tracecc ingest corpus.parquet --db trace.duckdb \
  --id-col document_id --text-col text
tracecc ingest part-1.csv part-2.csv --db trace.duckdb --restart
tracecc index --db trace.duckdb --targets targets.txt
tracecc embed --db trace.duckdb --model /path/to/model
tracecc sense-report --db trace.duckdb --out reports/sense_report.html \
  --axis '$.published:date'
tracecc run runs/kwmatch.toml --devices 0
```

## Running each stage separately

`tracecc run` calls the same code as the individual commands, which can also be
run directly:

```bash
tracecc ingest data/kwmatch.parquet --db data/kwmatch.duckdb \
  --id-col uuid --title-col title --text-col body
tracecc index --db data/kwmatch.duckdb --targets rules/kwmatch.txt
tracecc embed --db data/kwmatch.duckdb --model model/focus-v3-pyramid-06-08-s16-nopsl \
  --embedding-devices 0,1
tracecc sense-report --db data/kwmatch.duckdb --out report.html \
  --targets rules/kwmatch.txt --axis '$.canonical_date:date' \
  --show-field '$.media_name' --show-field '$.language'
```

## Document metadata and report axes

`--title-col` names an optional title column, which is model input like the text.
Every other column is kept as metadata under its original name; dates are not
parsed at ingestion. Each new document ID gets the next ingestion position, kept
when the ID is updated. The axis is a report setting: `sense-report --axis
PATH[:dtype]` names a metadata field by its JSON path, such as `'$.published'`.
Without `--axis`, reports use corpus order (ingestion position). The field's
metadata dtype is `date` when more than half of its non-empty values parse as
dates (date-times, dates, `1923-05` or `1923`) and `category` otherwise;
`:date` or `:category` forces it. Category axes compare metadata values such as
outlets or publishers. Dates are read wall-clock, ignoring offsets. Omit
`--axis` for corpus order.

### Categories

For a category axis, omit `--bins`: each distinct value is a bin. Scalar values
are compared as text; JSON arrays contribute each distinct nonempty scalar
value. Strings such as `"['zda']"` stay literal strings; prepare real JSON arrays
if you want list membership. Missing values and values with no usable scalar
category are excluded and counted. Categories follow first appearance by
position (and array order within a document). `--categories 'A,B,C'` sets the
complete display order and must list every category passing the filters exactly
once. Use `--filter` to restrict membership.

```bash
tracecc sense-report --db trace.duckdb --out reports/by_outlet.html \
  --concept poverty --axis '$.newspaper:category' \
  --filter '$.language=sl' --show-field '$.newspaper'
```

Each concept/duplicate group contributes once per category represented by its
members passing all filters. Its vector is reused across categories. Sampling
and clustering use unique groups; category totals count memberships and can
exceed the number of groups. The displayed top 10 frames are chosen by unique
groups and shared by scores, plots, and cards. Frame-card sizes, shares, and
general examples also use unique groups; reprinting does not increase frame
support. Category plots use bars; a category axis has no context drift. The association score uses NMI with permutations of
labels between whole groups, preserving overlap between categories; reliability
counts unique groups. Ranking requires at least two populated categories;
other reliability gates still apply. Manual period comparisons require a date
axis or corpus order.

### Bins and filters

`--bins` sets the analysis bins: for dates a size such as `1M`, `3M` (the
default), `6M`, `1Y` or `2Y`, counted from a fixed calendar epoch so bins never
shift with the data (`3M` are quarters, `2Y` are 2018-2019, 2020-2021, ...);
for corpus order (no `--axis`) a count of equal-width bins over the positions of
the documents passing the filters (default 20). A group falls in the earliest bin among its members, ties broken
by position. Missing or unparseable dates, and year-only dates in bins finer
than a year, are left out and listed in the report settings. Scores and plots
(sampled occurrences per bin) use these bins; reports without an
axis are labelled as corpus order and warn when that order mixes source files.
`--filter 'PATH=V1,V2'` (repeatable, equality only) keeps groups with a member
passing every filter; the embedded passage never changes.
Every ingested document is processed; drop unwanted rows when preparing the
corpus. A document whose text or title changes loses its spans, scan state and
vectors and is rescanned as new input.
Report examples show only metadata named with `--show-field` JSON paths.

### Changing target rules

`sense-report` resolves concepts with the rules stored at indexing time; pass
`--targets other_rules.txt` to try different rules without re-indexing, as long as
they need no new patterns. Other rules can make a different near-duplicate the
representative of a concept; if any representative has no vector yet, the report
stops and lists the affected concepts instead of silently leaving them out.

See [Reports](reports.md) for interpretation and [exporting occurrences](reports.md#exporting-occurrences).

## Near-duplicate grouping

Near-duplicate grouping runs lazily, before concepts are resolved for embedding
or a report; indexing only scans. While scanning, each span stores its grouping
signatures: the left and right contexts (ten whitespace tokens each, target
excluded) are normalized for OCR noise (Unicode NFKC, soft-hyphen removal,
line-break dehyphenation, casefolding, and Unicode letter/number filtering), and
each side gets six 16-bit token-bigram plus six 16-bit character-fivegram
MinHashes (xxHash64 features, SplitMix64-derived rankings), stored as six 32-bit
band words, together with a hash of the normalized sides and window. Grouping
then runs three stages in the database: candidate pairs from a DuckDB self-join
on the band words (spans with identical normalized contexts are collapsed first
and linked directly; a pair is shortlisted when a two-hash band matches on both
sides, or on one side with a matching three-hash band), a RapidFuzz check of
every candidate pair at 80% similarity over the normalized context window with
the matched word included (batched and multithreaded, reading text only for
candidate spans), and connected components (SciPy) over the verified pairs. A
group is everything linked directly or through other spans, so membership does
not depend on ingestion order; its `near_duplicate_id` is its earliest span by
position, offsets and occurrence ID. Grouping ignores the matched word for
candidates, so OCR or inflection variants of a reprinted passage share a group.
Only pairs involving ungrouped spans are generated, with existing groups acting
as single nodes, so new spans join or merge groups without a full regroup; when
spans are forgotten, the remaining members of their groups are recomputed. The
largest group sizes are reported, with a warning above 10,000 spans. The recipe
is versioned: when it changes, signatures are recomputed and spans regrouped
without rescanning documents or deleting vectors. A read-only connection that
would need to group stops with a message instead of using stale groups.

## Schema compatibility

The project is pre-release and does not maintain schema compatibility. Rebuild an
older database when the schema changes; unrelated durable tables are not dropped.
