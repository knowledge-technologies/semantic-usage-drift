# Corpus metadata and report-time interpretation

## Objective

Store corpus attributes under their original names in JSON. Require text and
a source document ID, but allow ingestion without a date. Interpret dates,
axis values, and descriptive metadata when preparing a report. Report
optimization is outside this refactor.

## Agreed behavior

- A report is a pivot over a fixed fact table. The fact table has one
  observation per (concept, near-duplicate group) with one fixed vector,
  computed from text rules only. Concepts decide which occurrences are
  aggregated, metadata filters (`--filter`) decide which are kept, and the
  axis (`--axis` with `--bins`) decides how they are split. Filters and the
  axis never change what was computed or which vector is used.
- The core assumes only a document ID and text, plus an optional title. The
  title is model context: up to its last 32 tokens are added to the first and
  last embedding window of its document (so occurrences near the start or end
  see it); it is never searched for occurrences, and it counts toward
  exact-duplicate identity and change detection. It stays named `title` (it
  almost always is one). Every other field (dates, categories, outlets, display
  fields) is named explicitly by whoever runs it; nothing in the core knows a
  dataset's field names. Dataset pipelines such as the multilingual one are
  ordinary users of the core: they prepare their input and call the generic
  commands.
- Source document IDs are required. Identity comes only from the input: an ID
  column or identifiers an adapter takes from the source (for example the
  multilingual `uuid`). Ingestion never generates IDs. Sources without IDs are
  out of scope for this refactor; deriving IDs, for example from content, can
  be added later as an explicit loader option.
- Keep a separate numeric ingestion position. Never infer input order from IDs.
- Preserve corpus-specific metadata names, nesting, values, and JSON types. No
  shared vocabulary of publication, author, or date fields is required.
- The report axis (corpus position, a date field, or a category field) is an
  optional report setting, relevant only to reports. Without `--axis`, reports
  use corpus position; nothing is stored per database.
- Corpus order supports historical interpretation only when the source order is
  chronological. Never turn positions into artificial calendar dates.
- Existing title/body handling remains model input. A descriptive source title
  can also remain in metadata; it need not become an embedding title prefix.
- Ordinary metadata changes do not invalidate occurrence spans or stored
  vectors. Corpus edits are otherwise treated as "all bets off": when a
  representative's model input changes, its derived rows are forgotten and the
  next exact copy, if any, is scanned and embedded as new input. Derived rows
  are never moved between documents.
- Never physically delete duplicate documents or their metadata. Record
  duplicate membership and select representatives; non-representatives are
  excluded from embedding and downstream analysis.
- Embed one selected occurrence per concept and duplicate group, for both exact
  and near duplicates. Near-duplicate members remain retained source records;
  their representative's vector describes the selected group context, not an
  independently computed vector for every member.

## Decisions about representatives, axis values, and filters

For a fixed corpus, grouping recipe, and concept rules:

1. The embedding representative is the earliest matching occurrence by numeric
   ingestion position, then span offsets and occurrence ID. Resolve it before
   report axes and report filters. Changing an axis or a report filter never
   selects a different vector-bearing occurrence.
2. Report filters determine which concept-resolved source members are eligible.
   A group contributes one observation if it has an eligible member with a
   usable axis value. Its bin comes from the earliest valid value among those
   members on the chosen axis; break ties by ingestion position, then span
   offsets and occurrence ID. Category axes are the exception: a group
   counts once in each category with an eligible member (section 3).
3. The source shown for an observation is its axis source: the member passing
   all filters that places the group on the axis. Without an axis (corpus
   order) and on category axes that is the first imported passing member
   (within the category); on date axes it is the earliest-dated passing member,
   ties broken by position. Without an axis and without filters it is the
   embedded document itself. A
   group with no passing member is excluded. There is no separate "first
   imported passing copy" selection: on a date axis it would name a third
   document chosen by ingestion order, which explains nothing the reader sees.
4. Retain the vector-bearing source and the axis source separately. When they
   differ, show both. Never present the embedded passage as if it came from the
   axis source. Show the passage's own metadata as well as the group's assigned
   bin. `embedding_passes_filters` is evaluated on the embedded document's own
   metadata against the report filters (always true without filters); when it
   is false, say that the passage's own source is outside the filters.
5. Apply this policy to exact and near duplicates. For near duplicates this is
   an explicit approximation: eligible members determine inclusion and dating,
   while a fixed member represents the group's contextual geometry. A filtered
   report does not promise that its vector was computed from an eligible member.
   This follows the decision to analyze a near-duplicate group once, without
   independently embedding its members. State the policy in the report summary.
6. Corpus edits, regrouping, or concept-rule changes can change embedding
   representatives. Preserve existing occurrence vectors and encode newly
   selected representatives when needed. The missing-vector guard covers these
   cases, not ordinary report-axis or report-filter changes.

Concepts are computed from text rules only. Metadata never restricts concept
membership or embedding representatives, so it never decides which vectors are
computed. Every exact copy of a matching document is a member. Metadata is
dataset-level extra information used only through report filters; each member
must pass every filter itself. Fields named `categories` have no special
meaning in the core. (The multilingual `categories` field holds the output of
an earlier rule-based keyword match; our own text rules replace it.) A
database whose stored rules still carry the removed category restriction stops
with "rerun tracecc index"; rerunning scans nothing new, and `tracecc embed`
then encodes only newly required representatives, reusing compatible vectors.

## 1. Storage and ingestion

Work in `db.py`, `ingest.py`, the ingestion CLI, and corpus adapters.

Ingestion decisions:

- The core is DuckDB-native. It consumes staged batches with the columns
  `document_id, title, body, metadata, source_file, input_row`; validation,
  upserts, invalidation, and position assignment are SQL.
  Pandas is not used in ingestion.
- A batch is `(source_index, first_input_row, data)`, where `data` is anything
  DuckDB can query: a relation, a pyarrow Table or RecordBatch, or a Polars
  frame. Standard formats load through DuckDB readers. Python adapters, such as
  a future sPeriodika importer, may use Polars and hand over Arrow data.
- Adapters are plain generators. Their contract: yield rows in the same order on
  every run, report where each batch starts, and allow skipping to a row. No
  adapter base class, registry, plugin mechanism, or wire format; design a
  shared adapter interface only once a second streaming adapter exists.
- Imports are resumable. An import record stores the ordered sources with
  fingerprints, the loader configuration and version, a status (`running`,
  `complete`, `failed`), and a checkpoint of source index and last committed
  input row. Each batch's validation, upsert, position assignment, and
  checkpoint commit in one transaction, so a crash loses at most the batch in
  progress. Rerunning resumes from the checkpoint when source contents
  (fingerprints, not file paths, so moved files still resume) and configuration
  match, and refuses when they differ. `--restart` deletes the incomplete import
  record and starts a new one; documents it already wrote stay, with `import_id`
  cleared until the new import reaches them. Re-running a complete import with
  byte-identical sources and the same configuration does nothing; any change in
  a file, including metadata, is a new import that updates rows in place.
  Completed import records are kept for this replay check; there is no
  `abandoned` status. Source IDs must be unique across the whole import, not
  just within a batch: each document records the import that last wrote it
  (`documents.import_id`), committed with its batch, and an ID already written
  by the current import is rejected with an error naming both sources. Later
  imports may update the ID as usual. With that rule a crashed batch rolls back
  completely and resuming never replays a committed row, so an older value can
  never overwrite a newer one within one import.
- Indexing, embedding, and reports may run during an incomplete import. They
  warn, and report summaries state that the import is incomplete. For batches
  that only add new IDs, under unchanged rules, nothing
  computed on the partial import is invalidated: new rows have later
  positions, so they never become representatives. Indexing between batches
  only scans; grouping runs lazily before resolution, and for such appends it
  takes the fast path that links only the new spans (section 2). Three things
  can still change:
  - A batch that updates an existing ID (changed text or title) follows the
    forget-and-rescan rule in this section, which can split a near-duplicate
    group and requires regrouping it.
  - A new span can link two existing near-duplicate groups into one. The
    merged group keeps the earlier representative per concept, which already
    has a vector, so no new embedding is needed; only labels change.
  - Report bins can move earlier when a later-arriving copy carries
    an earlier date, since a group is dated by its earliest eligible member.
- Positions follow ingestion order, whatever the source chronology. Ingesting
  in an unusual order, for example newest chunks first, never moves existing
  representatives, but "earliest" then means first ingested: near-duplicate
  vectors may come from later reprints, and corpus-order reports follow the
  ingestion order. Group membership itself does not depend on order (section
  2). Date axes still
  date groups by their earliest eligible member. A later maintenance command
  may reassign positions by a chosen field, then regroup and embed newly
  selected representatives; it is not part of this refactor.

- Add a persistent, unique numeric document position, assigned by a database
  sequence and retained when a source ID is upserted. Retain an input row index
  in staging. Reserve sequence values and assign them in increasing order to new
  rows in explicit input order; insert staged rows ordered by that index. Do not
  rely on evaluation order of `nextval` inside an unordered INSERT SELECT.
  Process files and batches in an explicit, recorded order.
- Require a non-null source ID per row, unique across the whole import (see
  the resumable-import decision); reject a batch with missing or duplicate IDs
  before database mutations, with an explanatory error. The
  uncommitted optional-ID work (generated `auto:N` IDs) is not carried forward.
- Nothing is deleted after import. Exact copies with different IDs are distinct
  source records: they are stored and become members of an exact-duplicate
  group (section 2). Reimporting an unchanged record is a no-op upsert.
- Remove the required timestamp from documents and occurrence spans. Keep raw
  source dates in metadata instead of parsing them during generic ingestion.
- Preserve additional input columns as metadata by default, under their original
  names. Keep explicit metadata selection available for curators who want it.
- Do not duplicate the ID column (for example the multilingual `uuid`) in
  metadata; it is already the document ID. The import record keeps the name of
  the source column it came from. Source date columns stay in metadata.
- Remove timestamp validation and coalescing from the generic ingestion
  contract. Keep intentional corpus quality policies in corpus preparation,
  separate from the report's interpretation of dates.
- There is no processing-eligibility flag. Every ingested document is
  processed. A dataset that wants documents excluded drops them in its
  preparation step before ingestion (for example the multilingual cleaner's
  six-month rule). Keeping rejected records for provenance can be added later
  if needed.
- Forget-and-rescan is the only update rule: when a representative's `body` or
  `title` changes, delete its spans, context matches, scanned-document state,
  and their vectors. Recompute exact membership; the earliest remaining copy
  becomes the representative and is scanned as new input against all indexed
  patterns, and its selected representatives are embedded. An edited document is
  scanned as new text unless its new input matches an existing exact group, in
  which case it simply joins it as a member. Affected spans become ungrouped and
  are regrouped before downstream use (section 2). Source documents and metadata
  are always retained. This deliberately accepts re- encoding a few occurrences
  on these uncommon events instead of moving derived rows between documents.
- Ordinary metadata edits keep scans and
  groups intact, apart from concept-resolution effects, and invalidate resolved
  report views. Reimporting the same IDs updates those records in place.

## 2. Indexing, grouping, and embeddings

Work in `occurrences.py`, `dedup.py`, `resolution.py`, and
`occurrence_pipeline.py`.

- Remove timestamps from scan batches, dedup records, token-window tables, and
  embedding preparation. Embedding inputs and recipes must not include report
  time settings.
- Near-duplicate groups are connected components (union-find) over verified
  pairs: two spans whose contexts pass the fuzzy check are linked, and a group
  is everything linked directly or through other spans. Membership does not
  depend on ingestion order. On the 2018-2019 global-warming slice this
  replaced 6,020 greedy groups with 5,975; a random sample of the members it
  added (below 80 against their group's first member) were all true reprints
  that greedy split: OCR noise, ijekavian/ekavian variants, truncated
  contexts, appended site text. Ingestion position, span offsets, and
  occurrence ID still pick the group label (its earliest span) and the
  model-context representative. Risk: chains through boilerplate can form
  giant groups; report the largest group sizes after grouping and warn above a
  threshold (for example 10,000 spans).
- Replace destructive document deduplication with persistent exact-duplicate
  membership. Retain every document row, its text, ID, position, and raw
  metadata. No separate archive of deleted source records is needed.
- Store exact-duplicate membership in `documents.exact_duplicate_id`, always
  set. The exact key remains `(title, body)`, matching the current model-input
  grouping. Within an exact group, the earliest document by ingestion position
  is the representative and every member, including the representative itself,
  stores its document ID. The representative test is `exact_duplicate_id =
  document_id`; scan selection, grouping, resolution, and embedding use it. Only
  representatives own physical scan rows, so occurrence queries have no
  dormant-row branch.
- The two duplicate levels have parallel names and conventions. Both are
  always-set group labels equal to the first member's ID:
  `documents.exact_duplicate_id` for identical documents and
  `occurrence_spans.near_duplicate_id` (renamed from today's `group_id`) for
  near-duplicate matches of one passage. `near_duplicate_id` is a group label,
  not a pointer to the embedded representative, which is chosen per concept.
- Keep global scan-pattern coverage over representatives. Scan new inputs
  against all indexed patterns, and scan already-scanned inputs for newly added
  patterns before recording completed coverage.
- Scan an exact-duplicate group's model input once: only representatives own
  physical `occurrence_spans` and `context_matches` rows, and resolution expands
  them to the group's retained member documents (identical text gives identical
  offsets; expanded records are views, not new spans). Members' metadata decides
  report filters and axis values, never concept membership.
- Group the resulting occurrences with the near-duplicate context matcher and
  embed one selected occurrence per concept and duplicate group, exact or near.
  Non-representatives add no observations to clustering, PCA, counts, or change
  scores, but their rows and provenance are kept. As in the decisions section,
  the embedded occurrence is fixed before report settings apply; report filters
  only select eligible members and the axis source, groups with no
  eligible member are excluded, and the passage is never presented as coming
  from the axis source's record.
- Corpus edits follow the forget-and-rescan rule in
  section 1. No occurrence rows, context matches, scan state, or vectors move
  between documents. Exact copies of a forgotten representative get their
  `exact_duplicate_id` labels updated to the new representative, which owns
  freshly scanned rows with new occurrence IDs.
- Group lazily. Scanning only stores spans; spans without a
  `near_duplicate_id` are the signal that grouping is needed, so no separate
  stale flag exists. Grouping runs before concept resolution (embedding or a
  report) whenever ungrouped spans exist or the grouping recipe changed, and in
  the same transaction as its writes, so a failure leaves spans ungrouped and
  the next run retries. Removing spans (forget-and-rescan) also requires a
  regroup: mark the remaining members of affected groups ungrouped. Reports open
  the database read-write and can group first; a report on a read-only
  connection with ungrouped spans stops with a clear message to run indexing or
  embedding first, instead of using stale groups.
- Grouping must scale to millions of spans within minutes. Measured on the
  2018-2019 global-warming slice (8,943 spans), today's full regroup costs about
  260 microseconds per span: roughly 4-5 minutes per million spans and 45
  minutes per ten million, single-threaded. Most of it re-reads document text
  and recomputes MinHash signatures, although signatures never change for an
  existing span: today only anchors' signatures are stored, and nothing reads
  them back. Plan for:
  - Compute each span's signatures once, at scan time inside the parallel scan
    workers (the text is already in memory; ingestion has no spans yet), and
    store them for every span, not only anchors (48 bytes per span, about 50
    MB per million). Recompute only when the input changes: a text or title edit
    forgets the document's spans and the rescanned spans get new signatures
    (rare), and a dedup recipe change recomputes all of them. A signature
    depends only on its own document's text, so an edit never affects other
    documents' signatures.
  - Generate candidate pairs in DuckDB: a self-join on the stored band keys
    (earlier span = lower rank), with the shortlist rule in SQL where
    practical. Collapse identical normalized contexts first so heavily
    reprinted texts do not produce quadratic pair counts.
  - Run the fuzzy check in parallel Python over the candidate pairs, loading
    text only for those spans. It compares each span's normalized context
    window as it appears in the text, keyword included; signatures stay per
    side (left and right, without the keyword) for candidate generation. The
    old synthetic `left target right` string inflated scores for short contexts
    and is dropped (grouping recipe version bump).
  - Assign groups with connected components over the verified pairs
    (measured: about 5 s for 50 million spans and links, linear, so about
    30 s and 5-6 GB for a few hundred million). Label each group with its
    earliest span.
  - An append fast path: link only the new spans' verified pairs into the
    existing groups (each existing group acts as one node). The result equals
    a full regroup; test that equality.
  - After a text edit forgets spans, recompute only the groups those spans
    belonged to, since removing a span can split a group.
  - Full regroups only after edits, removals, or recipe changes. They run over
    stored signatures.
  - A benchmark on a synthetic or real corpus of at least a million spans,
    with targets of seconds to a minute for appends and a few minutes per
    million spans for a full regroup. Also measure concept resolution on real
    data including the most-copied texts (boilerplate repeated thousands of
    times), since expanding matches to all exact copies multiplies rows.
- Retain the missing-vector guard for changes to corpus, grouping, or concept
  resolution that require a new model-context representative. Preserve
  compatible vectors for retained inputs; encode newly required
  selected occurrences.
- Version the changed grouping order. Regroup stored spans when required without
  retokenizing documents or discarding compatible vectors.
- Define a canonical embedding recipe containing only vector-affecting settings:
  model/weights identity, dimension, dtype, tokenizer/window/context behavior,
  and title-prefix/model-input settings. Report axes, paths, filters, binning,
  storage schema versions, scheduling, and display settings stay outside it.
  Keep runner report configuration separate from embedding configuration.

## 3. Report preparation

Add a small report-resolution module, shared by HTML reports and the demo.
Keep concept matching in `resolution.py`; put interpretation of corpus metadata
in the new module.

Decisions:

- One report setting, `--axis PATH[:dtype]`, names the metadata field the
  report splits by (it replaces the former `--ordering`). Corpus order is not
  an axis option: it is the fallback without `--axis`, and the summary says
  "Axis: none (corpus order)".
  - `--axis '$.published'`: the field's metadata dtype is detected from its
    values. If more than
    half of the non-empty values parse as dates, it is a date axis (bare years
    such as `2019` are year-precision dates); otherwise it is a category axis.
    The summary states the detected dtype and why, for example "dtype date
    (detected: 97% of values parsed)".
  - `:date` or `:category` forces the dtype, for example
    `--axis '$.issue:category'`. Split at the last `:` outside quotes, so
    `$."a:b"` still works.
  There is no separate order-field option and no fallback lists of
  paths. A custom sequence (issue number, curated order) is handled by the
  later maintenance command that reorders positions by a field, after which
  corpus order follows it.
- The axis is a report setting only: ingestion stores no default. Callers that
  want a date axis (run files, the Slovene demo) pass an axis. Record the effective
  axis in the report summary. Never infer an axis from available metadata
  keys.
- When a date needs extra rules (for example multilingual "published, else
  created"), the dataset's preparation step computes one value before ingestion
  and stores it as a column, for example `canonical_date`. Changing those rules
  means re-importing with corrected metadata; there are no report-time presets.
- Use DuckDB JSONPath quoting for literal field names: `$."pub.date"` for a key
  containing a dot and `$."publication date"` for one containing spaces. Quote
  the whole argument in shell commands, for example `--axis
  '$."pub.date"'`. Pass paths as query parameters, not interpolated SQL.
- Report filters stay minimal: repeatable `--filter 'PATH=V1,V2'`, equality
  only, several values within one filter are OR-ed, different filters are
  AND-ed. A JSON array passes if any element matches; scalar values are
  compared as text, and list-looking strings are not interpreted. Filters use
  the any-member semantics above. A richer filter language,
  possibly as an API, can come later if needed.
- Do parsing in bulk, in DuckDB SQL or Polars once metadata is pulled; never per
  row in Python.
 Resolve the axis in two layers. Values are parsed per source document
(`document_id -> value, precision, raw value`), because that is where metadata
lives. Observations are then resolved per `(concept_id, near_duplicate_id)` for
date axes and corpus order, and per `(concept_id, near_duplicate_id, bin)` for
category axes. In code the field's type is `metadata_dtype` (`date`,
`category`, or none for corpus order) and per-document values live in
`report_axis_values`. The temporary report table records the metadata dtype,
bin, display label, `embedding_occurrence_id`, `axis_document_id`, and
provenance for
both sources. Also expose retained members through a group-members view. This is
ordinary preparation, with no new caching or performance machinery.

Dates:

- Parse as best we can: date-times (including fractional seconds), full dates,
  year-month values (`1923-05`), and year-only values (`1923`), keeping their
  precision. Never fill an unknown day, month, or clock time.
- Documents whose value is missing or cannot be parsed are left out of the
  report and listed separately in the summary (counts and examples). They can be
  fixed later by re-importing the same document ID with corrected metadata; a
  metadata edit keeps spans and vectors.
- One report option, `--bins`, sets the analysis resolution for date axes and
  corpus order (category axes omit it). For dates it is a count plus unit: `1M`,
  `3M` (default), `6M`, `1Y`, `2Y`, and so on (M = months, Y = years). Bins are
  anchored to the calendar, counted from a fixed epoch, so divisors of 12 months
  give calendar-aligned bins (3M = quarters, 6M = half-years) and `2Y` gives
  2018-2019, 2020-2021, and so on. Bins never shift with filters or data. For
  corpus order it is a plain count (default 20). A size that does not fit the
  axis is an error. It replaces `--ranking-bin` and `--position-bins`; run files
  set it as `report.bins`. It changes results (scores, group dating,
  exclusions), not only the plots.
- The finest bin is a month, and smoothing is monthly instead of the earlier
  28-day rolling window over daily counts. Values are compared at the report's
  bin: a group's bin is the earliest bin among its eligible members with a
  usable value, ties broken by ingestion position. A value is usable when its
  precision fits the bin: year-only values only in whole-year bins (`1Y`, `2Y`,
  ...), all finer values everywhere; excluded values are counted like
  unparseable ones.
  Dated examples show each passage's original raw value.
- Timezone policy is wall-clock: ignore supplied offsets (including `Z`),
  matching the current multilingual `TRY_CAST(... AS TIMESTAMP)` behavior.
  State this in the report summary.
- A report with no usable values stops clearly.

Position:

- Positions are always present and unique. Bin them as described in section 4.

Categories (implemented):

- Resolve scalar metadata as text and JSON arrays as distinct nonempty scalar
  memberships. Do not interpret list-looking strings. Missing values and
  values without a usable scalar category are excluded and counted.
- A concept/group counts once in each category represented by members passing
  all filters; within a category it counts once. A reprint in two outlets is
  in both; neither is "first". Exact and near copies use this rule and the
  same fixed embedded occurrence. The summary states the counting unit
  (observations = group x category).
- Order categories by first appearance by position, then array order within a
  document. `--categories A,B,C` sets the complete display order and must list
  every category passing the filters exactly once; `--filter` selects subsets.
- Sample unique groups and include all their category memberships. Cluster
  each fixed vector once and reuse its label and vector in every membership.
  The sample cap and effective sample size count unique groups.
- Select the displayed top 10 frames once by unique-group support and reuse
  that selection for scores, plots, and cards; undisplayed frames form the
  score's other bucket. Frame-card sizes, shares, centroids, and general
  examples use unique groups; category bars and per-category centroid examples
  use one membership per group and category.
- The score is an association score: NMI over the category/sense table, with
  permutations of labels between whole groups that preserve category overlaps.
  Early/late and emergence diagnostics do not apply to unordered categories.
  Ranking needs two populated categories.
- Use per-category bars, unconnected labeled PCA centroids, and representative
  passages per category centroid. Show the assigned category and its source
  independently of the embedded passage's own metadata.
- Manual period comparisons remain limited to date axes and corpus order.

## 4. Analysis and presentation

Work in the `inventory` package and `cli.py`.

- Date analysis retains calendar bins (`--bins`, for example 3M or 2Y) and dated
  examples; smoothing becomes monthly instead of a 28-day rolling window.
- Position analysis uses a documented count of equal-width bins. Compute the
  edges once per report, before occurrence sampling, over the positions of all
  documents that pass the report filters, not over the included concepts'
  groups, so adding or removing a concept never shifts the bins. Use these same
  edges for every concept's counts, change scores, and position-bin plots/PCA
  paths. Default to 20 bins (`--bins 20`). Record the edges. Bins are not
  equal-count quantiles. Label the axis, scores, smoothing, endpoints, and PCA
  trajectories as corpus order.
- If fallback ingestion order mixes multiple `source_file` values, display a
  prominent warning in the report: file order can be arbitrary and is
  not evidence of chronology. Show the source-file count and recommend a date
  axis or reordering positions by a field.
- Refactor annual PCA/endpoint helpers to use analysis periods, so they can
  operate on calendar years or order bins without synthetic timestamps.
- Keep occurrence sampling, framing vectors, Leiden clustering, and change
  diagnostics unchanged apart from their resolved axis inputs.
- Manual period comparison (`analyze_manual_selection`, used by the Slovene
  demo) uses the same axis resolver. Position selections must not pass
  through datetime conversion.
- Distinguish a group's axis source from the embedded passage's source when they
  differ (decisions 3 and 4). Show both, the embedded passage's own axis value
  if present, and whether its own document passes the report filters. Disclose
  fixed-vector near-duplicate approximation.
- Fields shown with examples (outlet, URL, and so on) are explicit and
  repeatable, for example `--show-field '$.media_name'`; nothing is shown by
  default. No core query names a dataset field.
- The report's settings summary states the axis and how its dtype was
  detected, the bins, the filters, the excluded values (unparseable or missing
  dates with examples, year-only values in month or quarter reports, groups
  left without a usable value) with their counting units, and the timezone
  policy.

## 5. Existing workflows and database transition

- The multilingual pipeline is one user of the core (preparatory step 7): its
  preparation script (`scripts/prepare_kwmatch.py`) writes one Parquet file, and
  the run file `runs/kwmatch.toml` drives `tracecc run`, which calls the same
  code as `tracecc ingest`, `index`, `embed`, and `sense-report`. There is no
  multilingual adapter, and Make has no dataset-specific rules.
- The cleaner keeps its dataset rules: text normalization and dropping rows
  whose complete published and created dates differ by more than six calendar
  months. In the core change it also writes `canonical_date` (published, else
  created, as today); the run file sets `axis = "$.canonical_date:date"` for
  reports. Different rules mean
  re-running the cleaner and re-importing. The core has no date-quality rule.
- Run files, the Slovene demo, and documentation pass report settings (axis,
  filters, show fields) explicitly.
- No schema conversion. Existing databases are rebuilt from source with the new
  code, which re-embeds them. Porting a specific database, for example the
  global-warming one, is a one-off script for that database, outside the
  package and this plan.
- Import/update summaries report forgotten inputs, required regrouping, new
  inputs needing scans, and newly selected representatives without vectors.
  New imports use their actual input order, not reconstructed publication
  order; differently ordered imports give the same groups but can pick
  different representatives. To reproduce an older timestamp order, sort the
  input before ingestion.

## Verification

Focused tests should cover:

1. Ingestion with positions across batches and database reopening. Verify
   input-order assignment, position retention on upsert, and rejection of
   missing or duplicate IDs before writes, including duplicates across batches
   and files of one import while later imports may update them. Resumable
   imports: a crash mid-batch rolls back that batch only; resuming continues
   from the checkpoint without replaying committed rows; changed fingerprints
   or configuration refuse to resume, while a moved but unchanged file resumes;
   `--restart` deletes the incomplete record, clears its documents' `import_id`
   and starts a new import; replaying a complete import changes nothing. Partial
   imports: indexing between batches that add new IDs leaves earlier groups
   and representatives unchanged, while a batch updating an existing ID
   forgets and rescans it, and a later copy with an earlier date moves the
   group's report bin.
2. Native/nested metadata round trips without renamed keys.
3. Metadata-only upserts retain occurrence IDs and vectors. Editing a
   representative's body or title forgets its derived rows; the earliest
   remaining exact copy becomes representative, is scanned as new input, and its
   selected occurrences are embedded. An edited document whose new input matches
   an existing exact group joins it without scanning. Forgotten or added spans
   are regrouped before downstream use; a failed regroup leaves spans ungrouped
   and is retried. The append fast path equals a full regroup, an append that
   bridges two groups merges them without new embeddings, and shuffling the
   ingestion order gives the same groups. Ordinary report filters never change
   processing membership.
4. Date and position reports, including ties, missing and unparseable dates
   (excluded and listed), a corrected date re-imported under the same ID
   keeping vectors, date-times with fractional seconds and offsets, wall-clock
   timezone handling, year-only exclusions in month/quarter reports, year-month
   values, comparison at the bin with position tie-breaks, monthly smoothing,
   multilingual `canonical_date`, quoted JSON paths, equality filters, shared
   bins before sampling, and mixed-source order warnings. Without `--axis`,
   reports use position.
5. For unchanged corpus/rules/recipe, the same vectors, embedding
   representatives, and groups survive changes of report axis or report filters.
   Metadata never decides which text matches a concept. A filter excluding the
   embedded member still uses that vector and selects the axis source from
   passing members; near-duplicate approximation and both sources are shown.
   Without filters `embedding_passes_filters` is true. Without an axis the
   shown source is the first imported passing member; on a date axis it is the
   earliest-dated passing member. Category reports count a group once per
   represented category with provenance from its earliest passing member in
   that category; repeated array values and repeated copies within a category
   add no observations. Axes, filters, and category order never alter spans,
   groups, or vectors.
6. Exact and near duplicates remain physically present with their metadata. Both
   exact and near-duplicate groups embed only one selected occurrence per
   concept, and only representatives contribute to downstream analysis. Exact
   aliases expand to every copy without creating physical spans. Representative
   text edits forget its rows and rescan the next exact copy as new input.
   Concept-rule changes can choose new embedding representatives; ordinary
   report filters cannot. A database with a stored category restriction stops
   with "rerun tracecc index"; rerunning scans nothing and embedding encodes
   only the newly required representatives. Exact copies under different IDs
   retain separate metadata while contributing one group observation. Editing
   the last exact copy's text deletes its spans, context matches, scan state,
   and vectors, while retaining every source record. Repeat unchanged indexing
   afterward and assert zero regroup calls.
7. Order-mode plots and manual period selections contain no invented calendar
   dates.

Run the full test suite after integration. Use a small sPeriodika import as a
smoke check after the general refactor; building a full streaming sPeriodika
importer is a subsequent task. Do not add report performance optimizations or
global-warming-specific code in this refactor.

## Suggested implementation sequence

### Preparatory changes

These can be reviewed separately while the current workflow still works:

1. Build a shared test fixture before anything
   else changes. The fixture is a small corpus (a few dozen documents) covering
   exact copies with different metadata, near copies, source-ID updates, and
   varied corpus field names, used by tests in every later step. Do not record
   report outputs as a golden baseline: the core change alters representatives,
   dating, and binning by design, and clustering/scoring output is fragile to
   snapshot. Assert invariants that hold before and after the change instead:
   representatives are the earliest member, each group counts once,
   replaying an import is a no-op, an unchanged index run scans nothing, and a
   metadata-only update deletes no vectors. (A legacy snapshot was built for
   conversion tests; conversion is dropped, so the core change deletes it.)
2. Extract a DuckDB-native ingestion core,
   `ingest_batches(connection, import_spec, batches)`, following the ingestion
   decisions in section 1. CSV/Parquet/JSON loaders become small generators over
   DuckDB readers; the generic and multilingual paths both use the core. Remove
   pandas from ingestion. Require source IDs; drop the uncommitted optional-ID
   work rather than committing it. Positions do not exist yet, so checkpoints
   use per-source input rows. Preserve current timestamp behavior during this
   step.
3. Preserve raw source metadata in both ingestion paths. By default keep all
   unmapped columns under their original names; `--metadata-cols` remains an
   explicit selection. Read CSV as all-varchar so values are stored exactly as
   written; keep native types from Parquet/JSON. Keep raw date fields, including
   multilingual `published` and `uuid`. The legacy `timestamp` is still parsed
   as today, and invalid-date handling is unchanged until the core change; no
   rejects table or file is added for this temporary state. Narrow change
   detection in the same step, so richer metadata cannot wipe derived rows on
   re-ingestion: only a `body` or `title` change invalidates spans, scan state,
   and vectors (a title change is treated like a body change). Otherwise update
   the row in place, refresh the span timestamp copy and mark grouping dirty if
   the timestamp changed, and drop the resolved concept view.
4. Split `inventory.py` into a package along its existing seams: loading,
   clustering, community summaries, change scoring, geometry/plots, and HTML
   rendering. Pure move, no behavior change; callers and tests update imports.
   Time enters only loading, scoring, geometry/plots, and rendering, so the
   core change touches those modules only. Do not introduce analysis periods
   in this step.
5. Delete the Dash explorer (`explorer.py`, the explorer-only parts of
   `explorer_data.py`, and their tests). It is tied to daily timestamps and
   datetime brushing and would need a rewrite for axes anyway; a future UI
   should plug into the finished report data layer. Move
   `analyze_manual_selection`, which the Slovene demo uses, into the analysis
   package. The explorer remains available in git history.
6. Build the report data layer: gather every report query (from the inventory
   loading module, `explorer_data.py`, `cli.py`,
   `occurrence_pipeline.sample_occurrence_contexts`, and the Slovene demo) into
   one module. Queries take time from two inputs instead of reading
   `timestamp`: document coordinates (`document_id -> coordinate, precision,
   path`) and observations keyed by `(concept_id, group_id)` (renamed
   `near_duplicate_id` in the core change) carrying the
   embedding occurrence and the coordinate-source document (section 3). A
   minimal resolver supplies them from the legacy timestamp or a metadata path
   until section 3's policy replaces it.
   No compatibility shims: callers import the new module. Results must stay
   correct, not byte-identical. The missing-vector guard lives here, so every
   report refuses representatives without vectors instead of silently dropping
   them.

7. Make the generic commands the only pipeline entry points. Add
   `--title-col` to `tracecc ingest`, and add `tracecc index` and
   `tracecc embed` commands carrying over the multilingual runner's options
   (index workers, embedding devices and dtype,
   rebuild-embeddings, check-config). Make's multilingual targets call
   `tracecc ingest`, `index`, `embed`, and `sense-report` on the cleaned
   Parquet. Delete `src/tracecc/multilingual_corpus.py`,
   `scripts/run_multilingual_senses.py`, and the unused
   `scripts/clean_ml_polars_fast.py`. Replace the hard-coded `media_name`
   display field with `--show-field`. (The hard-coded `categories` key first
   became `--category-field` and was then removed: concepts come from text
   only, and metadata restrictions are report filters.)

Batch ingestion, raw metadata preservation, the inventory split, the report
data layer, and generic entry points are the first useful preparation steps.
Each preparatory change must leave the maintained pipeline working.

### Core changes

1. Storage and ingestion (no conversion; databases are rebuilt).
2. Date-independent indexing/grouping/embedding and non-destructive
   deduplication: indexing stops deleting exact duplicates and records
   `exact_duplicate_id` membership instead. Until then, the preparatory phase
   keeps today's deletion so the current pipeline works.
3. Shared report axis resolution (position and dates); `--ordering` renamed
   to `--axis`.
4. HTML analysis support for both axes.
5. Category axes (section 3), with per-category deduplication, and removal of
   the metadata category restriction from concept resolution.
6. Existing workflow updates, documentation, and integration verification.

Land these as one working integration or keep intermediate commits on a branch:
removing stored timestamps before report resolution is wired in would otherwise
break the maintained workflow.
