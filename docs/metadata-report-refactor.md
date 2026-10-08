# Corpus metadata and report-time interpretation

## Objective

Store corpus attributes under their original names in JSON. Require text and
a source document ID, but allow ingestion without a date. Interpret dates,
ordering values, and descriptive metadata when preparing a report. Report
optimization is outside this refactor.

## Agreed behavior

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
- The report ordering (corpus position, a date field, or later a category field)
  is an optional report setting. Use the stored database default when none is
  supplied: corpus position unless ingestion stored another default.
- Corpus order supports historical interpretation only when the source order is
  chronological. Never turn positions into artificial calendar dates.
- Existing title/body handling remains model input. A descriptive source title
  can also remain in metadata; it need not become an embedding title prefix.
- Ordinary metadata changes do not invalidate occurrence spans or stored
  vectors. Corpus edits are otherwise treated as "all bets off": when a
  representative's model input changes or it stops being eligible, its derived
  rows are forgotten and the next eligible exact copy, if any, is scanned and
  embedded as new input. Derived rows are never moved between documents.
- Never physically delete duplicate documents or their metadata. Record
  duplicate membership and select representatives; non-representatives are
  excluded from embedding and downstream analysis.
- Embed one selected occurrence per concept and duplicate group, for both exact
  and near duplicates. Near-duplicate members remain retained source records;
  their representative's vector describes the selected group context, not an
  independently computed vector for every member.

## Decisions about representatives, coordinates, and filters

For a fixed corpus, grouping recipe, and concept rules:

1. The embedding representative is the earliest matching occurrence by numeric
   ingestion position, then span offsets and occurrence ID, among sources
   eligible for processing. Resolve it before report axes and report filters.
   Changing an axis or a report filter never selects a different vector-bearing
   occurrence.
2. Report filters determine which concept-resolved source members are eligible.
   A group contributes one observation if it has an eligible member with a
   usable coordinate. Its coordinate is the earliest valid value among those
   members on the chosen axis; break ties by ingestion position, then span
   offsets and occurrence ID. Category orderings are the exception: a group
   counts once in each category with an eligible member (section 3).
3. Retain the vector-bearing source and coordinate-bearing source separately.
   When they differ, show both. Never present the embedded passage as if it came
   from the coordinate-bearing record. Show the passage's own metadata as well
   as the group's assigned coordinate, including when its source is outside a
   report filter.
4. Apply this policy to exact and near duplicates. For near duplicates this is
   an explicit approximation: eligible members determine inclusion and dating,
   while a fixed member represents the group's contextual geometry. A filtered
   report does not promise that its vector was computed from an eligible member.
   This follows the decision to analyze a near-duplicate group once, without
   independently embedding its members. State the policy in the report summary.
5. Corpus edits, regrouping, or concept-rule changes can change embedding
   representatives. Preserve existing occurrence vectors and encode newly
   selected representatives when needed. The missing-vector guard covers these
   cases, not ordinary report-axis or report-filter changes.

The current category restriction stays a concept-resolution rule, not an
ordinary report filter. Its configuration remains stored with the concept rules
and available to embedding. Restricting by category requires an explicit
category JSON path (for example `--category-field '$.categories'`); there is no
default key.
Keep exact membership and the current list validation. Changes to categories or
this configuration can change concept membership and embedding representatives;
they invalidate resolved views, retain compatible vectors, and may require
embedding newly selected representatives. Ordinary report filters are applied
after this resolution and have the semantics above.

For exact duplicates, evaluate categories on every processing-eligible member. A
physical occurrence on the representative qualifies for a concept if its text
matches the concept rules and at least one member passes that concept's category
restriction. Keep that physical occurrence as the vector-bearing occurrence,
even if the representative document's own categories do not qualify. Only
members that pass the category rule enter that concept's eligible source pool
for later report filters and coordinate selection. Several qualifying copies
still give one group observation.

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
  fingerprints, the loader configuration including eligibility policy and
  version, a status (`running`, `complete`, `failed`), and a checkpoint of
  source index and last committed input row. Each batch's validation, upsert,
  position assignment, and checkpoint commit in one transaction, so a crash
  loses at most the batch in progress. Rerunning resumes from the checkpoint
  when source contents (fingerprints, not file paths, so moved files still
  resume) and configuration match, and refuses when they differ. `--restart`
  deletes the incomplete import record and starts a new one; documents it
  already wrote stay, with `import_id` cleared until the new import reaches
  them. Re-running a complete import with byte-identical sources and the same
  configuration does nothing; any change in a file, including metadata, is a
  new import that updates rows in place. Completed import records are kept
  for this replay check; there is no `abandoned` status. Source IDs must be
  unique across the whole import, not just within a batch: each document
  records the import that last wrote it (`documents.import_id`), committed with
  its batch, and an ID already written by the current import is rejected with
  an error naming both sources. Later imports may update the ID as usual. With
  that rule a crashed batch rolls back completely and resuming never replays a
  committed row, so an older value can never overwrite a newer one within one
  import.
- Indexing, embedding, and reports may run during an incomplete import. They
  warn, and report summaries state that the import is incomplete. For batches
  that only add new IDs, under unchanged rules and processing policy, nothing
  computed on the partial import is invalidated: new rows have later
  positions, and scanning, exact-duplicate membership, near-duplicate
  grouping, and representative selection depend only on earlier positions.
  Indexing between batches only scans; grouping runs lazily before
  resolution, and for such appends it takes the fast path that classifies only
  the new spans (section 2). Three things can still change:
  - A batch that updates an existing ID (changed text, title, or
    eligibility) follows the forget-and-rescan rule in this section, which
    can remove a group anchor and requires regrouping.
  - A later exact copy's categories can make an earlier occurrence newly
    qualify for a concept, requiring an extra embedding; the missing-vector
    guard covers this.
  - Report coordinates can move earlier when a later-arriving copy carries
    an earlier date, since a group is dated by its earliest eligible member.
- Positions follow ingestion order, whatever the source chronology. Ingesting
  in an unusual order, for example newest chunks first, never moves existing
  representatives, but "earliest" then means first ingested: near-duplicate
  vectors may come from later reprints, groups can differ from a chronological
  build, and corpus-order reports follow the ingestion order. Date axes still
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
- Add internal `documents.processing_eligible` (default true) and an exclusion
  reason for configured preparation/ingestion policies. Retain ineligible rows
  and raw metadata, but exclude them from scanning, representative selection,
  near-duplicate grouping, concept resolution, and embedding. They cannot supply
  vectors or report coordinates. Record the policy/version in pipeline state and
  expose rejected records through a provenance/exclusion view.
- Re-evaluate processing policies on source updates. Forget-and-rescan is the
  only rule: when a representative's `body` or `title` changes, or it becomes
  ineligible, delete its spans, context matches, scanned-document state, and
  their vectors. Recompute exact membership; the earliest remaining eligible
  copy becomes the representative and is scanned as new input against all
  indexed patterns, and its selected representatives are embedded. An edited
  document is scanned as new text unless its new input matches an existing exact
  group, in which case it simply joins it as a member. Affected spans become
  ungrouped and are regrouped before downstream use (section 2). Source
  documents and metadata are always retained. This deliberately accepts re-
  encoding a few occurrences on these uncommon events instead of moving derived
  rows between documents.
- Ordinary metadata edits with unchanged processing eligibility keep scans and
  groups intact, apart from concept-resolution effects, and invalidate resolved
  report views. Reimporting the same IDs updates those records in place.

## 2. Indexing, grouping, and embeddings

Work in `occurrences.py`, `dedup.py`, `resolution.py`, and
`occurrence_pipeline.py`.

- Remove timestamps from scan batches, dedup records, token-window tables, and
  embedding preparation. Embedding inputs and recipes must not include report
  time settings.
- Use ingestion position, span offsets, and occurrence ID for deterministic
  grouping and model-context representative selection. Grouping is deterministic
  for a fixed ingestion order, not invariant to a different order: the current
  matcher compares against earlier group anchors and does not chain matches.
- Replace destructive document deduplication with persistent exact-duplicate
  membership. Retain every document row, its text, ID, position, and raw
  metadata. No separate archive of deleted source records is needed.
- Store exact-duplicate membership in `documents.exact_duplicate_id`, always
  set. The exact key remains `(title, body)`, matching the current model-input
  grouping. Within an exact group with eligible members, the earliest eligible
  document by ingestion position is the representative and every member,
  including the representative itself, stores its document ID. A group whose
  members are all ineligible is labelled with its earliest member and owns no
  scan rows. The representative test is
  `exact_duplicate_id = document_id AND processing_eligible`; scan selection,
  grouping, resolution, and embedding use it. Only eligible representatives
  own physical scan rows, so occurrence queries have no dormant-row branch.
- The two duplicate levels have parallel names and conventions. Both are
  always-set group labels equal to the first member's ID:
  `documents.exact_duplicate_id` for identical documents and
  `occurrence_spans.near_duplicate_id` (renamed from today's `group_id`) for
  near-duplicate matches of one passage. `near_duplicate_id` is a group label,
  not a pointer to the embedded representative, which is chosen per concept.
- Keep global scan-pattern coverage over eligible representatives. Scan new
  eligible inputs against all indexed patterns, and scan already-scanned inputs
  for newly added patterns before recording completed coverage. Ineligible
  inputs have no `scanned_documents` entry; re-eligibility therefore follows the
  normal new-input path without a per-document pattern ledger.
- Scan an exact-duplicate group's model input once: only eligible
  representatives own physical `occurrence_spans` and `context_matches` rows,
  and resolution expands them to the group's retained member documents
  (identical text gives identical offsets; expanded records are views, not new
  spans). Members' metadata decides concept eligibility, report filters, and
  coordinates. Category eligibility is an any-member test per concept, never
  restricted to the representative's own metadata; keep the qualifying member
  identities for filtering and dating.
- Group the resulting occurrences with the near-duplicate context matcher and
  embed one selected occurrence per concept and duplicate group, exact or near.
  Non-representatives add no observations to clustering, PCA, counts, or change
  scores, but their rows and provenance are kept. As in the decisions section,
  the embedded occurrence is fixed before report settings apply; report filters
  only select eligible members and the coordinate supplier, groups with no
  eligible member are excluded, and the passage is never presented as coming
  from the coordinate's record.
- Corpus edits and eligibility changes follow the forget-and-rescan rule in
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
  - Compute each span's signatures once, when it is first grouped, and store
    them for every span, not only anchors (48 bytes per span, about 50 MB per
    million). Recompute only when the input changes: a text or title edit
    forgets the document's spans and the rescanned spans get new signatures
    (rare), and a dedup recipe change recomputes all of them. A signature
    depends only on its own document's text, so an edit never affects other
    documents' signatures.
  - Load text only for the fuzzy check, and only for the candidate pairs the
    signatures shortlist, instead of re-reading every document.
  - An append fast path. When every ungrouped span comes after every grouped
    span in ingestion order (imports that only add new IDs), classify only the
    new spans against the stored group anchors. Matching only looks backward,
    so the result equals a full regroup; test that equality.
  - Full regroups only after edits, removals, or recipe changes. They run over
    stored signatures; only spans without one (newly scanned) need computing,
    which can run in parallel.
  - A benchmark on a synthetic or real corpus of at least a million spans,
    with targets of seconds to a minute for appends and a few minutes per
    million spans for a full regroup. Also measure concept resolution on real
    data including the most-copied texts (boilerplate repeated thousands of
    times), since expanding matches to all exact copies multiplies rows.
- Retain the missing-vector guard for changes to corpus, grouping, or concept
  resolution that require a new model-context representative. Preserve
  compatible vectors for retained eligible inputs; encode newly required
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

- One report setting, `--ordering PATH[:type]`, chooses the report's axis:
  - No `--ordering`: the database default (below).
  - `--ordering '$.published'`: the kind is detected from the values. If most
    non-empty values parse as dates, it is a date ordering (bare years such as
    `2019` are year-precision dates); otherwise it is a category ordering
    (numeric categories sort as numbers). The summary states the detected kind
    and why, for example "date: 97% of values parsed".
  - `:date` or `:category` forces the kind, for example
    `--ordering '$.issue:category'`. Split at the last `:` outside quotes, so
    `$."a:b"` still works.
  - `position` names corpus order (ingestion position) explicitly.
  Category orderings are designed now and implemented as a later step (see
  below). There is no separate order-field option and no fallback lists of
  paths. A custom sequence (issue number, curated order) is handled by the
  later maintenance command that reorders positions by a field, after which
  `position` follows it.
- Without `--ordering`, read the database's stored default from pipeline state:
  `position` unless `tracecc ingest --default-ordering PATH[:type]` stored a
  different default.
  An explicit option overrides the default without changing it. Record the
  effective ordering and its source (option or database default) in the report
  summary. Never infer defaults from available metadata keys.
- When a date needs extra rules (for example multilingual "published, else
  created"), the dataset's preparation step computes one value before ingestion
  and stores it as a column, for example `canonical_date`. Changing those rules
  means re-importing with corrected metadata; there are no report-time presets.
- Use DuckDB JSONPath quoting for literal field names: `$."pub.date"` for a key
  containing a dot and `$."publication date"` for one containing spaces. Quote
  the whole argument in shell commands, for example `--ordering
  '$."pub.date"'`. Pass paths as query parameters, not interpolated SQL.
- Report filters stay minimal: repeatable `--filter 'PATH=V1,V2'`, equality
  only, several values within one filter are OR-ed, different filters are
  AND-ed. Filters use the any-member semantics above. A richer filter language,
  possibly as an API, can come later if needed.
- Do parsing in bulk, in DuckDB SQL or Polars once metadata is pulled; never per
  row in Python.

Resolve the ordering in two layers. Values are parsed per source document
(`document_id -> value, precision, raw value`), because that is where metadata
lives. Observations are then resolved per `(concept_id, near_duplicate_id)`:
category eligibility differs by concept, so the same physical occurrence can
represent two concepts with different coordinates (identical copies dated 1900
with category A and 1910 with category B give A 1900 and B 1910). The temporary
report table is keyed by `(concept_id, near_duplicate_id)` and records the
ordering kind, bin, display label, `embedding_occurrence_id`,
`coordinate_document_id`, and provenance for both sources. Also expose retained
members through a group-members view. This is ordinary preparation, with no new
caching or performance machinery.

Dates:

- Parse as best we can: date-times (including fractional seconds), full dates,
  year-month values (`1923-05`), and year-only values (`1923`), keeping their
  precision. Never fill an unknown day, month, or clock time.
- Documents whose value is missing or cannot be parsed are left out of the
  report and listed separately in the summary (counts and examples). They can be
  fixed later by re-importing the same document ID with corrected metadata; a
  metadata edit keeps spans and vectors.
- The finest bin is a month. Bins are month, quarter, or year, and smoothing
  is monthly instead of the earlier 28-day rolling window over daily counts.
  Values are compared at the report's bin: a group's bin is the earliest bin
  among its eligible members with a usable value, ties broken by ingestion
  position. Year-only values are usable only in year reports; in month and
  quarter reports they are excluded and counted like unparseable values.
  Dated examples show each passage's original raw value.
- Timezone policy is wall-clock: ignore supplied offsets (including `Z`),
  matching the current multilingual `TRY_CAST(... AS TIMESTAMP)` behavior.
  State this in the report summary.
- A report with no usable values stops clearly.

Position:

- Positions are always present and unique. Bin them as described in section 4.

Categories (later step):

- A group counts once in each category where it has an eligible member, the
  same any-member rule as filters; within a category it counts once. A
  reprint in two outlets is in both; neither is "first".
- Category order is an explicit `--categories A,B,C` list or, by default, the
  order of first appearance by position.
- Change scores compare bins and work unchanged. Rolling plots become
  per-category bars, and per-year geometry becomes per-bin geometry.
- The rest of this refactor names things "ordering" and "bins" rather than
  "time" and "timeline", so adding categories needs no renaming later.

## 4. Analysis and presentation

Work in the `inventory` package and `cli.py`.

- Date analysis retains calendar bins (month, quarter, year) and dated
  examples; smoothing becomes monthly instead of a 28-day rolling window.
- Position analysis uses a documented count of equal-width bins. Compute the
  edges once per report, before occurrence sampling, over the positions of all
  processing-eligible documents that pass the report filters, not over the
  included concepts' groups, so adding or removing a concept never shifts the
  bins. Use these same edges for every concept's counts, change scores, and
  position-bin plots/PCA paths. Default to 20 bins and expose that count as a
  report setting. Record the edges. Bins are not equal-count quantiles. Label
  the axis, scores, smoothing, endpoints, and PCA trajectories as corpus
  order.
- If fallback ingestion order mixes multiple `source_file` values, display a
  prominent warning in the report: file order can be arbitrary and is
  not evidence of chronology. Show the source-file count and recommend a date
  ordering or reordering positions by a field.
- Refactor annual PCA/endpoint helpers to use analysis periods, so they can
  operate on calendar years or order bins without synthetic timestamps.
- Keep occurrence sampling, framing vectors, Leiden clustering, and change
  diagnostics unchanged apart from their resolved coordinate inputs.
- Manual period comparison (`analyze_manual_selection`, used by the Slovene
  demo) uses the same ordering resolver. Position selections must not pass
  through datetime conversion.
- Distinguish a group's assigned analysis coordinate from the actual provenance
  of displayed passages when they differ. Show both sources, the representative
  passage's own date/order metadata if present, and whether that passage's
  member satisfies the report filter. Disclose fixed-vector near-duplicate
  approximation.
- Fields shown with examples (outlet, URL, and so on) are explicit and
  repeatable, for example `--show-field '$.media_name'`; nothing is shown by
  default. No core query names a dataset field.
- The report's settings summary states the ordering and how its kind was
  detected, the bins, the filters, the excluded values (unparseable or missing
  dates with examples, year-only values in month or quarter reports, groups
  left without a usable value) with their counting units, and the timezone
  policy.

## 5. Existing workflows and database transition

- The multilingual pipeline is one user of the core (preparatory step 7): its
  cleaner (`scripts/clean_ml_duckdb_fast.py`) prepares one Parquet file, and
  Make runs the generic `tracecc ingest`, `index`, `embed`, and
  `sense-report` commands on it. There is no multilingual adapter or runner.
- The cleaner keeps its dataset rules: text normalization and dropping rows
  whose complete published and created dates differ by more than six calendar
  months. In the core change it also writes `canonical_date` (published, else
  created, as today); Make ingests with
  `--default-ordering '$.canonical_date:date'`. Different rules mean
  re-running the cleaner and re-importing. The core has no date-quality rule.
- Update Make targets, the Slovene demo, and documentation to pass report
  settings (ordering, category field, show fields) explicitly.
- No schema conversion. Existing databases are rebuilt from source with the new
  code, which re-embeds them. Porting a specific database, for example the
  global-warming one, is a one-off script for that database, outside the
  package and this plan.
- Import/update summaries report forgotten inputs, required regrouping, new
  inputs needing scans, and newly selected representatives without vectors.
  New imports use their actual input order, not reconstructed publication
  order; differently ordered imports can produce different groups. To
  reproduce an older timestamp order, sort the input before ingestion.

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
   group's report coordinate.
2. Native/nested metadata round trips without renamed keys.
3. Metadata-only upserts retain occurrence IDs and vectors. Editing a
   representative's body or title forgets its derived rows; the earliest
   remaining eligible exact copy becomes representative, is scanned as new
   input, and its selected occurrences are embedded. An edited document whose
   new input matches an existing exact group joins it without scanning.
   Forgotten or added spans are regrouped before downstream use; a failed
   regroup leaves spans ungrouped and is retried. The append fast path equals
   a full regroup. Source-policy eligibility changes follow
   the same rule; ordinary report filters never change processing membership.
4. Date and position reports, including ties, missing and unparseable dates
   (excluded and listed), a corrected date re-imported under the same ID
   keeping vectors, date-times with fractional seconds and offsets, wall-clock
   timezone handling, year-only exclusions in month/quarter reports, year-month
   values, comparison at the bin with position tie-breaks, monthly smoothing,
   multilingual `canonical_date`, quoted JSON paths, equality filters, shared
   bins before sampling, and mixed-source order warnings. Verify the stored
   ordering default (position, or the one set at ingestion), and explicit
   `--ordering` overrides without mutating it.
5. For unchanged corpus/rules/recipe, the same vectors, embedding
   representatives, and groups survive changes of report axis or report filters.
   Observations are per concept: identical copies with different categories
   and dates give each concept its own coordinate from the same occurrence.
   A filter excluding the embedded member still uses that vector and selects its
   coordinate from eligible members; near-duplicate approximation and both
   sources are shown.
6. Exact and near duplicates remain physically present with their metadata. Both
   exact and near-duplicate groups embed only one selected occurrence per
   concept, and only representatives contribute to downstream analysis. Exact
   aliases expand for source eligibility without creating physical spans.
   Category eligibility carried only by an exact-copy member still resolves the
   concept to the representative's physical occurrence and vector; that member
   enters the eligible coordinate pool, while category-ineligible members do
   not. Representative text edits forget its rows and rescan the next eligible
   copy as new input. Category-rule changes can choose new embedding
   representatives; ordinary report filters cannot. Exact copies under different
   IDs retain separate metadata while contributing one group observation.
   Include an otherwise matching ineligible record at the earliest position,
   proving it cannot become a group anchor or supply vectors. Making the last
   eligible exact copy ineligible deletes its spans, context matches, scan
   state, and vectors, while retaining every source record. Repeat unchanged
   indexing afterward and assert zero regroup calls. Add a pattern while the
   input is ineligible, then re-enable a copy: normal scanning must find every
   current pattern, including the new one, and selected missing vectors must be
   encoded. An eligibility change on a representative with an eligible copy
   remaining forgets its rows and rescans that copy.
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
   representatives are the earliest eligible member, each group counts once,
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
   (index workers, category restriction, embedding devices and dtype,
   rebuild-embeddings, check-config). Make's multilingual targets call
   `tracecc ingest`, `index`, `embed`, and `sense-report` on the cleaned
   Parquet. Delete `src/tracecc/multilingual_corpus.py`,
   `scripts/run_multilingual_senses.py`, and the unused
   `scripts/clean_ml_polars_fast.py`. Replace the hard-coded `categories`
   key and `media_name` display field with explicit options
   (`--category-field`, `--show-field`).
 Batch ingestion, raw metadata preservation, the inventory split, the report
data layer, and generic entry points are the first useful preparation steps.
Each preparatory change must leave the maintained pipeline working.

### Core changes

1. Storage and ingestion (no conversion; databases are rebuilt).
2. Date-independent indexing/grouping/embedding and non-destructive
   deduplication: indexing stops deleting exact duplicates and records
   `exact_duplicate_id` membership instead. Until then, the preparatory phase
   keeps today's deletion so the current pipeline works.
3. Shared report ordering resolution (position and dates).
4. HTML analysis support for both orderings.
5. Later: category orderings (section 3).
6. Existing workflow updates, documentation, and integration verification.

Land these as one working integration or keep intermediate commits on a branch:
removing stored timestamps before report resolution is wired in would otherwise
break the maintained workflow.
