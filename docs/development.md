# Development

[Semantic Usage Drift](../README.md)

## Python architecture

The maintained Python code is organized around this data flow:

```text
CSV/Parquet documents
  -> OCR and Unicode cleanup
  -> DuckDB document storage
  -> target-rule occurrence indexing
  -> OCR-aware occurrence deduplication
  -> contextual target-span embeddings of canonical occurrences
  -> Leiden sense clustering and temporal-change reports
```

The core package lives under `src/tracecc`:

- `clean.py` and `text.py` normalize scraped text and remove likely OCR artifacts
  while preserving the source offsets needed to locate target spans.
- `db.py` and `ingest.py` manage the DuckDB schema and CSV, Parquet and JSON
  ingestion. The database stores document titles and bodies separately, concept-free
  occurrence spans with body-relative offsets, context-deny matches, occurrence
  embeddings, pipeline state and a record of each import. Concepts are not stored;
  they are resolved from rules when needed. Every source column except the ID and
  text is kept as JSON metadata under its original name (CSV values as written, Parquet
  and JSON values with their types) unless `--metadata-cols` selects columns.
  Re-ingesting a changed body or title drops that document's spans and vectors so
  it is rescanned; metadata changes, dates included, keep everything.
- Ingestion runs in DuckDB. Corpus adapters are generators of staged batches;
  `ingest_batches` validates and upserts each batch and advances the import's
  checkpoint in one transaction. An interrupted import resumes from its last
  committed batch when rerun with files of the same content (paths may change) and
  settings, and is refused for other inputs until restarted; a restart discards
  the unfinished import record but keeps the documents it wrote. Replaying a
  complete import of byte-identical files does nothing. Source
  document IDs are required and must be unique across an import; later imports
  may update them. Indexing, embedding and reports warn while the latest import
  is incomplete.
- `rules.py` parses target rules. `occurrences.py` indexes every span that any
  allow pattern matches, once and without a concept, plus the matches of context
  denies; it tracks changes per pattern. `resolution.py` resolves concepts from
  rules at report time. `matcher.py` resolves a single document directly with the
  same rule semantics. `indexing.py` is the shared indexing workflow and
  `target_rules.py` re-exports the public API for existing callers. `lexical.py`
  provides optional language lemmatization. Only article bodies create
  occurrences. Nothing is deleted: documents with the same title and body form
  an exact-duplicate group (`documents.exact_duplicate_id`, the earliest member
  by position), only its representative is scanned, and resolution expands its
  occurrences to every member, whose metadata decides categories and dates.
- `embeddings.py` tokenizes each complete article body once, then derives
  overlapping windows of at most 128 model tokens with an approximately 64-token
  stride adjusted to whitespace-word boundaries. Windows without a target are
  discarded. Each occurrence uses the retained window that puts its target closest
  to the model-input center, and every selected window is encoded only once even
  when it contains several targets. To give boundary targets useful
  context, up to 32 title tokens are prepended to the opening boundary window
  and appended to the final partial body window; titles remain context only. The
  final-layer subtokens overlapping each target are averaged and L2-normalized.
- `occurrence_pipeline.py` coordinates embedding batches, including multi-GPU
  workers and staging-table validation before atomically publishing vectors. It
  embeds only concept representatives that do not have a vector yet.
  Occurrence indexing orchestration lives in `indexing.py`.
- `dedup.py` groups occurrences whose surrounding text is a near duplicate,
  whatever word they match, using a temporary MinHash sidecar verified with
  RapidFuzz. A group is identified by its oldest member.
- Reports call the clusters usages: ways a concept is used, found from the
  contexts of all its words with each word's and each spelling rule's average removed, so they are
  not dictionary senses of single words. The code still calls them senses.
- The `inventory` package builds sense inventories over the report's bins: `loading`
  queries vectors and contexts, `clustering`, `communities`, `scoring`,
  `mix`, `frequency` and `drift` hold the steps below, `rendering` writes the HTML, `model` holds the
  shared data classes and constants, and `binned` assembles a concept's
  inventory. Leiden is igraph's CPM implementation. Each report is one
  self-contained HTML file with an overview tab (settings, the ranked concepts
  and the rules for all concepts) and one tab per concept, linked as
  `report.html#concept`. The overview also explains how each chart and list is
  found ("How to read this report", `report_methods`); the concept tabs keep a
  one-line caption per chart with a "How?" link there. A concept's tab opens with its rules as written in the
  rules file, each with the comment above it and, for allow rules, the sampled
  occurrences it admits (`report_rules`); rules stored at indexing time have no
  comments. A row of usage checkboxes per concept shows or hides
  a usage in the charts, passages and usage list. The report embeds the chart
  data and draws every chart in the browser with d3 (vendored in
  `src/tracecc/report_assets` with `report.js`, ISC licence, inlined so reports
  work offline); the usage-mix chart rescales the shares to the usages shown.
  It prepares framing vectors by removing each concept word's average and then
  each rule's within its word (in part for small groups) and applying partial
  PCA whitening, constructs an unweighted reciprocal nearest-neighbor graph, and
  runs Leiden with a CPM resolution of 0.4 times the graph's edge density
  (`report.resolution`), so that the resolution means the same for every sample
  size and k. `scripts/cluster_sensitivity.py --relative` measures how the
  usages, their reproducibility across seeds and the change points respond to
  it; 0.4 is the highest value at which every concept of the poverty and
  global-warming runs kept at least 82% of its occurrences in usages that recur
  across seeds. It stabilizes Leiden with edge consensus:
  edges are reweighted by the squared fraction of initial runs that place their
  endpoints together, followed by a multi-run medoid partition. Independent,
  fully converged Leiden seeds run in parallel worker processes. It then computes
  Leiden microcommunity centroids and merges them by exact cosine average-linkage,
  stopping before a merge would combine two
  supported Leiden cores. Remaining fragments attach to the closest supported
  group by average centroid distance, and
  deterministic ordering makes the result independent of Leiden's numeric labels.
  It then selects representative contexts and measures how strongly the resulting
  usage distribution depends on the report's bins (calendar or corpus-order). Ranking
  uses a reliability-gated, permutation-corrected normalized mutual-information
  score, with additional emergence and early-versus-late diagnostics. Change-type
  labels require a diagnostic at least two null standard deviations above its
  mean. If null variance is zero (including `--null-permutations 0`), they instead
  require an excess greater than 0.01 and describe effect size rather than
  statistical significance.
- `axis.py` interprets corpus metadata for a report: it parses the axis
  and filters, resolves the axis field's metadata dtype (date or category), and
  gives every document passing the filters its axis value and bin (calendar
  bins of whole months or years, one bin per category, or equal-width position
  bins in corpus order when there is no axis).
- `report_data.py` holds every query reports read occurrences through. It
  prepares one observation per concept and near-duplicate group (the
  vector-bearing representative plus the member that supplies the group's bin),
  exposes all members in `report_group_members`, and stops when a
  representative has no vector instead of silently leaving it out.
- `inventory/manual.py` compares balanced samples from two selected periods.
- `pipeline_state.py` records stable hashes of input and model configuration so a
  run can report whether an indexing or embedding stage is current.
- `cli.py` provides the installed `tracecc` commands, the only pipeline entry
  points: `ingest`, `index`, `embed`, `sense-report` and `run`. Each command
  body is a plain function (`ingest_files`, `index_database`, `embed_database`,
  `write_sense_report`) that `run` shares. The core assumes only a
  document ID and text, plus an optional title; every other field (dates,
  categories, displayed metadata) is named by the caller.
- `runfile.py` reads and validates TOML run files and runs their steps for
  `tracecc run`.

Supporting Python programs under `scripts/` prepare datasets
(`prepare_kwmatch.py`, the high-throughput DuckDB keyword-match cleaner, and
`prepare_speriodika.py`) and provide cleaning audits and output comparisons.

## Development checks

From the repository root, install the development dependencies with `uv sync --locked` and activate the environment with `source .venv/bin/activate`.

```bash
ruff check .
pytest
pyrefly check
```

Pyrefly currently covers the clean core modules listed under `[tool.pyrefly]` in
`pyproject.toml`. Expand that list module by module as the remaining DuckDB,
pandas, and Torch boundary types are tightened.

The project deliberately favors focused integrity tests over production-scale
operational machinery. In particular, tests cover re-ingestion invalidation,
target-rule reconciliation, embedding deduplication, and atomic embedding rebuild
failure.
