# TRACE contextual-sense analysis

TRACE is a research pipeline for examining how the contextual senses of selected
terms vary over time. The maintained workflow is multilingual and occurrence
oriented:

1. clean source documents;
2. ingest timestamped documents into DuckDB;
3. resolve ordered target rules into exact source-text occurrences;
4. embed each target span in context;
5. optionally suppress near-duplicate occurrence embeddings; and
6. cluster occurrences and render a whole-timeline HTML sense report.

The older social-services, PELT segmentation, prototype-sketch, AUC, and heatmap
workflow has been removed.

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
- `db.py` and `ingest.py` manage the DuckDB schema and CSV/Parquet ingestion.
  The database stores document titles and bodies separately, canonical concepts,
  body-relative occurrence offsets, occurrence embeddings, and pipeline
  configuration hashes. Re-ingesting changed text or timestamps invalidates the
  affected derived rows.
- `rules.py` parses target rules and computes semantic hashes per concept.
  `matcher.py` compiles one ordered matcher for surface, lemma, case-sensitive,
  multiword, glob, span-deny, and document-deny rules. `indexing.py` manages workers,
  database transactions and incremental updates. `target_rules.py` re-exports the
  public API for existing callers. Concept IDs use the legacy `lemmas` table through
  `vocabulary.py`; `lexical.py` provides optional language lemmatization.
  Only article bodies create occurrences. The multilingual pipeline removes exact
  duplicate articles in an explicit step before calling the occurrence indexer;
  the indexer itself never deletes documents.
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
  workers and staging-table validation before atomically replacing live embeddings.
  Occurrence indexing orchestration lives in `indexing.py`.
- `dedup.py` builds a temporary per-concept MinHash sidecar, verifies candidates
  with RapidFuzz, and assigns duplicate occurrences to the oldest canonical row
  before any embeddings are produced.
- `inventory.py` prepares framing vectors by removing frequent target-form
  centroids and applying partial PCA whitening, constructs an unweighted
  reciprocal nearest-neighbor graph, and stabilizes Leiden with edge consensus:
  edges are reweighted by the squared fraction of initial runs that place their
  endpoints together, followed by a multi-run medoid partition. Independent,
  fully converged Leiden seeds run in parallel worker processes. It then computes
  Leiden microcommunity centroids and merges them by exact cosine average-linkage,
  stopping before a merge would combine two
  supported Leiden cores. Remaining fragments attach to the closest supported
  group by average centroid distance, and
  deterministic ordering makes the result independent of Leiden's numeric labels.
  It then selects representative contexts and measures how strongly the resulting
  sense distribution depends on calendar time. Ranking
  uses a reliability-gated, permutation-corrected normalized mutual-information
  score, with additional emergence and early-versus-late diagnostics. Change-type
  labels require a diagnostic at least two null standard deviations above its
  mean. If null variance is zero (including `--null-permutations 0`), they instead
  require an excess greater than 0.01 and describe effect size rather than
  statistical significance.
- `explorer_data.py` implements balanced baseline/current period comparisons, and
  `explorer.py` presents them through the standalone Dash application.
- `pipeline_state.py` records stable hashes of input and model configuration so a
  run can report whether an indexing or embedding stage is current.
- `cli.py` provides the installed `tracecc` commands. Full multilingual indexing
  and embedding orchestration lives in `scripts/run_multilingual_senses.py`, not
  in a single general CLI command.

Supporting Python programs under `scripts/` provide high-throughput DuckDB and
Polars cleaners, cleaning audits, and output comparisons. The
`slovene-demo/trace_word_usage_report.py` program fuzzy-matches inflected forms in
the 1997/2018 Slovene word-usage dataset, runs the same occurrence pipeline, and
writes an HTML comparison report.

## Setup

TRACE requires Python 3.12 or newer. Install the project and its dependencies with
your preferred Python environment manager. For example, in a dedicated virtual
environment:

```bash
python -m pip install -e .
```

The checked-in model directory contains configuration and tokenizer files only.
Model weights (`*.safetensors`) are intentionally excluded from Git. Place the
weights for the configured model under
`model/focus-v3-pyramid-06-08-s16-nopsl/`, or pass another local model path to
the runner.

## Multilingual workflow

The Make workflow expects source shards named `data/ml-kw-match-*.csv` and target
rules in `data/ml_kw_targets.txt`.

```bash
make ml-cleaned  # combine and clean source shards
make ml-index    # ingest documents and resolve target occurrences
make ml-embed    # produce contextual occurrence embeddings
make ml-report   # write the HTML sense report
make ml-run      # run all of the above
```

Important defaults can be overridden on the command line or in `.config.mk`:

```make
ML_MODEL = /path/to/local/model
ML_INDEX_WORKERS = 1
ML_RESTRICT_TO_CATEGORIES = 0
ML_EMBEDDING_DEVICES = 0,1
ML_BATCH_SIZE = 512
ML_SENSE_MAX_SAMPLE = 50000
ML_SENSE_RANKING_BIN = quarter
```

Indexing defaults to one worker and runs in the main process. This avoids sending
every document body to a process pool. If indexing is still a bottleneck, compare
two to four workers on your corpus before increasing `ML_INDEX_WORKERS` further.

Category filtering is disabled by default, so concept IDs need not match dataset
labels. Enable it with `ML_RESTRICT_TO_CATEGORIES=1` or the runner's
`--restrict-to-categories` option. Categories must be a list of strings (native, JSON,
or a Python list literal such as `['zda']`); labels match concept IDs exactly.
Missing, empty, or unmatched lists select no concepts. Malformed values raise an
error. Changing this option triggers occurrence re-indexing.

Generated state defaults to:

- cleaned corpus: `data/ml-kw-match.duckdb-fast.cleaned.parquet`
- database: `data/ml_keyword_senses.duckdb`
- report: `reports/ml_keyword_senses/sense_report.html`

The Python runner exposes the indexing and embedding stages directly:

```bash
python scripts/run_multilingual_senses.py --no-embedding
python scripts/run_multilingual_senses.py --embedding-only --embedding-devices 0,1
```

Ordinary runs preserve the database and reconcile changes. Use `--rebuild-db`
only when you explicitly want to delete and reconstruct the complete database.
Embedding runs reuse existing vectors when the model and context-window settings
are unchanged, and encode only missing or incompatible canonical occurrences.
Changing the GPU list or switching between one and multiple GPUs preserves cached
vectors, including caches written before device selection was excluded.
Changing the embedding settings rebuilds all vectors. Use `--rebuild-embeddings` to
refresh everything explicitly, for example after replacing model weights at the
same path. Updates are prepared and
validated in a staging table before they are published atomically. The first run
with the new matcher/cache state performs a rebuild to establish those states.

## Target rules

Rules are evaluated in order; the last matching rule wins. A file commonly starts
with `-*` to deny everything and then opts selected forms in:

```text
-*
+USA:concept=united_states,case=sensitive
+United States:concept=united_states
+val:concept=wave,match=lemma
-New Wave:concept=wave
-Nikola Tesla:concept=tesla,scope=document
```

Each rule has the form
`<+|-><target>[:concept=<id>,match=<surface|lemma>,case=<insensitive|sensitive>,scope=<span|document>]`.
Rules can include files; see the comments and multilingual examples in
`data/ml_kw_targets.txt`.

Ending lists in braces list several forms of a word on one line. They expand
when the file is loaded into one literal rule per form, in place and with the
line's options:

```text
+tesl{a,e,i,o,u,om}:concept=tesla
+SAD{,-u,-a,-om}:concept=zda,case=sensitive
```

An empty option stands for the bare stem, so `SAD{,-u}` expands to `SAD` and
`SAD-u`. Several lists on one line expand to every combination; a line that
expands to more than 100 targets warns, and more than 10,000 is an error.
Converting explicit forms to ending lists does not change rule hashes, so it does
not trigger re-indexing or re-embedding.

Wildcards match within words: `*` matches zero or more letters or digits and `?`
exactly one. Neither crosses a space or a hyphen, and they may appear in any word
of a phrase:

```text
+tesl*:concept=tesla                          # Tesla, Tesle, Teslom, teslametri, ...
-teslin*:concept=tesla                        # but not the possessive adjective
+nikol? tesl?:concept=nikola_tesla            # Nikola Tesla, Nikole Tesle, ...
```

A word consisting only of `*` matches at least one character. Wildcard rules keep
the last-matching-rule-wins order, so forms can be layered as above. A target that
starts with a wildcard (`*esla`) works but warns: it cannot skip ahead to candidate
letters, and in a benchmark one such rule added about 70% to matching time.
Character classes `[...]` are not supported and are rejected instead of being
matched as literal text. Prefix `\` to match `\ { } , ? [ ] *` literally, for
example `+what\?`. In open-vocabulary rules such as `+*:match=lemma`, and in
concept-less denies, wildcards are matched against whole tokens.

Nested variants of the same concept count as one occurrence: `United States of
America` takes precedence over `United States` inside that phrase. Standalone
shorter variants and overlapping matches for different concepts are retained.

New and changed documents are marked for occurrence indexing during ingestion.
Their complete occurrence sets are extracted and classified in one transaction.
Reconciliation reuses an existing `occurrence_row_id` when concept, document and
span are unchanged, and assigns a new ID otherwise. Ingestion clears occurrences
and vectors for changed documents, so their updated contexts are embedded again.
Each affected concept is deduplicated before commit.
Rule hashes ignore comments, file paths and absolute positions of other concepts'
rules. Editing Tesla's rules reprocesses Tesla across the corpus and retains NATO's
occurrence IDs and vectors. Unchanged Tesla spans also retain their IDs and vectors
when they remain canonical. New or changed documents are searched for all concepts.
Removed or newly duplicate rows lose their embeddings. Global denies affect every
concept; changing language or category restriction rebuilds the index. Open
vocabulary allows such as `+*:match=lemma` use a full rebuild when their rules
change because the emitted concept list is not known in advance.

Surface rules keep their compiled regex searches when lemma/glob rules are added or
when a language is set. The matcher shares one lazy normalization per document and
retains ordered allow/deny behaviour, including a later allow overriding a deny.

For the standard document-deduplication and indexing workflow, use the shared
entry point used by both multilingual pipelines:

```python
from tracecc.indexing import run_occurrence_indexing_pipeline

result = run_occurrence_indexing_pipeline(connection, rule_set)
print(result.removed_documents, result.indexed_occurrences)
```

It deletes exact duplicate documents, keeping the earliest article, then indexes
the remaining corpus. The two steps commit independently. Direct calls to
`materialize_target_rule_occurrences` retains documents and only deduplicates
occurrence contexts. The convenience helpers `index_word_occurrences` and
`index_mwe_occurrences`, and the Slovene demo, use the shared workflow and remove
exact duplicate documents first. Importing `tracecc.indexing` does not load the
embedding models or their Torch/Transformers dependencies.

## CLI and database schema

The general CLI supports corpus preparation, schema management, report generation,
and report generation:

```bash
tracecc init-db --db trace.duckdb
tracecc clean-corpus raw.parquet cleaned.parquet --text-col body
tracecc ingest corpus.parquet --db trace.duckdb \
  --id-col document_id --text-col text --timestamp-col timestamp
tracecc sense-report --db trace.duckdb --out reports/sense_report.html
```

Occurrence deduplication runs during target indexing, before embedding. The target
itself is excluded and the left and right contexts are normalized separately for
OCR noise (Unicode NFKC, soft-hyphen removal, line-break dehyphenation, casefolding,
and Unicode letter/number filtering). Each side stores a 24-byte signature: six
16-bit token-bigram MinHashes plus six 16-bit character-fivegram MinHashes. Each
feature is hashed once with xxHash64, then six rankings are derived with
vectorized SplitMix64 mixing. Minima are taken at 64 bits before storage at 16
bits. The temporary sidecar uses strict three-value or paired two-value bands to
generate candidates, and RapidFuzz verifies them at 80% similarity. Only canonical rows
retain signatures; duplicate rows store `duplicate_of`, pointing directly to the
oldest verified canonical `occurrence_row_id`, and never receive an embedding row.
The hash recipe is versioned: the next indexing run reclassifies existing
occurrences when it changes, even if the target rules are unchanged. Occurrence
IDs and embeddings survive for rows that remain canonical; newly canonical rows
are embedded on the next embedding run.

The project is pre-release and does not maintain schema compatibility. Rebuild an
older database when the schema changes; unrelated durable tables are not dropped.

## Interactive explorer

The Dash explorer is intentionally a standalone application rather than a TRACE
CLI command:

```bash
python -m tracecc.explorer --db data/ml_keyword_senses.duckdb
```

Open `http://127.0.0.1:8050`, choose a concept, brush baseline and current date
ranges, and compare their clustered senses and representative contexts. Use
`--host`, `--port`, or `--debug` when needed.

## Slovene 1997/2018 demo

The tracked demo uses RapidFuzz to resolve inflected forms, then runs the same
occurrence embedding and sense-comparison path:

```bash
python slovene-demo/trace_word_usage_report.py --local-files-only
```

Use `--prepare-only` to generate the resolved corpus, target rules, and matching
audit without loading a model.

## Containers and remote runs

`preprocess.container.def` packages the complete Make workflow. Build and run it
with a project directory mounted at `/work`:

```bash
apptainer build out/trace-preprocess.sif preprocess.container.def
apptainer run --nv --bind /path/to/TRACE:/work out/trace-preprocess.sif
```

The remote targets and site-specific defaults are listed by `make help`. Persistent
local overrides belong in the untracked `.config.mk` file.

## Development checks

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
