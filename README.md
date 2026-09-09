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
make ml-dedup    # mark near-duplicate embeddings as suppressed
make ml-report   # write the HTML sense report
make ml-run      # run all of the above
```

Important defaults can be overridden on the command line or in `.config.mk`:

```make
ML_MODEL = /path/to/local/model
ML_EMBEDDING_DEVICES = 0,1
ML_BATCH_SIZE = 512
ML_SENSE_MAX_SAMPLE = 30000
ML_SENSE_RANKING_BIN = quarter
```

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
Embedding rebuilds are prepared and validated in a staging table before the live
rows are replaced.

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

Changing the rule set reconciles occurrences transactionally. Occurrences that
still resolve to the same identifiers retain their embeddings, removed matches
lose their dependent embeddings first, and newly added matches remain ready for
the next embedding run. Re-ingesting changed document text or timestamps
invalidates derived rows for those documents; unchanged documents keep theirs.

## CLI and schema migrations

The general CLI supports corpus preparation, schema management, report generation,
and deduplication:

```bash
tracecc init-db --db trace.duckdb
tracecc migrate-db --db trace.duckdb
tracecc clean-corpus raw.parquet cleaned.parquet --text-col body
tracecc ingest corpus.parquet --db trace.duckdb \
  --id-col document_id --text-col text --timestamp-col timestamp
tracecc suppress-duplicate-occurrences --db trace.duckdb
tracecc sense-report --db trace.duckdb --out reports/sense_report.html
```

Schema migrations are additive and versioned in the `schema_migrations` table.
Opening a connection never drops legacy or unrelated durable tables.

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
