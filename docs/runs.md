# Run files

[Semantic Usage Drift](../README.md)

See the [quick start](../README.md#run-on-your-own-corpus) for a minimal run. The [example runs](../runs/) use separate corpora and model weights.

## Setup

Install TRACE and its dependencies in a Python 3.12+ virtual environment.

```bash
python -m pip install -e .
```

TRACE loads models offline. Git ignores the entire `model/` directory.
For the example runs, place the complete encoder (weights, tokenizer and
configuration) in `model/focus-v3-pyramid-06-08-s16-nopsl/`. To use another
encoder, set `embed.model` in the run file to its local directory. For Docker
Compose, keep the encoder under `model/` so the container can read it.

## Choosing a run

Choose one TOML file under `runs/` for each analysis. For example, these commands
run the keyword and sPeriodika analyses respectively.

```bash
tracecc run runs/kwmatch.toml --devices 0
tracecc run runs/speriodika-poverty.toml --machine machines/single-gpu.toml
```

Paths are relative to the working directory. Run from the repository root.

| Directory | Contents |
| --- | --- |
| [rules](../rules/) | Terms and patterns for each concept |
| [runs](../runs/) | One TOML file per analysis |
| [machines](../machines/) | Hardware settings for indexing and embedding |
| [scripts](../scripts/) | Corpus preparation scripts |
| `data/` | Local corpora and DuckDB databases, ignored by Git |
| `reports/` | Generated HTML and assignment files, ignored by Git |

The keyword-match preparation (`scripts/prepare_kwmatch.py`) reads the
`data/ml-kw-match-*.csv` shards, drops rows whose published and created dates are
more than six months apart and adds `canonical_date` (published, else created),
which `runs/kwmatch.toml` uses as its axis.

## Example configuration

This example adapts [the sPeriodika poverty run](../runs/speriodika-poverty.toml).

```toml
database = "data/speriodika.duckdb"

[dataset]
prepare  = ["python", "scripts/prepare_speriodika.py",
            "--input", "data/speriodika-fixed.xml", "--output", "{file}"]
file     = "data/speriodika.parquet"
id_col   = "id"
text_col = "text"

[index]
rules = "rules/poverty_sl.txt"

[embed]
model = "model/focus-v3-pyramid-06-08-s16-nopsl"
dtype = "bfloat16"
context_radius = 64

[report]
out   = "reports/speriodika/poverty.html"
axis  = "$.date:date"
bins  = "1Y"
show_fields = ["$.periodical"]
filters     = []
comparison  = "$.periodical=Slovenec (1873),Slovenski narod"
resample_by = "$.issue_id"
title = "sPeriodika poverty"
```

## Configuration reference

| Key | Default | Meaning |
| --- | --- | --- |
| `database` | required | DuckDB database |
| `dataset.file` | required | the ingested file (Parquet, CSV or JSON lines) |
| `dataset.prepare` | none | command (argv list, no shell) that writes `file`; `{file}` is replaced with `dataset.file` |
| `dataset.id_col`, `text_col`, `title_col` | `document_id`, `text`, none | as `tracecc ingest --id-col/--text-col/--title-col` |
| `index.rules` | required | target rule file |
| `embed.model`, `dtype`, `context_radius` | CLI defaults | as `tracecc embed --model/--embedding-dtype/--context-radius` |
| `report.out` | required | report HTML path |
| `report.axis`, `bins`, `comparison`, `resample_by`, `concept`, `title`, `seed` | CLI defaults | as the `tracecc sense-report` options |
| `report.show_fields`, `filters`, `categories` | empty | lists; one `--show-field`/`--filter` per element, categories in display order |
| `report.max_sample`, `context_words`, `null_permutations` | 50000, 10, 100 | as the `tracecc sense-report` options |
| `report.change_permutations`, `bootstrap_resamples` | 1000, 500 | permutations of each change-point and drift test, and bootstrap resamples of the intervals and support, as `--change-permutations/--bootstrap-resamples`; fewer run faster, but verdicts near the threshold then depend on the seed |
| `report.seeds` | 1 | runs with different seeds (`seed`, `seed + 100`, ...), as `--seeds`; with more than one, each usage and change says in how many runs it recurs (robust in all, likely in at least 80%, borderline in two or more), and changes most runs find but the first does not are listed |
| `report.agreement` | all four | what the runs with other seeds compare, as `--agreement`: any of `"usages"`, `"words"`, `"frequency"`, `"drift"`; the other runs compute only these, and without usages they skip the clustering, the slowest part. A drift axis recurs where another run has one within an absolute cosine of 0.8 |
| `report.resolution` | 0.4 | Leiden CPM resolution as a multiple of the kNN graph's edge density, as `--resolution`; higher splits concepts into more usages |

See [Target rules](rules.md) for `index.rules` and [Reports](reports.md) for the analysis settings.

## Running and resuming an analysis

TRACE checks the file before starting and reports unknown keys and invalid values.

`tracecc run` runs five steps and stops with a non-zero status at the first
failure:

1. **prepare**: only when `dataset.prepare` is given and neither `dataset.file`
   nor `database` exists; the command must then write `dataset.file`;
2. **ingest** `dataset.file`, a no-op when it is unchanged. When the file is
   missing but the database exists, ingest is skipped: this is the case of a
   database copied to the GPU server without the raw data. When both are missing
   and there is no `prepare`, the run stops;
3. **index** with `index.rules`, scanning only new documents or patterns;
4. **embed**, encoding only missing vectors;
5. **report**, always written, resolving concepts with this run's rules.

Ordinary runs preserve the database and reconcile changes. An import is
resumable; after an interruption, rerun with the same inputs to continue, or pass
`--restart` to `tracecc ingest` to discard it and import other inputs. Delete the
database file only when you explicitly want to reconstruct it completely.
Embedding runs reuse existing vectors when the model and context-window settings
are unchanged, and encode only missing or incompatible canonical occurrences.
Changing the GPU list or switching between one and multiple GPUs preserves cached
vectors, including caches written before device selection was excluded.
Changing the embedding settings rebuilds all vectors. Use `--rebuild-embeddings` to
refresh everything explicitly, for example after replacing model weights at the
same path. Updates are prepared and
validated in a staging table before they are published atomically. The first run
with the new matcher/cache state performs a rebuild to establish those states.

## Machine settings

Settings that change only speed, never results, belong to the machine, not the
run file. Put them in a machine file and pass it with `--machine`, for example
`machines/single-gpu.toml` for the GPU server:

```toml
devices = "0"         # embedding devices, as tracecc embed --embedding-devices
batch_size = 2048     # embedding batch size (default 16; GPUs want much more)
index_workers = 8     # indexing workers (default 1)
duckdb_threads = 32   # DuckDB threads while embedding (default: DuckDB's own)
```

Unknown keys and wrong types are errors, as in run files. The flags
`--devices`, `--index-workers` and `--batch-size` override the machine file (or
the defaults without one), and `--progress/--no-progress` toggles progress bars.

Indexing defaults to one worker and runs in the main process. This avoids sending
every document body to a process pool. If indexing is still a bottleneck, compare
two to four workers on your corpus before increasing `--index-workers` further.
