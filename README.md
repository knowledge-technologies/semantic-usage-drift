# Semantic Usage Drift

How has the use of a word changed over time? How does it differ across newspapers
or languages? Semantic Usage Drift (TRACE) groups passages by how a term is used
in context. Its interactive HTML report shows how common each usage is, when
the mix changes, and which passages illustrate those changes.

For example, the [global warming analysis](runs/global-warming.toml) groups
[expressions in five languages](rules/global_warming.txt) under one concept
and compares their usage across years and languages.

## Run on your own corpus

For the historical Slovene newspaper corpus, follow the
[sPeriodika quick start](docs/speriodika.md). For other corpora on a GPU server,
see [Docker Compose on one NVIDIA GPU](docs/containers.md#docker-compose-on-one-nvidia-gpu).
For a local run, activate a Python 3.12+ virtual environment and run these
commands from the repository root.

```bash
python -m pip install -e .
mkdir -p data reports
```

Bring your own corpus and model weights. This example uses a CSV at
`data/articles.csv` with a unique `document_id`, article `text`, and a `date`
such as `2024-06-15`. Put a local Hugging Face encoder, including its tokenizer,
configuration and weights, in `model/encoder/`. TRACE loads the model offline.

### Target rules

To explore how *bank* is used in financial and riverside contexts, save these
lines in `rules/bank.txt`. They group *bank* and *banks* under one concept.

```text
-*
+bank{,s}:concept=bank
```

### Run file

Save this as `runs/bank.toml` to compare usage by year.

```toml
database = "data/bank.duckdb"

[dataset]
file = "data/articles.csv"

[index]
rules = "rules/bank.txt"

[embed]
model = "model/encoder"

[report]
out = "reports/bank.html"
axis = "$.date:date"
bins = "1Y"
```

Run the analysis locally.

```bash
tracecc run runs/bank.toml
```

Open `reports/bank.html` in a browser and select **bank** to inspect the
passages behind each usage. Rerunning the command reuses compatible embeddings
in `data/bank.duckdb` and regenerates the report.

## Documentation

- [Run files](docs/runs.md) cover input formats, model settings and resuming a run.
- [Target rules](docs/rules.md) cover spelling variants, phrases and context filters.
- [Reports](docs/reports.md) explain comparisons, change points, drift and exports.
- [Containers](docs/containers.md) cover Docker Compose, Apptainer and remote runs.
- [CLI reference](docs/cli.md) covers individual commands and database behavior.
- [Development](docs/development.md) describes the pipeline, modules and checks.

## Citation and license

Please use [CITATION.cff](CITATION.cff) to cite the software.
The project code is available under the [MIT License](LICENSE).
