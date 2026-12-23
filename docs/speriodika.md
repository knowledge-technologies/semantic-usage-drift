# Run sPeriodika on one NVIDIA GPU

The [poverty analysis](../runs/speriodika-poverty.toml) compares how Slovene
newspapers used [terms related to poverty](../rules/poverty_sl.txt) over time.
It produces an interactive HTML report with yearly charts and example passages.

Use a Linux server with Docker Compose, the NVIDIA Container Toolkit configured
for Docker, and a driver compatible with CUDA 13.0. The run uses one GPU with
BF16 support, such as an A30. You'll also need the sPeriodika corpus and the
two model download links supplied separately.

## 1. Set up the checkout

Use Bash on the GPU server. If you connect over SSH, start a `tmux` session
first so the job can continue after you disconnect. Keep the same shell and
working directory through step 4.

```bash
git clone https://github.com/knowledge-technologies/semantic-usage-drift.git
cd semantic-usage-drift
mkdir -p data reports
export TRACE_GPU=0
```

Set `TRACE_GPU` to the host GPU you want to use. Inside the container that GPU
is always device 0. For a rootful Docker daemon, run the following command so
your account owns the outputs. Skip it for rootless Docker.

```bash
export TRACE_USER="$(id -u):$(id -g)"
```

## 2. Install the model

If you already ran the download commands supplied with the links, skip this
step. Otherwise, paste each signed URL at its prompt. The weights download can
resume after an interruption. Only the small archive needs unpacking.

```bash
d=model/focus-v3-pyramid-06-08-s16-nopsl
mkdir -p "$d"
read -rsp 'Weights URL> ' weights_url && echo
read -rsp 'Tokenizer and configuration URL> ' config_url && echo
curl -fL --retry 3 -C - -o "$d/model.safetensors" "$weights_url"
curl -fL --retry 3 -o "$d/tokenizer-and-config.tar.gz" "$config_url" &&
  tar -xzf "$d/tokenizer-and-config.tar.gz" -C "$d"
unset weights_url config_url
```

Check that `model.safetensors`, `config.json`, `focus_config.json`,
`tokenizer.json`, `tokenizer_config.json` and `training_run_metadata.json`
are together in `$d`. Compose mounts the model directory read-only.

## 3. Build the image and check the GPU

```bash
docker compose config --quiet
docker compose build tracecc
docker compose run --rm --entrypoint python tracecc -c \
  'import torch; print(torch.cuda.get_device_name(0))'
```

The last command should print the selected GPU's name. Resolve any GPU access
errors before starting the full corpus run.

## 4. Run the analysis

Choose **one** of the following options based on where your corpus lives.

### Existing XML elsewhere on the server

Replace the example path with the absolute path to the uncompressed sPeriodika
XML. This mounts the file read-only at the path expected by the run file,
so you can leave the original in place.

```bash
xml="/absolute/path/to/speriodika.xml"
if [[ -f "$xml" && -r "$xml" ]]; then
  docker compose run --rm -v "$xml:$PWD/data/speriodika-fixed.xml:ro" \
    tracecc run runs/speriodika-poverty.toml --devices 0
else
  echo "Cannot read XML file at $xml" >&2
fi
```

The [preparation script](../scripts/prepare_speriodika.py) expects vertical XML
with one tag or token per line and one `<text>` per issue. It keeps nonempty
paragraphs marked `quality="good"` and writes `data/speriodika.parquet`.

### Input already in the checkout

If you have the XML at `data/speriodika-fixed.xml`, the prepared file at
`data/speriodika.parquet`, or an existing TRACE database at
`data/speriodika.duckdb`, run the command without the extra mount.

```bash
docker compose run --rm tracecc run runs/speriodika-poverty.toml --devices 0
```

### What to expect

TRACE skips XML preparation when the Parquet file or database already exists.
It ingests the Parquet file when available, indexes the target terms, embeds
passages, and generates the report. Reruns reuse compatible embeddings.
Run only one writer per database at a time.

## 5. Open the report

Open `reports/speriodika/poverty.html` in a browser. If you connected over SSH,
you can copy just the HTML file to your laptop for offline viewing. Run this
on the laptop with your SSH host and the absolute path to the checkout.

```bash
scp user@server:/path/to/semantic-usage-drift/reports/speriodika/poverty.html .
```

The database stays on the server at `data/speriodika.duckdb`. Keep it and
`reports/speriodika/poverty.assignments.parquet` for
[exporting occurrences](reports.md#exporting-occurrences).
