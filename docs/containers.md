# Containers and remote runs

[Semantic Usage Drift](../README.md)

## Docker Compose on one NVIDIA GPU

For sPeriodika, follow the [sPeriodika quick start](speriodika.md) to use an
existing XML file on the server and generate the poverty report.

Run these commands from the TRACE repository root **on the GPU server**.
The server needs Docker with Compose, the NVIDIA Container Toolkit configured
for Docker, and a driver compatible with the CUDA 13.0 runtime in `uv.lock`.
TRACE runs one analysis per container and exits when the report is ready.

1. Prepare the [bank example](../README.md#run-on-your-own-corpus) from the
   README, including the CSV, local model, rules and TOML file. You can skip
   the Python installation on the host. For a [different run](runs.md#setup),
   use its model, dataset and run file in place of the bank example.
2. Create the output directories and check the configuration. For a standard
   rootful Docker daemon, set `TRACE_USER` to keep outputs owned by your account.
   With rootless Docker, omit the `export` line and use the default `0:0`.

   ```bash
   mkdir -p data reports
   export TRACE_USER="$(id -u):$(id -g)"
   docker compose config --quiet
   ```

3. When ready, build the image and check GPU access before running the analysis.

   ```bash
   docker compose build tracecc
   docker compose run --rm --entrypoint python tracecc -c \
     'import torch; print(torch.cuda.get_device_name(0))'
   docker compose run --rm tracecc run runs/bank.toml --devices 0
   ```

Compose exposes host GPU 0 by default. To choose another, set `TRACE_GPU`
in the shell before running Compose. The single visible GPU is still device 0
inside the container. To use the GPU server's throughput settings, replace
`--devices 0` with `--machine machines/single-gpu.toml` if they suit your hardware.

For `runs/social-services-poverty.toml`, supply `data/social-services.parquet`
or `data/social-services.duckdb`. The raw EMMA directory is outside the mounted
project paths.

For a long job that should survive an SSH disconnect, start it detached and
follow the logs. Choose a unique container name for each job and run only one
writer per database.

```bash
docker compose run -d --name trace-poverty tracecc run runs/speriodika-poverty.toml --devices 0
docker logs -f trace-poverty
docker wait trace-poverty  # prints the exit code
```

The database and reports persist in `data/` and `reports/`. Open the HTML
directly or use `docker compose run --rm tracecc export` with a selection
file and an explicit `--out` under `reports/`. The mounts preserve absolute
paths so the host and container can use the same report assignments.

The image contains Python and the locked dependencies. Compose mounts the
server's `src/` read-only and starts `python -m tracecc` from that checkout.
The model, rules, run files, machine settings and preparation scripts are also
mounted read-only. Update the checkout between jobs and start a fresh run to
use new code. Rebuild only when the Dockerfile, `pyproject.toml` or `uv.lock`
changes.

## Apptainer and remote runs

`container.def` defines the Apptainer image for every step. It holds the
dependencies at the versions pinned in `uv.lock`; the code comes from the
project directory mounted at `/work`, so synced code changes need no rebuild
(Make rebuilds the image when `pyproject.toml` or `uv.lock` changes). Upgrade
dependencies deliberately with `uv lock --upgrade`, run the tests, then commit
the lock. Run any command inside it:

```bash
apptainer build out/trace.sif container.def
apptainer run --nv --bind /path/to/TRACE:/work out/trace.sif tracecc run runs/kwmatch.toml --devices 0
```

Configure any required HTTP or HTTPS proxy in the build or runtime environment.
For remote runs, set `REMOTE_HOST` to your server's SSH alias or `user@host`.
For example, with an SSH alias named `gpu-server`, run

```bash
make remote-run REMOTE_HOST=gpu-server RUN=runs/speriodika-poverty.toml
```

- `make remote-sync` sends the code, `rules/` and `runs/` to
  `REMOTE_HOST:REMOTE_DIR`, never `data/`, databases, corpora, models, reports or
  local state. Copy the data, database and model to the server separately; a
  copied database without its raw data file is enough for `tracecc run`.
- `make remote-run RUN=runs/x.toml` (local) syncs, then runs `make tmux-run` on
  the server over ssh.
- `make tmux-run RUN=runs/x.toml` (server) builds the container if needed and
  starts `tracecc run $(RUN) --machine $(MACHINE)` inside it, in a tmux session
  named after the run file stem (`x`), logging to `out/x.log`. It refuses to
  start when that session already exists.

Variables: `REMOTE_HOST`, `REMOTE_DIR`, `REMOTE_CUDA_VISIBLE_DEVICES` (the GPUs
visible in the container, default `0`) and `MACHINE` (the machine file, default
`machines/single-gpu.toml`; its `devices` count the GPUs left visible). `make help`
lists them.
For a persistent default, put `REMOTE_HOST = gpu-server` in `.config.mk` at
the repository root. Git and `make remote-sync` both ignore this file.
