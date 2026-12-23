APPTAINER ?= apptainer
TMUX ?= tmux
RSYNC ?= rsync -4
SSH ?= ssh -4
RSYNC_REMOTE_FLAGS ?= -avzP --update

CONTAINER_DEF ?= container.def
CONTAINER_SIF ?= out/trace.sif
APPTAINER_BUILD_FLAGS ?= --force --fakeroot
GPU_FLAGS ?= --nv

DIR := $(notdir $(CURDIR))
REMOTE_HOST ?=
REMOTE_DIR ?= $(DIR)
REMOTE_CUDA_VISIBLE_DEVICES ?= 0

# The run file, and the machine file with the GPU server's speed settings
# (devices, batch size, workers, DuckDB threads).
RUN ?=
MACHINE ?= machines/single-gpu.toml
RUN_NAME = $(basename $(notdir $(RUN)))

# Sync code, rule files and run files, never corpora, databases, models or
# local state. The first matching pattern wins, so rules/ and runs/ go whole.
RSYNC_EXCLUDES := \
    --include=/rules/*** \
    --include=/runs/*** \
    --exclude=/data/ \
    --exclude=/.config.mk \
    --exclude=.git \
    --exclude=.claude/ \
    --exclude=.cache/ \
    --exclude=.agents \
    --exclude=.codex \
    --exclude=.make/ \
    --exclude=.venv \
    --exclude=__pycache__/ \
    --exclude=.pytest_cache/ \
    --exclude=.ruff_cache/ \
    --exclude=.pyrefly/ \
    --exclude=dist/ \
    --exclude=build/ \
    --exclude=*.egg-info/ \
    --exclude=*.duckdb \
    --exclude=*.duckdb.wal \
    --exclude=*.csv \
    --exclude=*.parquet \
    --exclude=*.log \
    --exclude=reports/ \
    --exclude=out/ \
    --exclude=model/ \
    --exclude=tests/ \
    --exclude=docs/ \
    --exclude=.github/

# Check RUN while reading the Makefile, before any prerequisite is made.
ifneq ($(filter remote-run tmux-run,$(MAKECMDGOALS)),)
  ifeq ($(RUN),)
    $(error Usage: make $(filter remote-run tmux-run,$(MAKECMDGOALS)) RUN=runs/NAME.toml)
  endif
  ifeq ($(wildcard $(RUN)),)
    $(error Missing run file: $(RUN))
  endif
endif

ifneq ($(filter remote-sync remote-run,$(MAKECMDGOALS)),)
  ifeq ($(strip $(REMOTE_HOST)),)
    $(error Set REMOTE_HOST to an SSH host on the command line or in .config.mk)
  endif
endif

out:
> mkdir -p $@

$(CONTAINER_SIF): $(CONTAINER_DEF) pyproject.toml uv.lock README.md | out
> $(APPTAINER) build $(APPTAINER_BUILD_FLAGS) $(CONTAINER_SIF) $(CONTAINER_DEF)

container: $(CONTAINER_SIF)
.PHONY: container

shell: $(CONTAINER_SIF)
> $(APPTAINER) shell $(GPU_FLAGS) --bind '$(CURDIR)':/work --pwd /work $(CONTAINER_SIF)
.PHONY: shell

clean:
> rm -rf out
.PHONY: clean

remote-sync:
> $(RSYNC) $(RSYNC_REMOTE_FLAGS) $(RSYNC_EXCLUDES) ./ $(REMOTE_HOST):$(REMOTE_DIR)/
> # Mirror the package exactly so modules deleted locally do not linger remotely.
> $(RSYNC) $(RSYNC_REMOTE_FLAGS) --delete --exclude=__pycache__/ src/ $(REMOTE_HOST):$(REMOTE_DIR)/src/
.PHONY: remote-sync

# Local side: sync, then start the run in tmux on the server.
remote-run: remote-sync
> $(SSH) $(REMOTE_HOST) "cd $(REMOTE_DIR) && make tmux-run RUN='$(RUN)' MACHINE='$(MACHINE)' REMOTE_CUDA_VISIBLE_DEVICES='$(REMOTE_CUDA_VISIBLE_DEVICES)'"
.PHONY: remote-run

# Server side: build the container if needed, then run in a tmux session
# named after the run file, logging to out/<name>.log.
tmux-run: $(CONTAINER_SIF) | out
> if $(TMUX) has-session -t '=$(RUN_NAME)' 2>/dev/null; then
>   echo 'tmux session already exists: $(RUN_NAME)'
>   echo 'Attach with: $(TMUX) attach -t $(RUN_NAME)'
>   echo 'Log: out/$(RUN_NAME).log'
>   exit 1
> fi
> $(TMUX) new-session -d -s '$(RUN_NAME)' "cd '$(CURDIR)' && CUDA_VISIBLE_DEVICES=$(REMOTE_CUDA_VISIBLE_DEVICES) $(APPTAINER) exec $(GPU_FLAGS) --bind '$(CURDIR)':/work --pwd /work $(CONTAINER_SIF) tracecc run '$(RUN)' --machine '$(MACHINE)' > 'out/$(RUN_NAME).log' 2>&1"
> echo 'Started tmux session: $(RUN_NAME)'
> echo 'Attach with: $(TMUX) attach -t $(RUN_NAME)'
> echo 'Log: out/$(RUN_NAME).log'
.PHONY: tmux-run
