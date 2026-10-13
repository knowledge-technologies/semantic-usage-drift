PYTHON ?= python
TRACECC ?= PYTHONPATH=src $(PYTHON) -m tracecc.cli
APPTAINER ?= apptainer
TMUX ?= tmux
RSYNC ?= rsync -4
SSH ?= ssh -4
RSYNC_REMOTE_FLAGS ?= -avzP --update

TRACECC_SOURCES := $(wildcard src/tracecc/*.py)
PREPROCESS_SOURCES := $(TRACECC_SOURCES) $(wildcard scripts/*.py)

CONTAINER_DEF ?= container.def
CONTAINER_SIF ?= out/trace.sif
APPTAINER_BUILD_FLAGS ?= --force --fakeroot
GPU_FLAGS ?= --nv

STATE_DIR ?= .make
DIR := $(notdir $(CURDIR))
REMOTE_HOST ?= gpu-server.invalid
REMOTE_DIR ?= $(DIR)
REMOTE_CUDA_VISIBLE_DEVICES ?= 0

comma := ,

# Sync code and target rules, never corpora, databases, models or local state.
RSYNC_EXCLUDES := \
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
	--exclude=.github/ \
	--include=data/ \
	--include=data/*_targets.txt \
	--exclude=data/** \
	--exclude=slovene-demo/

prepare-remote-dir:
> $(SSH) $(REMOTE_HOST) "mkdir -p $(REMOTE_DIR)"
.PHONY: prepare-remote-dir

sync-remote: prepare-remote-dir
> $(RSYNC) $(RSYNC_REMOTE_FLAGS) $(RSYNC_EXCLUDES) ./ $(REMOTE_HOST):$(REMOTE_DIR)/
> # Mirror the package exactly so modules deleted locally do not linger remotely.
> $(RSYNC) $(RSYNC_REMOTE_FLAGS) --delete --exclude=__pycache__/ src/ $(REMOTE_HOST):$(REMOTE_DIR)/src/
.PHONY: sync-remote

$(STATE_DIR):
> mkdir -p $@

out:
> mkdir -p $@

data:
> mkdir -p $@

define write_param_file
mkdir -p $(STATE_DIR)
tmp="$@.tmp"
cat > "$$tmp" <<'EOF'
$(1)
EOF
if test -f "$@" && cmp -s "$$tmp" "$@"; then rm "$$tmp"; else mv "$$tmp" "$@"; fi
endef

$(CONTAINER_SIF): $(CONTAINER_DEF) pyproject.toml README.md | out
> $(APPTAINER) build $(APPTAINER_BUILD_FLAGS) $(CONTAINER_SIF) $(CONTAINER_DEF)

container: $(CONTAINER_SIF)
.PHONY: container

shell: $(CONTAINER_SIF)
> $(APPTAINER) shell $(GPU_FLAGS) --bind '$(CURDIR)':/work --pwd /work $(CONTAINER_SIF)
.PHONY: shell

clean:
> rm -rf out
.PHONY: clean
