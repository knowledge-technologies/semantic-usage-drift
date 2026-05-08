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
CONTAINER_SIF ?= out/container.sif
PREPROCESS_CONTAINER_DEF ?= preprocess.container.def
PREPROCESS_CONTAINER_SIF ?= out/trace-preprocess.sif
APPTAINER_BUILD_FLAGS ?= --force --fakeroot
GPU_FLAGS ?= --nv

STATE_DIR ?= .make
DIR := $(notdir $(CURDIR))
REMOTE_HOST ?= gpu-server.invalid
REMOTE_DIR ?= $(DIR)
REMOTE_CUDA_VISIBLE_DEVICES ?= 0

comma := ,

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

$(PREPROCESS_CONTAINER_SIF): $(PREPROCESS_CONTAINER_DEF) pyproject.toml README.md | out
> $(APPTAINER) build $(APPTAINER_BUILD_FLAGS) $(PREPROCESS_CONTAINER_SIF) $(PREPROCESS_CONTAINER_DEF)

container: $(CONTAINER_SIF)
.PHONY: container

shell: $(CONTAINER_SIF)
> $(APPTAINER) shell $(GPU_FLAGS) $(CONTAINER_SIF)
.PHONY: shell

clean:
> rm -rf out
.PHONY: clean
