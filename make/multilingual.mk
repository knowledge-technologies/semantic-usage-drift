REMOTE_SESSION ?= trace-ml-keywords
REMOTE_LOG ?= out/trace-ml-keywords.log

ML_INPUTS := $(wildcard data/ml-kw-match-*.csv)
ML_CLEANED ?= data/ml-kw-match.duckdb-fast.cleaned.parquet
ML_DB ?= data/ml_keyword_prefix.duckdb
ML_TARGETS ?= data/ml_kw_targets.txt
ML_MODEL ?= model/focus-v3-pyramid-06-08-s16-nopsl
ML_BATCH_SIZE ?= 2048
ML_CONTEXT_RADIUS ?= 64
ML_CLEAN_THREADS ?= 32
ML_EMBED_THREADS ?= $(ML_CLEAN_THREADS)
ML_INDEX_WORKERS ?= 32
ML_EMBEDDING_DTYPE ?= bfloat16
ML_EMBEDDING_DEVICES ?= 0
ML_REPORT_DIR ?= reports/ml_keyword_prefix
ML_SENSE_REPORT ?= $(ML_REPORT_DIR)/sense_report.html
ML_SNIPPET_REPORT_DIR ?= $(ML_REPORT_DIR)/snippet_report
ML_SENSE_MAX_SAMPLE ?= 30000
ML_SENSE_CONTEXT_WORDS ?= 10
ML_SENSE_RANKING_BIN ?= quarter
ML_SENSE_NULL_PERMUTATIONS ?= 100
ML_SENSE_REPORT_TITLE ?= Whole-Timeline Multilingual Sense Report
ML_DEDUP_MAX_SAMPLE ?= 30000
ML_DEDUP_PASSES ?= 3
ML_DEDUP_CONTEXT_WORDS ?= 10
ML_DEDUP_TOP_PER_CLUSTER ?= 100
ML_DEDUP_MIN_CLUSTER_SIZE ?= 20
ML_WINDOWS ?= 3M,1Y,5Y
ML_MIN_SUPPORT ?= 10
ML_HEATMAP_MIN_SUPPORT ?= 10

ML_INDEX_STAMP := $(STATE_DIR)/ml-index.stamp
ML_EMBED_STAMP := $(STATE_DIR)/ml-embed.stamp
ML_DEDUP_STAMP := $(STATE_DIR)/ml-dedup.stamp
ML_REPORT_STAMP := $(STATE_DIR)/ml-report.stamp

ML_INDEX_SOURCES := \
	scripts/run_multilingual_keyword_prefix.py \
	src/tracecc/db.py \
	src/tracecc/multilingual_keyword_prefix.py \
	src/tracecc/pipeline_state.py \
	src/tracecc/target_rules.py \
	src/tracecc/text.py
ML_EMBED_SOURCES := \
	scripts/run_multilingual_keyword_prefix.py \
	src/tracecc/embeddings.py \
	src/tracecc/occurrence_pipeline.py \
	src/tracecc/pipeline_state.py \
	src/tracecc/text.py
ML_REPORT_SOURCES := \
	src/tracecc/cli.py \
	src/tracecc/dedup.py \
	src/tracecc/inventory.py \
	src/tracecc/visualize.py

ML_RSYNC_EXCLUDES := \
	--exclude=.git \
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
	--include=data/ \
	--include=data/ml_kw_targets.txt \
	--exclude=data/** \
	--exclude=slovene-demo/

$(STATE_DIR)/ml-index.params: Makefile make/multilingual.mk | $(STATE_DIR)
> $(call write_param_file,ML_CLEANED=$(ML_CLEANED)
> ML_DB=$(ML_DB)
> ML_TARGETS=$(ML_TARGETS)
> ML_INDEX_WORKERS=$(ML_INDEX_WORKERS)
> ML_CONTEXT_RADIUS=$(ML_CONTEXT_RADIUS))

$(STATE_DIR)/ml-embed.params: Makefile make/multilingual.mk | $(STATE_DIR)
> $(call write_param_file,ML_DB=$(ML_DB)
> ML_MODEL=$(ML_MODEL)
> ML_BATCH_SIZE=$(ML_BATCH_SIZE)
> ML_CONTEXT_RADIUS=$(ML_CONTEXT_RADIUS)
> ML_EMBED_THREADS=$(ML_EMBED_THREADS)
> ML_EMBEDDING_DTYPE=$(ML_EMBEDDING_DTYPE)
> ML_EMBEDDING_DEVICES=$(ML_EMBEDDING_DEVICES))

$(STATE_DIR)/ml-report.params: Makefile make/multilingual.mk | $(STATE_DIR)
> $(call write_param_file,ML_DB=$(ML_DB)
> ML_SENSE_REPORT=$(ML_SENSE_REPORT)
> ML_SENSE_MAX_SAMPLE=$(ML_SENSE_MAX_SAMPLE)
> ML_SENSE_CONTEXT_WORDS=$(ML_SENSE_CONTEXT_WORDS)
> ML_SENSE_RANKING_BIN=$(ML_SENSE_RANKING_BIN)
> ML_SENSE_NULL_PERMUTATIONS=$(ML_SENSE_NULL_PERMUTATIONS)
> ML_SENSE_REPORT_TITLE=$(ML_SENSE_REPORT_TITLE))

$(STATE_DIR)/ml-dedup.params: Makefile make/multilingual.mk | $(STATE_DIR)
> $(call write_param_file,ML_DB=$(ML_DB)
> ML_DEDUP_MAX_SAMPLE=$(ML_DEDUP_MAX_SAMPLE)
> ML_DEDUP_PASSES=$(ML_DEDUP_PASSES)
> ML_DEDUP_CONTEXT_WORDS=$(ML_DEDUP_CONTEXT_WORDS)
> ML_DEDUP_TOP_PER_CLUSTER=$(ML_DEDUP_TOP_PER_CLUSTER)
> ML_DEDUP_MIN_CLUSTER_SIZE=$(ML_DEDUP_MIN_CLUSTER_SIZE))

prepare-remote-dir:
> $(SSH) $(REMOTE_HOST) "mkdir -p $(REMOTE_DIR)"
.PHONY: prepare-remote-dir

sync-preprocess-to-remote: prepare-remote-dir
> $(RSYNC) $(RSYNC_REMOTE_FLAGS) $(ML_RSYNC_EXCLUDES) ./ $(REMOTE_HOST):$(REMOTE_DIR)/
.PHONY: sync-preprocess-to-remote

remote-preprocess: $(PREPROCESS_CONTAINER_SIF)
> mkdir -p out reports
> test -e data/ml-kw-match-00.csv || { echo "Missing remote data/ml-kw-match-00.csv"; exit 1; }
> test -e data/ml-kw-match-75.csv || { echo "Missing remote data/ml-kw-match-75.csv"; exit 1; }
> test -d $(ML_MODEL) || { echo "Missing remote $(ML_MODEL)"; exit 1; }
> if $(TMUX) has-session -t $(REMOTE_SESSION) 2>/dev/null; then \
>   echo "tmux session already exists: $(REMOTE_SESSION)"; \
>   echo "Attach with: $(TMUX) attach -t $(REMOTE_SESSION)"; \
>   echo "Log: $(REMOTE_LOG)"; \
>   exit 1; \
> fi
> $(TMUX) new-session -d -s $(REMOTE_SESSION) "cd '$(CURDIR)' && CUDA_VISIBLE_DEVICES=$(REMOTE_CUDA_VISIBLE_DEVICES) $(APPTAINER) exec $(GPU_FLAGS) --bind '$(CURDIR)':/work $(PREPROCESS_CONTAINER_SIF) make ml-run > '$(REMOTE_LOG)' 2>&1"
> echo "Started tmux session: $(REMOTE_SESSION)"
> echo "Attach with: $(TMUX) attach -t $(REMOTE_SESSION)"
> echo "Log: $(REMOTE_LOG)"
.PHONY: remote-preprocess

$(ML_CLEANED): $(ML_INPUTS) scripts/clean_ml_duckdb_fast.py | data
> test -n "$(ML_INPUTS)" || { echo "No data/ml-kw-match-*.csv inputs found"; exit 1; }
> python scripts/clean_ml_duckdb_fast.py \
>   --input $(ML_INPUTS) \
>   --output $(ML_CLEANED) \
>   --threads $(ML_CLEAN_THREADS)

ml-cleaned: $(ML_CLEANED)
.PHONY: ml-cleaned

$(ML_INDEX_STAMP): $(ML_CLEANED) $(ML_TARGETS) $(STATE_DIR)/ml-index.params $(ML_INDEX_SOURCES) | $(STATE_DIR)
> python scripts/run_multilingual_keyword_prefix.py \
>   --input $(ML_CLEANED) \
>   --db $(ML_DB) \
>   --targets $(ML_TARGETS) \
>   --model $(ML_MODEL) \
>   --batch-size $(ML_BATCH_SIZE) \
>   --index-workers $(ML_INDEX_WORKERS) \
>   --embedding-dtype $(ML_EMBEDDING_DTYPE) \
>   --no-embedding \
>   --context-radius $(ML_CONTEXT_RADIUS)
> touch $@

ml-index: $(ML_INDEX_STAMP)
.PHONY: ml-index

$(ML_EMBED_STAMP): $(ML_INDEX_STAMP) $(ML_DB) $(ML_EMBED_SOURCES) $(STATE_DIR)/ml-embed.params | $(STATE_DIR)
> TRACECC_DUCKDB_THREADS=$(ML_EMBED_THREADS) \
> python scripts/run_multilingual_keyword_prefix.py \
>   --input $(ML_CLEANED) \
>   --db $(ML_DB) \
>   --targets $(ML_TARGETS) \
>   --model $(ML_MODEL) \
>   --batch-size $(ML_BATCH_SIZE) \
>   --embedding-devices $(ML_EMBEDDING_DEVICES) \
>   --embedding-dtype $(ML_EMBEDDING_DTYPE) \
>   --embedding-only \
>   --context-radius $(ML_CONTEXT_RADIUS)
> touch $@

ml-embed: $(ML_EMBED_STAMP)
.PHONY: ml-embed

ml-prefix: $(ML_EMBED_STAMP)
.PHONY: ml-prefix

$(ML_DEDUP_STAMP): $(ML_EMBED_STAMP) $(ML_DB) $(STATE_DIR)/ml-dedup.params $(ML_REPORT_SOURCES) | $(STATE_DIR)
> python -m tracecc.cli suppress-duplicate-occurrences \
>   --db $(ML_DB) \
>   --max-sample $(ML_DEDUP_MAX_SAMPLE) \
>   --passes $(ML_DEDUP_PASSES) \
>   --context-words $(ML_DEDUP_CONTEXT_WORDS) \
>   --top-per-cluster $(ML_DEDUP_TOP_PER_CLUSTER) \
>   --min-cluster-size $(ML_DEDUP_MIN_CLUSTER_SIZE)
> touch $@

ml-dedup: $(ML_DEDUP_STAMP)
.PHONY: ml-dedup

$(ML_REPORT_STAMP): $(ML_DEDUP_STAMP) $(ML_DB) $(STATE_DIR)/ml-report.params $(ML_REPORT_SOURCES) | $(STATE_DIR)
> python -m tracecc.cli sense-report \
>   --db $(ML_DB) \
>   --out $(ML_SENSE_REPORT) \
>   --max-sample $(ML_SENSE_MAX_SAMPLE) \
>   --context-words $(ML_SENSE_CONTEXT_WORDS) \
>   --ranking-bin $(ML_SENSE_RANKING_BIN) \
>   --null-permutations $(ML_SENSE_NULL_PERMUTATIONS) \
>   --title "$(ML_SENSE_REPORT_TITLE)"
> touch $@

ml-report: $(ML_REPORT_STAMP)
.PHONY: ml-report

ml-report-only:
> python -m tracecc.cli sense-report \
>   --db $(ML_DB) \
>   --out $(ML_SENSE_REPORT) \
>   --max-sample $(ML_SENSE_MAX_SAMPLE) \
>   --context-words $(ML_SENSE_CONTEXT_WORDS) \
>   --ranking-bin $(ML_SENSE_RANKING_BIN) \
>   --null-permutations $(ML_SENSE_NULL_PERMUTATIONS) \
>   --title "$(ML_SENSE_REPORT_TITLE)"
.PHONY: ml-report-only

ml-snippet-report-only: $(PREPROCESS_CONTAINER_SIF)
> $(APPTAINER) exec --bind '$(CURDIR)':/work --pwd /work $(PREPROCESS_CONTAINER_SIF) make ml-snippet-report-only-host
.PHONY: ml-snippet-report-only

ml-snippet-report-only-host:
> $(MAKE) ml-report-only
.PHONY: ml-snippet-report-only-host

ml-run: ml-report
.PHONY: ml-run

run-remote-preprocess: sync-preprocess-to-remote
> $(SSH) $(REMOTE_HOST) "cd $(REMOTE_DIR) && make remote-preprocess REMOTE_CUDA_VISIBLE_DEVICES=$(REMOTE_CUDA_VISIBLE_DEVICES)"
.PHONY: run-remote-preprocess
