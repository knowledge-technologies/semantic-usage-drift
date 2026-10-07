COPY context_matches FROM 'legacy_snapshot/context_matches.parquet' (FORMAT 'parquet');
COPY documents FROM 'legacy_snapshot/documents.parquet' (FORMAT 'parquet');
COPY occurrence_embeddings FROM 'legacy_snapshot/occurrence_embeddings.parquet' (FORMAT 'parquet');
COPY occurrence_spans FROM 'legacy_snapshot/occurrence_spans.parquet' (FORMAT 'parquet');
COPY pipeline_step_state FROM 'legacy_snapshot/pipeline_step_state.parquet' (FORMAT 'parquet');
COPY scanned_documents FROM 'legacy_snapshot/scanned_documents.parquet' (FORMAT 'parquet');
