CREATE SEQUENCE occurrence_id_sequence INCREMENT BY 1 MINVALUE 1 MAXVALUE 9223372036854775807 START 32 NO CYCLE;;
CREATE TABLE context_matches(pattern VARCHAR, document_id VARCHAR, char_start INTEGER, char_end INTEGER, PRIMARY KEY(pattern, document_id, char_start, char_end));;
CREATE TABLE documents(document_id VARCHAR PRIMARY KEY, "timestamp" TIMESTAMP NOT NULL, title VARCHAR, body VARCHAR NOT NULL, metadata JSON, source_file VARCHAR NOT NULL, ingested_at TIMESTAMP DEFAULT(CURRENT_TIMESTAMP));;
CREATE TABLE occurrence_embeddings(occurrence_id BIGINT PRIMARY KEY, model_name VARCHAR NOT NULL, dimension INTEGER NOT NULL, vector FLOAT[] NOT NULL, created_at TIMESTAMP DEFAULT(CURRENT_TIMESTAMP));;
CREATE TABLE occurrence_spans(occurrence_id BIGINT DEFAULT(nextval('occurrence_id_sequence')) PRIMARY KEY, document_id VARCHAR NOT NULL, char_start INTEGER NOT NULL, char_end INTEGER NOT NULL, "timestamp" TIMESTAMP NOT NULL, matched_text VARCHAR NOT NULL, hyphen_joined BOOLEAN NOT NULL, lemma VARCHAR, group_id BIGINT, left_minhash BLOB, right_minhash BLOB, UNIQUE(document_id, char_start, char_end), CHECK(((char_start >= 0) AND (char_end > char_start))));;
CREATE TABLE pipeline_step_state(step_name VARCHAR PRIMARY KEY, config_hash VARCHAR NOT NULL, config_json JSON NOT NULL, updated_at TIMESTAMP DEFAULT(CURRENT_TIMESTAMP));;
CREATE TABLE scanned_documents(document_id VARCHAR PRIMARY KEY);;

