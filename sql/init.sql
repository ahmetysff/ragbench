-- 1. PGVector Eklentisi
CREATE EXTENSION IF NOT EXISTS vector;

-- 2. İlişkisel Tablolar (10 Tablo)
CREATE TABLE IF NOT EXISTS source_document (
    doc_id SERIAL PRIMARY KEY,
    source_table VARCHAR(100) NOT NULL,
    title TEXT,
    body TEXT NOT NULL,
    version INTEGER NOT NULL DEFAULT 1,
    is_deleted BOOLEAN NOT NULL DEFAULT FALSE,
    source_file VARCHAR(255),
    source_sheet VARCHAR(255),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS document_source_row (
    doc_id INTEGER NOT NULL REFERENCES source_document(doc_id) ON DELETE CASCADE,
    source_table VARCHAR(100) NOT NULL,
    source_row_id INTEGER NOT NULL,
    PRIMARY KEY (source_table, source_row_id)
);

CREATE TABLE IF NOT EXISTS excel_column_map (
    map_id SERIAL PRIMARY KEY,
    source_file VARCHAR(255) NOT NULL,
    excel_column VARCHAR(255) NOT NULL,
    target_table VARCHAR(100) NOT NULL,
    target_column VARCHAR(100) NOT NULL,
    UNIQUE (source_file, excel_column)
);

CREATE TABLE IF NOT EXISTS chunk_config (
    config_id SERIAL PRIMARY KEY,
    chunk_size INTEGER NOT NULL,
    overlap INTEGER NOT NULL,
    strategy VARCHAR(50) NOT NULL,
    collection_name VARCHAR(100) NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS vector_db (
    vdb_id SERIAL PRIMARY KEY,
    name VARCHAR(50) NOT NULL UNIQUE,
    index_type VARCHAR(50) NOT NULL DEFAULT 'HNSW',
    distance VARCHAR(50) NOT NULL DEFAULT 'cosine',
    m INTEGER NOT NULL DEFAULT 16,
    ef_construction INTEGER NOT NULL DEFAULT 100,
    ef_search INTEGER NOT NULL DEFAULT 64,
    run_mode VARCHAR(50) NOT NULL
);

CREATE TABLE IF NOT EXISTS vector_sync (
    id SERIAL PRIMARY KEY,
    doc_id INTEGER NOT NULL REFERENCES source_document(doc_id) ON DELETE CASCADE,
    config_id INTEGER NOT NULL REFERENCES chunk_config(config_id),
    chunk_index INTEGER NOT NULL,
    vdb_id INTEGER NOT NULL REFERENCES vector_db(vdb_id),
    external_vector_id UUID,
    doc_version INTEGER NOT NULL,
    content_hash CHAR(64) NOT NULL,
    status VARCHAR(20) NOT NULL DEFAULT 'stale',
    retry_count INTEGER NOT NULL DEFAULT 0,
    indexed_at TIMESTAMPTZ,
    UNIQUE (doc_id, config_id, chunk_index, vdb_id)
);

CREATE TABLE IF NOT EXISTS query_set (
    query_id SERIAL PRIMARY KEY,
    question TEXT NOT NULL,
    gold_doc_id INTEGER REFERENCES source_document(doc_id) ON DELETE RESTRICT,
    gold_text TEXT,
    is_impossible BOOLEAN NOT NULL DEFAULT FALSE
);

CREATE TABLE IF NOT EXISTS experiment (
    exp_id SERIAL PRIMARY KEY,
    config_id INTEGER NOT NULL REFERENCES chunk_config(config_id),
    vdb_id INTEGER NOT NULL REFERENCES vector_db(vdb_id),
    run_no INTEGER NOT NULL DEFAULT 1,
    embedding_model VARCHAR(100) NOT NULL DEFAULT 'BAAI/bge-m3',
    k INTEGER NOT NULL DEFAULT 5,
    precision_at_k NUMERIC(6,4),
    recall_at_k NUMERIC(6,4),
    mrr NUMERIC(6,4),
    avg_latency_ms NUMERIC(10,2),
    index_time_s NUMERIC(10,2),
    storage_mb NUMERIC(10,2),
    started_at TIMESTAMPTZ DEFAULT NOW(),
    finished_at TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS result (
    result_id SERIAL PRIMARY KEY,
    exp_id INTEGER NOT NULL REFERENCES experiment(exp_id) ON DELETE CASCADE,
    query_id INTEGER NOT NULL REFERENCES query_set(query_id),
    retrieved_id UUID NOT NULL,
    rank INTEGER NOT NULL,
    score NUMERIC(8,6) NOT NULL,
    is_relevant BOOLEAN NOT NULL DEFAULT FALSE,
    latency_ms NUMERIC(10,2) NOT NULL,
    UNIQUE (exp_id, query_id, rank)
);

CREATE TABLE IF NOT EXISTS error_log (
    log_id SERIAL PRIMARY KEY,
    source VARCHAR(100) NOT NULL,
    error_code VARCHAR(50) NOT NULL,
    message TEXT NOT NULL,
    payload JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 3. Sabit Konfigürasyon Verileri (6 Chunk Ayarı ve 3 Vektör DB)
INSERT INTO chunk_config (config_id, chunk_size, overlap, strategy, collection_name) VALUES
(1, 200, 0, 'non_overlapping', 'chunks_200_nov'),
(2, 200, 20, 'overlapping', 'chunks_200_ov'),
(3, 500, 0, 'non_overlapping', 'chunks_500_nov'),
(4, 500, 50, 'overlapping', 'chunks_500_ov'),
(5, 1000, 0, 'non_overlapping', 'chunks_1000_nov'),
(6, 1000, 100, 'overlapping', 'chunks_1000_ov')
ON CONFLICT (config_id) DO NOTHING;

INSERT INTO vector_db (vdb_id, name, index_type, distance, m, ef_construction, ef_search, run_mode) VALUES
(1, 'chromadb', 'HNSW', 'cosine', 16, 100, 64, 'embedded'),
(2, 'qdrant', 'HNSW', 'cosine', 16, 100, 64, 'docker'),
(3, 'pgvector', 'HNSW', 'cosine', 16, 100, 64, 'extension')
ON CONFLICT (vdb_id) DO NOTHING;

-- 4. PGVector Koleksiyon Tabloları (6 Koleksiyon)
DO $$
DECLARE
    tbl text;
    tables text[] := ARRAY['chunks_200_nov', 'chunks_200_ov', 'chunks_500_nov', 'chunks_500_ov', 'chunks_1000_nov', 'chunks_1000_ov'];
BEGIN
    FOREACH tbl IN ARRAY tables LOOP
        EXECUTE format('
            CREATE TABLE IF NOT EXISTS %I (
                id uuid PRIMARY KEY,
                doc_id integer NOT NULL REFERENCES source_document(doc_id) ON DELETE CASCADE,
                doc_version integer NOT NULL,
                chunk_index integer NOT NULL,
                chunk_text text NOT NULL,
                token_count integer,
                content_hash char(64) NOT NULL,
                metadata jsonb,
                embedding vector(1024) NOT NULL,
                indexed_at timestamptz DEFAULT now()
            );
            CREATE INDEX IF NOT EXISTS %I ON %I USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 100);
            CREATE INDEX IF NOT EXISTS %I ON %I (doc_id, doc_version);
        ', tbl, tbl || '_hnsw_idx', tbl, tbl || '_doc_idx', tbl);
    END LOOP;
END $$;

-- 5. Saklı Yordam (sp_import_document)
CREATE OR REPLACE PROCEDURE sp_import_document(
  p_source_table text, p_row_ids integer[], p_title text, p_body text,
  p_file text, p_sheet text)
LANGUAGE plpgsql AS $$
DECLARE
  v_doc_id integer;
BEGIN
  IF p_body IS NULL OR length(trim(p_body)) = 0 THEN
    RAISE EXCEPTION 'EMPTY_BODY' USING ERRCODE = 'P0001';
  END IF;
 
  SELECT doc_id INTO v_doc_id
  FROM   document_source_row
  WHERE  source_table = p_source_table
    AND  source_row_id = ANY(p_row_ids)
  LIMIT  1;
 
  IF v_doc_id IS NULL THEN
    INSERT INTO source_document(source_table, title, body, source_file, source_sheet)
    VALUES (p_source_table, p_title, p_body, p_file, p_sheet)
    RETURNING doc_id INTO v_doc_id;
 
    INSERT INTO document_source_row(doc_id, source_table, source_row_id)
    SELECT v_doc_id, p_source_table, unnest(p_row_ids);
  ELSE
    IF EXISTS (SELECT 1 FROM document_source_row
               WHERE source_table = p_source_table
                 AND source_row_id = ANY(p_row_ids)
                 AND doc_id <> v_doc_id) THEN
      RAISE EXCEPTION 'ROW_CONFLICT' USING ERRCODE = 'unique_violation';
    END IF;
 
    UPDATE source_document
       SET title = p_title, body = p_body
     WHERE doc_id = v_doc_id
       AND body IS DISTINCT FROM p_body;
 
    INSERT INTO document_source_row(doc_id, source_table, source_row_id)
    SELECT v_doc_id, p_source_table, unnest(p_row_ids)
    ON CONFLICT DO NOTHING;
  END IF;
 
EXCEPTION
  WHEN unique_violation THEN
    INSERT INTO error_log(source, error_code, message, payload)
    VALUES ('etl', 'ROW_CONFLICT', SQLERRM, jsonb_build_object('row_ids', p_row_ids, 'file', p_file));
  WHEN not_null_violation THEN
    INSERT INTO error_log(source, error_code, message, payload)
    VALUES ('etl', 'NULL_FIELD', SQLERRM, jsonb_build_object('row_ids', p_row_ids, 'file', p_file));
  WHEN SQLSTATE 'P0001' THEN
    INSERT INTO error_log(source, error_code, message, payload)
    VALUES ('etl', 'EMPTY_BODY', SQLERRM, jsonb_build_object('row_ids', p_row_ids, 'file', p_file));
END $$;

-- 6. Tetikleyici (trg_document_version)
CREATE OR REPLACE FUNCTION trg_document_version() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
  IF NEW.is_deleted AND NOT OLD.is_deleted THEN
    NEW.updated_at := now();
    UPDATE vector_sync SET status = 'deleted' WHERE doc_id = OLD.doc_id;
  ELSIF OLD.is_deleted AND NOT NEW.is_deleted THEN
    IF NEW.body IS DISTINCT FROM OLD.body THEN
      NEW.version := OLD.version + 1;
    END IF;
    NEW.updated_at := now();
    UPDATE vector_sync SET status = 'stale' WHERE doc_id = OLD.doc_id;
  ELSIF NEW.body IS DISTINCT FROM OLD.body THEN
    NEW.version    := OLD.version + 1;
    NEW.updated_at := now();
    UPDATE vector_sync SET status = 'stale' WHERE doc_id = OLD.doc_id AND status = 'indexed';
  END IF;
  RETURN NEW;
END $$;
 
DROP TRIGGER IF EXISTS document_version ON source_document;
CREATE TRIGGER document_version
BEFORE UPDATE ON source_document
FOR EACH ROW EXECUTE FUNCTION trg_document_version();