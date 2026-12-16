CREATE EXTENSION IF NOT EXISTS vector;

-- 1. Mevcut source_document tablosuna eksik V3 alanlarını güvenle ekle
ALTER TABLE source_document
    ADD COLUMN IF NOT EXISTS source_table text DEFAULT 'requirements',
    ADD COLUMN IF NOT EXISTS version integer DEFAULT 1,
    ADD COLUMN IF NOT EXISTS is_deleted boolean DEFAULT false,
    ADD COLUMN IF NOT EXISTS source_file text,
    ADD COLUMN IF NOT EXISTS source_sheet text,
    ADD COLUMN IF NOT EXISTS updated_at timestamptz DEFAULT now();

-- 2. Rapordaki diğer ilişkisel tablolar (3.5.3)
CREATE TABLE IF NOT EXISTS document_source_row (
    doc_id integer NOT NULL REFERENCES source_document(doc_id) ON DELETE CASCADE,
    source_table text NOT NULL,
    source_row_id integer NOT NULL,
    PRIMARY KEY (source_table, source_row_id)
);

CREATE TABLE IF NOT EXISTS excel_column_map (
    map_id serial PRIMARY KEY,
    source_file text NOT NULL,
    excel_column text NOT NULL,
    target_table text NOT NULL,
    target_column text NOT NULL,
    UNIQUE (source_file, excel_column)
);

CREATE TABLE IF NOT EXISTS chunk_config (
    config_id serial PRIMARY KEY,
    chunk_size integer NOT NULL,
    overlap integer NOT NULL,
    strategy text NOT NULL,
    collection_name text NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS vector_db (
    vdb_id serial PRIMARY KEY,
    name text NOT NULL UNIQUE,
    index_type text DEFAULT 'HNSW',
    distance text DEFAULT 'cosine',
    m integer DEFAULT 16,
    ef_construction integer DEFAULT 100,
    ef_search integer DEFAULT 64,
    run_mode text NOT NULL
);

CREATE TABLE IF NOT EXISTS vector_sync (
    id serial PRIMARY KEY,
    doc_id integer NOT NULL REFERENCES source_document(doc_id) ON DELETE CASCADE,
    config_id integer NOT NULL REFERENCES chunk_config(config_id),
    chunk_index integer NOT NULL,
    vdb_id integer NOT NULL REFERENCES vector_db(vdb_id),
    external_vector_id text,
    doc_version integer NOT NULL DEFAULT 1,
    content_hash char(64) NOT NULL,
    status text NOT NULL DEFAULT 'indexed',
    retry_count integer NOT NULL DEFAULT 0,
    indexed_at timestamptz DEFAULT now(),
    UNIQUE (doc_id, config_id, chunk_index, vdb_id)
);

CREATE TABLE IF NOT EXISTS query_set (
    query_id serial PRIMARY KEY,
    question text NOT NULL,
    gold_doc_id integer REFERENCES source_document(doc_id) ON DELETE RESTRICT,
    gold_text text,
    is_impossible boolean NOT NULL DEFAULT false
);

CREATE TABLE IF NOT EXISTS experiment (
    exp_id serial PRIMARY KEY,
    config_id integer NOT NULL REFERENCES chunk_config(config_id),
    vdb_id integer NOT NULL REFERENCES vector_db(vdb_id),
    run_no integer NOT NULL DEFAULT 1,
    embedding_model text NOT NULL DEFAULT 'BAAI/bge-m3',
    k integer NOT NULL DEFAULT 5,
    precision_at_k numeric(6,4),
    recall_at_k numeric(6,4),
    mrr numeric(6,4),
    avg_latency_ms numeric(10,2),
    index_time_s numeric(10,4),
    storage_mb numeric(10,4),
    started_at timestamptz DEFAULT now(),
    finished_at timestamptz
);

CREATE TABLE IF NOT EXISTS result (
    result_id serial PRIMARY KEY,
    exp_id integer NOT NULL REFERENCES experiment(exp_id) ON DELETE CASCADE,
    query_id integer NOT NULL REFERENCES query_set(query_id) ON DELETE CASCADE,
    retrieved_id text NOT NULL,
    rank integer NOT NULL,
    score numeric(8,6),
    is_relevant boolean NOT NULL DEFAULT false,
    latency_ms numeric(10,2),
    UNIQUE (exp_id, query_id, rank)
);

CREATE TABLE IF NOT EXISTS error_log (
    log_id serial PRIMARY KEY,
    source text NOT NULL,
    error_code text NOT NULL,
    message text,
    payload jsonb,
    created_at timestamptz DEFAULT now()
);

-- 3. Varsayılan chunk_config ve vector_db kayıtlarını ekle
INSERT INTO chunk_config (config_id, chunk_size, overlap, strategy, collection_name) VALUES
    (1, 200, 0, 'no_overlap', 'chunks_200_nov'),
    (2, 200, 20, 'overlap_10pct', 'chunks_200_ov'),
    (3, 500, 0, 'no_overlap', 'chunks_500_nov'),
    (4, 500, 50, 'overlap_10pct', 'chunks_500_ov'),
    (5, 1000, 0, 'no_overlap', 'chunks_1000_nov'),
    (6, 1000, 100, 'overlap_10pct', 'chunks_1000_ov')
ON CONFLICT DO NOTHING;

INSERT INTO vector_db (vdb_id, name, run_mode) VALUES
    (1, 'PGVector', 'postgresql_extension'),
    (2, 'Qdrant', 'docker_container'),
    (3, 'ChromaDB', 'embedded_python')
ON CONFLICT DO NOTHING;

-- 4. Saklı Yordam: sp_import_document (ERR-01)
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

-- 5. Tetikleyici: trg_document_version (FR-06, DBR-05)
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
        NEW.version := OLD.version + 1;
        NEW.updated_at := now();
        UPDATE vector_sync SET status = 'stale' WHERE doc_id = OLD.doc_id AND status = 'indexed';
    END IF;
    RETURN NEW;
END $$;

DROP TRIGGER IF EXISTS document_version ON source_document;
CREATE TRIGGER document_version
BEFORE UPDATE ON source_document
FOR EACH ROW EXECUTE FUNCTION trg_document_version();