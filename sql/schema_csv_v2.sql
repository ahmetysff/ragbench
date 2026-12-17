BEGIN;

-- RagBench CSV V2 vector tables.
-- Requires sql/init.sql and sql/schema_csv.sql.

DO $$
DECLARE
    cfg RECORD;
    target_table TEXT;
    config_count INTEGER;
BEGIN

    SELECT COUNT(*)
    INTO config_count
    FROM public.chunk_config
    WHERE config_id BETWEEN 1 AND 6;

    IF config_count <> 6 THEN
        RAISE EXCEPTION
            'Expected six chunk configurations.';
    END IF;

    FOR cfg IN
        SELECT config_id, collection_name
        FROM public.chunk_config
        WHERE config_id BETWEEN 1 AND 6
        ORDER BY config_id
    LOOP

        target_table := 'csv_v2_' || cfg.collection_name;

        IF to_regclass(
            format('public.%I', target_table)
        ) IS NULL THEN

            EXECUTE format(
                'CREATE TABLE public.%I (
                    id UUID PRIMARY KEY,
                    doc_id INTEGER NOT NULL
                        REFERENCES public.csv_document_group(doc_id)
                        ON DELETE CASCADE,
                    doc_version INTEGER NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    chunk_text TEXT NOT NULL,
                    token_count INTEGER,
                    content_hash CHAR(64) NOT NULL,
                    metadata JSONB,
                    embedding vector(1024) NOT NULL,
                    indexed_at TIMESTAMPTZ DEFAULT now()
                )',
                target_table
            );

            EXECUTE format(
                'CREATE INDEX %I ON public.%I
                 USING hnsw (embedding vector_cosine_ops)
                 WITH (m = 16, ef_construction = 100)',
                target_table || '_embedding_idx',
                target_table
            );

            EXECUTE format(
                'CREATE INDEX %I ON public.%I
                 (doc_id, doc_version)',
                target_table || '_doc_id_doc_version_idx',
                target_table
            );

        END IF;

    END LOOP;

END;
$$;

COMMIT;
