BEGIN;

-- CSV doküman grupları
CREATE TABLE IF NOT EXISTS csv_document_group (
    doc_id SERIAL PRIMARY KEY,
    source_table VARCHAR(100) NOT NULL UNIQUE,
    version INTEGER NOT NULL DEFAULT 1
);

INSERT INTO csv_document_group (source_table)
VALUES ('DEF'), ('DOC'), ('REQ'), ('TC')
ON CONFLICT (source_table) DO NOTHING;

-- Mevcut chunk tablolarının yapısını ve indekslerini kopyala
DO $$
DECLARE
    cfg RECORD;
    new_table TEXT;
BEGIN
    FOR cfg IN
        SELECT collection_name
        FROM chunk_config
        WHERE config_id BETWEEN 1 AND 6
    LOOP
        new_table := 'csv_' || cfg.collection_name;

        IF to_regclass('public.' || new_table) IS NULL THEN

            EXECUTE format(
                'CREATE TABLE public.%I
                 (LIKE public.%I INCLUDING ALL)',
                new_table,
                cfg.collection_name
            );

            EXECUTE format(
                'ALTER TABLE public.%I
                 ADD FOREIGN KEY (doc_id)
                 REFERENCES csv_document_group(doc_id)
                 ON DELETE CASCADE',
                new_table
            );

        END IF;
    END LOOP;
END $$;

COMMIT;