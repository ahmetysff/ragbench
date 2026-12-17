
CREATE TABLE IF NOT EXISTS public.csv_vector_sync (

    id BIGSERIAL PRIMARY KEY,

    group_id INTEGER NOT NULL
        REFERENCES public.csv_document_group(doc_id)
        ON DELETE RESTRICT,

    config_id INTEGER NOT NULL
        REFERENCES public.chunk_config(config_id),

    chunk_index INTEGER NOT NULL,

    vdb_id INTEGER NOT NULL
        REFERENCES public.vector_db(vdb_id),

    collection_name TEXT NOT NULL,

    external_vector_id UUID NOT NULL,

    doc_version INTEGER NOT NULL,

    content_hash CHAR(64) NOT NULL,

    status VARCHAR(20) NOT NULL DEFAULT 'stale',

    retry_count INTEGER NOT NULL DEFAULT 0,

    indexed_at TIMESTAMPTZ,

    verified_at TIMESTAMPTZ,

    CONSTRAINT csv_sync_status_check
        CHECK (
            status IN (
                'indexed',
                'stale',
                'deleted',
                'failed'
            )
        ),

    CONSTRAINT csv_sync_retry_check
        CHECK (retry_count >= 0),

    CONSTRAINT csv_sync_unique_chunk
        UNIQUE (
            group_id,
            config_id,
            chunk_index,
            vdb_id,
            collection_name
        ),

    CONSTRAINT csv_sync_unique_vector
        UNIQUE (
            vdb_id,
            collection_name,
            external_vector_id
        )
);

CREATE INDEX IF NOT EXISTS csv_sync_status_idx
ON public.csv_vector_sync(status);

CREATE INDEX IF NOT EXISTS csv_sync_group_idx
ON public.csv_vector_sync(group_id, doc_version);

CREATE INDEX IF NOT EXISTS csv_sync_config_idx
ON public.csv_vector_sync(config_id, vdb_id);
