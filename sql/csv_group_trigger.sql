
CREATE OR REPLACE FUNCTION public.trg_csv_group_change()
RETURNS trigger
LANGUAGE plpgsql
AS $$
DECLARE

    old_group TEXT;
    new_group TEXT;
    target_group TEXT;
    target_id INTEGER;

BEGIN

    IF TG_OP = 'UPDATE' THEN

        IF NEW.body IS NOT DISTINCT FROM OLD.body
           AND NEW.title IS NOT DISTINCT FROM OLD.title
           AND NEW.source_table IS NOT DISTINCT FROM OLD.source_table
           AND NEW.source_file IS NOT DISTINCT FROM OLD.source_file
           AND NEW.is_deleted IS NOT DISTINCT FROM OLD.is_deleted
        THEN
            RETURN NEW;
        END IF;

    END IF;

    IF TG_OP IN ('UPDATE', 'DELETE') THEN

        IF OLD.source_file = 'ogrenci_metinler_temiz.csv'
           AND OLD.is_deleted = FALSE
        THEN
            old_group := OLD.source_table;
        END IF;

    END IF;

    IF TG_OP IN ('INSERT', 'UPDATE') THEN

        IF NEW.source_file = 'ogrenci_metinler_temiz.csv'
           AND NEW.is_deleted = FALSE
        THEN
            new_group := NEW.source_table;
        END IF;

    END IF;

    FOR target_group IN

        SELECT DISTINCT group_name
        FROM unnest(
            ARRAY[old_group, new_group]
        ) AS g(group_name)
        WHERE group_name IS NOT NULL
        ORDER BY group_name

    LOOP

        UPDATE public.csv_document_group
        SET version = version + 1
        WHERE source_table = target_group
        RETURNING doc_id INTO target_id;

        IF NOT FOUND THEN
            RAISE EXCEPTION
                'CSV group not found: %',
                target_group;
        END IF;

        UPDATE public.csv_vector_sync
        SET status = CASE
                WHEN EXISTS (
                    SELECT 1
                    FROM public.source_document
                    WHERE source_file = 'ogrenci_metinler_temiz.csv'
                      AND source_table = target_group
                      AND is_deleted = FALSE
                )
                THEN 'stale'
                ELSE 'deleted'
            END,
            retry_count = 0
        WHERE group_id = target_id;

    END LOOP;

    IF TG_OP = 'DELETE' THEN
        RETURN OLD;
    END IF;

    RETURN NEW;

END;
$$;

CREATE TRIGGER csv_group_change
AFTER INSERT OR UPDATE OR DELETE
ON public.source_document
FOR EACH ROW
EXECUTE FUNCTION public.trg_csv_group_change();
