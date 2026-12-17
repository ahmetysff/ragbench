
import os
import hashlib
import logging

from pathlib import Path

os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["HF_HUB_OFFLINE"] = "1"

import psycopg
from psycopg import sql

from benchmark_search import BenchmarkSearch
from gold_chunks import COLLECTIONS, load_source_positions
from db_config import DB_CONFIG

logging.getLogger(
    "chromadb.telemetry.product.posthog"
).setLevel(logging.CRITICAL)


def main():

    print("=" * 65)
    print("CSV VECTOR SYNC INITIALIZATION")
    print("=" * 65)

    schema = Path(
        "sql/schema_csv_sync.sql"
    ).read_text(encoding="utf-8")

    print("1 - Vektor veritabanlari kontrol ediliyor...")

    engine = BenchmarkSearch()

    try:

        for database in ("PGVector", "Qdrant", "ChromaDB"):

            print(f"Ilk kurulum kontrolu: {database}")

            engine.check_database_indexes(database)

        print("Fiziksel indeks kontrolleri basarili.")

    finally:
        engine.close()

    print()
    print("2 - PostgreSQL sync tablosu hazirlaniyor...")

    with psycopg.connect(**DB_CONFIG) as conn:

        conn.execute(
            "SET LOCAL lock_timeout = '10s'"
        )

        conn.execute(schema)

        conn.execute(
            """
            LOCK TABLE public.csv_vector_sync
            IN SHARE ROW EXCLUSIVE MODE
            """
        )

        existing = conn.execute(
            """
            SELECT COUNT(*)
            FROM public.csv_vector_sync
            """
        ).fetchone()[0]

        if existing != 0:
            raise ValueError(
                "Sync tablosu bos degil. Kayitlar korunuyor."
            )

        databases = conn.execute(
            """
            SELECT vdb_id, LOWER(name)
            FROM public.vector_db
            ORDER BY vdb_id
            """
        ).fetchall()

        supported = {
            "pgvector",
            "qdrant",
            "chromadb"
        }

        databases = [
            row for row in databases
            if row[1] in supported
        ]

        if len(databases) != 3 or {
            r[1] for r in databases
        } != supported:
            raise ValueError(
                "Beklenen 3 veritabani bulunamadi."
            )

        configs = {
            "csv_v2_" + name: config_id
            for config_id, name in conn.execute(
                """
                SELECT config_id, collection_name
                FROM public.chunk_config
                WHERE config_id BETWEEN 1 AND 6
                """
            ).fetchall()
        }

        if set(configs) != set(COLLECTIONS):
            raise ValueError(
                "Konfigurasyonlar uyusmuyor."
            )

        positions, groups = load_source_positions(conn)

        group_info = {
            group_id: (source_table, version)
            for group_id, source_table, version
            in conn.execute(
                """
                SELECT doc_id, source_table, version
                FROM public.csv_document_group
                """
            ).fetchall()
        }

        if len(group_info) != 4:
            raise ValueError("4 CSV grubu bekleniyor.")

        sync_rows = []

        print()
        print("3 - Chunk ve kaynak kontrolleri...")

        for collection, expected in COLLECTIONS.items():

            config_id = configs[collection]

            rows = conn.execute(
                sql.SQL("""
                    SELECT id,
                           doc_id,
                           doc_version,
                           chunk_index,
                           content_hash,
                           chunk_text,
                           metadata,
                           indexed_at
                    FROM {}
                    ORDER BY doc_id, chunk_index
                """).format(
                    sql.Identifier("public", collection)
                )
            ).fetchall()

            if len(rows) != expected:
                raise ValueError(
                    f"Chunk sayisi hatali: {collection}"
                )

            covered_sources = set()

            for row in rows:

                vector_id = row[0]
                group_id = row[1]
                version = row[2]
                chunk_index = row[3]
                stored_hash = row[4].strip()
                text = row[5]
                metadata = row[6]
                indexed_at = row[7]

                table_name, current_version = (
                    group_info[group_id]
                )

                if version != current_version:
                    raise ValueError(
                        f"Eski grup versiyonu: {vector_id}"
                    )

                calculated_hash = hashlib.sha256(
                    text.encode("utf-8")
                ).hexdigest()

                if stored_hash != calculated_hash:
                    raise ValueError(
                        f"Hash hatasi: {vector_id}"
                    )

                if metadata["source_table"] != table_name:
                    raise ValueError(
                        f"Grup uyusmazligi: {vector_id}"
                    )

                start = metadata["start_char"]
                end = metadata["end_char"]

                if groups[table_name][start:end] != text:
                    raise ValueError(
                        f"Kaynak metin degismis: {vector_id}"
                    )

                for original_id in metadata["original_doc_ids"]:

                    source = positions.get(original_id)

                    if (
                        source is None
                        or source["source_table"] != table_name
                    ):
                        raise ValueError(
                            f"Kaynak baglantisi hatali: {vector_id}"
                        )

                    covered_sources.add(original_id)

                for vdb_id, db_name in databases:

                    sync_rows.append((
                        group_id,
                        config_id,
                        chunk_index,
                        vdb_id,
                        collection,
                        vector_id,
                        version,
                        stored_hash,
                        "indexed",
                        0,
                        indexed_at if db_name == "pgvector"
                        else None
                    ))

            if covered_sources != set(positions):
                raise ValueError(
                    f"Kaynak kapsami eksik: {collection}"
                )

            print(
                f"[OK] {collection}: "
                f"{len(rows)} chunk, "
                f"{len(covered_sources)} kaynak"
            )

        expected_chunks = sum(COLLECTIONS.values())
        expected_sync = expected_chunks * len(databases)

        if len(sync_rows) != expected_sync:
            raise ValueError(
                f"Beklenen {expected_sync} sync kaydi."
            )

        print()
        print("4 - Sync kayitlari ekleniyor...")

        with conn.cursor() as cur:

            cur.executemany(
                """
                INSERT INTO public.csv_vector_sync (
                    group_id,
                    config_id,
                    chunk_index,
                    vdb_id,
                    collection_name,
                    external_vector_id,
                    doc_version,
                    content_hash,
                    status,
                    retry_count,
                    indexed_at,
                    verified_at
                )
                VALUES (
                    %s,%s,%s,%s,%s,%s,
                    %s,%s,%s,%s,%s,NOW()
                )
                """,
                sync_rows
            )

            if cur.rowcount != expected_sync:
                raise ValueError(
                    "Eksik sync kaydi."
                )

        summary = conn.execute(
            """
            SELECT
                d.name,
                s.status,
                COUNT(*)
            FROM public.csv_vector_sync s
            JOIN public.vector_db d
                ON d.vdb_id = s.vdb_id
            GROUP BY d.name, s.status
            ORDER BY d.name
            """
        ).fetchall()

        if (
            len(summary) != 3
            or any(
                status != "indexed" or count != expected_chunks
                for _, status, count in summary
            )
        ):
            raise ValueError("Sync dogrulama hatasi.")

    print()
    print("=" * 65)
    print("CSV VECTOR SYNC TAMAMLANDI")
    print("=" * 65)

    for name, status, count in summary:

        print(
            f"{name:<15} "
            f"{status:<12} "
            f"{count}"
        )

    print()
    print("Toplam sync kaydi:", len(sync_rows))
    print("Kaynak gruplari: 4")
    print("Konfigurasyon: 6")
    print("Vektor veritabani: 3")
    print("Kimlik ve content hash kontrolu: BASARILI")
    print("Mevcut indeksler korunuyor.")


if __name__ == "__main__":
    main()
