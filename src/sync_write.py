
import os

os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["HF_HUB_OFFLINE"] = "1"

import json
import uuid
import logging
from pathlib import Path
from datetime import datetime

import psycopg
from psycopg import sql

from vector_dbs import (
    PGVectorStore,
    QdrantStore,
    ChromaStore
)

from sync_retry import execute_with_retry
from db_config import DB_CONFIG

logging.getLogger(
    "chromadb.telemetry.product.posthog"
).setLevel(logging.CRITICAL)


def write_verified(
    conn,
    db_name,
    name,
    chunks,
    vectors,
    sync_ids,
    store=None,
    *,
    test_mode=False
):

    if not chunks:
        raise ValueError("Bos chunk listesi.")

    if len(chunks) != len(vectors) or len(chunks) != len(sync_ids):
        raise ValueError("Chunk, vektor ve sync sayilari uyusmuyor.")

    if any(len(v) != 1024 for v in vectors):
        raise ValueError("Vektor boyutu hatali.")

    expected = {
        c["id"]: (
            c["content_hash"],
            c["doc_version"],
            c["doc_id"],
            c["chunk_index"],
            c["chunk_text"]
        )
        for c in chunks
    }

    if len(expected) != len(chunks):
        raise ValueError("Tekrarlanan chunk ID.")

    ids = list(expected)

    table = sql.Identifier(name)

    schema = "pg_temp" if test_mode else "public"

    sync_table = sql.Identifier(schema, "csv_vector_sync")

    targets = conn.execute(
        sql.SQL("""
            SELECT s.id, s.external_vector_id,
                   s.group_id, s.chunk_index
            FROM {} s
            JOIN public.vector_db d
              ON d.vdb_id = s.vdb_id
            WHERE s.id = ANY(%s)
              AND s.collection_name = %s
              AND LOWER(d.name) = %s
            FOR UPDATE OF s
        """).format(sync_table),
        (sync_ids, name, db_name)
    ).fetchall()

    mapping = {
        str(row[1]): (row[0], row[2], row[3])
        for row in targets
    }

    if len(targets) != len(chunks) or set(mapping) != set(ids):
        raise ValueError("Sync ve vektor kimlikleri uyusmuyor.")

    for c in chunks:
        _, group_id, chunk_index = mapping[c["id"]]

        if (group_id, chunk_index) != (
            c["doc_id"], c["chunk_index"]
        ):
            raise ValueError("Grup veya chunk sirasi hatali.")

    def operation():

        if db_name == "pgvector":

            rows = PGVectorStore.prepare_pg_rows(
                chunks, vectors
            )

            PGVectorStore.write_pg_rows(
                conn, name, rows, bulk=True
            )

        elif db_name in ("qdrant", "chromadb"):

            store.upsert_chunks(name, chunks, vectors)

        else:
            raise ValueError("Bilinmeyen DB.")

    def verify():

        if db_name == "pgvector":

            rows = conn.execute(
                sql.SQL("""
                    SELECT id, content_hash, doc_version,
                           doc_id, chunk_index, chunk_text
                    FROM {}
                    WHERE id = ANY(%s::uuid[])
                """).format(table),
                (ids,)
            ).fetchall()

            actual = {
                str(r[0]): (
                    r[1].strip(), r[2], r[3], r[4], r[5]
                )
                for r in rows
            }

        elif db_name == "qdrant":

            points = store.client.retrieve(
                collection_name=name,
                ids=ids,
                with_payload=True,
                with_vectors=False
            )

            actual = {
                str(p.id): (
                    p.payload["content_hash"],
                    p.payload["doc_version"],
                    p.payload["doc_id"],
                    p.payload["chunk_index"],
                    p.payload["chunk_text"]
                )
                for p in points
            }

        elif db_name == "chromadb":

            data = store.client.get_collection(
                name=name
            ).get(
                ids=ids,
                include=["metadatas", "documents"]
            )

            actual = {
                str(i): (
                    m["content_hash"],
                    m["doc_version"],
                    m["doc_id"],
                    m["chunk_index"],
                    text
                )
                for i, m, text in zip(
                    data["ids"],
                    data["metadatas"],
                    data["documents"]
                )
            }

        else:
            return False

        if actual != expected:
            return False

        for c in chunks:

            result = conn.execute(
                sql.SQL("""
                    UPDATE {}
                    SET doc_version = %s,
                        content_hash = %s
                    WHERE id = %s
                      AND external_vector_id = %s
                """).format(sync_table),
                (
                    c["doc_version"],
                    c["content_hash"],
                    mapping[c["id"]][0],
                    c["id"]
                )
            )

            if result.rowcount != 1:
                raise RuntimeError("Sync satiri guncellenemedi.")

        return True

    return execute_with_retry(
        conn,
        db_name,
        sync_ids,
        operation,
        verify,
        test_mode=test_mode
    )


def main():

    print("=" * 65)
    print("GERCEK YAZMA VE ERR-02 ENTEGRASYON TESTI")
    print("=" * 65)

    name = "csv_sync_write_" + uuid.uuid4().hex[:12]

    qdrant = QdrantStore()

    chroma = ChromaStore(
        persist_dir="exports/sync_test_chroma"
    )

    q_created = False
    ch_created = False

    results = []

    with psycopg.connect(**DB_CONFIG) as conn:

        before = conn.execute("""
            SELECT status, COUNT(*)
            FROM public.csv_vector_sync
            GROUP BY status
            ORDER BY status
        """).fetchall()

        try:

            rows = conn.execute("""
                SELECT id, doc_id, doc_version,
                       chunk_index, chunk_text,
                       token_count, content_hash,
                       metadata, embedding::text
                FROM public.csv_v2_chunks_200_nov
                WHERE doc_id = 1
                ORDER BY chunk_index
                LIMIT 3
            """).fetchall()

            if len(rows) != 3:
                raise RuntimeError("Kaynak vektorler bulunamadi.")

            chunks = []
            vectors = []

            for r in rows:

                chunks.append({
                    **r[7],
                    "id": str(r[0]),
                    "doc_id": r[1],
                    "doc_version": r[2],
                    "chunk_index": r[3],
                    "chunk_text": r[4],
                    "token_count": r[5],
                    "content_hash": r[6].strip()
                })

                vectors.append(json.loads(r[8]))

            print("Okunan vektor sayisi:", len(vectors))

            conn.execute(
                sql.SQL("""
                    CREATE TEMP TABLE {} (
                        LIKE public.csv_v2_chunks_200_nov
                        INCLUDING ALL
                    ) ON COMMIT DROP
                """).format(sql.Identifier(name))
            )

            conn.execute("""
                CREATE TEMP TABLE csv_vector_sync (
                    LIKE public.csv_vector_sync
                    INCLUDING CONSTRAINTS
                    INCLUDING INDEXES
                ) ON COMMIT DROP
            """)

            conn.execute("""
                CREATE TEMP TABLE error_log (
                    log_id INTEGER GENERATED ALWAYS AS IDENTITY,
                    source VARCHAR(100) NOT NULL,
                    error_code VARCHAR(50) NOT NULL,
                    message TEXT NOT NULL,
                    payload JSONB,
                    created_at TIMESTAMPTZ DEFAULT now()
                ) ON COMMIT DROP
            """)

            if qdrant.client.collection_exists(name):
                raise RuntimeError("Qdrant test adi mevcut.")

            if name in chroma.client.list_collections():
                raise RuntimeError("Chroma test adi mevcut.")

            qdrant.ensure_collection(name)
            q_created = True

            chroma._get_collection(name)
            ch_created = True

            print("Gecici test ortami hazir.")

            db_ids = {
                db: db_id
                for db_id, db in conn.execute("""
                    SELECT vdb_id, LOWER(name)
                    FROM public.vector_db
                """).fetchall()
            }

            stores = {
                "pgvector": None,
                "qdrant": qdrant,
                "chromadb": chroma
            }

            sync_map = {}

            current_id = 0

            for db in stores:

                sync_map[db] = []

                for c in chunks:

                    current_id += 1

                    conn.execute("""
                        INSERT INTO pg_temp.csv_vector_sync (
                            id, group_id, config_id,
                            chunk_index, vdb_id,
                            collection_name,
                            external_vector_id,
                            doc_version, content_hash,
                            status, retry_count
                        )
                        VALUES (
                            %s, %s, 1, %s, %s,
                            %s, %s, %s, %s, 'stale', 0
                        )
                    """, (
                        current_id,
                        c["doc_id"],
                        c["chunk_index"],
                        db_ids[db],
                        name,
                        c["id"],
                        c["doc_version"],
                        c["content_hash"]
                    ))

                    sync_map[db].append(current_id)

            for version in (1, 2):

                print()
                print("=" * 65)
                print("TEST VERSIYONU:", version)
                print("=" * 65)

                test_chunks = [
                    {**c, "doc_version": version}
                    for c in chunks
                ]

                conn.execute("""
                    UPDATE pg_temp.csv_vector_sync
                    SET status = 'stale',
                        retry_count = 0
                """)

                for db, store in stores.items():

                    result = write_verified(
                        conn,
                        db,
                        name,
                        test_chunks,
                        vectors,
                        sync_map[db],
                        store,
                        test_mode=True
                    )

                    results.append({
                        "version": version,
                        **result
                    })

                    if result["status"] != "indexed":
                        raise RuntimeError(
                            f"{db} yazma basarisiz."
                        )

                    verified = conn.execute("""
                        SELECT COUNT(*)
                        FROM pg_temp.csv_vector_sync
                        WHERE id = ANY(%s)
                          AND status = 'indexed'
                          AND doc_version = %s
                          AND indexed_at IS NOT NULL
                          AND verified_at IS NOT NULL
                    """, (
                        sync_map[db],
                        version
                    )).fetchone()[0]

                    if verified != 3:
                        raise RuntimeError(
                            f"{db} sync kontrolu basarisiz."
                        )

                    print(
                        f"{db}: {verified}/3 "
                        "yazma ve geri okuma BASARILI"
                    )

            states = conn.execute("""
                SELECT LOWER(d.name),
                       s.status,
                       s.doc_version,
                       COUNT(*)
                FROM pg_temp.csv_vector_sync s
                JOIN public.vector_db d
                  ON d.vdb_id = s.vdb_id
                GROUP BY LOWER(d.name),
                         s.status, s.doc_version
                ORDER BY LOWER(d.name)
            """).fetchall()

            print()
            print("SON SYNC DURUMU")

            for state in states:
                print(state)

            error_count = conn.execute("""
                SELECT COUNT(*)
                FROM pg_temp.error_log
            """).fetchone()[0]

            if error_count != 0:
                raise RuntimeError("Beklenmeyen hata kaydi.")

        finally:

            conn.rollback()

            try:
                if q_created:
                    qdrant.client.delete_collection(
                        collection_name=name
                    )
            finally:
                if ch_created:
                    chroma.client.delete_collection(
                        name=name
                    )

        after = conn.execute("""
            SELECT status, COUNT(*)
            FROM public.csv_vector_sync
            GROUP BY status
            ORDER BY status
        """).fetchall()

        if before != after:
            raise RuntimeError("Gercek sync durumu degisti.")

    folder = Path("exports")
    folder.mkdir(exist_ok=True)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    output = folder / f"sync_write_test_{stamp}.json"

    with output.open("x", encoding="utf-8") as file:
        json.dump({
            "requirement": "ERR-02",
            "real_vector_writes": True,
            "database_count": 3,
            "versions": 2,
            "results": results,
            "production_sync_unchanged": True
        }, file, indent=2)

    print()
    print("=" * 65)
    print("GERCEK YAZMA ENTEGRASYONU TAMAMLANDI")
    print("=" * 65)
    print("Veritabani: 3")
    print("Test edilen surum: 2")
    print("Toplam vektor yazimi: 18")
    print("Yazma ve geri okuma: BASARILI")
    print("Sync durum guncelleme: BASARILI")
    print("Versiyon guncelleme: BASARILI")
    print("Error log kaydi:", error_count)
    print("Gercek sync durumu:", after)
    print("Gecici test tablolari ve koleksiyonlari kaldirildi.")
    print("Sonuc dosyasi:", output)
    print("=" * 65)


if __name__ == "__main__":
    main()
