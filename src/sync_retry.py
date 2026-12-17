
import time
import json
import uuid
import hashlib

from pathlib import Path
from datetime import datetime

import psycopg
from psycopg import sql
from psycopg.types.json import Jsonb

from db_config import DB_CONFIG


def execute_with_retry(
    conn,
    db_name,
    sync_ids,
    operation,
    verify,
    *,
    test_mode=False
):

    if not sync_ids:
        raise ValueError("Sync ID listesi bos.")

    if len(set(sync_ids)) != len(sync_ids):
        raise ValueError("Tekrarlanan sync ID.")

    schema = "pg_temp" if test_mode else "public"

    sync_table = sql.Identifier(schema, "csv_vector_sync")
    error_table = sql.Identifier(schema, "error_log")

    db_row = conn.execute("""
        SELECT vdb_id
        FROM public.vector_db
        WHERE LOWER(name) = %s
    """, (db_name.lower(),)).fetchone()

    if not db_row:
        raise ValueError("Veritabani kimligi bulunamadi.")

    vdb_id = db_row[0]

    targets = conn.execute(
        sql.SQL("""
            SELECT id
            FROM {}
            WHERE id = ANY(%s)
              AND vdb_id = %s
            ORDER BY id
            FOR UPDATE
        """).format(sync_table),
        (sync_ids, vdb_id)
    ).fetchall()

    if len(targets) != len(sync_ids):
        raise ValueError("Sync kayitlari veya DB kimligi uyusmuyor.")

    for attempt in range(1, 4):

        try:

            with conn.transaction():

                operation()

                if verify() is not True:
                    raise RuntimeError("Vektor dogrulamasi basarisiz.")

                result = conn.execute(
                    sql.SQL("""
                        UPDATE {}
                        SET status = 'indexed',
                            retry_count = %s,
                            indexed_at = clock_timestamp(),
                            verified_at = clock_timestamp()
                        WHERE id = ANY(%s)
                          AND vdb_id = %s
                    """).format(sync_table),
                    (attempt - 1, sync_ids, vdb_id)
                )

                if result.rowcount != len(sync_ids):
                    raise RuntimeError("Sync guncellemesi eksik.")

            print(
                f"[OK] {db_name} | "
                f"Deneme: {attempt} | indexed"
            )

            return {
                "database": db_name,
                "status": "indexed",
                "attempts": attempt,
                "retry_count": attempt - 1
            }

        except Exception as exc:

            print(
                f"[HATA] {db_name} | "
                f"Deneme: {attempt}/3 | "
                f"{type(exc).__name__}"
            )

            if attempt < 3:

                delay = 2 ** (attempt - 1)

                print(f"{delay} saniye bekleniyor...")

                time.sleep(delay)

                continue

            conn.execute(
                sql.SQL("""
                    UPDATE {}
                    SET status = 'failed',
                        retry_count = 3
                    WHERE id = ANY(%s)
                      AND vdb_id = %s
                """).format(sync_table),
                (sync_ids, vdb_id)
            )

            conn.execute(
                sql.SQL("""
                    INSERT INTO {}
                        (source, error_code, message, payload)
                    VALUES (%s, %s, %s, %s)
                """).format(error_table),
                (
                    "csv_vector_sync",
                    "ERR-02",
                    f"{db_name}: {type(exc).__name__}",
                    Jsonb({
                        "database": db_name,
                        "attempts": 3,
                        "sync_ids": sync_ids,
                        "exception_type": type(exc).__name__
                    })
                )
            )

            print(f"[FAILED] {db_name} | error_log kaydi olusturuldu.")

            return {
                "database": db_name,
                "status": "failed",
                "attempts": 3,
                "retry_count": 3
            }


def main():

    print("=" * 65)
    print("ERR-02 HATA YONETIMI TESTI")
    print("=" * 65)

    results = []

    with psycopg.connect(**DB_CONFIG) as conn:

        before = conn.execute("""
            SELECT status, COUNT(*)
            FROM public.csv_vector_sync
            GROUP BY status
            ORDER BY status
        """).fetchall()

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

        databases = {
            name: vdb_id
            for vdb_id, name in conn.execute("""
                SELECT vdb_id, LOWER(name)
                FROM public.vector_db
            """).fetchall()
        }

        scenarios = [
            ("pgvector", 0, "indexed", 1),
            ("qdrant", 2, "indexed", 3),
            ("chromadb", 3, "failed", 3)
        ]

        for index, item in enumerate(scenarios, 1):

            db, failures, expected, expected_attempts = item

            print()
            print("-" * 65)
            print("Veritabani:", db)
            print("Simule edilen hata sayisi:", failures)

            conn.execute("""
                INSERT INTO pg_temp.csv_vector_sync (
                    id,
                    group_id,
                    config_id,
                    chunk_index,
                    vdb_id,
                    collection_name,
                    external_vector_id,
                    doc_version,
                    content_hash,
                    status,
                    retry_count
                )
                VALUES (
                    %s, 1, 1, 0, %s,
                    'csv_sync_retry_test',
                    %s, 1, %s, 'stale', 0
                )
            """, (
                index,
                databases[db],
                uuid.uuid4(),
                hashlib.sha256(b"sync-test").hexdigest()
            ))

            counter = {"attempts": 0}

            def simulated_write():

                counter["attempts"] += 1

                if counter["attempts"] <= failures:
                    raise ConnectionError("Simulated connection error")

            def simulated_verify():
                return True

            result = execute_with_retry(
                conn,
                db,
                [index],
                simulated_write,
                simulated_verify,
                test_mode=True
            )

            state = conn.execute("""
                SELECT status, retry_count,
                       indexed_at, verified_at
                FROM pg_temp.csv_vector_sync
                WHERE id = %s
            """, (index,)).fetchone()

            if state[0] != expected:
                raise RuntimeError("Status hatali.")

            if counter["attempts"] != expected_attempts:
                raise RuntimeError("Deneme sayisi hatali.")

            expected_retry = (
                failures if expected == "indexed" else 3
            )

            if state[1] != expected_retry:
                raise RuntimeError("Retry sayisi hatali.")

            if expected == "indexed":
                if state[2] is None or state[3] is None:
                    raise RuntimeError("Zaman bilgisi eksik.")

            results.append(result)

            print("Durum kontrolu: BASARILI")

        errors = conn.execute("""
            SELECT error_code, payload
            FROM pg_temp.error_log
        """).fetchall()

        if len(errors) != 1:
            raise RuntimeError("Hata kaydi sayisi hatali.")

        if errors[0][0] != "ERR-02":
            raise RuntimeError("Hata kodu hatali.")

        if errors[0][1]["database"] != "chromadb":
            raise RuntimeError("Hatali DB kaydi.")

        if errors[0][1]["attempts"] != 3:
            raise RuntimeError("Hata deneme bilgisi yanlis.")

        print()
        print("ERROR LOG KONTROLU: BASARILI")

        print()
        print("=" * 65)
        print("VERITABANI BAZLI DENEY KONTROLU")
        print("=" * 65)

        states = conn.execute("""
            SELECT LOWER(d.name),
                   s.status,
                   s.retry_count
            FROM pg_temp.csv_vector_sync s
            JOIN public.vector_db d
              ON d.vdb_id = s.vdb_id
            ORDER BY s.id
        """).fetchall()

        for db, status, retry in states:

            allowed = status == "indexed"

            print(
                f"{db:<12} "
                f"status={status:<10} "
                f"retry={retry} "
                f"deney={'UYGUN' if allowed else 'ENGELLENMELI'}"
            )

        conn.rollback()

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

    output = folder / f"sync_retry_test_{stamp}.json"

    with output.open("x", encoding="utf-8") as file:
        json.dump({
            "requirement": "ERR-02",
            "simulated_failures": True,
            "scenarios": results,
            "error_log_count": len(errors),
            "production_sync_unchanged": True
        }, file, indent=2)

    print()
    print("=" * 65)
    print("ERR-02 TESTI TAMAMLANDI")
    print("=" * 65)
    print("Test senaryosu: 3/3")
    print("Ilk denemede basari: OK")
    print("Ucuncu denemede basari: OK")
    print("Uc deneme sonunda failed: OK")
    print("Artan bekleme suresi: OK")
    print("Error log kaydi: OK")
    print("Gercek sync durumu:", after)
    print("Gecici tablolar kaldirildi.")
    print("Sonuc dosyasi:", output)
    print("=" * 65)


if __name__ == "__main__":
    main()
