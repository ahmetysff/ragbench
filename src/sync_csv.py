
import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["ANONYMIZED_TELEMETRY"] = "False"

import argparse
from collections import Counter

import psycopg
from psycopg import sql

from db_config import DB_CONFIG
from chunker import CHUNK_CONFIGS, chunk_csv_document
from sync_plan import (
    load_group,
    build_document,
    compare_chunks,
    load_existing_chunks
)


DATABASES = ("pgvector", "qdrant", "chromadb")


def load_sync_rows(conn, group_id, cfg, db_name):

    name = "csv_v2_" + cfg["collection_name"]

    rows = conn.execute("""
        SELECT
            s.id,
            s.external_vector_id,
            s.chunk_index,
            s.doc_version,
            s.content_hash,
            s.status,
            s.retry_count
        FROM public.csv_vector_sync s
        JOIN public.vector_db d
          ON d.vdb_id = s.vdb_id
        WHERE s.group_id = %s
          AND s.config_id = %s
          AND s.collection_name = %s
          AND LOWER(d.name) = %s
        ORDER BY s.chunk_index
    """, (
        group_id,
        cfg["config_id"],
        name,
        db_name
    )).fetchall()

    return {
        str(r[1]): {
            "sync_id": r[0],
            "id": str(r[1]),
            "chunk_index": r[2],
            "doc_version": r[3],
            "content_hash": r[4].strip(),
            "status": r[5],
            "retry_count": r[6]
        }
        for r in rows
    }


def plan_database(existing, chunks):

    expected = {
        c["id"]: c
        for c in chunks
    }

    if len(expected) != len(chunks):
        raise ValueError("Tekrarlanan chunk kimligi.")

    plan = {
        "INSERT": [],
        "UPDATE": [],
        "METADATA": [],
        "DELETE": [],
        "RETRY": [],
        "UNCHANGED": []
    }

    for chunk_id, chunk in expected.items():

        old = existing.get(chunk_id)

        if old is None:
            plan["INSERT"].append(chunk)
            continue

        if old["chunk_index"] != chunk["chunk_index"]:
            raise ValueError("Chunk index uyusmuyor.")

        if old["status"] == "failed":
            plan["RETRY"].append(chunk)
            continue

        if old["content_hash"] != chunk["content_hash"]:
            plan["UPDATE"].append(chunk)
            continue

        if (
            old["doc_version"] != chunk["doc_version"]
            or old["status"] != "indexed"
        ):
            plan["METADATA"].append(chunk)
            continue

        plan["UNCHANGED"].append(chunk)

    for chunk_id, old in existing.items():

        if chunk_id not in expected:
            plan["DELETE"].append(old)

    return plan


def prepare_sync_plan(conn, since=None):

    if since is None:

        groups = conn.execute("""
            SELECT doc_id, source_table, version
            FROM public.csv_document_group
            ORDER BY doc_id
        """).fetchall()

        if not groups:
            raise RuntimeError("CSV gruplari bulunamadi.")

    else:

        print("Tarih filtresi:", since)
        print("Saat dilimi: Europe/Istanbul")
        print("Bekleyen sync kayitlari kapsama dahil.")

        groups = conn.execute("""
            SELECT
                g.doc_id,
                g.source_table,
                g.version
            FROM public.csv_document_group g
            WHERE EXISTS (
                SELECT 1
                FROM public.source_document d
                WHERE d.source_file =
                      'ogrenci_metinler_temiz.csv'
                  AND d.source_table = g.source_table
                  AND d.updated_at >= (
                      %s::date::timestamp
                      AT TIME ZONE 'Europe/Istanbul'
                  )
            )
            OR EXISTS (
                SELECT 1
                FROM public.csv_vector_sync s
                WHERE s.group_id = g.doc_id
                  AND (
                      s.status <> 'indexed'
                      OR s.doc_version <> g.version
                  )
            )
            ORDER BY g.doc_id
        """, (since,)).fetchall()

        print("Filtrelenen grup sayisi:", len(groups))
        print("Gruplar:", [g[1] for g in groups])

    db_names = {
        row[0] for row in conn.execute("""
            SELECT LOWER(name)
            FROM public.vector_db
        """).fetchall()
    }

    if not set(DATABASES).issubset(db_names):
        raise RuntimeError("Vektor DB tanimlari eksik.")

    configs = dict(conn.execute("""
        SELECT config_id, collection_name
        FROM public.chunk_config
    """).fetchall())

    for cfg in CHUNK_CONFIGS:

        if configs.get(cfg["config_id"]) != cfg["collection_name"]:
            raise RuntimeError("Konfigurasyon uyusmuyor.")

    plans = []
    source_count = 0

    for group_id, source, version in groups:

        group = load_group(conn, source)

        if group["doc_id"] != group_id:
            raise RuntimeError("Grup kimligi hatali.")

        doc = build_document(group)

        source_count += len(group["records"])

        print()
        print("=" * 70)
        print(
            f"GRUP: {source} | "
            f"Versiyon: {version} | "
            f"Kayit: {len(group['records'])}"
        )
        print("=" * 70)

        for cfg in CHUNK_CONFIGS:

            name = "csv_v2_" + cfg["collection_name"]

            chunks = (
                chunk_csv_document(doc, cfg)
                if group["records"] else []
            )

            pg_existing = load_existing_chunks(
                conn, group_id, cfg
            )

            physical = compare_chunks(
                pg_existing, chunks
            )

            db_plans = {}
            db_existing = {}

            for db in DATABASES:

                existing = load_sync_rows(
                    conn, group_id, cfg, db
                )

                db_existing[db] = existing

                db_plans[db] = plan_database(
                    existing, chunks
                )

            physical_changes = sum(
                len(items)
                for action, items in physical.items()
                if action != "UNCHANGED"
            )

            pending = sum(
                len(items)
                for plan in db_plans.values()
                for action, items in plan.items()
                if action != "UNCHANGED"
            )

            embedding_count = (
                len(physical["INSERTED"])
                + len(physical["UPDATED"])
            )

            print(
                f"{name:<28} "
                f"chunk={len(chunks):>3} "
                f"PG fark={physical_changes:>3} "
                f"sync islem={pending:>3} "
                f"embedding={embedding_count:>3}"
            )

            plans.append({
                "group_id": group_id,
                "source": source,
                "version": version,
                "cfg": cfg,
                "name": name,
                "chunks": chunks,
                "physical": physical,
                "db_plans": db_plans,
                "db_existing": db_existing
            })

    return groups, source_count, plans


def run_check(since=None):

    print("=" * 70)
    print("CSV SENKRONIZASYON PIPELINE - CHECK")
    print("=" * 70)

    with psycopg.connect(**DB_CONFIG) as conn:

        conn.execute("""
            SET TRANSACTION ISOLATION LEVEL
            REPEATABLE READ, READ ONLY
        """)

        groups, source_count, plans = prepare_sync_plan(conn, since)

        totals = {
            db: Counter()
            for db in DATABASES
        }

        chunk_count = 0
        embedding_count = 0
        physical_changes = 0

        for entry in plans:

            chunk_count += len(entry["chunks"])

            physical = entry["physical"]

            embedding_count += (
                len(physical["INSERTED"])
                + len(physical["UPDATED"])
            )

            physical_changes += sum(
                len(items)
                for action, items in physical.items()
                if action != "UNCHANGED"
            )

            for db, plan in entry["db_plans"].items():

                for action, items in plan.items():
                    totals[db][action] += len(items)

        states = dict(conn.execute("""
            SELECT status, COUNT(*)
            FROM public.csv_vector_sync
            WHERE group_id = ANY(%s::integer[])
            GROUP BY status
        """, (
            [g[0] for g in groups],
        )).fetchall())

        tracked_count = sum(
            len(existing)
            for entry in plans
            for existing in entry["db_existing"].values()
        )

        if tracked_count != sum(states.values()):
            raise RuntimeError(
                "Plan disinda sync kayitlari bulundu."
            )

        print()
        print("=" * 78)
        print("VERITABANI BAZLI SENKRONIZASYON PLANI")
        print("=" * 78)

        print(
            f"{'DB':<12}"
            f"{'Insert':>8}"
            f"{'Update':>8}"
            f"{'Meta':>8}"
            f"{'Delete':>8}"
            f"{'Retry':>8}"
            f"{'Ayni':>8}"
        )

        total_pending = 0

        for db in DATABASES:

            t = totals[db]

            total_pending += sum(
                value for key, value in t.items()
                if key != "UNCHANGED"
            )

            print(
                f"{db:<12}"
                f"{t['INSERT']:>8}"
                f"{t['UPDATE']:>8}"
                f"{t['METADATA']:>8}"
                f"{t['DELETE']:>8}"
                f"{t['RETRY']:>8}"
                f"{t['UNCHANGED']:>8}"
            )

        print()
        print("=" * 70)
        print("SENKRONIZASYON KONTROLU TAMAMLANDI")
        print("=" * 70)
        print("Kaynak grup:", len(groups))
        print("Aktif kaynak kaydi:", source_count)
        print("Konfigurasyon:", len(CHUNK_CONFIGS))
        print("Vektor veritabani:", len(DATABASES))
        print("Toplam chunk:", chunk_count)
        print("Toplam sync kaydi:", tracked_count)
        print("Durumlar:", states)
        print("PGVector fiziksel fark:", physical_changes)
        print("Bekleyen sync islemi:", total_pending)
        print("Yeni embedding ihtiyaci:", embedding_count)

        if total_pending == 0 and physical_changes == 0:
            print("SONUC: SENKRONIZASYON GEREKMIYOR.")
        else:
            print("SONUC: SENKRONIZASYON GEREKIYOR.")

        print("Veritabaninda degisiklik yapilmadi.")
        print("Embedding uretilmedi.")
        print("=" * 70)


def get_sync_ids(conn, entry, db, chunks, db_id):

    existing = entry["db_existing"][db]
    ids = []

    for chunk in chunks:

        old = existing.get(chunk["id"])

        if old is not None:
            ids.append(old["sync_id"])
            continue

        row = conn.execute("""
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
                retry_count
            )
            VALUES (
                %s, %s, %s, %s, %s,
                %s, %s, %s, 'stale', 0
            )
            RETURNING id
        """, (
            entry["group_id"],
            entry["cfg"]["config_id"],
            chunk["chunk_index"],
            db_id,
            entry["name"],
            chunk["id"],
            chunk["doc_version"],
            chunk["content_hash"]
        )).fetchone()

        ids.append(row[0])

    return ids


def delete_verified(conn, entry, db, store, removed):

    from sync_retry import execute_with_retry
    from qdrant_client.models import PointIdsList

    name = entry["name"]
    group_id = entry["group_id"]

    ids = [r["id"] for r in removed]
    sync_ids = [r["sync_id"] for r in removed]

    expected_ids = {
        c["id"] for c in entry["chunks"]
    }

    if expected_ids.intersection(ids):
        raise RuntimeError("Aktif vektor silme girisimi.")

    table = sql.Identifier("public", name)

    def operation():

        if db == "pgvector":

            conn.execute(
                sql.SQL("""
                    DELETE FROM {}
                    WHERE doc_id = %s
                      AND id = ANY(%s::uuid[])
                """).format(table),
                (group_id, ids)
            )

        elif db == "qdrant":

            store.client.delete(
                collection_name=name,
                points_selector=PointIdsList(
                    points=ids
                ),
                wait=True
            )

        elif db == "chromadb":

            store.client.get_collection(
                name=name
            ).delete(ids=ids)

    def verify():

        if db == "pgvector":

            count = conn.execute(
                sql.SQL("""
                    SELECT COUNT(*)
                    FROM {}
                    WHERE id = ANY(%s::uuid[])
                """).format(table),
                (ids,)
            ).fetchone()[0]

            return count == 0

        if db == "qdrant":

            result = store.client.retrieve(
                collection_name=name,
                ids=ids,
                with_vectors=False,
                with_payload=False
            )

            return len(result) == 0

        if db == "chromadb":

            result = store.client.get_collection(
                name=name
            ).get(ids=ids, include=[])

            return len(result["ids"]) == 0

        return False

    result = execute_with_retry(
        conn,
        db,
        sync_ids,
        operation,
        verify
    )

    if result["status"] == "indexed":

        deleted = conn.execute("""
            DELETE FROM public.csv_vector_sync
            WHERE id = ANY(%s)
              AND group_id = %s
              AND collection_name = %s
        """, (sync_ids, group_id, name))

        if deleted.rowcount != len(sync_ids):
            raise RuntimeError("Sync silme sayisi hatali.")

    return result


def update_metadata_verified(
    conn, entry, db, store, chunks, sync_ids
):

    from sync_retry import execute_with_retry
    from vector_dbs import (
        build_metadata,
        build_chroma_metadata
    )
    from psycopg.types.json import Jsonb

    name = entry["name"]

    ids = [c["id"] for c in chunks]

    table = sql.Identifier("public", name)

    expected = {
        c["id"]: (
            c["doc_version"],
            c["content_hash"]
        )
        for c in chunks
    }

    def operation():

        if db == "pgvector":

            for c in chunks:

                result = conn.execute(
                    sql.SQL("""
                        UPDATE {}
                        SET doc_version = %s,
                            metadata = %s
                        WHERE id = %s
                          AND doc_id = %s
                          AND content_hash = %s
                    """).format(table),
                    (
                        c["doc_version"],
                        Jsonb(build_metadata(c)),
                        c["id"],
                        c["doc_id"],
                        c["content_hash"]
                    )
                )

                if result.rowcount != 1:
                    raise RuntimeError("PG metadata uyusmazligi.")

        elif db == "qdrant":

            for c in chunks:

                store.client.set_payload(
                    collection_name=name,
                    payload=build_metadata(c),
                    points=[c["id"]],
                    wait=True
                )

        elif db == "chromadb":

            store.client.get_collection(
                name=name
            ).update(
                ids=ids,
                metadatas=[
                    build_chroma_metadata(c)
                    for c in chunks
                ]
            )

    def verify():

        if db == "pgvector":

            rows = conn.execute(
                sql.SQL("""
                    SELECT id, doc_version, content_hash,
                           chunk_text
                    FROM {}
                    WHERE id = ANY(%s::uuid[])
                """).format(table),
                (ids,)
            ).fetchall()

            actual = {
                str(r[0]): (r[1], r[2].strip())
                for r in rows
            }

            texts = {
                str(r[0]): r[3] for r in rows
            }

        elif db == "qdrant":

            points = store.client.retrieve(
                collection_name=name,
                ids=ids,
                with_payload=True,
                with_vectors=False
            )

            actual = {
                str(p.id): (
                    p.payload["doc_version"],
                    p.payload["content_hash"]
                )
                for p in points
            }

            texts = {
                str(p.id): p.payload["chunk_text"]
                for p in points
            }

        elif db == "chromadb":

            data = store.client.get_collection(
                name=name
            ).get(
                ids=ids,
                include=["metadatas", "documents"]
            )

            actual = {
                str(i): (
                    m["doc_version"],
                    m["content_hash"]
                )
                for i, m in zip(
                    data["ids"], data["metadatas"]
                )
            }

            texts = dict(zip(
                data["ids"], data["documents"]
            ))

        else:
            return False

        if actual != expected:
            return False

        if texts != {
            c["id"]: c["chunk_text"]
            for c in chunks
        }:
            return False

        for c, sync_id in zip(chunks, sync_ids):

            result = conn.execute("""
                UPDATE public.csv_vector_sync
                SET doc_version = %s,
                    content_hash = %s
                WHERE id = %s
                  AND external_vector_id = %s
            """, (
                c["doc_version"],
                c["content_hash"],
                sync_id,
                c["id"]
            ))

            if result.rowcount != 1:
                raise RuntimeError("Sync metadata hatasi.")

        return True

    return execute_with_retry(
        conn, db, sync_ids, operation, verify
    )


def run_apply(since=None):

    import json

    print("=" * 70)
    print("CSV SENKRONIZASYON PIPELINE - APPLY")
    print("=" * 70)

    stats = Counter()
    embedder = None
    stores = {}

    with psycopg.connect(**DB_CONFIG) as conn:

        conn.execute("SET LOCAL lock_timeout = '10s'")

        locked = conn.execute("""
            SELECT pg_try_advisory_xact_lock(73620451)
        """).fetchone()[0]

        if not locked:
            raise RuntimeError(
                "Baska bir sync islemi calisiyor."
            )

        conn.execute("""
            SELECT doc_id
            FROM public.csv_document_group
            ORDER BY doc_id
            FOR UPDATE
        """).fetchall()

        groups, source_count, plans = prepare_sync_plan(conn, since)

        db_ids = {
            name: db_id
            for db_id, name in conn.execute("""
                SELECT vdb_id, LOWER(name)
                FROM public.vector_db
            """).fetchall()
        }

        tracked = sum(
            len(records)
            for entry in plans
            for records in entry["db_existing"].values()
        )

        actual_count = conn.execute("""
            SELECT COUNT(*)
            FROM public.csv_vector_sync
            WHERE group_id = ANY(%s::integer[])
        """, (
            [g[0] for g in groups],
        )).fetchone()[0]

        if tracked != actual_count:
            raise RuntimeError(
                "Plan disinda sync kaydi bulundu."
            )

        for entry in plans:

            name = entry["name"]

            physical = entry["physical"]
            db_plans = entry["db_plans"]

            pg_plan = db_plans["pgvector"]

            physical_full = (
                physical["INSERTED"]
                + physical["UPDATED"]
            )

            force_ids = {
                c["id"] for c in physical_full
            }

            if force_ids:

                for action in (
                    "UNCHANGED", "METADATA", "RETRY",
                    "INSERT", "UPDATE"
                ):
                    pg_plan[action] = [
                        c for c in pg_plan[action]
                        if c["id"] not in force_ids
                    ]

                pg_plan["UPDATE"].extend(physical_full)

            meta_ids = {
                c["id"] for c in physical["METADATA_ONLY"]
            }

            pg_extra_meta = [
                c for c in pg_plan["UNCHANGED"]
                if c["id"] in meta_ids
            ]

            pg_plan["UNCHANGED"] = [
                c for c in pg_plan["UNCHANGED"]
                if c["id"] not in meta_ids
            ]

            pg_plan["METADATA"].extend(pg_extra_meta)

            tracked_deletes = {
                c["id"] for c in pg_plan["DELETE"]
            }

            if any(
                c["id"] not in tracked_deletes
                for c in physical["DELETED"]
            ):
                raise RuntimeError(
                    f"Sync kaydi olmayan eski PG vektoru: {name}"
                )

            pending = sum(
                len(items)
                for plan in db_plans.values()
                for action, items in plan.items()
                if action != "UNCHANGED"
            )

            if pending == 0:
                continue

            print()
            print("-" * 65)
            print("Grup:", entry["source"])
            print("Koleksiyon:", name)
            print("Bekleyen islem:", pending)

            from sync_write import write_verified
            from vector_dbs import QdrantStore, ChromaStore

            required = {}

            for plan in db_plans.values():

                for action in ("INSERT", "UPDATE", "RETRY"):

                    for c in plan[action]:
                        required[c["id"]] = c

            vector_map = {}

            if required:

                cached = conn.execute(
                    sql.SQL("""
                        SELECT id, content_hash,
                               embedding::text
                        FROM {}
                        WHERE id = ANY(%s::uuid[])
                          AND doc_id = %s
                    """).format(
                        sql.Identifier("public", name)
                    ),
                    (list(required), entry["group_id"])
                ).fetchall()

                for vector_id, content_hash, value in cached:

                    key = str(vector_id)

                    if (
                        required[key]["content_hash"]
                        == content_hash.strip()
                    ):
                        vector_map[key] = json.loads(value)

                missing = [
                    c for key, c in required.items()
                    if key not in vector_map
                ]

                if missing:

                    if embedder is None:

                        from embedder import BGEM3Embedder

                        print("BGE-M3 yukleniyor...")

                        embedder = BGEM3Embedder(
                            use_fp16=False
                        )

                    vectors, elapsed = embedder.embed_texts(
                        [c["chunk_text"] for c in missing],
                        batch_size=4
                    )

                    if len(vectors) != len(missing):
                        raise RuntimeError(
                            "Embedding sayisi hatali."
                        )

                    for chunk, vector in zip(missing, vectors):

                        if len(vector) != 1024:
                            raise RuntimeError(
                                "Embedding boyutu hatali."
                            )

                        vector_map[chunk["id"]] = vector

                    stats["embedding"] += len(missing)

            for db in DATABASES:

                plan = db_plans[db]

                changed = (
                    plan["INSERT"]
                    + plan["UPDATE"]
                    + plan["RETRY"]
                )

                metadata = plan["METADATA"]
                removed = plan["DELETE"]

                if not changed and not metadata and not removed:
                    continue

                if db not in stores:

                    if db == "pgvector":
                        stores[db] = None

                    elif db == "qdrant":
                        stores[db] = QdrantStore()

                    elif db == "chromadb":
                        stores[db] = ChromaStore()

                store = stores[db]

                if changed:

                    sync_ids = get_sync_ids(
                        conn, entry, db,
                        changed, db_ids[db]
                    )

                    result = write_verified(
                        conn,
                        db,
                        name,
                        changed,
                        [vector_map[c["id"]] for c in changed],
                        sync_ids,
                        store
                    )

                    if result["status"] == "indexed":
                        stats["written"] += len(changed)
                    else:
                        stats["failed"] += len(changed)

                if metadata:

                    sync_ids = get_sync_ids(
                        conn, entry, db,
                        metadata, db_ids[db]
                    )

                    result = update_metadata_verified(
                        conn, entry, db, store,
                        metadata, sync_ids
                    )

                    if result["status"] == "indexed":
                        stats["metadata"] += len(metadata)
                    else:
                        stats["failed"] += len(metadata)

                if removed:

                    result = delete_verified(
                        conn, entry, db, store, removed
                    )

                    if result["status"] == "indexed":
                        stats["deleted"] += len(removed)
                    else:
                        stats["failed"] += len(removed)

        states = dict(conn.execute("""
            SELECT status, COUNT(*)
            FROM public.csv_vector_sync
            WHERE group_id = ANY(%s::integer[])
            GROUP BY status
        """, (
            [g[0] for g in groups],
        )).fetchall())

    print()
    print("=" * 70)
    print("CSV SENKRONIZASYON SONUCU")
    print("=" * 70)
    print("Kaynak kaydi:", source_count)
    print("Yeni embedding:", stats["embedding"])
    print("Yazilan vektor:", stats["written"])
    print("Metadata guncelleme:", stats["metadata"])
    print("Silinen vektor:", stats["deleted"])
    print("Basarisiz islem:", stats["failed"])
    print("Sync durumlari:", states)

    if stats["failed"] or any(
        status != "indexed" and count > 0
        for status, count in states.items()
    ):
        raise SystemExit(
            "UYARI: Tamamlanamayan sync islemleri var."
        )

    print("SENKRONIZASYON BASARILI")
    print("=" * 70)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    mode = parser.add_mutually_exclusive_group()

    mode.add_argument(
        "--check",
        action="store_true",
        help="Degisiklikleri sadece kontrol eder."
    )

    mode.add_argument(
        "--apply",
        action="store_true",
        help="Senkronizasyon islemlerini uygular."
    )

    parser.add_argument(
        "--since",
        default=None,
        help="Baslangic tarihi YYYY-MM-DD"
    )

    args = parser.parse_args()

    since = None

    if args.since is not None:

        from datetime import datetime

        try:
            parsed = datetime.strptime(
                args.since, "%Y-%m-%d"
            )

            if parsed.strftime("%Y-%m-%d") != args.since:
                raise ValueError()

            since = parsed.date()

        except ValueError:
            parser.error(
                "Gecersiz tarih. YYYY-MM-DD kullanin."
            )

    if args.apply:
        run_apply(since)
    else:
        run_check(since)
