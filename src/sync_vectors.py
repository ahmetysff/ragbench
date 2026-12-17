
import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import json
import uuid
import logging
from pathlib import Path
from datetime import datetime

import psycopg
from psycopg import sql
from psycopg.types.json import Jsonb

from runner import load_grouped_csv_documents
from embedder import BGEM3Embedder
from chunker import CHUNK_CONFIGS, chunk_csv_document
from sync_plan import build_document, compare_chunks

from vector_dbs import (
    PGVectorStore,
    QdrantStore,
    ChromaStore,
    build_metadata,
    build_chroma_metadata
)

from db_config import DB_CONFIG
from qdrant_client.models import PointIdsList

logging.getLogger(
    "chromadb.telemetry.product.posthog"
).setLevel(logging.CRITICAL)


def sync_vectors(conn, qdrant, chroma, name,
                 group_id, chunks, embedder):

    table = sql.Identifier(name)

    existing = {}

    rows = conn.execute(
        sql.SQL("""
            SELECT id, chunk_index, content_hash,
                   doc_version, metadata
            FROM {}
            WHERE doc_id = %s
        """).format(table),
        (group_id,)
    ).fetchall()

    for row in rows:
        existing[str(row[0])] = {
            "id": str(row[0]),
            "chunk_index": row[1],
            "content_hash": row[2].strip(),
            "doc_version": row[3],
            "metadata": row[4]
        }

    if any(c["doc_id"] != group_id for c in chunks):
        raise ValueError("Grup kimligi uyusmuyor.")

    actions = compare_chunks(existing, chunks)

    changed = (
        actions["INSERTED"]
        + actions["UPDATED"]
    )

    metadata_only = actions["METADATA_ONLY"]

    removed = [
        row["id"]
        for row in actions["DELETED"]
    ]

    collection = chroma._get_collection(name)

    if changed:

        texts = [c["chunk_text"] for c in changed]

        vectors, seconds = embedder.embed_texts(
            texts,
            batch_size=4
        )

        if len(vectors) != len(changed):
            raise ValueError("Embedding sayisi hatali.")

        if any(len(v) != 1024 for v in vectors):
            raise ValueError("Embedding boyutu hatali.")

        pg_rows = PGVectorStore.prepare_pg_rows(
            changed,
            vectors
        )

        PGVectorStore.write_pg_rows(
            conn,
            name,
            pg_rows,
            bulk=True
        )

        qdrant.upsert_chunks(name, changed, vectors)
        chroma.upsert_chunks(name, changed, vectors)

    for chunk in metadata_only:

        metadata = build_metadata(chunk)

        conn.execute(
            sql.SQL("""
                UPDATE {}
                SET doc_version = %s,
                    metadata = %s
                WHERE id = %s
                  AND doc_id = %s
            """).format(table),
            (
                chunk["doc_version"],
                Jsonb(metadata),
                chunk["id"],
                group_id
            )
        )

        qdrant.client.set_payload(
            collection_name=name,
            payload=metadata,
            points=[chunk["id"]],
            wait=True
        )

    if metadata_only:

        collection.update(
            ids=[c["id"] for c in metadata_only],
            metadatas=[
                build_chroma_metadata(c)
                for c in metadata_only
            ]
        )

    if removed:

        conn.execute(
            sql.SQL("""
                DELETE FROM {}
                WHERE doc_id = %s
                  AND id = ANY(%s::uuid[])
            """).format(table),
            (group_id, removed)
        )

        qdrant.client.delete(
            collection_name=name,
            points_selector=PointIdsList(
                points=removed
            ),
            wait=True
        )

        collection.delete(ids=removed)

    return {
        "inserted": len(actions["INSERTED"]),
        "updated": len(actions["UPDATED"]),
        "metadata_only": len(metadata_only),
        "unchanged": len(actions["UNCHANGED"]),
        "deleted": len(removed),
        "embedding": len(changed),
        "total": len(chunks)
    }


def verify(conn, qdrant, chroma, name, chunks):

    expected = {
        c["id"]: (
            c["content_hash"],
            c["doc_version"],
            c["chunk_text"]
        )
        for c in chunks
    }

    pg_rows = conn.execute(
        sql.SQL("""
            SELECT id, content_hash,
                   doc_version, chunk_text
            FROM {}
        """).format(sql.Identifier(name))
    ).fetchall()

    pg = {
        str(r[0]): (r[1].strip(), r[2], r[3])
        for r in pg_rows
    }

    points, offset = qdrant.client.scroll(
        collection_name=name,
        limit=1000,
        with_payload=True,
        with_vectors=False
    )

    if offset is not None:
        raise ValueError("Beklenmeyen Qdrant kayit sayisi.")

    q = {
        str(p.id): (
            p.payload["content_hash"],
            p.payload["doc_version"],
            p.payload["chunk_text"]
        )
        for p in points
    }

    result = chroma.client.get_collection(
        name=name
    ).get(include=["metadatas", "documents"])

    ch = {
        str(i): (
            m["content_hash"],
            m["doc_version"],
            text
        )
        for i, m, text in zip(
            result["ids"],
            result["metadatas"],
            result["documents"]
        )
    }

    for db, actual in [
        ("PGVector", pg),
        ("Qdrant", q),
        ("ChromaDB", ch)
    ]:

        if actual != expected:
            raise ValueError(
                f"{db} veri tutarliligi hatasi."
            )

        print(f"  {db}: {len(actual)} kayit - OK")


def main():

    print("=" * 65)
    print("GERCEK VEKTOR SENKRONIZASYON TESTI")
    print("=" * 65)

    name = "csv_sync_test_" + uuid.uuid4().hex[:12]

    cfg = next(
        c for c in CHUNK_CONFIGS
        if c["collection_name"] == "chunks_200_nov"
    )

    group_id = 900001

    records = [
        {
            "doc_id": 900001,
            "title": "TEST-001",
            "body": (
                "The application must validate user credentials "
                "before granting access to the secure dashboard. "
            ) * 25
        }
    ]

    print("BGE-M3 modeli yukleniyor...")

    embedder = BGEM3Embedder(use_fp16=False)

    print("Model yuklendi.")

    qdrant = QdrantStore()

    chroma = ChromaStore(
        persist_dir="exports/sync_test_chroma"
    )

    results = []

    q_created = False
    ch_created = False

    with psycopg.connect(**DB_CONFIG) as conn:

        try:

            conn.execute(
                sql.SQL("""
                    CREATE TEMP TABLE {} (
                        LIKE public.csv_v2_chunks_200_nov
                        INCLUDING ALL
                    ) ON COMMIT DROP
                """).format(sql.Identifier(name))
            )

            if qdrant.client.collection_exists(name):
                raise RuntimeError("Test adi zaten mevcut.")

            if name in chroma.client.list_collections():
                raise RuntimeError("Chroma test adi mevcut.")

            qdrant.ensure_collection(name)
            q_created = True

            chroma._get_collection(name)
            ch_created = True

            def run(scenario, version, current):

                print()
                print("=" * 65)
                print("SENARYO:", scenario)
                print("Versiyon:", version)

                if current:

                    group = {
                        "doc_id": group_id,
                        "title": "TEST",
                        "version": version,
                        "records": current
                    }

                    doc = build_document(group)

                    chunks = chunk_csv_document(doc, cfg)

                else:
                    chunks = []

                stats = sync_vectors(
                    conn, qdrant, chroma,
                    name, group_id, chunks, embedder
                )

                for key, value in stats.items():
                    print(f"{key:<18}: {value}")

                verify(
                    conn, qdrant, chroma,
                    name, chunks
                )

                results.append({
                    "scenario": scenario,
                    "version": version,
                    **stats,
                    "verified": True
                })

                return stats

            initial = run("INITIAL", 1, records)

            if initial["inserted"] < 2:
                raise ValueError("Test verisi yetersiz.")

            same = run("NO_CHANGE", 1, records)

            if same["embedding"] != 0:
                raise ValueError("Gereksiz embedding.")

            records.append({
                "doc_id": 900002,
                "title": "TEST-002",
                "body": (
                    "Password reset requests must expire "
                    "after fifteen minutes for security. "
                ) * 25
            })

            added = run("INSERT", 2, records)

            if added["inserted"] < 1:
                raise ValueError("INSERT testi basarisiz.")

            records[-1]["body"] = (
                "Account recovery requires confirmation "
                "using a verified email address. "
            ) * 25

            updated = run("UPDATE", 3, records)

            if updated["updated"] < 1:
                raise ValueError("UPDATE testi basarisiz.")

            if updated["metadata_only"] < 1:
                raise ValueError("Metadata testi basarisiz.")

            records.pop()

            deleted = run("DELETE_RECORD", 4, records)

            if deleted["deleted"] < 1:
                raise ValueError("DELETE testi basarisiz.")

            empty = run("DELETE_DOCUMENT", 5, [])

            if empty["total"] != 0:
                raise ValueError("Dokuman silinemedi.")

            if empty["deleted"] < 1:
                raise ValueError("Vektorler silinemedi.")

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

    output = Path("exports")
    output.mkdir(exist_ok=True)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    file = output / f"sync_vectors_test_{stamp}.json"

    with file.open("x", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print()
    print("=" * 65)
    print("VEKTOR SENKRONIZASYON TESTI TAMAMLANDI")
    print("=" * 65)
    print("Test senaryosu:", len(results))
    print("Veritabani: 3")
    print("Toplam dogrulama:", len(results) * 3)
    print("INSERT: BASARILI")
    print("UPDATE: BASARILI")
    print("DELETE: BASARILI")
    print("HASH KONTROLU: BASARILI")
    print("METADATA GUNCELLEME: BASARILI")
    print("Gecici test tablosu ve koleksiyonlari kaldirildi.")
    print("Orijinal indeksler korunuyor.")
    print("Sonuc dosyasi:", file)
    print("=" * 65)


if __name__ == "__main__":
    main()
