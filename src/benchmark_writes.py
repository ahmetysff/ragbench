
import os

os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["HF_HUB_OFFLINE"] = "1"

import csv
import json
import time
import uuid
import logging
import urllib.request

from pathlib import Path
from datetime import datetime
from statistics import mean, stdev

import psycopg
from psycopg import sql

from vector_dbs import (
    PGVectorStore,
    QdrantStore,
    ChromaStore,
    PointStruct,
    VectorParams,
    Distance,
    HnswConfigDiff,
    OptimizersConfigDiff,
    build_metadata,
    build_chroma_metadata,
    DB_CONFIG
)

from gold_chunks import COLLECTIONS

logging.getLogger(
    "chromadb.telemetry.product.posthog"
).setLevel(logging.CRITICAL)

METHODS = [
    "PGVector_Single",
    "PGVector_Bulk",
    "Qdrant",
    "ChromaDB"
]

REPEATS = 3


def load_data(conn, source):

    rows = conn.execute(
        sql.SQL("""
            SELECT id,
                   doc_id,
                   doc_version,
                   chunk_index,
                   chunk_text,
                   token_count,
                   content_hash,
                   metadata,
                   embedding::text
            FROM {}
            ORDER BY doc_id, chunk_index
        """).format(sql.Identifier(source))
    ).fetchall()

    if len(rows) != COLLECTIONS[source]:
        raise ValueError(
            f"Kaynak sayisi hatali: {source}"
        )

    chunks = []
    vectors = []

    for row in rows:

        chunks.append({
            **row[7],
            "id": str(row[0]),
            "doc_id": row[1],
            "doc_version": row[2],
            "chunk_index": row[3],
            "chunk_text": row[4],
            "token_count": row[5],
            "content_hash": row[6].strip()
        })

        vector = json.loads(row[8])

        if len(vector) != 1024:
            raise ValueError("Vektor boyutu hatali.")

        vectors.append(vector)

    return chunks, vectors


def pg_test(conn, source, chunks, vectors, bulk):

    name = "wb_pg_" + uuid.uuid4().hex

    table = sql.Identifier("public", name)

    rows = PGVectorStore.prepare_pg_rows(
        chunks, vectors
    )

    conn.execute(
        sql.SQL("""
            CREATE TABLE {} (
                LIKE {} INCLUDING ALL
            )
        """).format(
            table,
            sql.Identifier("public", source)
        )
    )

    try:

        conn.execute(
            sql.SQL("""
                ALTER TABLE {}
                ADD FOREIGN KEY (doc_id)
                REFERENCES public.csv_document_group(doc_id)
                ON DELETE CASCADE
            """).format(table)
        )

        start = time.perf_counter()

        PGVectorStore.write_pg_rows(
            conn,
            name,
            rows,
            bulk=bulk
        )

        elapsed = time.perf_counter() - start

        actual = {
            str(row[0]): row[1].strip()
            for row in conn.execute(
                sql.SQL(
                    "SELECT id, content_hash FROM {}"
                ).format(table)
            ).fetchall()
        }

        expected = {
            c["id"]: c["content_hash"]
            for c in chunks
        }

        if actual != expected:
            raise ValueError("PGVector veri hatasi.")

        return elapsed, elapsed

    finally:

        conn.execute(
            sql.SQL("DROP TABLE {}").format(table)
        )


def qdrant_info(name):

    url = (
        "http://localhost:6333/collections/"
        + name
    )

    with urllib.request.urlopen(
        url, timeout=15
    ) as response:
        return json.load(response)["result"]


def qdrant_test(client, chunks, vectors):

    name = "wb_qd_" + uuid.uuid4().hex

    points = [
        PointStruct(
            id=c["id"],
            vector=v,
            payload={
                **build_metadata(c),
                "chunk_text": c["chunk_text"]
            }
        )
        for c, v in zip(chunks, vectors)
    ]

    created = client.create_collection(
        collection_name=name,
        vectors_config=VectorParams(
            size=1024,
            distance=Distance.COSINE
        ),
        hnsw_config=HnswConfigDiff(
            m=16,
            ef_construct=100,
            full_scan_threshold=10
        ),
        optimizers_config=OptimizersConfigDiff(
            indexing_threshold=1
        )
    )

    if not created:
        raise ValueError(
            "Qdrant test koleksiyonu olusturulamadi."
        )

    try:

        start = time.perf_counter()

        client.upsert(
            collection_name=name,
            points=points,
            wait=True
        )

        elapsed = time.perf_counter() - start

        deadline = time.perf_counter() + 90

        while True:

            info = qdrant_info(name)

            if (
                info.get("indexed_vectors_count", 0)
                == len(chunks)
                and info.get("status") == "green"
            ):
                break

            if time.perf_counter() >= deadline:
                raise TimeoutError(
                    "Qdrant indeksleme zaman asimi."
                )

            time.sleep(0.1)

        ready = time.perf_counter() - start

        records, offset = client.scroll(
            collection_name=name,
            limit=len(chunks) + 1,
            with_vectors=False,
            with_payload=True
        )

        actual = {
            str(p.id): p.payload["content_hash"]
            for p in records
        }

        expected = {
            c["id"]: c["content_hash"]
            for c in chunks
        }

        if actual != expected or offset is not None:
            raise ValueError("Qdrant veri hatasi.")

        return elapsed, ready

    finally:

        client.delete_collection(
            collection_name=name
        )


def chroma_test(client, chunks, vectors):

    name = "wb_ch_" + uuid.uuid4().hex

    ids = [c["id"] for c in chunks]

    documents = [
        c["chunk_text"] for c in chunks
    ]

    metadatas = [
        build_chroma_metadata(c)
        for c in chunks
    ]

    collection = client.create_collection(
        name=name,
        metadata={
            "hnsw:space": "cosine",
            "hnsw:M": 16,
            "hnsw:construction_ef": 100,
            "hnsw:search_ef": 64,
            "hnsw:batch_size": 3,
            "hnsw:sync_threshold": 10
        }
    )

    try:

        start = time.perf_counter()

        collection.upsert(
            ids=ids,
            embeddings=vectors,
            documents=documents,
            metadatas=metadatas
        )

        elapsed = time.perf_counter() - start

        data = collection.get(
            include=["metadatas"]
        )

        actual = {
            i: m["content_hash"]
            for i, m in zip(
                data["ids"],
                data["metadatas"]
            )
        }

        expected = {
            c["id"]: c["content_hash"]
            for c in chunks
        }

        if actual != expected:
            raise ValueError("ChromaDB veri hatasi.")

        return elapsed, None

    finally:

        client.delete_collection(name=name)


def main():

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    folder = Path("exports")
    folder.mkdir(exist_ok=True)

    raw_path = folder / (
        f"write_benchmark_raw_{stamp}.csv"
    )

    summary_path = folder / (
        f"write_benchmark_summary_{stamp}.csv"
    )

    chroma_path = folder / (
        f"write_test_chroma_{stamp}"
    )

    chroma_path.mkdir(exist_ok=False)

    results = []

    total_start = time.perf_counter()

    print("=" * 65)
    print("RAGBENCH WRITE PERFORMANCE TEST")
    print("=" * 65)
    print("Toplam olcum: 72")
    print("Yeniden embedding: HAYIR")

    qdrant = QdrantStore().client

    chroma = ChromaStore(
        persist_dir=str(chroma_path)
    ).client

    try:

        with psycopg.connect(
            **DB_CONFIG,
            autocommit=True
        ) as conn:

            conn.execute(
                "SET search_path TO public"
            )

            print("Vektorler okunuyor...")

            datasets = {
                name: load_data(conn, name)
                for name in COLLECTIONS
            }

            total = sum(
                len(data[0])
                for data in datasets.values()
            )

            expected_total = sum(COLLECTIONS.values())

            if total != expected_total:
                raise ValueError(
                    f"Beklenen {expected_total}, bulunan {total}"
                )

            print(f"{total} vektor hazir.")

            counter = 0

            with raw_path.open(
                "x",
                newline="",
                encoding="utf-8-sig"
            ) as file:

                fields = [
                    "repeat",
                    "method",
                    "collection",
                    "chunk_count",
                    "write_seconds",
                    "index_ready_seconds",
                    "vectors_per_second",
                    "verified"
                ]

                writer = csv.DictWriter(
                    file,
                    fieldnames=fields
                )

                writer.writeheader()

                for repeat in range(REPEATS):

                    print()
                    print("=" * 65)
                    print(f"TEKRAR {repeat + 1}/3")

                    for idx, source in enumerate(
                        COLLECTIONS
                    ):

                        chunks, vectors = datasets[source]

                        shift = (repeat + idx) % 4

                        order = (
                            METHODS[shift:]
                            + METHODS[:shift]
                        )

                        for method in order:

                            counter += 1

                            print()
                            print(
                                f"[{counter}/72] "
                                f"{method} | {source}"
                            )

                            if method == "PGVector_Single":

                                elapsed, ready = pg_test(
                                    conn,
                                    source,
                                    chunks,
                                    vectors,
                                    bulk=False
                                )

                            elif method == "PGVector_Bulk":

                                elapsed, ready = pg_test(
                                    conn,
                                    source,
                                    chunks,
                                    vectors,
                                    bulk=True
                                )

                            elif method == "Qdrant":

                                elapsed, ready = qdrant_test(
                                    qdrant,
                                    chunks,
                                    vectors
                                )

                            else:

                                elapsed, ready = chroma_test(
                                    chroma,
                                    chunks,
                                    vectors
                                )

                            row = {
                                "repeat": repeat + 1,
                                "method": method,
                                "collection": source,
                                "chunk_count": len(chunks),
                                "write_seconds": round(
                                    elapsed, 6
                                ),
                                "index_ready_seconds": (
                                    round(ready, 6)
                                    if ready is not None
                                    else ""
                                ),
                                "vectors_per_second": round(
                                    len(chunks) / elapsed, 3
                                ),
                                "verified": True
                            }

                            results.append(row)

                            writer.writerow(row)
                            file.flush()

                            print(
                                f"Yazma: {elapsed:.6f} sn"
                            )

                            if ready is not None:
                                print(
                                    f"Indeks hazir: "
                                    f"{ready:.6f} sn"
                                )

                            print("ID ve hash: OK")

    finally:
        qdrant.close()

    if len(results) != 72:
        raise ValueError("Eksik olcum bulundu.")

    summaries = []

    for source in COLLECTIONS:

        for method in METHODS:

            rows = [
                row for row in results
                if row["method"] == method
                and row["collection"] == source
            ]

            if len(rows) != 3:
                raise ValueError("Eksik tekrar.")

            times = [
                r["write_seconds"] for r in rows
            ]

            ready_times = [
                r["index_ready_seconds"]
                for r in rows
                if r["index_ready_seconds"] != ""
            ]

            summaries.append({
                "method": method,
                "collection": source,
                "chunk_count": COLLECTIONS[source],
                "repeats": 3,
                "mean_write_s": round(
                    mean(times), 6
                ),
                "std_write_s": round(
                    stdev(times), 6
                ),
                "min_write_s": min(times),
                "max_write_s": max(times),
                "mean_index_ready_s": (
                    round(mean(ready_times), 6)
                    if ready_times else ""
                ),
                "vectors_per_second": round(
                    COLLECTIONS[source] / mean(times),
                    3
                )
            })

    with summary_path.open(
        "x",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(summaries[0].keys())
        )

        writer.writeheader()
        writer.writerows(summaries)

    print()
    print("=" * 65)
    print("ORTALAMA TOPLAM YAZMA SURELERI")
    print("=" * 65)

    totals = {}

    for method in METHODS:

        seconds = sum(
            r["mean_write_s"]
            for r in summaries
            if r["method"] == method
        )

        totals[method] = seconds

        print(
            f"{method:<22} {seconds:.6f} sn"
        )

    speedup = (
        totals["PGVector_Single"]
        / totals["PGVector_Bulk"]
    )

    reduction = (
        1 - totals["PGVector_Bulk"]
        / totals["PGVector_Single"]
    ) * 100

    print()
    print("=" * 65)
    print("WRITE BENCHMARK TAMAMLANDI")
    print("=" * 65)
    print("Toplam olcum:", len(results))
    print("Toplam ozet:", len(summaries))
    print(
        "Toplam vektor yazimi:",
        sum(r["chunk_count"] for r in results)
    )
    print(
        "PGVector hizlanma:",
        round(speedup, 2),
        "kat"
    )
    print(
        "PGVector sure azalmasi:",
        round(reduction, 2),
        "%"
    )

    print("Ham sonuc:", raw_path)
    print("Ozet sonuc:", summary_path)

    print(
        "Deney suresi:",
        round(time.perf_counter() - total_start, 2),
        "sn"
    )


if __name__ == "__main__":
    main()
