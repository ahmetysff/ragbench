
import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import csv
import json
import time
import math
import uuid
import random
import logging
import urllib.request

from pathlib import Path
from datetime import datetime
from collections import defaultdict
from statistics import mean, stdev

import psycopg
from qdrant_client import QdrantClient as ExcelGrpcClient
# EXCEL_QDRANT_GRPC_SEARCH
import numpy as np
from pgvector.psycopg import register_vector
# BINARY_PGVECTOR_SEARCH
from psycopg import sql

from runner import TEST_QUERIES
from embedder import BGEM3Embedder
from chunker import CHUNK_CONFIGS, chunk_document

from metrics import (
    precision_at_k,
    recall_at_k,
    reciprocal_rank
)

from vector_dbs import (
    PGVectorStore,
    QdrantStore,
    ChromaStore,
    PointStruct,
    VectorParams,
    Distance,
    HnswConfigDiff,
    OptimizersConfigDiff,
    SearchParams,
    build_metadata,
    build_chroma_metadata
)

from db_config import DB_CONFIG

logging.getLogger(
    "chromadb.telemetry.product.posthog"
).setLevel(logging.CRITICAL)

EXCEL_FILE = "smartestqa_db_odev_1.xlsx"

DATABASES = [
    "PGVector",
    "Qdrant",
    "ChromaDB"
]

REPEATS = 3
K = 5
WARMUP = 5

EXPECTED = {
    "chunks_200_nov": 335,
    "chunks_200_ov": 335,
    "chunks_500_nov": 133,
    "chunks_500_ov": 134,
    "chunks_1000_nov": 70,
    "chunks_1000_ov": 76
}


def save_csv(path, rows):

    if not rows:
        raise RuntimeError("Bos sonuc.")

    with path.open(
        "x",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


def percentile95(values):

    values = sorted(values)

    return values[
        max(0, math.ceil(len(values) * 0.95) - 1)
    ]


def protected_counts(conn):

    result = {}

    for name in [
        "source_document",
        "csv_vector_sync",
        "query_set",
        "experiment",
        "result",
        *EXPECTED.keys(),
        *["csv_v2_" + x for x in EXPECTED]
    ]:

        result[name] = conn.execute(
            sql.SQL(
                "SELECT COUNT(*) FROM {}"
            ).format(
                sql.Identifier("public", name)
            )
        ).fetchone()[0]

    return result


def load_excel(conn):

    rows = conn.execute("""
        SELECT doc_id, title, body, source_sheet
        FROM public.source_document
        WHERE source_file = %s
          AND is_deleted = FALSE
        ORDER BY doc_id
    """, (EXCEL_FILE,)).fetchall()

    if len(rows) != 830:
        raise RuntimeError(
            f"830 Excel kaydi bekleniyor. Bulunan: {len(rows)}"
        )

    groups = defaultdict(list)

    for doc_id, title, body, sheet in rows:

        if not sheet or not body:
            raise RuntimeError("Eksik Excel kaydi.")

        groups[sheet.strip()].append(
            body.strip()
        )

    if len(groups) != 13:
        raise RuntimeError(
            f"13 sayfa bekleniyor. Bulunan: {len(groups)}"
        )

    docs = []

    for i, (title, bodies) in enumerate(
        sorted(groups.items()),
        start=1
    ):

        docs.append({
            "doc_id": i,
            "version": 1,
            "title": title,
            "body": (
                f"Sayfa: {title}\n\n"
                + "\n".join(bodies)
            )
        })

    return docs


def prepare_chunks(docs):

    prepared = {}

    for cfg in CHUNK_CONFIGS:

        name = cfg["collection_name"]

        chunks = []

        for doc in docs:

            chunks.extend(
                chunk_document(
                    doc_id=doc["doc_id"],
                    doc_version=doc["version"],
                    body=doc["body"],
                    config_id=cfg["config_id"],
                    chunk_size=cfg["chunk_size"],
                    overlap=cfg["overlap"]
                )
            )

        if len(chunks) != EXPECTED[name]:
            raise RuntimeError(
                f"{name}: beklenen {EXPECTED[name]}, "
                f"bulunan {len(chunks)}"
            )

        if len({c["id"] for c in chunks}) != len(chunks):
            raise RuntimeError("Tekrarlanan chunk ID.")

        if len({c["doc_id"] for c in chunks}) != 13:
            raise RuntimeError("Eksik Excel sayfasi.")

        print(
            f"[OK] {name:<20} {len(chunks)} chunk"
        )

        prepared[name] = chunks

    return prepared


def wait_qdrant(name, expected):

    deadline = time.perf_counter() + 90

    while True:

        url = "http://localhost:6333/collections/" + name

        with urllib.request.urlopen(
            url,
            timeout=15
        ) as response:

            info = json.load(response)["result"]

        if (
            info["status"] == "green"
            and info.get("indexed_vectors_count", 0)
                == expected
        ):
            return

        if time.perf_counter() > deadline:
            raise RuntimeError(
                f"Qdrant HNSW zaman asimi: {name}"
            )

        time.sleep(0.25)


def create_pg_table(conn, name, source):

    conn.execute(
        sql.SQL("""
            CREATE TEMP TABLE {} (
                LIKE {} INCLUDING ALL
            ) ON COMMIT PRESERVE ROWS
        """).format(
            sql.Identifier(name),
            sql.Identifier("public", source)
        )
    )


def run_one(
    conn,
    qdrant,
    chroma,
    cfg,
    chunks,
    vectors,
    query_vectors,
    questions,
    database,
    repeat,
    embedding_time
):

    source = cfg["collection_name"]

    name = "excel_v2_test_" + uuid.uuid4().hex

    if not name.startswith("excel_v2_test_"):
        raise RuntimeError("Guvenlik kontrolu basarisiz.")

    table = sql.Identifier("pg_temp", name)

    ids = [c["id"] for c in chunks]
    texts = [c["chunk_text"] for c in chunks]

    mapping = {
        c["id"]: c["doc_id"]
        for c in chunks
    }

    expected_hashes = {
        c["id"]: c["content_hash"]
        for c in chunks
    }

    pg_created = False
    q_created = False
    excel_grpc = None
    ch_created = False

    collection = None

    try:

        if database == "PGVector":

            create_pg_table(conn, name, source)
            pg_created = True

            rows = PGVectorStore.prepare_pg_rows(
                chunks, vectors
            )

            start = time.perf_counter()

            PGVectorStore.write_pg_rows(
                conn,
                name,
                rows,
                bulk=True
            )

            write_s = time.perf_counter() - start

            ready_s = write_s

            conn.execute(
                sql.SQL("ANALYZE {}").format(table)
            )

            actual = {
                str(r[0]): r[1].strip()
                for r in conn.execute(
                    sql.SQL("""
                        SELECT id, content_hash
                        FROM {}
                    """).format(table)
                ).fetchall()
            }

            pg_query = sql.SQL("""
                SELECT id,
                       1 - (embedding <=> %(v)b::vector)
                FROM {}
                ORDER BY embedding <=> %(v)b::vector
                LIMIT %(k)s
            """).format(table)

            test_vec = np.ascontiguousarray(query_vectors[0], dtype=np.float32)

            plan = conn.execute(
                sql.SQL("EXPLAIN (FORMAT JSON) ")
                + pg_query,
                {"v": test_vec, "k": int(K)}
            ).fetchone()[0]

            if "Index Scan" not in json.dumps(plan):
                raise RuntimeError(
                    "PGVector HNSW kullanilmiyor."
                )

        elif database == "Qdrant":

            if qdrant.client.collection_exists(name):
                raise RuntimeError("Test adi zaten mevcut.")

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

            created = qdrant.client.create_collection(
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
                raise RuntimeError(
                    "Qdrant koleksiyonu olusturulamadi."
                )

            q_created = True

            start = time.perf_counter()

            qdrant.client.upsert(
                collection_name=name,
                points=points,
                wait=True
            )

            write_s = time.perf_counter() - start

            wait_qdrant(name, len(chunks))

            excel_grpc = ExcelGrpcClient(
                host="127.0.0.1",
                port=6333,
                grpc_port=6334,
                prefer_grpc=True,
                timeout=30
            )

            ready_s = time.perf_counter() - start

            stored, offset = qdrant.client.scroll(
                collection_name=name,
                limit=len(chunks) + 1,
                with_payload=True,
                with_vectors=False
            )

            if offset is not None:
                raise RuntimeError("Fazla Qdrant kaydi.")

            actual = {
                str(p.id): p.payload["content_hash"]
                for p in stored
            }

        elif database == "ChromaDB":

            collection = chroma.client.create_collection(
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

            ch_created = True

            metadata = [
                build_chroma_metadata(c)
                for c in chunks
            ]

            start = time.perf_counter()

            collection.upsert(
                ids=ids,
                embeddings=vectors,
                documents=texts,
                metadatas=metadata
            )

            write_s = time.perf_counter() - start

            ready_s = None

            data = collection.get(
                include=["metadatas"]
            )

            actual = {
                str(i): m["content_hash"]
                for i, m in zip(
                    data["ids"], data["metadatas"]
                )
            }

        else:
            raise RuntimeError("Bilinmeyen DB.")

        if actual != expected_hashes:
            raise RuntimeError(
                f"{database}: ID veya hash uyusmazligi."
            )

        def search(vector):

            if database == "PGVector":

                vector_bin = np.ascontiguousarray(
                    vector, dtype=np.float32
                )

                start_ns = time.perf_counter_ns()

                result = conn.execute(
                    pg_query,
                    {"v": vector_bin, "k": int(K)}
                ).fetchall()

                end_ns = time.perf_counter_ns()

                hit_ids = [
                    str(row[0]) for row in result
                ]

            elif database == "Qdrant":

                params = SearchParams(
                    hnsw_ef=64,
                    exact=False
                )

                start_ns = time.perf_counter_ns()

                result = excel_grpc.search(
                    collection_name=name,
                    query_vector=vector,
                    limit=K,
                    search_params=params,
                    with_payload=False,
                    with_vectors=False
                )

                end_ns = time.perf_counter_ns()

                hit_ids = [
                    str(row.id) for row in result
                ]

            else:

                start_ns = time.perf_counter_ns()

                result = collection.query(
                    query_embeddings=[vector],
                    n_results=K,
                    include=["distances"]
                )

                end_ns = time.perf_counter_ns()

                hit_ids = [
                    str(i) for i in result["ids"][0]
                ]

            if len(hit_ids) != K:
                raise RuntimeError(
                    "Eksik arama sonucu."
                )

            if len(set(hit_ids)) != K:
                raise RuntimeError(
                    "Tekrarlanan arama sonucu."
                )

            if any(i not in mapping for i in hit_ids):
                raise RuntimeError(
                    "Beklenmeyen vektor kimligi."
                )

            elapsed_ms = (end_ns - start_ns) / 1_000_000

            return hit_ids, elapsed_ms

        order = list(range(len(questions)))

        random.Random(
            20261218 + repeat
        ).shuffle(order)

        for i in order[:WARMUP]:
            search(query_vectors[i])

        latencies = []
        precision = []
        recall = []
        mrr = []
        details = []

        for i in order:

            q = questions[i]

            hit_ids, latency = search(
                query_vectors[i]
            )

            docs = [
                mapping[x] for x in hit_ids
            ]

            p = precision_at_k(
                docs, q["gold_ids"], K
            )

            r = recall_at_k(
                docs, q["gold_ids"], K
            )

            rr = reciprocal_rank(
                docs, q["gold_ids"]
            )

            precision.append(p)
            recall.append(r)
            mrr.append(rr)
            latencies.append(latency)

            details.append({
                "database": database,
                "collection": source,
                "repeat": repeat,
                "question_no": i + 1,
                "latency_ms": round(latency, 6),
                "precision_at_5": p,
                "recall_at_5": r,
                "mrr": rr,
                "retrieved_ids": json.dumps(hit_ids)
            })

        result = {
            "database": database,
            "collection": source,
            "chunk_size": cfg["chunk_size"],
            "overlap": cfg["overlap"],
            "chunk_count": len(chunks),
            "repeat": repeat,
            "write_s": round(write_s, 6),
            "index_ready_s": (
                round(ready_s, 6)
                if ready_s is not None else None
            ),
            "avg_ms": round(mean(latencies), 6),
            "p95_ms": round(
                percentile95(latencies), 6
            ),
            "precision": mean(precision),
            "recall": mean(recall),
            "mrr": mean(mrr),
            "embedding_time_s": embedding_time
        }

        print(
            f"  Yazma: {write_s:.4f} sn | "
            f"Arama: {mean(latencies):.3f} ms | "
            f"Recall: {mean(recall):.4f}"
        )

        return result, details

    finally:

        if excel_grpc is not None:
            try:
                excel_grpc.close()
            except Exception as exc:
                print("gRPC kapatma uyarisi:", exc)

        if pg_created:

            conn.execute(
                sql.SQL("DROP TABLE {}").format(
                    table
                )
            )

        if q_created:

            qdrant.client.delete_collection(
                collection_name=name
            )

        if ch_created:

            chroma.client.delete_collection(
                name=name
            )


def main():

    started = time.perf_counter()

    print("=" * 70)
    print("EXCEL V2 - IZOLE BENCHMARK")
    print("=" * 70)

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    folder = Path("exports") / f"excel_v2_{stamp}"

    folder.mkdir(
        parents=True,
        exist_ok=False
    )

    print("Sonuc klasoru:", folder)

    with psycopg.connect(
        **DB_CONFIG,
        autocommit=True,
        connect_timeout=10
    ) as conn:

        register_vector(conn)

        conn.execute(
            "SELECT '[1,2,3]'::vector"
        )

        conn.execute(
            "SET hnsw.ef_search = 64"
        )

        conn.execute(
            "SET enable_seqscan = off"
        )

        print()
        print("1 - Mevcut kayit sayilari kontrol ediliyor...")

        before = protected_counts(conn)

        print("Kaynak:", before["source_document"])
        print("Sync:", before["csv_vector_sync"])
        print("Soru:", before["query_set"])
        print("Deney:", before["experiment"])

        docs = load_excel(conn)

        print()
        print("Excel kaydi: 830")
        print("Excel grubu:", len(docs))

        questions = []

        for item in TEST_QUERIES:

            keyword = item["match_keyword"].lower()

            gold = {
                doc["doc_id"]
                for doc in docs
                if (
                    keyword in doc["title"].lower()
                    or keyword in doc["body"].lower()
                )
            }

            if not gold:
                raise RuntimeError(
                    f"Gold bulunamadi: {keyword}"
                )

            questions.append({
                "query": item["query"],
                "gold_ids": gold
            })

        if len(questions) != 5:
            raise RuntimeError("5 soru bekleniyor.")

        print("Excel soru sayisi:", len(questions))

        print()
        print("2 - Chunk sayilari dogrulaniyor...")

        prepared = prepare_chunks(docs)

        total_chunks = sum(
            len(c) for c in prepared.values()
        )

        if total_chunks != 1083:
            raise RuntimeError(
                "Excel chunk sayisi beklenenden farkli."
            )

        print("Toplam chunk:", total_chunks)

        print()
        print("3 - BGE-M3 modeli yukleniyor...")

        model = BGEM3Embedder(
            use_fp16=False
        )

        print("Model yuklendi.")

        query_vectors = []

        for q in questions:

            vector, _ = model.embed_query(
                q["query"]
            )

            query_vectors.append(vector)

        qdrant = QdrantStore()

        chroma = ChromaStore(
            persist_dir=str(
                folder / "isolated_chroma"
            )
        )

        runs = []
        raw = []

        counter = 0

        print()
        print("4 - Benchmark basliyor...")

        for cfg in CHUNK_CONFIGS:

            name = cfg["collection_name"]
            chunks = prepared[name]

            print()
            print("=" * 70)
            print("Konfigurasyon:", name)
            print("Chunk:", len(chunks))
            print("Embedding uretiliyor...")

            vectors, embedding_time = model.embed_texts(
                [c["chunk_text"] for c in chunks],
                batch_size=4
            )

            if len(vectors) != len(chunks):
                raise RuntimeError(
                    "Embedding sayisi hatali."
                )

            if any(
                len(v) != 1024
                or not all(math.isfinite(x) for x in v)
                for v in vectors
            ):
                raise RuntimeError(
                    "Gecersiz embedding."
                )

            print(
                "Embedding suresi:",
                embedding_time,
                "sn"
            )

            for repeat in range(1, REPEATS + 1):

                shift = (repeat - 1) % len(DATABASES)

                db_order = (
                    DATABASES[shift:]
                    + DATABASES[:shift]
                )

                for database in db_order:

                    counter += 1

                    print(
                        f"[{counter}/54] "
                        f"{database} | "
                        f"Tekrar {repeat}/3",
                        flush=True
                    )

                    result, details = run_one(
                        conn,
                        qdrant,
                        chroma,
                        cfg,
                        chunks,
                        vectors,
                        query_vectors,
                        questions,
                        database,
                        repeat,
                        embedding_time
                    )

                    runs.append(result)
                    raw.extend(details)

            checkpoint = (
                folder / f"checkpoint_{name}.json"
            )

            with checkpoint.open(
                "x", encoding="utf-8"
            ) as f:

                json.dump(
                    [
                        r for r in runs
                        if r["collection"] == name
                    ],
                    f,
                    indent=2
                )

        if len(runs) != 54:
            raise RuntimeError("Eksik deney.")

        if len(raw) != 270:
            raise RuntimeError("Eksik arama.")

        after = protected_counts(conn)

        if before != after:
            raise RuntimeError(
                "Korunan tablo kayit sayilari degisti."
            )

    final = []

    for cfg in CHUNK_CONFIGS:

        name = cfg["collection_name"]

        for database in DATABASES:

            subset = [
                r for r in runs
                if r["collection"] == name
                and r["database"] == database
            ]

            if len(subset) != REPEATS:
                raise RuntimeError(
                    "Eksik tekrar."
                )

            latency_values = [
                r["latency_ms"]
                for r in raw
                if r["collection"] == name
                and r["database"] == database
            ]

            writes = [
                r["write_s"] for r in subset
            ]

            final.append({
                "Config": (
                    f"{cfg['chunk_size']}t_ov"
                    f"{cfg['overlap']}"
                ),
                "Collection": name,
                "Chunk Size": cfg["chunk_size"],
                "Overlap": cfg["overlap"],
                "Chunk Count": subset[0]["chunk_count"],
                "Veritaban\u0131": database,
                "Yazma (sn)": round(mean(writes), 6),
                "Ort. Arama (ms)": round(
                    mean(latency_values), 4
                ),
                "p95 Arama (ms)": round(
                    percentile95(latency_values), 4
                ),
                "P@5": round(
                    mean(r["precision"] for r in subset), 4
                ),
                "R@5": round(
                    mean(r["recall"] for r in subset), 4
                ),
                "MRR": round(
                    mean(r["mrr"] for r in subset), 4
                ),
                "Embed (sn)": subset[0]["embedding_time_s"],
                "Tekrar": REPEATS,
                "Write Std (sn)": round(stdev(writes), 6)
            })

    save_csv(folder / "runs.csv", runs)
    save_csv(folder / "raw.csv", raw)

    save_csv(
        folder / "benchmark_results_excel_v2.csv",
        final
    )

    with (folder / "experiment.json").open(
        "x", encoding="utf-8"
    ) as f:

        json.dump({
            "dataset": EXCEL_FILE,
            "records": 830,
            "groups": 13,
            "chunk_count": total_chunks,
            "questions": len(questions),
            "repeats": REPEATS,
            "warmup": WARMUP,
            "top_k": K,
            "pgvector_bulk": True,
            "pgvector_temporary_table": True,
            "persistent_connection": True,
            "production_counts_before": before,
            "production_counts_after": after
        }, f, indent=2)

    print()
    print("=" * 80)
    print("EXCEL V2 NIHAI SONUCLARI")
    print("=" * 80)

    db_key = "Veritaban\u0131"

    print(
        f"{'Database':<12}"
        f"{'Config':<15}"
        f"{'Yazma(sn)':>12}"
        f"{'Arama(ms)':>13}"
        f"{'P95(ms)':>12}"
        f"{'Recall':>10}"
    )

    for r in final:

        print(
            f"{r[db_key]:<12}"
            f"{r['Config']:<15}"
            f"{r['Yazma (sn)']:>12.5f}"
            f"{r['Ort. Arama (ms)']:>13.3f}"
            f"{r['p95 Arama (ms)']:>12.3f}"
            f"{r['R@5']:>10.4f}"
        )

    print()
    print("=" * 70)
    print("ESKI VE YENI EXCEL YAZMA SURELERI")
    print("=" * 70)

    previous = {
        "PGVector": 47.7270,
        "Qdrant": 0.4156,
        "ChromaDB": 2.8360
    }

    for db in DATABASES:

        current = sum(
            r["Yazma (sn)"] for r in final
            if r[db_key] == db
        )

        print(
            f"{db:<12} "
            f"Eski: {previous[db]:.4f} sn | "
            f"Yeni: {current:.4f} sn | "
            f"Oran: {previous[db] / current:.2f}x"
        )

    print()
    print("=" * 70)
    print("EXCEL V2 BENCHMARK TAMAMLANDI")
    print("=" * 70)
    print("Excel kaydi: 830")
    print("Gruplandirilmis dokuman: 13")
    print("Toplam chunk:", total_chunks)
    print("Toplam deney:", len(runs))
    print("Olculen arama:", len(raw))
    print("Toplam sonuc:", len(raw) * K)
    print("Nihai kombinasyon:", len(final))
    print("Korunan PG tablo sayilari: BASARILI")
    print("Orijinal CSV dosyalari korunuyor.")
    print("Mevcut dashboard degistirilmedi.")
    print("Sonuc klasoru:", folder)
    print(
        "Toplam sure:",
        round(time.perf_counter() - started, 2),
        "sn"
    )
    print("=" * 70)


if __name__ == "__main__":
    main()
