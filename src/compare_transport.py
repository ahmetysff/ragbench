import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import math
import time
from statistics import mean, quantiles

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg import sql
from qdrant_client import QdrantClient
from qdrant_client.models import SearchParams

from db_config import DB_CONFIG
from embedder import BGEM3Embedder
from gold_chunks import load_gold_questions, load_source_positions

K = 5
EF = 64
SIZES = ["200_nov", "200_ov", "500_nov", "500_ov", "1000_nov", "1000_ov"]
COLLECTIONS = ["csv_v2_chunks_" + s for s in SIZES] + ["csv_v2_rec_chunks_" + s for s in SIZES]


def p95(values):
    return quantiles(values, n=100)[94]


def pg_conn(binary):
    conn = psycopg.connect(**DB_CONFIG, autocommit=True)
    if binary:
        register_vector(conn)
    conn.execute(f"SET hnsw.ef_search = {EF}")
    conn.execute("SET enable_seqscan = off")
    return conn


def main():
    with psycopg.connect(**DB_CONFIG) as conn:
        positions, _ = load_source_positions(conn)
        questions = load_gold_questions(conn, positions)
    vectors, _ = BGEM3Embedder(use_fp16=False).embed_texts([q["question"] for q in questions], batch_size=4)

    pg_text, pg_bin = pg_conn(False), pg_conn(True)
    rest = QdrantClient(host="localhost", port=6333)
    grpc = QdrantClient(host="127.0.0.1", port=6333, grpc_port=6334, prefer_grpc=True, timeout=30)
    params = SearchParams(hnsw_ef=EF, exact=False)

    print()
    print("=" * 96)
    print("ESKI (metin / REST) ve YENI (binary / gRPC) ARAMA KARSILASTIRMASI, 80 soru")
    print("=" * 96)
    print(f"{'koleksiyon':28s}{'DB':10s}{'ayni sonuc':>12s}{'max skor farki':>16s}{'eski ort':>10s}{'yeni ort':>10s}{'eski p95':>10s}{'yeni p95':>10s}")

    mismatch_total = 0
    summary = {"PGVector": ([], []), "Qdrant": ([], [])}

    for name in COLLECTIONS:
        exists = pg_text.execute("SELECT to_regclass(%s)", (f"public.{name}",)).fetchone()[0]
        if exists is None:
            print(f"{name:28s}(tablo yok, atlandi)")
            continue
        q_text = sql.SQL(
            "SELECT id, 1 - (embedding <=> %s::vector) FROM public.{} ORDER BY embedding <=> %s::vector LIMIT %s"
        ).format(sql.Identifier(name))
        q_bin = sql.SQL(
            "SELECT id, 1 - (embedding <=> %(v)b::vector) FROM public.{} ORDER BY embedding <=> %(v)b::vector LIMIT %(k)s"
        ).format(sql.Identifier(name))

        for vec in vectors[:5]:
            text = "[" + ",".join(str(float(x)) for x in vec) + "]"
            pg_text.execute(q_text, (text, text, K)).fetchall()
            pg_bin.execute(q_bin, {"v": np.ascontiguousarray(vec, dtype=np.float32), "k": K}).fetchall()
            rest.search(collection_name=name, query_vector=vec, limit=K, search_params=params)
            grpc.search(collection_name=name, query_vector=vec, limit=K, search_params=params)

        res = {"PGVector": [0, 0.0, [], []], "Qdrant": [0, 0.0, [], []]}
        for vec in vectors:
            text = "[" + ",".join(str(float(x)) for x in vec) + "]"
            t0 = time.perf_counter_ns()
            a = pg_text.execute(q_text, (text, text, K)).fetchall()
            t1 = time.perf_counter_ns()
            b = pg_bin.execute(q_bin, {"v": np.ascontiguousarray(vec, dtype=np.float32), "k": K}).fetchall()
            t2 = time.perf_counter_ns()
            r = res["PGVector"]
            if [str(x[0]) for x in a] == [str(x[0]) for x in b]:
                r[0] += 1
            r[1] = max(r[1], max(abs(float(x[1]) - float(y[1])) for x, y in zip(a, b)))
            r[2].append((t1 - t0) / 1e6)
            r[3].append((t2 - t1) / 1e6)

            t0 = time.perf_counter_ns()
            a = rest.search(collection_name=name, query_vector=vec, limit=K, search_params=params,
                            with_payload=False, with_vectors=False)
            t1 = time.perf_counter_ns()
            b = grpc.search(collection_name=name, query_vector=vec, limit=K, search_params=params,
                            with_payload=False, with_vectors=False)
            t2 = time.perf_counter_ns()
            r = res["Qdrant"]
            if [str(x.id) for x in a] == [str(x.id) for x in b]:
                r[0] += 1
            r[1] = max(r[1], max(abs(x.score - y.score) for x, y in zip(a, b)))
            r[2].append((t1 - t0) / 1e6)
            r[3].append((t2 - t1) / 1e6)

        for db, (same, diff, old, new) in res.items():
            mismatch_total += len(vectors) - same
            summary[db][0].extend(old)
            summary[db][1].extend(new)
            print(f"{name:28s}{db:10s}{same:>9d}/{len(vectors)}{diff:16.2e}"
                  f"{mean(old):9.2f}ms{mean(new):8.2f}ms{p95(old):8.2f}ms{p95(new):8.2f}ms")

    pg_text.close()
    pg_bin.close()
    rest.close()
    grpc.close()

    print("=" * 96)
    for db, (old, new) in summary.items():
        if old:
            print(f"{db:10s} genel: eski ort {mean(old):.2f} ms -> yeni ort {mean(new):.2f} ms "
                  f"({mean(old) / mean(new):.1f} kat), p95 {p95(old):.2f} -> {p95(new):.2f} ms")
    print()
    if mismatch_total == 0:
        print("SONUC: Tum aramalarda eski ve yeni yontem ayni 5 sonucu ayni sirayla getirdi. Benchmark tekrarlanabilir.")
    else:
        print(f"SONUC: {mismatch_total} aramada sonuc sirasi farkli. Benchmark'i tekrar calistirmadan once incele.")


if __name__ == "__main__":
    main()