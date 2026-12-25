import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["ANONYMIZED_TELEMETRY"] = "False"

import argparse
import csv
import random
import time
import uuid
from datetime import datetime
from pathlib import Path
from statistics import mean, median

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg import sql
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue, PayloadSchemaType, PointStruct

from benchmark_module_filter import FilterSearch, p95
from db_config import DB_CONFIG
from embedder import BGEM3Embedder
from gold_chunks import load_gold_questions, load_source_positions
from vector_dbs import HNSW_EF_CONSTRUCTION, HNSW_EF_SEARCH, HNSW_M, ChromaStore, QdrantStore

K = 5
REPEATS = 3
WARMUP = 20
NOISE = 0.004
BASE = "csv_v2_rec_chunks_200_nov"
P95_TARGET_MS = 300.0
EXPORTS = Path("exports")


def scale_name(scale):
    return f"csv_v2_rec_scale{scale}_200_nov"


def load_base(conn):
    rows = conn.execute(
        sql.SQL("SELECT id, doc_id, modul_kodu, embedding FROM public.{} ORDER BY id").format(sql.Identifier(BASE))
    ).fetchall()
    if not rows or any(r[2] is None for r in rows):
        raise SystemExit("Temel koleksiyonda modul_kodu yok. Once: python src\\benchmark_module_filter.py --setup-only")
    ids = [str(r[0]) for r in rows]
    docs = np.array([r[1] for r in rows], dtype=np.int64)
    mods = np.array([r[2] for r in rows])
    vecs = np.vstack([np.asarray(r[3], dtype=np.float32) for r in rows])
    return ids, docs, mods, vecs


def normalize(v):
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def make_scaled(ids, docs, mods, vecs, scale):
    rng = np.random.default_rng(20261220 + scale)
    all_ids, all_docs, all_mods, parts = [], [], [], []
    for s in range(scale):
        v = vecs if s == 0 else normalize(vecs + rng.normal(0, NOISE, size=vecs.shape).astype(np.float32))
        parts.append(v.astype(np.float32))
        all_ids += [str(uuid.uuid5(uuid.NAMESPACE_URL, f"scale{scale}-{s}-{i}")) for i in ids]
        all_docs.append(docs)
        all_mods.append(mods)
    return all_ids, np.concatenate(all_docs), np.concatenate(all_mods), np.vstack(parts)


def counts(conn, name):
    out = {"PGVector": None, "Qdrant": None, "ChromaDB": None}
    try:
        out["PGVector"] = conn.execute(sql.SQL("SELECT COUNT(*) FROM public.{}").format(sql.Identifier(name))).fetchone()[0]
    except Exception:
        pass
    try:
        qd = QdrantClient(host="127.0.0.1", port=6333, timeout=30)
        if qd.collection_exists(name):
            out["Qdrant"] = qd.count(name, exact=True).count
        qd.close()
    except Exception:
        pass
    try:
        out["ChromaDB"] = ChromaStore().client.get_collection(name=name).count()
    except Exception:
        pass
    return out


def drop_all(conn, name):
    conn.execute(sql.SQL("DROP TABLE IF EXISTS public.{}").format(sql.Identifier(name)))
    qd = QdrantClient(host="127.0.0.1", port=6333, timeout=30)
    if qd.collection_exists(name):
        qd.delete_collection(name)
    qd.close()
    chroma = ChromaStore().client
    try:
        chroma.delete_collection(name)
    except Exception:
        pass


def build_pg(conn, name, ids, docs, mods, vecs):
    t = time.perf_counter()
    conn.execute(
        sql.SQL(
            "CREATE TABLE public.{} (id UUID PRIMARY KEY, doc_id INTEGER NOT NULL, modul_kodu TEXT NOT NULL, embedding vector(1024) NOT NULL)"
        ).format(sql.Identifier(name))
    )
    with conn.cursor() as cur:
        with cur.copy(
            sql.SQL("COPY public.{} (id, doc_id, modul_kodu, embedding) FROM STDIN WITH (FORMAT BINARY)").format(sql.Identifier(name))
        ) as copy:
            copy.set_types(["uuid", "int4", "text", "vector"])
            for i in range(len(ids)):
                copy.write_row((uuid.UUID(ids[i]), int(docs[i]), str(mods[i]), vecs[i]))
    t_load = time.perf_counter() - t
    t = time.perf_counter()
    conn.execute(
        sql.SQL("CREATE INDEX {} ON public.{} USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 100)").format(
            sql.Identifier(name + "_embedding_idx"), sql.Identifier(name)
        )
    )
    t_hnsw = time.perf_counter() - t
    conn.execute(
        sql.SQL("CREATE INDEX {} ON public.{} (modul_kodu)").format(sql.Identifier(name + "_modul_kodu_idx"), sql.Identifier(name))
    )
    conn.execute(sql.SQL("ANALYZE public.{}").format(sql.Identifier(name)))
    return t_load, t_hnsw


def build_qdrant(name, ids, docs, mods, vecs):
    t = time.perf_counter()
    store = QdrantStore()
    store.ensure_collection(name)
    client = store.client
    client.create_payload_index(name, field_name="modul_kodu", field_schema=PayloadSchemaType.KEYWORD)
    for a in range(0, len(ids), 500):
        b = min(a + 500, len(ids))
        client.upsert(
            collection_name=name,
            points=[
                PointStruct(id=ids[i], vector=vecs[i].tolist(), payload={"doc_id": int(docs[i]), "modul_kodu": str(mods[i])})
                for i in range(a, b)
            ],
            wait=True,
        )
    for _ in range(240):
        info = client.get_collection(name)
        if str(info.status).lower().endswith("green"):
            break
        time.sleep(1)
    return time.perf_counter() - t


def build_chroma(name, ids, docs, mods, vecs):
    t = time.perf_counter()
    col = ChromaStore().client.get_or_create_collection(
        name=name,
        metadata={
            "hnsw:space": "cosine",
            "hnsw:M": HNSW_M,
            "hnsw:construction_ef": HNSW_EF_CONSTRUCTION,
            "hnsw:search_ef": HNSW_EF_SEARCH,
        },
    )
    for a in range(0, len(ids), 1000):
        b = min(a + 1000, len(ids))
        col.add(
            ids=ids[a:b],
            embeddings=vecs[a:b].tolist(),
            metadatas=[{"doc_id": int(docs[i]), "modul_kodu": str(mods[i])} for i in range(a, b)],
        )
    return time.perf_counter() - t


def ensure_scale(conn, scale, base, rebuild):
    name = scale_name(scale)
    ids, docs, mods, vecs = make_scaled(*base, scale)
    have = counts(conn, name)
    if rebuild or not all(v == len(ids) for v in have.values()):
        drop_all(conn, name)
        have = counts(conn, name)
    if all(v == len(ids) for v in have.values()):
        print(f"{name}: {len(ids)} chunk zaten hazir")
        return name, ids, docs, mods, vecs
    print(f"{name}: {len(ids)} chunk uretiliyor ve 3 veritabanina yaziliyor...")
    t_load, t_hnsw = build_pg(conn, name, ids, docs, mods, vecs)
    print(f"  PGVector   yukleme {t_load:.1f} sn, HNSW indeks kurma {t_hnsw:.1f} sn")
    print(f"  Qdrant     yukleme+indeks {build_qdrant(name, ids, docs, mods, vecs):.1f} sn")
    print(f"  ChromaDB   yukleme {build_chroma(name, ids, docs, mods, vecs):.1f} sn")
    have = counts(conn, name)
    if not all(v == len(ids) for v in have.values()):
        raise SystemExit(f"Sayilar uyusmuyor: {have}")
    print("  sayi kontrolu: OK")
    return name, ids, docs, mods, vecs


def exact_top(vn, orig, mods, qn, module):
    idx = np.arange(len(orig)) if module is None else np.where(mods == module)[0]
    scores = vn[idx] @ qn
    truth = set()
    for j in np.argsort(-scores):
        truth.add(int(orig[idx[j]]))
        if len(truth) == K:
            break
    return truth, len(idx)


def plan_nodes(engine, vector, module):
    vec = np.ascontiguousarray(vector, dtype=np.float32)
    if module is None:
        query = sql.SQL("EXPLAIN ") + engine.q_plain
        params = {"v": vec, "k": K}
    else:
        query = sql.SQL("EXPLAIN ") + engine.q_filter
        params = {"v": vec, "k": K, "m": module}
    rows = [r[0].strip() for r in engine.pg.execute(query, params).fetchall()]
    return [r.split("  (cost")[0].lstrip("-> ") for r in rows if "Scan" in r]


def run_scale(scale, name, ids, docs, mods, vecs, qvec, gold_mods, results):
    vn = normalize(vecs)
    qn = normalize(np.asarray(qvec, dtype=np.float32))
    orig = np.tile(np.arange(len(ids) // scale), scale)
    id_to_orig = {ids[i]: int(orig[i]) for i in range(len(ids))}
    unique, cnt = np.unique(mods, return_counts=True)
    order_m = [str(m) for _, m in sorted(zip(-cnt, unique))]
    sweep = [order_m[0], order_m[len(order_m) // 2], order_m[-1]]
    size = {str(m): int(c) for m, c in zip(unique, cnt)}
    scenarios = [("filtresiz", [None] * len(qn)), ("kendi modulu", list(gold_mods))]
    for m in sweep:
        scenarios.append((f"modul {m} ({size[m]} chunk)", [m] * len(qn)))

    engine = FilterSearch(name)
    try:
        print()
        print(f"=== OLCEK x{scale}: {len(ids)} chunk ===")
        for label, m in (("filtresiz", None), (f"modul {order_m[0]}", order_m[0]), (f"modul {order_m[-1]}", order_m[-1])):
            try:
                print(f"PostgreSQL plani ({label}):", " > ".join(plan_nodes(engine, qvec[0], m)))
            except Exception as exc:
                print(f"EXPLAIN alinamadi ({label}): {exc}")
        exact_cache = {}
        order = list(range(len(qn)))
        print()
        print(f"{'varyant':20s}{'senaryo':30s}{'ANN uyumu %':>12s}{'ort ms':>9s}{'p95 ms':>9s}{'p95 med':>9s}{'eksik':>7s}{'hata':>6s}")
        for variant in engine.variants():
            worst = 0.0
            for i in range(len(qn)):
                engine.search(variant, qvec[i], None)
            for label, mod_list in scenarios:
                agree, lats, short, per_repeat = [], [], 0, []
                err_before = engine.errors
                for repeat in range(REPEATS):
                    random.Random(20261220 + repeat).shuffle(order)
                    for i in order[:WARMUP]:
                        engine.search(variant, qvec[i], mod_list[i])
                    start_len = len(lats)
                    for i in order:
                        key = (label, i)
                        if key not in exact_cache:
                            exact_cache[key] = exact_top(vn, orig, mods, qn[i], mod_list[i])
                        truth, scope = exact_cache[key]
                        hits, lat = engine.search(variant, qvec[i], mod_list[i])
                        need = min(K, scope)
                        agree.append(sum(id_to_orig[h] in truth for h in hits) / need)
                        lats.append(lat)
                        short += len(hits) < need
                    per_repeat.append(p95(lats[start_len:]))
                worst = max(worst, p95(lats))
                row = {
                    "scale": scale, "chunks": len(ids), "variant": variant, "scenario": label,
                    "ann_agreement_pct": round(100 * mean(agree), 2), "avg_ms": round(mean(lats), 3),
                    "p95_ms": round(p95(lats), 3), "p95_median_of_repeats_ms": round(median(per_repeat), 3), "short_results": short, "errors": engine.errors - err_before,
                    "queries": len(lats),
                }
                results.append(row)
                print(f"{variant:20s}{label:30s}{row['ann_agreement_pct']:12.2f}{row['avg_ms']:9.3f}{row['p95_ms']:9.3f}{row['p95_median_of_repeats_ms']:9.3f}{short:7d}{row['errors']:6d}")
            ok = "GECTI" if worst < P95_TARGET_MS else "KALDI"
            print(f"{variant:20s} en kotu senaryo p95 = {worst:.3f} ms (hedef < {P95_TARGET_MS:.0f} ms: {ok})")
            print()
    finally:
        engine.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scales", default="10,50")
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    scales = [int(x) for x in args.scales.split(",")]
    started = time.perf_counter()

    with psycopg.connect(**DB_CONFIG, autocommit=True) as conn:
        register_vector(conn)
        positions, _ = load_source_positions(conn)
        questions = load_gold_questions(conn, positions)
        module_of = dict(conn.execute("SELECT doc_id, modul_kodu FROM public.record_module").fetchall())
        gold_mods = [module_of[q["gold_doc_id"]] for q in questions]
        base = load_base(conn)
        built = {}
        for scale in scales:
            built[scale] = ensure_scale(conn, scale, base, args.rebuild)

    print()
    print("BGE-M3 yukleniyor...")
    model = BGEM3Embedder(use_fp16=False)
    qvec, _ = model.embed_texts([q["question"] for q in questions], batch_size=4)

    results = []
    with psycopg.connect(**DB_CONFIG, autocommit=True) as conn:
        register_vector(conn)
        ids, docs, mods, vecs = base
        run_scale(1, BASE, ids, docs, mods, vecs, qvec, gold_mods, results)
    for scale in scales:
        name, ids, docs, mods, vecs = built[scale]
        run_scale(scale, name, ids, docs, mods, vecs, qvec, gold_mods, results)

    EXPORTS.mkdir(exist_ok=True)
    path = EXPORTS / f"scale_benchmark_{datetime.now():%Y%m%d_%H%M%S}.csv"
    with path.open("x", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    print("CSV:", path)
    print("Toplam sure:", round(time.perf_counter() - started, 1), "sn")


if __name__ == "__main__":
    main()
