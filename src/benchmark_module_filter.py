import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["ANONYMIZED_TELEMETRY"] = "False"

import argparse
import csv
import logging
import math
import random
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg import sql
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue, PayloadSchemaType

from benchmark_record import RECORD_CONFIGS, build_chunks, build_gold, full_name, kind_of, load_records
from db_config import DB_CONFIG
from embedder import BGEM3Embedder
from gold_chunks import load_gold_questions, load_source_positions
from vector_dbs import HNSW_EF_SEARCH, ChromaStore, SearchParams

logging.getLogger("chromadb.telemetry.product.posthog").setLevel(logging.CRITICAL)

K = 5
REPEATS = 3
WARMUP = 5
NO_MODULE = "YOK"
EXPORTS = Path("exports")
P95_TARGET_MS = 300.0


def read_modules(path):
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"Modul dosyasi bulunamadi: {path.resolve()}")
    out = {}
    with path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            code = (row["modul_kodu"] or "").strip()
            out[row["id"].strip()] = code if code else NO_MODULE
    return out


def p95(values):
    s = sorted(values)
    return s[max(0, math.ceil(0.95 * len(s)) - 1)]


def setup_pg(conn, name, records, modules):
    title_to_doc = {r["title"]: r["doc_id"] for r in records}
    missing = [t for t in title_to_doc if t not in modules]
    if missing:
        raise SystemExit(f"Modul dosyasinda olmayan kayit sayisi: {len(missing)}")
    with conn.transaction():
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS public.record_module (
                doc_id INTEGER PRIMARY KEY REFERENCES public.source_document(doc_id) ON DELETE CASCADE,
                source_id TEXT NOT NULL,
                modul_kodu TEXT NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS record_module_modul_kodu_idx ON public.record_module (modul_kodu)")
        for title, doc_id in title_to_doc.items():
            conn.execute(
                """
                INSERT INTO public.record_module (doc_id, source_id, modul_kodu)
                VALUES (%s, %s, %s)
                ON CONFLICT (doc_id) DO UPDATE SET source_id = EXCLUDED.source_id, modul_kodu = EXCLUDED.modul_kodu
                """,
                (doc_id, title, modules[title]),
            )
        conn.execute(sql.SQL("ALTER TABLE public.{} ADD COLUMN IF NOT EXISTS modul_kodu TEXT").format(sql.Identifier(name)))
        conn.execute(
            sql.SQL(
                "UPDATE public.{} t SET modul_kodu = m.modul_kodu FROM public.record_module m WHERE m.doc_id = t.doc_id"
            ).format(sql.Identifier(name))
        )
        conn.execute(
            sql.SQL("CREATE INDEX IF NOT EXISTS {} ON public.{} (modul_kodu)").format(
                sql.Identifier(name + "_modul_kodu_idx"), sql.Identifier(name)
            )
        )
    conn.execute(sql.SQL("ANALYZE public.{}").format(sql.Identifier(name)))
    return {
        r[0]: r[1]
        for r in conn.execute(
            sql.SQL("SELECT modul_kodu, COUNT(*) FROM public.{} GROUP BY modul_kodu").format(sql.Identifier(name))
        ).fetchall()
    }


def setup_qdrant(client, name, ids_by_module):
    for module, ids in ids_by_module.items():
        client.set_payload(collection_name=name, payload={"modul_kodu": module}, points=ids)
    client.create_payload_index(name, field_name="modul_kodu", field_schema=PayloadSchemaType.KEYWORD)
    return {
        m: client.count(name, count_filter=Filter(must=[FieldCondition(key="modul_kodu", match=MatchValue(value=m))]), exact=True).count
        for m in ids_by_module
    }


def setup_chroma(col, ids_by_module):
    probe_module, probe_ids = next(iter(ids_by_module.items()))
    before = col.get(ids=[probe_ids[0]], include=["metadatas"])["metadatas"][0]
    col.update(ids=[probe_ids[0]], metadatas=[{"modul_kodu": probe_module}])
    after = col.get(ids=[probe_ids[0]], include=["metadatas"])["metadatas"][0]
    if not set(before) <= set(after):
        col.update(ids=[probe_ids[0]], metadatas=[{**before, "modul_kodu": probe_module}])
        raise SystemExit("Chroma update metadata alanlarini siliyor; islem durduruldu.")
    for module, ids in ids_by_module.items():
        col.update(ids=ids, metadatas=[{"modul_kodu": module}] * len(ids))
    got = col.get(include=["metadatas"])
    counts = Counter(m.get("modul_kodu") for m in got["metadatas"])
    if any("doc_id" not in m for m in got["metadatas"]):
        raise ValueError("Chroma metadata guncellemesi doc_id alanini bozdu.")
    return dict(counts)


class FilterSearch:
    def __init__(self, name):
        self.name = name
        self.errors = 0
        self.pg = psycopg.connect(**DB_CONFIG, autocommit=True)
        register_vector(self.pg)
        self.pg.execute(f"SET hnsw.ef_search = {HNSW_EF_SEARCH}")
        self.pg.execute("SET enable_seqscan = off")
        self.pg_iter = None
        try:
            c = psycopg.connect(**DB_CONFIG, autocommit=True)
            register_vector(c)
            c.execute(f"SET hnsw.ef_search = {HNSW_EF_SEARCH}")
            c.execute("SET enable_seqscan = off")
            c.execute("SET hnsw.iterative_scan = relaxed_order")
            self.pg_iter = c
        except Exception:
            self.pg_iter = None
        ident = sql.Identifier(name)
        self.q_plain = sql.SQL(
            "SELECT id, 1 - (embedding <=> %(v)b::vector) FROM public.{} ORDER BY embedding <=> %(v)b::vector LIMIT %(k)s"
        ).format(ident)
        self.q_filter = sql.SQL(
            "SELECT id, 1 - (embedding <=> %(v)b::vector) FROM public.{} WHERE modul_kodu = %(m)s "
            "ORDER BY embedding <=> %(v)b::vector LIMIT %(k)s"
        ).format(ident)
        self.qdrant = QdrantClient(host="127.0.0.1", port=6333, grpc_port=6334, prefer_grpc=True, timeout=30)
        self.chroma = ChromaStore().client.get_collection(name=name)

    def variants(self):
        v = ["PGVector", "Qdrant", "ChromaDB"]
        if self.pg_iter is not None:
            v.insert(1, "PGVector-iterative")
        return v

    def search(self, variant, vector, module):
        if variant.startswith("PGVector"):
            conn = self.pg_iter if variant == "PGVector-iterative" else self.pg
            vec = np.ascontiguousarray(vector, dtype=np.float32)
            query = self.q_plain if module is None else self.q_filter
            params = {"v": vec, "k": K} if module is None else {"v": vec, "k": K, "m": module}
            start = time.perf_counter_ns()
            rows = conn.execute(query, params).fetchall()
            end = time.perf_counter_ns()
            hits = [str(r[0]) for r in rows]
        elif variant == "Qdrant":
            flt = None if module is None else Filter(must=[FieldCondition(key="modul_kodu", match=MatchValue(value=module))])
            params = SearchParams(hnsw_ef=HNSW_EF_SEARCH, exact=False)
            start = time.perf_counter_ns()
            rows = self.qdrant.search(
                collection_name=self.name, query_vector=vector, limit=K, query_filter=flt,
                search_params=params, with_payload=False, with_vectors=False,
            )
            end = time.perf_counter_ns()
            hits = [str(r.id) for r in rows]
        else:
            where = None if module is None else {"modul_kodu": module}
            start = time.perf_counter_ns()
            try:
                rows = self.chroma.query(query_embeddings=[vector], n_results=K, where=where, include=["distances"])
                hits = [str(i) for i in rows["ids"][0]]
            except RuntimeError:
                self.errors += 1
                hits = []
            end = time.perf_counter_ns()
        return hits, (end - start) / 1_000_000

    def explain(self, vector, module):
        vec = np.ascontiguousarray(vector, dtype=np.float32)
        query = sql.SQL("EXPLAIN ") + self.q_filter
        rows = self.pg.execute(query, {"v": vec, "k": K, "m": module}).fetchall()
        return [r[0] for r in rows]

    def close(self):
        self.pg.close()
        if self.pg_iter is not None:
            self.pg_iter.close()
        self.qdrant.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="ogrenci_modul_kodu.csv")
    parser.add_argument("--config", type=int, default=7)
    parser.add_argument("--setup-only", action="store_true")
    args = parser.parse_args()
    cfg = next(c for c in RECORD_CONFIGS if c["config_id"] == args.config)
    name = full_name(cfg)
    started = time.perf_counter()

    modules = read_modules(args.csv)
    print("Modul dosyasi:", len(modules), "kayit,", len(set(modules.values())), "farkli deger (YOK dahil)")

    with psycopg.connect(**DB_CONFIG, autocommit=True) as conn:
        records = load_records(conn)
        positions, _ = load_source_positions(conn)
        questions = load_gold_questions(conn, positions)
        chunks = build_chunks(records, cfg)
        gold = build_gold(chunks, questions, positions, records)
        doc_module = {r["doc_id"]: modules[r["title"]] for r in records}
        ids_by_module = defaultdict(list)
        for c in chunks:
            ids_by_module[doc_module[c["doc_id"]]].append(str(c["id"]))
        expected = {m: len(v) for m, v in ids_by_module.items()}

        print()
        print("Koleksiyon:", name, "-", len(chunks), "chunk")
        pg_counts = setup_pg(conn, name, records, modules)
        print("PostgreSQL: record_module tablosu + modul_kodu kolonu ve B-tree indeksi hazir")

    qd_client = QdrantClient(host="127.0.0.1", port=6333, grpc_port=6334, prefer_grpc=True, timeout=30)
    qd_counts = setup_qdrant(qd_client, name, ids_by_module)
    qd_client.close()
    print("Qdrant: payload + keyword indeksi hazir")
    ch_counts = setup_chroma(ChromaStore().client.get_collection(name=name), ids_by_module)
    print("ChromaDB: metadata guncellendi")

    bad = [m for m in expected if not (pg_counts.get(m) == qd_counts.get(m) == ch_counts.get(m) == expected[m])]
    if bad:
        raise SystemExit(f"Modul chunk sayilari uyusmuyor: {bad}")
    print("Modul bazli chunk sayilari 3 veritabaninda ayni: OK")
    print()
    print(f"{'modul':8s}{'chunk':>7s}{'oran %':>9s}")
    for m, n in sorted(expected.items(), key=lambda x: -x[1]):
        print(f"{m:8s}{n:7d}{100 * n / len(chunks):9.2f}")

    if args.setup_only:
        print()
        print("Kurulum tamam (--setup-only).")
        return

    print()
    print("BGE-M3 yukleniyor...")
    model = BGEM3Embedder(use_fp16=False)
    qvec, _ = model.embed_texts([q["question"] for q in questions], batch_size=4)
    gold_module = [doc_module[q["gold_doc_id"]] for q in questions]

    engine = FilterSearch(name)
    rows_out = []
    try:
        variants = engine.variants()
        print("Varyantlar:", ", ".join(variants))

        big = max(expected, key=expected.get)
        small = min((m for m in expected if expected[m] > 1), key=expected.get)
        print()
        for label, m in (("en buyuk modul " + big, big), ("kucuk modul " + small, small)):
            try:
                plan = engine.explain(qvec[0], m)
                print(f"PostgreSQL sorgu plani ({label}):")
                for line in plan[:8]:
                    print("  ", line if len(line) <= 110 else line[:70] + " ..." + line[-30:])
            except Exception as exc:
                print(f"EXPLAIN alinamadi ({label}): {exc}")

        print()
        print("Senaryo 1: her soru icin kaynak kaydin modulu filtre olarak verildi")
        print(f"{'varyant':20s}{'filtre':>8s}{'R@5 %':>8s}{'MRR':>8s}{'ort ms':>9s}{'p95 ms':>9s}{'eksik':>7s}")
        order = list(range(len(questions)))
        for variant in variants:
            for mode in ("yok", "var"):
                lats, hits_ok, rr, short = [], [], [], 0
                for repeat in range(REPEATS):
                    random.Random(20261220 + repeat).shuffle(order)
                    for i in order[:WARMUP]:
                        engine.search(variant, qvec[i], None if mode == "yok" else gold_module[i])
                    for i in order:
                        mod = None if mode == "yok" else gold_module[i]
                        hits, lat = engine.search(variant, qvec[i], mod)
                        correct = gold[questions[i]["query_id"]]
                        rank = next((r for r, h in enumerate(hits, 1) if h in correct), None)
                        hits_ok.append(1 if rank else 0)
                        rr.append(1 / rank if rank else 0.0)
                        lats.append(lat)
                        need = K if mod is None else min(K, expected[mod])
                        short += len(hits) < need
                row = {
                    "scenario": "gold_module", "variant": variant, "filter": mode, "module": "",
                    "chunks": "", "selectivity_pct": "", "recall_at_5": round(100 * mean(hits_ok), 2),
                    "mrr": round(mean(rr), 4), "avg_ms": round(mean(lats), 3), "p95_ms": round(p95(lats), 3),
                    "short_results": short, "queries": len(lats),
                }
                rows_out.append(row)
                print(f"{variant:20s}{mode:>8s}{row['recall_at_5']:8.2f}{row['mrr']:8.4f}{row['avg_ms']:9.3f}{row['p95_ms']:9.3f}{short:7d}")

        print()
        print("Senaryo 2: her modul icin 80 sorgu x 3 tekrar (filtre secicilige gore)")
        print(f"{'varyant':20s}{'modul':>7s}{'chunk':>7s}{'oran %':>8s}{'ort ms':>9s}{'p95 ms':>9s}{'eksik':>7s}")
        for variant in variants:
            all_lat = []
            for module in sorted(expected, key=lambda m: -expected[m]):
                lats, short = [], 0
                need = min(K, expected[module])
                for repeat in range(REPEATS):
                    random.Random(20261220 + repeat).shuffle(order)
                    for i in order[:WARMUP]:
                        engine.search(variant, qvec[i], module)
                    for i in order:
                        hits, lat = engine.search(variant, qvec[i], module)
                        lats.append(lat)
                        short += len(hits) < need
                all_lat += lats
                row = {
                    "scenario": "sweep", "variant": variant, "filter": "var", "module": module,
                    "chunks": expected[module], "selectivity_pct": round(100 * expected[module] / len(chunks), 2),
                    "recall_at_5": "", "mrr": "", "avg_ms": round(mean(lats), 3), "p95_ms": round(p95(lats), 3),
                    "short_results": short, "queries": len(lats),
                }
                rows_out.append(row)
                print(f"{variant:20s}{module:>7s}{expected[module]:7d}{row['selectivity_pct']:8.2f}{row['avg_ms']:9.3f}{row['p95_ms']:9.3f}{short:7d}")
            ok = "GECTI" if p95(all_lat) < P95_TARGET_MS else "KALDI"
            print(f"{variant:20s} TUM MODULLER p95 = {p95(all_lat):.3f} ms  (hedef < {P95_TARGET_MS:.0f} ms: {ok})")
            print()
    finally:
        engine.close()

    EXPORTS.mkdir(exist_ok=True)
    path = EXPORTS / f"module_filter_{name}_{datetime.now():%Y%m%d_%H%M%S}.csv"
    with path.open("x", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(rows_out)
    print("CSV:", path)
    print("Toplam sure:", round(time.perf_counter() - started, 1), "sn")


if __name__ == "__main__":
    main()
