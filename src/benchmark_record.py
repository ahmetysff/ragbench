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
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg import sql
from qdrant_client import QdrantClient

from benchmark_csv import calculate_sql_metrics, validate_metrics
from chunker import chunk_csv_document, count_tokens
from db_config import DB_CONFIG
from embedder import BGEM3Embedder
from fill_experiment_fields import chroma_storage, pg_storage, qdrant_storage
from gold_chunks import load_gold_questions, load_source_positions
from vector_dbs import HNSW_EF_SEARCH, ChromaStore, QdrantStore, PGVectorStore, SearchParams

logging.getLogger("chromadb.telemetry.product.posthog").setLevel(logging.CRITICAL)

K = 5
REPEATS = 3
WARMUP = 5
DATABASES = ["PGVector", "Qdrant", "ChromaDB"]
KINDS = ["REQ", "TC", "DEF", "DOC"]
EXPORTS = Path("exports")

RECORD_CONFIGS = [
    {"config_id": 7, "pair": 1, "chunk_size": 200, "overlap": 0, "strategy": "record_non_overlapping", "collection_name": "rec_chunks_200_nov"},
    {"config_id": 8, "pair": 2, "chunk_size": 200, "overlap": 20, "strategy": "record_overlapping", "collection_name": "rec_chunks_200_ov"},
    {"config_id": 9, "pair": 3, "chunk_size": 500, "overlap": 0, "strategy": "record_non_overlapping", "collection_name": "rec_chunks_500_nov"},
    {"config_id": 10, "pair": 4, "chunk_size": 500, "overlap": 50, "strategy": "record_overlapping", "collection_name": "rec_chunks_500_ov"},
    {"config_id": 11, "pair": 5, "chunk_size": 1000, "overlap": 0, "strategy": "record_non_overlapping", "collection_name": "rec_chunks_1000_nov"},
    {"config_id": 12, "pair": 6, "chunk_size": 1000, "overlap": 100, "strategy": "record_overlapping", "collection_name": "rec_chunks_1000_ov"},
]


def full_name(cfg):
    return "csv_v2_" + cfg["collection_name"]


def kind_of(title):
    return title.split("-")[0]


def load_records(conn):
    rows = conn.execute(
        """
        SELECT doc_id, version, title, body, source_table
        FROM source_document
        WHERE source_file = %s
          AND is_deleted = FALSE
        ORDER BY doc_id
        """,
        ("ogrenci_metinler_temiz.csv",),
    ).fetchall()
    if not rows:
        raise SystemExit("Aktif CSV kaydi bulunamadi.")
    records = []
    for doc_id, version, title, body, source_table in rows:
        text = f"[{title}] {body.strip()}"
        records.append({
            "doc_id": doc_id,
            "version": version,
            "title": title,
            "source_table": source_table,
            "prefix_len": len(f"[{title}] "),
            "text": text,
        })
    return records


def build_chunks(records, cfg):
    chunks = []
    for r in records:
        doc = {
            "doc_id": r["doc_id"],
            "version": r["version"],
            "title": r["title"],
            "body": r["text"],
            "record_spans": [{
                "source_id": r["title"],
                "original_doc_id": r["doc_id"],
                "start": 0,
                "end": len(r["text"]),
            }],
        }
        if r.setdefault("tokens", count_tokens(r["text"])) <= cfg["chunk_size"]:
            use = dict(cfg, overlap=0)
        else:
            use = cfg
        for c in chunk_csv_document(doc, use):
            c["source_table"] = r["source_table"]
            chunks.append(c)
    if len({c["id"] for c in chunks}) != len(chunks):
        raise ValueError(f"Tekrarlanan chunk kimligi: {full_name(cfg)}")
    if {c["doc_id"] for c in chunks} != {r["doc_id"] for r in records}:
        raise ValueError(f"Eksik kayit kapsami: {full_name(cfg)}")
    return chunks


def build_gold(chunks, questions, positions, records):
    by_doc = {}
    for c in chunks:
        by_doc.setdefault(c["doc_id"], []).append(c)
    prefix = {r["doc_id"]: r["prefix_len"] for r in records}
    gold = {}
    for q in questions:
        doc_id = q["gold_doc_id"]
        g0 = prefix[doc_id] + q["gold_start"] - positions[doc_id]["start"]
        g1 = g0 + len(q["gold_text"])
        cand = [
            (str(c["id"]), max(0, min(g1, c["end_char"]) - max(g0, c["start_char"])))
            for c in by_doc[doc_id]
        ]
        best = max(o for _, o in cand)
        if best <= 0:
            raise ValueError(f"Gold chunk bulunamadi: {q['query_id']}")
        gold[q["query_id"]] = {cid for cid, o in cand if o == best}
    return gold


def print_token_stats(records):
    print("=" * 72)
    print("KAYIT UZUNLUKLARI (BGE-M3 token)")
    print("=" * 72)
    lengths = {r["doc_id"]: count_tokens(r["text"]) for r in records}
    print(f"{'tur':6s}{'kayit':>7s}{'ort':>8s}{'max':>8s}{'>200':>7s}{'>500':>7s}{'>1000':>7s}")
    for kind in KINDS:
        vals = [lengths[r["doc_id"]] for r in records if kind_of(r["title"]) == kind]
        if not vals:
            continue
        print(
            f"{kind:6s}{len(vals):7d}{mean(vals):8.1f}{max(vals):8d}"
            f"{sum(v > 200 for v in vals):7d}{sum(v > 500 for v in vals):7d}{sum(v > 1000 for v in vals):7d}"
        )
    print("(>N: N token'dan uzun oldugu icin bolunen kayit sayisi)")


def ensure_configs(conn):
    with conn.transaction():
        for cfg in RECORD_CONFIGS:
            conn.execute(
                """
                INSERT INTO chunk_config (config_id, chunk_size, overlap, strategy, collection_name)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (config_id) DO NOTHING
                """,
                (cfg["config_id"], cfg["chunk_size"], cfg["overlap"], cfg["strategy"], cfg["collection_name"]),
            )
            row = conn.execute(
                "SELECT chunk_size, overlap, strategy, collection_name FROM chunk_config WHERE config_id = %s",
                (cfg["config_id"],),
            ).fetchone()
            if tuple(row) != (cfg["chunk_size"], cfg["overlap"], cfg["strategy"], cfg["collection_name"]):
                raise SystemExit(f"chunk_config {cfg['config_id']} baska bir ayarla dolu: {row}")


def ensure_pg_table(conn, name):
    with conn.transaction():
        conn.execute(sql.SQL(
            """
            CREATE TABLE IF NOT EXISTS public.{} (
                id UUID PRIMARY KEY,
                doc_id INTEGER NOT NULL REFERENCES public.source_document(doc_id) ON DELETE CASCADE,
                doc_version INTEGER NOT NULL,
                chunk_index INTEGER NOT NULL,
                chunk_text TEXT NOT NULL,
                token_count INTEGER,
                content_hash CHAR(64) NOT NULL,
                metadata JSONB,
                embedding vector(1024) NOT NULL,
                indexed_at TIMESTAMPTZ DEFAULT now()
            )
            """
        ).format(sql.Identifier(name)))
        conn.execute(sql.SQL(
            "CREATE INDEX IF NOT EXISTS {} ON public.{} USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 100)"
        ).format(sql.Identifier(name + "_embedding_idx"), sql.Identifier(name)))
        conn.execute(sql.SQL(
            "CREATE INDEX IF NOT EXISTS {} ON public.{} (doc_id, doc_version)"
        ).format(sql.Identifier(name + "_doc_id_doc_version_idx"), sql.Identifier(name)))


def remove_extra(conn, qdrant, chroma, name, keep):
    keep = set(keep)
    with conn.transaction():
        conn.execute(
            sql.SQL("DELETE FROM public.{} WHERE NOT (id::text = ANY(%s))").format(sql.Identifier(name)),
            (list(keep),),
        )
    if qdrant.client.collection_exists(name):
        extra, offset = [], None
        while True:
            points, offset = qdrant.client.scroll(name, limit=1000, offset=offset, with_payload=False, with_vectors=False)
            extra += [p.id for p in points if str(p.id) not in keep]
            if offset is None:
                break
        if extra:
            qdrant.client.delete(name, points_selector=extra)
    col = chroma._get_collection(name)
    extra = [i for i in col.get(include=[])["ids"] if i not in keep]
    if extra:
        col.delete(ids=extra)


def verify_counts(conn, qdrant, chroma, name, expected):
    pg = conn.execute(sql.SQL("SELECT COUNT(*) FROM public.{}").format(sql.Identifier(name))).fetchone()[0]
    qd = qdrant.client.count(name, exact=True).count
    ch = chroma._get_collection(name).count()
    if (pg, qd, ch) != (expected, expected, expected):
        raise ValueError(f"{name}: sayi uyusmuyor PG={pg} Qdrant={qd} Chroma={ch} beklenen={expected}")


class Search:
    def __init__(self, names):
        self.pg = psycopg.connect(**DB_CONFIG, autocommit=True)
        register_vector(self.pg)
        self.pg.execute(f"SET hnsw.ef_search = {HNSW_EF_SEARCH}")
        self.pg.execute("SET enable_seqscan = off")
        self.queries = {
            n: sql.SQL(
                "SELECT id, 1 - (embedding <=> %(v)b::vector) FROM public.{} ORDER BY embedding <=> %(v)b::vector LIMIT %(k)s"
            ).format(sql.Identifier(n))
            for n in names
        }
        self.qdrant = QdrantClient(host="127.0.0.1", port=6333, grpc_port=6334, prefer_grpc=True, timeout=30)
        chroma = ChromaStore().client
        self.chroma = {n: chroma.get_collection(name=n) for n in names}

    def search(self, database, name, vector):
        if database == "PGVector":
            vec = np.ascontiguousarray(vector, dtype=np.float32)
            start = time.perf_counter_ns()
            rows = self.pg.execute(self.queries[name], {"v": vec, "k": K}).fetchall()
            end = time.perf_counter_ns()
            hits = [(str(r[0]), float(r[1])) for r in rows]
        elif database == "Qdrant":
            params = SearchParams(hnsw_ef=HNSW_EF_SEARCH, exact=False)
            start = time.perf_counter_ns()
            rows = self.qdrant.search(collection_name=name, query_vector=vector, limit=K,
                                      search_params=params, with_payload=False, with_vectors=False)
            end = time.perf_counter_ns()
            hits = [(str(r.id), float(r.score)) for r in rows]
        else:
            start = time.perf_counter_ns()
            rows = self.chroma[name].query(query_embeddings=[vector], n_results=K, include=["distances"])
            end = time.perf_counter_ns()
            hits = [(str(i), 1.0 - float(d)) for i, d in zip(rows["ids"][0], rows["distances"][0])]
        if len(hits) != K or len({h[0] for h in hits}) != K:
            raise ValueError(f"Eksik veya tekrarlanan sonuc: {database} {name}")
        return hits, (end - start) / 1_000_000

    def close(self):
        self.pg.close()
        self.qdrant.close()


def write_times_file(new_rows):
    EXPORTS.mkdir(exist_ok=True)
    old = sorted(EXPORTS.glob("index_times_v2_*.csv"))
    rows = []
    if old:
        with open(old[-1], newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if not row["collection"].startswith("csv_v2_rec_"):
                    rows.append([row["database"], row["collection"], row["chunk_count"],
                                 row["embedding_time_s"], row["write_time_s"]])
    rows += new_rows
    path = EXPORTS / f"index_times_v2_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    with open(path, "x", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["database", "collection", "chunk_count", "embedding_time_s", "write_time_s"])
        w.writerows(rows)
    return path


def save_experiments(experiments, index_info):
    with psycopg.connect(**DB_CONFIG) as conn:
        conn.execute("SET LOCAL lock_timeout = '10s'")
        conn.execute("LOCK TABLE experiment IN SHARE ROW EXCLUSIVE MODE")
        db_ids = {n.lower(): i for n, i in conn.execute("SELECT name, vdb_id FROM vector_db").fetchall()}
        for item in experiments:
            vdb_id = db_ids[item["database"].lower()]
            run_no = conn.execute(
                "SELECT COALESCE(MAX(run_no), 0) + 1 FROM experiment WHERE config_id = %s AND vdb_id = %s",
                (item["config_id"], vdb_id),
            ).fetchone()[0]
            index_time, storage = index_info[(item["database"], item["collection"])]
            exp_id = conn.execute(
                """
                INSERT INTO experiment (config_id, vdb_id, run_no, embedding_model, k,
                                        index_time_s, storage_mb, started_at, finished_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING exp_id
                """,
                (item["config_id"], vdb_id, run_no, "BAAI/bge-m3", K,
                 round(index_time, 4), None if storage is None else round(storage, 4),
                 item["started_at"], item["finished_at"]),
            ).fetchone()[0]
            with conn.cursor() as cur:
                cur.executemany(
                    """
                    INSERT INTO result (exp_id, query_id, retrieved_id, rank, score, is_relevant, latency_ms)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    """,
                    [(exp_id, *row) for row in item["details"]],
                )
            metrics = calculate_sql_metrics(conn, exp_id)
            validate_metrics(item["details"], metrics)
            conn.execute(
                "UPDATE experiment SET precision_at_k = %s, recall_at_k = %s, mrr = %s, avg_latency_ms = %s WHERE exp_id = %s",
                (metrics["precision_at_5"], metrics["recall_at_5"], metrics["mrr_at_5"],
                 metrics["avg_latency_ms"], exp_id),
            )


def print_comparison():
    with psycopg.connect(**DB_CONFIG) as conn:
        rows = conn.execute(
            """
            WITH latest AS (
                SELECT e.*
                FROM experiment e
                WHERE e.recall_at_k IS NOT NULL
                  AND e.run_no > (SELECT MAX(x.run_no) - 3 FROM experiment x
                                  WHERE x.config_id = e.config_id AND x.vdb_id = e.vdb_id)
            ),
            p95 AS (
                SELECT l.config_id, l.vdb_id,
                       percentile_cont(0.95) WITHIN GROUP (ORDER BY r.latency_ms) AS p95
                FROM latest l JOIN result r ON r.exp_id = l.exp_id
                GROUP BY l.config_id, l.vdb_id
            )
            SELECT l.config_id, v.name, AVG(l.recall_at_k), AVG(l.mrr), MAX(p.p95)
            FROM latest l
            JOIN vector_db v ON v.vdb_id = l.vdb_id
            JOIN p95 p ON p.config_id = l.config_id AND p.vdb_id = l.vdb_id
            WHERE l.config_id BETWEEN 1 AND 12
            GROUP BY l.config_id, v.name
            """
        ).fetchall()
    data = {(c, n.lower()): (float(r), float(m), float(p)) for c, n, r, m, p in rows}
    print()
    print("=" * 92)
    print("BIRLESIK (1-6) ve KAYIT BAZLI (7-12) KARSILASTIRMA  (son 3 tekrar ortalamasi)")
    print("=" * 92)
    print(f"{'ayar':14s}{'DB':10s}{'birlesik R@5':>14s}{'kayit R@5':>12s}{'fark':>9s}{'birlesik MRR':>14s}{'kayit MRR':>11s}{'kayit p95':>11s}")
    for cfg in RECORD_CONFIGS:
        label = f"{cfg['chunk_size']}t_ov{cfg['overlap']}"
        for db in DATABASES:
            a = data.get((cfg["pair"], db.lower()))
            b = data.get((cfg["config_id"], db.lower()))
            if not a or not b:
                continue
            print(f"{label:14s}{db:10s}{100*a[0]:13.2f}%{100*b[0]:11.2f}%{100*(b[0]-a[0]):+8.2f}"
                  f"{a[1]:14.3f}{b[1]:11.3f}{b[2]:10.2f}ms")
        print("-" * 92)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    total = time.perf_counter()

    with psycopg.connect(**DB_CONFIG) as conn:
        records = load_records(conn)
        positions, _ = load_source_positions(conn)
        questions = load_gold_questions(conn, positions)

    kinds = {q["query_id"]: kind_of(q["source_id"]) for q in questions}
    print_token_stats(records)

    prepared = []
    print()
    print(f"{'koleksiyon':30s}{'chunk':>7s}{'bolunmus kayit':>16s}{'tam gold':>10s}")
    for cfg in RECORD_CONFIGS:
        chunks = build_chunks(records, cfg)
        gold = build_gold(chunks, questions, positions, records)
        per_doc = {}
        for c in chunks:
            per_doc[c["doc_id"]] = per_doc.get(c["doc_id"], 0) + 1
        split = sum(1 for v in per_doc.values() if v > 1)
        print(f"{full_name(cfg):30s}{len(chunks):7d}{split:16d}{len(gold):10d}")
        prepared.append((cfg, chunks, gold))

    if args.dry_run:
        print()
        print("Dry-run: veritabanina hicbir sey yazilmadi.")
        return

    print()
    print("BGE-M3 yukleniyor...")
    model = BGEM3Embedder(use_fp16=False)
    qvec, _ = model.embed_texts([q["question"] for q in questions], batch_size=4)

    pg_store, qdrant, chroma = PGVectorStore(), QdrantStore(), ChromaStore()
    stores = {"PGVector": pg_store, "Qdrant": qdrant, "ChromaDB": chroma}
    time_rows = []
    write_info = {}

    with psycopg.connect(**DB_CONFIG, autocommit=True) as conn:
        ensure_configs(conn)
        for i, (cfg, chunks, _) in enumerate(prepared, 1):
            name = full_name(cfg)
            print()
            print(f"[{i}/{len(prepared)}] {name}: {len(chunks)} chunk, embedding uretiliyor...")
            vectors, emb_time = model.embed_texts([c["chunk_text"] for c in chunks], batch_size=4)
            if len(vectors) != len(chunks) or any(len(v) != 1024 or not all(math.isfinite(x) for x in v) for v in vectors):
                raise ValueError("Gecersiz embedding.")
            ensure_pg_table(conn, name)
            qdrant.ensure_collection(name)
            remove_extra(conn, qdrant, chroma, name, [c["id"] for c in chunks])
            for db, store in stores.items():
                w = store.upsert_chunks(name, chunks, vectors)
                time_rows.append([db, name, len(chunks), emb_time, w])
                write_info[(db, name)] = emb_time + w
                print(f"  {db:9s} yazma {w:.4f} sn")
            verify_counts(conn, qdrant, chroma, name, len(chunks))
            print("  sayi kontrolu: OK")

        index_info = {}
        for (db, name), t in write_info.items():
            if db == "PGVector":
                s = pg_storage(conn, name)
            elif db == "Qdrant":
                s = qdrant_storage(name)
            else:
                s = chroma_storage(name)
            index_info[(db, name)] = (t, s)

    times_path = write_times_file(time_rows)
    print()
    print("Sure dosyasi:", times_path)

    engine = Search([full_name(c) for c, _, _ in prepared])
    experiments = []
    hit_by_kind = {}
    try:
        n_exp = len(prepared) * len(DATABASES) * REPEATS
        counter = 0
        for repeat in range(REPEATS):
            shift = repeat % len(DATABASES)
            order_db = DATABASES[shift:] + DATABASES[:shift]
            order = list(range(len(questions)))
            random.Random(20261218 + repeat).shuffle(order)
            for cfg, _, gold in prepared:
                name = full_name(cfg)
                for db in order_db:
                    counter += 1
                    for i in order[:WARMUP]:
                        engine.search(db, name, qvec[i])
                    started = datetime.now(timezone.utc)
                    details, hits_ok, lats = [], 0, []
                    for i in order:
                        q = questions[i]
                        correct = gold[q["query_id"]]
                        hits, lat = engine.search(db, name, qvec[i])
                        found = False
                        for rank, (cid, score) in enumerate(hits, 1):
                            rel = cid in correct
                            found = found or rel
                            details.append((q["query_id"], cid, rank, score, rel, round(lat, 2)))
                        hits_ok += found
                        lats.append(lat)
                        key = (cfg["config_id"], kinds[q["query_id"]])
                        hit_by_kind.setdefault(key, []).append(found)
                    finished = datetime.now(timezone.utc)
                    experiments.append({
                        "repeat": repeat + 1, "database": db, "collection": name,
                        "config_id": cfg["config_id"], "started_at": started,
                        "finished_at": finished, "details": details,
                    })
                    print(f"[{counter}/{n_exp}] {db:9s} {name:28s} R@5 {100*hits_ok/len(questions):6.2f}%  ort {mean(lats):.3f} ms")
    finally:
        engine.close()

    print()
    print("PostgreSQL'e kaydediliyor (experiment + result)...")
    save_experiments(experiments, index_info)
    print("SQL ve Python metrikleri uyumlu.")

    print()
    print("Kaynak turune gore R@5 (3 DB x 3 tekrar ortalamasi):")
    for cfg, _, _ in prepared:
        parts = []
        for kind in KINDS:
            v = hit_by_kind.get((cfg["config_id"], kind), [])
            if v:
                parts.append(f"{kind} {100*sum(v)/len(v):6.2f}%")
        print(f"  {full_name(cfg):28s}" + "  ".join(parts))

    print_comparison()
    print()
    print("Toplam sure:", round(time.perf_counter() - total, 1), "sn")


if __name__ == "__main__":
    main()
