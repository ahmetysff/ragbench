
import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["ANONYMIZED_TELEMETRY"] = "False"

import csv
import time
import math
import random
import logging

from pathlib import Path
from datetime import datetime, timezone
from statistics import mean

import psycopg

from runner import BGEM3Embedder
from benchmark_search import BenchmarkSearch
from gold_chunks import prepare_gold_maps, COLLECTIONS
from db_config import DB_CONFIG
from chunker import CHUNK_CONFIGS
from sklearn.metrics import precision_score, accuracy_score

logging.getLogger(
    "chromadb.telemetry.product.posthog"
).setLevel(logging.CRITICAL)

K = 5
REPEATS = 3
WARMUP = 5

DATABASES = [
    "PGVector",
    "Qdrant",
    "ChromaDB"
]

CONFIGS = {
    "csv_v2_" + c["collection_name"]: c
    for c in CHUNK_CONFIGS
}


def save_csv(path, rows):

    if not rows:
        raise ValueError("Bos CSV sonucu.")

    with path.open(
        "x",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


def calculate_sql_metrics(conn, exp_id):

    row = conn.execute(
        """
        WITH per_query AS (
            SELECT
                query_id,
                COUNT(*) AS result_count,
                COUNT(*) FILTER (
                    WHERE is_relevant
                ) AS correct_count,
                MIN(rank) FILTER (
                    WHERE is_relevant
                ) AS first_correct_rank,
                MAX(latency_ms) AS latency
            FROM result
            WHERE exp_id = %s
            GROUP BY query_id
        )
        SELECT
            COUNT(*),
            SUM(result_count),
            AVG(correct_count / 5.0),
            AVG(
                CASE
                    WHEN correct_count > 0 THEN 1.0
                    ELSE 0.0
                END
            ),
            AVG(
                CASE
                    WHEN first_correct_rank IS NOT NULL
                    THEN 1.0 / first_correct_rank
                    ELSE 0.0
                END
            ),
            AVG(latency),
            percentile_disc(0.95)
                WITHIN GROUP (ORDER BY latency),
            MIN(latency),
            MAX(latency)
        FROM per_query
        """,
        (exp_id,)
    ).fetchone()

    if row[0] != 80 or row[1] != 400:
        raise ValueError(
            f"SQL sonuc sayisi hatali: {exp_id}"
        )

    return {
        "precision_at_5": float(row[2]),
        "recall_at_5": float(row[3]),
        "mrr_at_5": float(row[4]),
        "avg_latency_ms": float(row[5]),
        "p95_latency_ms": float(row[6]),
        "min_latency_ms": float(row[7]),
        "max_latency_ms": float(row[8])
    }


def validate_metrics(details, metrics):

    relevance = [
        int(row[4]) for row in details
    ]

    python_precision = precision_score(
        relevance,
        [1] * len(relevance),
        zero_division=0
    )

    hit_flags = []
    reciprocal_ranks = []

    for i in range(0, len(details), K):

        group = details[i:i + K]

        correct_ranks = [
            row[2] for row in group if row[4]
        ]

        hit_flags.append(
            int(bool(correct_ranks))
        )

        reciprocal_ranks.append(
            1.0 / min(correct_ranks)
            if correct_ranks else 0.0
        )

    python_recall = accuracy_score(
        [1] * len(hit_flags),
        hit_flags
    )

    python_mrr = mean(reciprocal_ranks)

    checks = [
        (python_precision, metrics["precision_at_5"]),
        (python_recall, metrics["recall_at_5"]),
        (python_mrr, metrics["mrr_at_5"])
    ]

    for expected, actual in checks:

        if not math.isclose(
            expected,
            actual,
            abs_tol=0.000001
        ):
            raise ValueError(
                "SQL ve Python metrikleri uyusmuyor."
            )



def build_experiment_plan(active_databases, question_count=80):

    active = list(active_databases)

    if not active:
        raise RuntimeError(
            "Benchmark icin uygun veritabani yok."
        )

    if len(active) != len(set(active)):
        raise ValueError("Tekrarlanan veritabani.")

    if not set(active).issubset(set(DATABASES)):
        raise ValueError("Bilinmeyen veritabani.")

    combinations = len(active) * len(CONFIGS)

    experiments = combinations * REPEATS

    searches = experiments * question_count

    return {
        "databases": active,
        "database_count": len(active),
        "combinations": combinations,
        "experiments": experiments,
        "searches": searches,
        "results": searches * K,
        "question_count": question_count
    }


def validate_experiment_plan(experiments, plan):

    expected = {
        (repeat, database, collection)
        for repeat in range(1, REPEATS + 1)
        for database in plan["databases"]
        for collection in CONFIGS
    }

    actual = {
        (
            item["repeat"],
            item["database"],
            item["collection"]
        )
        for item in experiments
    }

    if len(experiments) != plan["experiments"]:
        raise ValueError("Deney sayisi uyusmuyor.")

    if actual != expected:
        raise ValueError(
            "Eksik veya beklenmeyen deney kombinasyonu."
        )

    details = sum(
        len(item["details"])
        for item in experiments
    )

    if details != plan["results"]:
        raise ValueError("Toplam sonuc sayisi hatali.")


def save_experiments(experiments, plan):

    summaries = []

    with psycopg.connect(**DB_CONFIG) as conn:

        conn.execute(
            "SET LOCAL lock_timeout = '10s'"
        )

        conn.execute(
            "LOCK TABLE experiment IN SHARE ROW EXCLUSIVE MODE"
        )

        db_ids = {
            name.lower(): vdb_id
            for name, vdb_id in conn.execute(
                "SELECT name, vdb_id FROM vector_db"
            ).fetchall()
        }

        for item in experiments:

            database = item["database"]
            config_id = item["config_id"]
            vdb_id = db_ids[database.lower()]

            run_no = conn.execute(
                """
                SELECT COALESCE(MAX(run_no), 0) + 1
                FROM experiment
                WHERE config_id = %s
                  AND vdb_id = %s
                """,
                (config_id, vdb_id)
            ).fetchone()[0]

            exp_id = conn.execute(
                """
                INSERT INTO experiment (
                    config_id,
                    vdb_id,
                    run_no,
                    embedding_model,
                    k,
                    started_at,
                    finished_at
                )
                VALUES (
                    %s, %s, %s, %s, %s, %s, %s
                )
                RETURNING exp_id
                """,
                (
                    config_id,
                    vdb_id,
                    run_no,
                    "BAAI/bge-m3",
                    K,
                    item["started_at"],
                    item["finished_at"]
                )
            ).fetchone()[0]

            with conn.cursor() as cur:

                cur.executemany(
                    """
                    INSERT INTO result (
                        exp_id,
                        query_id,
                        retrieved_id,
                        rank,
                        score,
                        is_relevant,
                        latency_ms
                    )
                    VALUES (
                        %s, %s, %s, %s, %s, %s, %s
                    )
                    """,
                    [
                        (exp_id, *row)
                        for row in item["details"]
                    ]
                )

            metrics = calculate_sql_metrics(
                conn,
                exp_id
            )

            validate_metrics(
                item["details"],
                metrics
            )

            conn.execute(
                """
                UPDATE experiment
                SET precision_at_k = %s,
                    recall_at_k = %s,
                    mrr = %s,
                    avg_latency_ms = %s
                WHERE exp_id = %s
                """,
                (
                    metrics["precision_at_5"],
                    metrics["recall_at_5"],
                    metrics["mrr_at_5"],
                    metrics["avg_latency_ms"],
                    exp_id
                )
            )

            summary = {
                "exp_id": exp_id,
                "repeat": item["repeat"],
                "run_no": run_no,
                "database": database,
                "collection": item["collection"],
                "config_id": config_id,
                "chunk_size": item["chunk_size"],
                "overlap": item["overlap"],
                "questions": 80,
                **metrics
            }

            summaries.append(summary)

        if len(summaries) != plan["experiments"]:
            raise ValueError(
                f"Beklenen deney: {plan['experiments']}, "
                f"kaydedilen: {len(summaries)}"
            )

        ids = [s["exp_id"] for s in summaries]

        result_count = conn.execute(
            """
            SELECT COUNT(*)
            FROM result
            WHERE exp_id = ANY(%s)
            """,
            (ids,)
        ).fetchone()[0]

        if result_count != plan["results"]:
            raise ValueError(
                f"Beklenen sonuc: {plan['results']}, "
                f"kaydedilen: {result_count}"
            )

    return summaries


def aggregate_results(summaries, active_databases):

    final = []

    for collection, cfg in CONFIGS.items():

        for database in active_databases:

            rows = [
                r for r in summaries
                if r["collection"] == collection
                and r["database"] == database
            ]

            if len(rows) != REPEATS:
                raise ValueError("Eksik tekrar bulundu.")

            precision = mean(
                r["precision_at_5"] for r in rows
            )

            recall = mean(
                r["recall_at_5"] for r in rows
            )

            mrr = mean(
                r["mrr_at_5"] for r in rows
            )

            avg_ms = mean(
                r["avg_latency_ms"] for r in rows
            )

            p95_mean = mean(
                r["p95_latency_ms"] for r in rows
            )

            p95_worst = max(
                r["p95_latency_ms"] for r in rows
            )

            final.append({
                "database": database,
                "collection": collection,
                "config_id": cfg["config_id"],
                "chunk_size": cfg["chunk_size"],
                "overlap": cfg["overlap"],
                "chunk_count": COLLECTIONS[collection],
                "repeats": REPEATS,
                "queries_per_repeat": 80,
                "precision_at_5": round(precision, 6),
                "recall_at_5": round(recall, 6),
                "mrr_at_5": round(mrr, 6),
                "avg_latency_ms": round(avg_ms, 4),
                "mean_p95_ms": round(p95_mean, 4),
                "worst_p95_ms": round(p95_worst, 4),
                "recall_target": recall >= 0.80,
                "latency_target_all_runs": p95_worst < 300,
                "target_pass": (
                    recall >= 0.80 and p95_worst < 300
                )
            })

    return final


def run_benchmark():

    total_start = time.perf_counter()

    print("=" * 65)
    print("RAGBENCH - SMARTESTQA V2")
    print("3 REPEAT CONTROLLED BENCHMARK")
    print("=" * 65)

    output_dir = Path("exports")
    output_dir.mkdir(exist_ok=True)

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    print("1) Ground Truth hazirlaniyor...")

    questions, gold_maps = prepare_gold_maps()

    if len(questions) != 80:
        raise ValueError("80 soru bekleniyor.")

    if set(CONFIGS) != set(gold_maps):
        raise ValueError("Konfigurasyonlar uyusmuyor.")

    print("80 soru ve 480 eslesme hazir.")

    print("2) Veritabani kontrolleri...")

    engine = BenchmarkSearch()

    experiments = []

    try:

        active_databases = engine.check_indexes()

        plan = build_experiment_plan(
            active_databases,
            len(questions)
        )

        print()
        print("=" * 65)
        print("DINAMIK BENCHMARK PLANI")
        print("=" * 65)

        print("Aktif DB:", active_databases)

        excluded = [
            db for db in DATABASES
            if db not in active_databases
        ]

        print("Deney disi DB:", excluded)
        print("Aktif DB sayisi:", plan["database_count"])
        print("Konfigurasyon:", len(CONFIGS))
        print("Tekrar:", REPEATS)
        print("Soru:", len(questions))
        print("Toplam deney:", plan["experiments"])
        print("Toplam arama:", plan["searches"])
        print("Toplam sonuc:", plan["results"])
        print("Nihai kombinasyon:", plan["combinations"])

        if excluded:
            print(
                "[UYARI] Benchmark yalnizca "
                "uygun veritabanlariyla calisacak."
            )

        print("=" * 65)

        print("3) BGE-M3 modeli yukleniyor...")

        model = BGEM3Embedder(use_fp16=False)

        texts = [
            q["question"] for q in questions
        ]

        print("80 soru vektoru uretiliyor...")

        vectors, emb_time = model.embed_texts(
            texts,
            batch_size=4
        )

        if len(vectors) != 80:
            raise ValueError("Embedding sayisi hatali.")

        if any(
            len(v) != 1024
            or not all(math.isfinite(x) for x in v)
            for v in vectors
        ):
            raise ValueError("Gecersiz vektor.")

        print("Embedding suresi:", emb_time, "sn")
        print("4) Benchmark basliyor...")

        counter = 0

        for repeat in range(REPEATS):

            print()
            print("=" * 65)
            print(f"TEKRAR {repeat + 1}/{REPEATS}")
            print("=" * 65)

            shift = repeat % len(active_databases)

            db_order = (
                active_databases[shift:]
                + active_databases[:shift]
            )

            order = list(range(len(questions)))

            random.Random(
                20261217 + repeat
            ).shuffle(order)

            for collection, cfg in CONFIGS.items():

                gold_map = gold_maps[collection]

                for database in db_order:

                    counter += 1

                    print()
                    print(
                        f"[{counter}/{plan['experiments']}] "
                        f"{database} | {collection}"
                    )

                    for i in order[:WARMUP]:
                        engine.search(
                            database,
                            collection,
                            vectors[i],
                            K
                        )

                    started = datetime.now(timezone.utc)

                    details = []
                    correct_questions = 0
                    latencies = []

                    for i in order:

                        q = questions[i]
                        qid = q["query_id"]

                        correct_ids = set(
                            gold_map[qid]["correct_chunk_ids"]
                        )

                        hits, latency = engine.search(
                            database,
                            collection,
                            vectors[i],
                            K
                        )

                        found = False

                        for rank, hit in enumerate(
                            hits,
                            start=1
                        ):

                            relevant = (
                                hit["id"] in correct_ids
                            )

                            if relevant:
                                found = True

                            details.append((
                                qid,
                                hit["id"],
                                rank,
                                float(hit["score"]),
                                relevant,
                                round(latency, 2)
                            ))

                        if found:
                            correct_questions += 1

                        latencies.append(latency)

                    finished = datetime.now(timezone.utc)

                    if len(details) != len(questions) * K:
                        raise ValueError(
                            "Deney sonuc sayisi hatali."
                        )

                    experiments.append({
                        "repeat": repeat + 1,
                        "database": database,
                        "collection": collection,
                        "config_id": cfg["config_id"],
                        "chunk_size": cfg["chunk_size"],
                        "overlap": cfg["overlap"],
                        "started_at": started,
                        "finished_at": finished,
                        "details": details
                    })

                    print(
                        f"Dogru soru: "
                        f"{correct_questions}/80"
                    )

                    print(
                        f"Recall@5: "
                        f"{correct_questions / 80 * 100:.2f}%"
                    )

                    print(
                        f"Ortalama: "
                        f"{mean(latencies):.3f} ms"
                    )

    finally:
        engine.close()

    validate_experiment_plan(experiments, plan)

    print()
    print("=" * 65)
    print("5) Ham sonuclar yedekleniyor...")

    raw_path = (
        output_dir / f"benchmark_raw_{stamp}.csv"
    )

    with raw_path.open(
        "x",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "repeat",
            "database",
            "collection",
            "query_id",
            "retrieved_id",
            "rank",
            "score",
            "is_relevant",
            "latency_ms"
        ])

        for exp in experiments:

            for detail in exp["details"]:

                writer.writerow([
                    exp["repeat"],
                    exp["database"],
                    exp["collection"],
                    *detail
                ])

    print("Ham sonuc dosyasi:", raw_path)

    print("6) PostgreSQL kayitlari ekleniyor...")
    print("SQL metrikleri hesaplaniyor...")
    print("Scikit-learn dogrulamasi yapiliyor...")

    summaries = save_experiments(experiments, plan)

    print("SQL ve Python metrikleri uyumlu.")

    final = aggregate_results(
        summaries,
        active_databases
    )

    if len(final) != plan["combinations"]:
        raise ValueError(
            "Nihai kombinasyon sayisi hatali."
        )

    detail_path = (
        output_dir / f"benchmark_runs_{stamp}.csv"
    )

    final_path = (
        output_dir / f"benchmark_final_{stamp}.csv"
    )

    save_csv(detail_path, summaries)
    save_csv(final_path, final)

    print()
    print("=" * 75)
    print("NIHAI BENCHMARK SONUCLARI")
    print("=" * 75)

    print(
        f"{'Database':<12}"
        f"{'Collection':<27}"
        f"{'Recall':>9}"
        f"{'MRR':>9}"
        f"{'P95(ms)':>11}"
    )

    for row in final:

        print(
            f"{row['database']:<12}"
            f"{row['collection']:<27}"
            f"{row['recall_at_5'] * 100:>8.2f}%"
            f"{row['mrr_at_5']:>9.4f}"
            f"{row['mean_p95_ms']:>11.3f}"
        )

    best = max(
        final,
        key=lambda r: (
            r["recall_at_5"],
            r["mrr_at_5"],
            -r["mean_p95_ms"]
        )
    )

    print()
    print("=" * 65)
    print("BENCHMARK TAMAMLANDI")
    print("=" * 65)
    print("Aktif veritabanlari:", active_databases)
    print("Deney disi veritabanlari:", excluded)
    print("Toplam deney:", len(summaries))
    print("Toplam olculen arama:", plan["searches"])
    print("Toplam sonuc:", plan["results"])
    print("Tekrar sayisi:", REPEATS)
    print("Nihai kombinasyon:", len(final))

    print(
        "Hedefi gecen kombinasyon:",
        sum(r["target_pass"] for r in final),
        f"/ {plan['combinations']}"
    )

    print("En yuksek Recall kombinasyonu:")
    print("Database:", best["database"])
    print("Collection:", best["collection"])
    print("Recall@5:", best["recall_at_5"])
    print("MRR@5:", best["mrr_at_5"])
    print("Ortalama P95:", best["mean_p95_ms"], "ms")

    print()
    print("Ham sonuclar:", raw_path)
    print("Tekrar sonuclari:", detail_path)
    print("Final sonuclari:", final_path)

    print(
        "Toplam sure:",
        round(time.perf_counter() - total_start, 2),
        "sn"
    )

    print("=" * 65)


if __name__ == "__main__":
    run_benchmark()
