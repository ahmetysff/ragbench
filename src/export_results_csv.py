import csv
from pathlib import Path

import psycopg

from db_config import DB_CONFIG

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "benchmark_results.csv"

LABELS = {
    1: "200t_ov0",
    2: "200t_ov20",
    3: "500t_ov0",
    4: "500t_ov50",
    5: "1000t_ov0",
    6: "1000t_ov100",
    7: "rec_200t_ov0",
    8: "rec_200t_ov20",
    9: "rec_500t_ov0",
    10: "rec_500t_ov50",
    11: "rec_1000t_ov0",
    12: "rec_1000t_ov100",
}

DISPLAY = {
    "pgvector": "PGVector",
    "qdrant": "Qdrant",
    "chromadb": "ChromaDB",
}


def load_index_times():
    files = sorted((ROOT / "exports").glob("index_times_v2_*.csv"))
    if not files:
        raise SystemExit("exports klasorunde index_times_v2_*.csv bulunamadi.")
    times = {}
    with open(files[-1], newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            key = (row["database"].lower(), row["collection"])
            times[key] = (
                int(float(row["chunk_count"])),
                float(row["embedding_time_s"]),
                float(row["write_time_s"]),
            )
    return times


def build_rows():
    times = load_index_times()

    with psycopg.connect(**DB_CONFIG) as conn:
        metrics = conn.execute(
            """
            SELECT c.config_id,
                   c.chunk_size,
                   c.overlap,
                   c.collection_name,
                   v.name,
                   COUNT(*),
                   AVG(e.precision_at_k),
                   AVG(e.recall_at_k),
                   AVG(e.mrr),
                   AVG(e.avg_latency_ms),
                   AVG(e.index_time_s),
                   AVG(e.storage_mb)
            FROM experiment e
            JOIN chunk_config c ON c.config_id = e.config_id
            JOIN vector_db v ON v.vdb_id = e.vdb_id
            WHERE e.recall_at_k IS NOT NULL
              AND e.run_no > (
                  SELECT MAX(x.run_no) - 3
                  FROM experiment x
                  WHERE x.config_id = e.config_id
                    AND x.vdb_id = e.vdb_id
              )
            GROUP BY c.config_id, c.chunk_size, c.overlap,
                     c.collection_name, v.name, v.vdb_id
            ORDER BY c.config_id, v.vdb_id
            """
        ).fetchall()

        p95_rows = conn.execute(
            """
            SELECT e.config_id,
                   e.vdb_id,
                   percentile_cont(0.95) WITHIN GROUP (ORDER BY r.latency_ms)
            FROM result r
            JOIN experiment e ON e.exp_id = r.exp_id
            WHERE e.run_no > (
                SELECT MAX(x.run_no) - 3
                FROM experiment x
                WHERE x.config_id = e.config_id
                  AND x.vdb_id = e.vdb_id
            )
            GROUP BY e.config_id, e.vdb_id
            """
        ).fetchall()

        vdb_ids = {
            name: vdb_id
            for vdb_id, name in conn.execute(
                "SELECT vdb_id, name FROM vector_db"
            ).fetchall()
        }

    p95 = {(cfg, vdb): float(v) for cfg, vdb, v in p95_rows}

    rows = []
    for (
        config_id, size, overlap, collection, db_name,
        runs, prec, rec, mrr, latency, index_s, storage,
    ) in metrics:
        full_name = "csv_v2_" + collection
        key = (db_name.lower(), full_name)
        if key not in times:
            raise SystemExit(f"Indeks suresi bulunamadi: {key}")
        chunk_count, embed_s, write_s = times[key]

        rows.append({
            "Config": LABELS[config_id],
            "Collection": full_name,
            "Chunk Size": size,
            "Overlap": overlap,
            "Chunk Count": chunk_count,
            "Veritabanı": DISPLAY[db_name.lower()],
            "Yazma (sn)": round(write_s, 2),
            "Ort. Arama (ms)": round(float(latency), 2),
            "p95 Arama (ms)": round(p95.get((config_id, vdb_ids[db_name]), 0.0), 2),
            "P@5": round(float(prec), 4),
            "R@5": round(float(rec), 4),
            "MRR": round(float(mrr), 4),
            "Embed (sn)": round(embed_s, 2),
            "Depolama (MB)": round(float(storage), 2) if storage is not None else "",
            "Tekrar": runs,
        })
    return rows


def main():
    rows = build_rows()
    if not rows:
        raise SystemExit("experiment tablosunda sonuc yok.")

    with open(OUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("Satir sayisi:", len(rows))
    print("Dosya:", OUT)
    best = max(rows, key=lambda r: r["R@5"])
    print("En yuksek R@5:", best["R@5"], best["Config"], best["Veritabanı"])


if __name__ == "__main__":
    main()