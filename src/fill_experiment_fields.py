import argparse
import csv
import sqlite3
import subprocess
import sys
from pathlib import Path

import psycopg

from db_config import DB_CONFIG

MB = 1024 * 1024
QDRANT_CONTAINER = "ragbench_qdrant"
CHROMA_DIR = Path("chroma_db")
EXPORTS = Path("exports")


def latest_times_file():
    files = sorted(EXPORTS.glob("index_times_v2_*.csv"))
    if not files:
        raise SystemExit("exports klasorunde index_times_v2_*.csv bulunamadi.")
    return files[-1]


def read_times(path):
    times = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = (row["database"].lower(), row["collection"])
            times[key] = float(row["embedding_time_s"]) + float(row["write_time_s"])
    return times


def dir_size(path):
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def pg_storage(conn, collection):
    size = conn.execute(
        "SELECT pg_total_relation_size(%s::regclass)",
        (f"public.{collection}",),
    ).fetchone()[0]
    return size / MB


def qdrant_storage(collection):
    cmd = [
        "docker", "exec", QDRANT_CONTAINER,
        "du", "-sk", f"/qdrant/storage/collections/{collection}",
    ]
    try:
        out = subprocess.run(
            cmd, capture_output=True, text=True, check=True, timeout=60
        ).stdout
        return int(out.split()[0]) / 1024
    except Exception as exc:
        print(f"  UYARI: Qdrant boyutu okunamadi ({collection}): {exc}")
        return None


def chroma_storage(collection):
    db_file = CHROMA_DIR / "chroma.sqlite3"
    if not db_file.exists():
        print("  UYARI: chroma_db/chroma.sqlite3 bulunamadi.")
        return None
    con = sqlite3.connect(f"file:{db_file.as_posix()}?mode=ro", uri=True)
    try:
        row = con.execute(
            """
            SELECT s.id
            FROM collections c
            JOIN segments s ON s.collection = c.id
            WHERE c.name = ? AND s.scope = 'VECTOR'
            """,
            (collection,),
        ).fetchone()
    finally:
        con.close()
    if row is None:
        print(f"  UYARI: Chroma segmenti bulunamadi ({collection}).")
        return None
    segment_dir = CHROMA_DIR / row[0]
    if not segment_dir.exists():
        print(f"  UYARI: Chroma segment klasoru yok ({collection}).")
        return None
    return dir_size(segment_dir) / MB


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--times-file")
    args = parser.parse_args()

    times_path = Path(args.times_file) if args.times_file else latest_times_file()
    times = read_times(times_path)

    print("=" * 70)
    print("EXPERIMENT ALANLARI:", "UYGULA" if args.apply else "DRY-RUN")
    print("Sure dosyasi:", times_path)
    print("=" * 70)

    with psycopg.connect(**DB_CONFIG) as conn:
        rows = conn.execute(
            """
            SELECT e.exp_id, v.name, c.collection_name
            FROM experiment e
            JOIN vector_db v ON v.vdb_id = e.vdb_id
            JOIN chunk_config c ON c.config_id = e.config_id
            ORDER BY e.exp_id
            """
        ).fetchall()

        print(f"Deney sayisi: {len(rows)}")

        cache = {}
        updates = []
        for exp_id, db_name, base in rows:
            collection = "csv_v2_" + base
            key = (db_name.lower(), collection)
            if key not in times:
                print(f"  HATA: sure kaydi yok: {key}")
                continue
            if key not in cache:
                if db_name.lower() == "pgvector":
                    storage = pg_storage(conn, collection)
                elif db_name.lower() == "qdrant":
                    storage = qdrant_storage(collection)
                else:
                    storage = chroma_storage(collection)
                cache[key] = (times[key], storage)
            index_time, storage = cache[key]
            updates.append((exp_id, index_time, storage))

        print()
        print(f"{'DB':<9}{'Koleksiyon':<26}{'index_time_s':>13}{'storage_mb':>12}")
        for key, (t, s) in sorted(cache.items()):
            s_txt = "-" if s is None else f"{s:.4f}"
            print(f"{key[0]:<9}{key[1]:<26}{t:>13.4f}{s_txt:>12}")

        totals = {}
        for key, (t, s) in cache.items():
            if s is not None:
                totals[key[0]] = totals.get(key[0], 0) + s
        print()
        for name, total in sorted(totals.items()):
            print(f"Toplam depolama {name:<9}: {total:.4f} MiB")

        missing = [u for u in updates if u[2] is None]
        if len(updates) != len(rows) or missing:
            print()
            print("Eksik deger var, hicbir sey yazilmadi.")
            sys.exit(1)

        if not args.apply:
            print()
            print(f"{len(updates)} kayit guncellenecek. Yazmak icin --apply ekle.")
            return

        with conn.transaction():
            for exp_id, t, s in updates:
                conn.execute(
                    """
                    UPDATE experiment
                    SET index_time_s = %s, storage_mb = %s
                    WHERE exp_id = %s
                    """,
                    (round(t, 4), round(s, 4), exp_id),
                )
        left = conn.execute(
            "SELECT COUNT(*) FROM experiment "
            "WHERE index_time_s IS NULL OR storage_mb IS NULL"
        ).fetchone()[0]
        print()
        print(f"{len(updates)} kayit guncellendi. Bos kalan: {left}")


if __name__ == "__main__":
    main()