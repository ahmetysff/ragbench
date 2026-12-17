import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import csv
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import psycopg

from db_config import DB_CONFIG
from gold_chunks import COLLECTIONS, load_source_positions, prepare_gold_maps
from runner import BGEM3Embedder

KS = (1, 3, 5, 10, 20)


def words(text):
    return set(re.findall(r"\w+", text.lower()))


def to_vec(v):
    return "[" + ",".join(f"{float(x):.6f}" for x in v) + "]"


def pct(n, d):
    return f"{100.0 * n / d:6.2f}%" if d else "   n/a"


def main():
    questions, maps = prepare_gold_maps()

    with psycopg.connect(**DB_CONFIG) as conn:
        positions, _ = load_source_positions(conn)

    bodies = [p["body"] for p in positions.values()]
    dup_gold = 0
    for q in questions:
        hits = sum(1 for b in bodies if q["gold_text"] in b)
        if hits > 1:
            dup_gold += 1

    model = BGEM3Embedder(use_fp16=False)
    vectors, _ = model.embed_texts([q["question"] for q in questions], batch_size=4)

    ranks = {}
    lenient_ranks = {}
    chunk_counts = {}

    with psycopg.connect(**DB_CONFIG) as conn:
        conn.execute("SET enable_indexscan = off")
        conn.execute("SET enable_bitmapscan = off")

        for collection in maps:
            strict = {}
            lenient = {}
            total_chunks = conn.execute(
                f"SELECT count(*) FROM {collection}"
            ).fetchone()[0]
            chunk_counts[collection] = total_chunks

            for q, vec in zip(questions, vectors):
                rows = conn.execute(
                    f"""
                    SELECT id, chunk_text
                    FROM {collection}
                    ORDER BY embedding <=> %s::vector
                    """,
                    (to_vec(vec),),
                ).fetchall()

                correct = set(maps[collection][q["query_id"]]["correct_chunk_ids"])
                strict_rank = None
                lenient_rank = None

                for i, (cid, text) in enumerate(rows, start=1):
                    if strict_rank is None and str(cid) in correct:
                        strict_rank = i
                    if lenient_rank is None and q["gold_text"] in text:
                        lenient_rank = i
                    if strict_rank is not None and lenient_rank is not None:
                        break

                strict[q["query_id"]] = strict_rank
                lenient[q["query_id"]] = lenient_rank

            ranks[collection] = strict
            lenient_ranks[collection] = lenient

    n = len(questions)

    print()
    print("=" * 78)
    print("1) RECALL@k (kesin esleme, tam tarama, sorular:", n, ")")
    print("=" * 78)
    header = f"{'koleksiyon':26s}{'chunk':>7s}" + "".join(f"{'@' + str(k):>9s}" for k in KS) + f"{'MRR@5':>9s}"
    print(header)
    for c in maps:
        r = ranks[c]
        line = f"{c:26s}{chunk_counts[c]:7d}"
        for k in KS:
            line += f"{pct(sum(1 for v in r.values() if v and v <= k), n):>9s}"
        mrr = sum((1.0 / v) for v in r.values() if v and v <= 5) / n
        line += f"{mrr:9.3f}"
        print(line)

    print()
    print("=" * 78)
    print("2) GEVSEK RECALL@5 (gold metni iceren herhangi bir chunk, kopya kayit dahil)")
    print("=" * 78)
    for c in maps:
        lr = lenient_ranks[c]
        sr = ranks[c]
        strict5 = sum(1 for v in sr.values() if v and v <= 5)
        len5 = sum(1 for v in lr.values() if v and v <= 5)
        print(f"{c:26s} kesin {pct(strict5, n)}   gevsek {pct(len5, n)}")

    print()
    print("=" * 78)
    print("3) KAYNAK TURUNE GORE RECALL@5 (kesin)")
    print("=" * 78)
    types = sorted({q["source_table"] for q in questions})
    print(f"{'koleksiyon':26s}" + "".join(f"{t:>14s}" for t in types))
    counts = {t: sum(1 for q in questions if q["source_table"] == t) for t in types}
    print(f"{'soru sayisi':26s}" + "".join(f"{counts[t]:>14d}" for t in types))
    for c in maps:
        line = f"{c:26s}"
        for t in types:
            ok = sum(
                1 for q in questions
                if q["source_table"] == t
                and ranks[c][q["query_id"]]
                and ranks[c][q["query_id"]] <= 5
            )
            line += f"{pct(ok, counts[t]):>14s}"
        print(line)

    print()
    print("=" * 78)
    print("4) ISKALANAN SORULARIN SIRA DAGILIMI (@5 disinda kalanlar)")
    print("=" * 78)
    bins = [(6, 10), (11, 20), (21, 50), (51, 10**9)]
    print(f"{'koleksiyon':26s}{'iskalama':>10s}" + "".join(f"{str(a) + '-' + (str(b) if b < 10**9 else '+'):>9s}" for a, b in bins))
    for c in maps:
        miss = [v for v in ranks[c].values() if v is None or v > 5]
        line = f"{c:26s}{len(miss):10d}"
        for a, b in bins:
            line += f"{sum(1 for v in miss if v and a <= v <= b):9d}"
        print(line)

    print()
    print("=" * 78)
    print("5) VERI KALITESI")
    print("=" * 78)
    print("Gold metni birden fazla kayitta gecen soru sayisi:", dup_gold, "/", n)

    first = next(iter(maps))
    hit_ratio = []
    miss_ratio = []
    for q in questions:
        qw = words(q["question"])
        gw = words(q["gold_text"])
        ratio = len(qw & gw) / len(qw) if qw else 0.0
        r = ranks[first][q["query_id"]]
        if r and r <= 5:
            hit_ratio.append(ratio)
        else:
            miss_ratio.append(ratio)

    def avg(x):
        return sum(x) / len(x) if x else 0.0

    print(f"Soru-gold kelime ortusmesi ({first}): isabet ort. {avg(hit_ratio):.2f} ({len(hit_ratio)} soru), iskalama ort. {avg(miss_ratio):.2f} ({len(miss_ratio)} soru)")

    kinds = defaultdict(int)
    for q in questions:
        kinds[q["source_table"]] += 1
    print("Soru dagilimi:", dict(kinds))

    out = Path("exports")
    out.mkdir(exist_ok=True)
    path = out / f"diagnose_recall_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["collection", "query_id", "source_id", "source_table", "strict_rank", "lenient_rank"])
        for c in maps:
            for q in questions:
                w.writerow([
                    c,
                    q["query_id"],
                    q["source_id"],
                    q["source_table"],
                    ranks[c][q["query_id"]] or "",
                    lenient_ranks[c][q["query_id"]] or "",
                ])

    print()
    print("Kayit:", path)
    print("Kontrol: csv_v2_chunks_200_nov satirinda @5 degeri 67.50% olmali.")


if __name__ == "__main__":
    main()