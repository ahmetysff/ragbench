import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import math
import random
from datetime import datetime
from pathlib import Path

import psycopg

from db_config import DB_CONFIG
from experiment_hybrid import (
    BM25,
    first_correct_rank,
    minmax,
    order_by,
    to_vec,
)
from gold_chunks import prepare_gold_maps
from runner import BGEM3Embedder

ALPHAS = [round(i / 10, 1) for i in range(11)]
FOLDS = 5
REPEATS = 200


def pick_alpha(train, hits, rrs):
    best = None
    for a in ALPHAS:
        h = sum(hits[a][q] for q in train) / len(train)
        m = sum(rrs[a][q] for q in train) / len(train)
        key = (h, m, -abs(a - 0.5))
        if best is None or key > best[0]:
            best = (key, a)
    return best[1]


def cross_validate(hits, rrs, n):
    scores = []
    chosen = []
    for rep in range(REPEATS):
        order = list(range(n))
        random.Random(rep).shuffle(order)
        folds = [order[i::FOLDS] for i in range(FOLDS)]
        total = 0
        for i, test in enumerate(folds):
            train = [q for j, f in enumerate(folds) if j != i for q in f]
            a = pick_alpha(train, hits, rrs)
            chosen.append(a)
            total += sum(hits[a][q] for q in test)
        scores.append(total / n)
    mean = sum(scores) / len(scores)
    sd = math.sqrt(sum((s - mean) ** 2 for s in scores) / len(scores))
    return mean, sd, chosen


def main():
    questions, maps = prepare_gold_maps()
    n = len(questions)

    model = BGEM3Embedder(use_fp16=False)
    vectors, _ = model.embed_texts([q["question"] for q in questions], batch_size=4)

    results = {}

    with psycopg.connect(**DB_CONFIG) as conn:
        conn.execute("SET enable_indexscan = off")
        conn.execute("SET enable_bitmapscan = off")

        for collection in maps:
            rows = conn.execute(
                f"SELECT id, chunk_text FROM {collection} ORDER BY id"
            ).fetchall()
            ids = [str(r[0]) for r in rows]
            texts = [r[1] for r in rows]
            index = {cid: i for i, cid in enumerate(ids)}
            bm25 = BM25(texts)

            hits = {a: [] for a in ALPHAS}
            rrs = {a: [] for a in ALPHAS}

            for q, vec in zip(questions, vectors):
                sims = conn.execute(
                    f"""
                    SELECT id, 1 - (embedding <=> %s::vector)
                    FROM {collection}
                    """,
                    (to_vec(vec),),
                ).fetchall()
                dense = [0.0] * len(ids)
                for cid, s in sims:
                    dense[index[str(cid)]] = float(s)

                nd = minmax(dense)
                ns = minmax(bm25.scores(q["question"]))
                correct = set(maps[collection][q["query_id"]]["correct_chunk_ids"])

                for a in ALPHAS:
                    fused = [a * nd[i] + (1 - a) * ns[i] for i in range(len(ids))]
                    r = first_correct_rank(order_by(fused), ids, correct)
                    ok = 1 if (r and r <= 5) else 0
                    hits[a].append(ok)
                    rrs[a].append(1.0 / r if (r and r <= 5) else 0.0)

            mean, sd, chosen = cross_validate(hits, rrs, n)
            results[collection] = (hits, rrs, mean, sd, chosen)

    print()
    print("=" * 90)
    print("ALFA TARAMASI: tum 80 soruda Recall@5 (alfa=0 sadece BM25, alfa=1 sadece dense)")
    print("=" * 90)
    print(f"{'koleksiyon':24s}" + "".join(f"{a:>6.1f}" for a in ALPHAS))
    for c, (hits, _, _, _, _) in results.items():
        print(f"{c:24s}" + "".join(f"{100 * sum(hits[a]) / n:6.1f}" for a in ALPHAS))

    print()
    print("=" * 90)
    print("CAPRAZ DOGRULAMA (5 katli, 200 tekrar): alfa egitim kisminda secilir, gorulmeyen kisimda olculur")
    print("=" * 90)
    print(f"{'koleksiyon':24s}{'dense':>8s}{'bm25':>8s}{'a=0.5':>8s}{'CV ort.':>9s}{'CV ss':>8s}{'%95 GA':>9s}{'secilen alfa (en sik)':>24s}")
    for c, (hits, _, mean, sd, chosen) in results.items():
        dense = sum(hits[1.0]) / n
        sparse = sum(hits[0.0]) / n
        half = sum(hits[0.5]) / n
        ci = 1.96 * math.sqrt(max(mean * (1 - mean), 1e-9) / n)
        top = max(set(chosen), key=chosen.count)
        share = chosen.count(top) / len(chosen)
        print(
            f"{c:24s}{100 * dense:7.1f}%{100 * sparse:7.1f}%{100 * half:7.1f}%"
            f"{100 * mean:8.1f}%{100 * sd:7.1f}%{100 * ci:8.1f}%"
            f"{top:>14.1f} (%{100 * share:.0f})"
        )

    print()
    print("Yorum: 'CV ort.' hedefe (80%) yakin ve GA dar ise sonuc guvenilirdir.")
    print("       a=0.5 sutunu hic alfa secmeden sabit agirlikla elde edilen sonuctur.")

    out = Path("exports")
    out.mkdir(exist_ok=True)
    path = out / f"experiment_hybrid_cv_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    with open(path, "w", encoding="utf-8") as f:
        for c, (hits, _, mean, sd, _) in results.items():
            f.write(f"{c}\t" + "\t".join(f"{a}:{sum(hits[a]) / n:.4f}" for a in ALPHAS) + f"\tCV:{mean:.4f}\tSD:{sd:.4f}\n")
    print("Kayit:", path)


if __name__ == "__main__":
    main()