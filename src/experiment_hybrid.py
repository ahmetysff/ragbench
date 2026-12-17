import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import csv
import math
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

import psycopg

from db_config import DB_CONFIG
from gold_chunks import prepare_gold_maps
from runner import BGEM3Embedder

K1 = 1.5
B = 0.75
RRF_K = 60
ALPHAS = (0.3, 0.5, 0.7)


def tokenize(text):
    return re.findall(r"\w+", text.lower())


def to_vec(v):
    return "[" + ",".join(f"{float(x):.6f}" for x in v) + "]"


class BM25:
    def __init__(self, texts):
        self.docs = [Counter(tokenize(t)) for t in texts]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.lengths) / len(self.lengths)
        df = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(self.docs)
        self.idf = {
            t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()
        }

    def scores(self, query):
        terms = set(tokenize(query))
        out = []
        for d, length in zip(self.docs, self.lengths):
            s = 0.0
            for t in terms:
                f = d.get(t)
                if f:
                    s += self.idf[t] * f * (K1 + 1) / (
                        f + K1 * (1 - B + B * length / self.avg)
                    )
            out.append(s)
        return out


def ranks_of(scores):
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    r = [0] * len(scores)
    for pos, i in enumerate(order, start=1):
        r[i] = pos
    return r


def minmax(x):
    lo, hi = min(x), max(x)
    if hi - lo < 1e-12:
        return [0.0] * len(x)
    return [(v - lo) / (hi - lo) for v in x]


def first_correct_rank(order, ids, correct):
    for pos, i in enumerate(order, start=1):
        if ids[i] in correct:
            return pos
    return None


def order_by(scores):
    return sorted(range(len(scores)), key=lambda i: -scores[i])


def summarize(rank_list, n):
    r5 = sum(1 for v in rank_list if v and v <= 5) / n
    r10 = sum(1 for v in rank_list if v and v <= 10) / n
    mrr = sum(1.0 / v for v in rank_list if v and v <= 5) / n
    return r5, r10, mrr


def main():
    questions, maps = prepare_gold_maps()
    n = len(questions)

    model = BGEM3Embedder(use_fp16=False)
    vectors, _ = model.embed_texts([q["question"] for q in questions], batch_size=4)

    methods = ["dense", "bm25", "rrf"] + [f"skor_{a}" for a in ALPHAS]
    table = {}
    detail = []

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

            per_method = {m: [] for m in methods}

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

                sparse = bm25.scores(q["question"])
                rd = ranks_of(dense)
                rs = ranks_of(sparse)
                rrf = [
                    1.0 / (RRF_K + rd[i]) + 1.0 / (RRF_K + rs[i])
                    for i in range(len(ids))
                ]
                nd = minmax(dense)
                ns = minmax(sparse)

                scored = {
                    "dense": dense,
                    "bm25": sparse,
                    "rrf": rrf,
                }
                for a in ALPHAS:
                    scored[f"skor_{a}"] = [
                        a * nd[i] + (1 - a) * ns[i] for i in range(len(ids))
                    ]

                correct = set(maps[collection][q["query_id"]]["correct_chunk_ids"])

                for m in methods:
                    r = first_correct_rank(order_by(scored[m]), ids, correct)
                    per_method[m].append(r)
                    detail.append([collection, m, q["query_id"], r or ""])

            for m in methods:
                table[(collection, m)] = summarize(per_method[m], n)

    print()
    print("=" * 86)
    print("HIBRIT ARAMA DENEYI (yeni indeks yok, mevcut vektorler kullaniliyor)")
    print("Recall@5 / Recall@10 / MRR@5, sorular:", n)
    print("=" * 86)
    print(f"{'koleksiyon':24s}{'yontem':12s}{'R@5':>9s}{'R@10':>9s}{'MRR@5':>9s}")
    for collection in maps:
        for m in methods:
            r5, r10, mrr = table[(collection, m)]
            print(f"{collection:24s}{m:12s}{100 * r5:8.2f}%{100 * r10:8.2f}%{mrr:9.3f}")
        print("-" * 86)

    print()
    print("Kontrol: dense satiri csv_v2_chunks_200_nov icin R@5 = 67.50% olmali.")
    print("Not: skor_a = a*dense + (1-a)*bm25 (min-max). Alfa ayni 80 soruda denendi,")
    print("     bu yuzden kesin sonuc olarak rrf (sabit parametreli) esas alinmali.")

    out = Path("exports")
    out.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = out / f"experiment_hybrid_{stamp}.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["collection", "method", "query_id", "rank"])
        w.writerows(detail)
    print("Kayit:", path)


if __name__ == "__main__":
    main()