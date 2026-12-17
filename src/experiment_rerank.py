import os
import sys
import time
from datetime import datetime
from pathlib import Path

from FlagEmbedding import FlagReranker

import psycopg

from db_config import DB_CONFIG
from experiment_hybrid import BM25, first_correct_rank, minmax, order_by, to_vec
from gold_chunks import prepare_gold_maps
from runner import BGEM3Embedder

ALPHA = 0.5
POOL = 15
TARGETS = ["csv_v2_chunks_200_nov", "csv_v2_chunks_200_ov"]


def main():
    targets = TARGETS
    if len(sys.argv) > 1:
        targets = ["csv_v2_chunks_" + a for a in sys.argv[1].split(",")]

    os.environ.pop("HF_HUB_OFFLINE", None)
    print("Reranker modeli yukleniyor")
    reranker = FlagReranker("BAAI/bge-reranker-v2-m3", use_fp16=False)

    questions, maps = prepare_gold_maps()
    n = len(questions)

    model = BGEM3Embedder(use_fp16=False)
    vectors, _ = model.embed_texts([q["question"] for q in questions], batch_size=4)

    summary = []

    with psycopg.connect(**DB_CONFIG) as conn:
        conn.execute("SET enable_indexscan = off")
        conn.execute("SET enable_bitmapscan = off")

        for collection in targets:
            rows = conn.execute(
                f"SELECT id, chunk_text FROM {collection} ORDER BY id"
            ).fetchall()
            ids = [str(r[0]) for r in rows]
            texts = [r[1] for r in rows]
            index = {cid: i for i, cid in enumerate(ids)}
            bm25 = BM25(texts)

            base_ranks = []
            new_ranks = []
            pool_hits = 0
            times = []
            started = time.perf_counter()

            for qi, (q, vec) in enumerate(zip(questions, vectors), start=1):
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
                fused = [ALPHA * nd[i] + (1 - ALPHA) * ns[i] for i in range(len(ids))]
                order = order_by(fused)
                correct = set(maps[collection][q["query_id"]]["correct_chunk_ids"])

                base_ranks.append(first_correct_rank(order, ids, correct))

                pool = order[:POOL]
                rest = order[POOL:]
                if any(ids[i] in correct for i in pool):
                    pool_hits += 1

                t0 = time.perf_counter()
                scores = reranker.compute_score(
                    [[q["question"], texts[i]] for i in pool],
                    batch_size=16,
                    max_length=512,
                    normalize=True,
                )
                times.append((time.perf_counter() - t0) * 1000)

                if not isinstance(scores, list):
                    scores = [scores]
                reordered = [i for _, i in sorted(zip(scores, pool), key=lambda x: -x[0])]
                new_ranks.append(first_correct_rank(reordered + rest, ids, correct))

                if qi % 20 == 0:
                    print(f"  {collection}: {qi}/{n} soru, gecen {time.perf_counter() - started:.0f} sn")

            def r5(rs):
                return sum(1 for v in rs if v and v <= 5) / n

            def mrr(rs):
                return sum(1.0 / v for v in rs if v and v <= 5) / n

            summary.append((
                collection,
                r5(base_ranks),
                r5(new_ranks),
                mrr(base_ranks),
                mrr(new_ranks),
                pool_hits / n,
                sum(times) / len(times),
                sorted(times)[int(0.95 * (len(times) - 1))],
            ))

    print()
    print("=" * 100)
    print(f"RERANKER DENEYI: hibrit (alfa={ALPHA}) ilk {POOL} aday, bge-reranker-v2-m3 ile yeniden siralama")
    print("=" * 100)
    print(f"{'koleksiyon':24s}{'hibrit R@5':>12s}{'+rerank R@5':>13s}{'hibrit MRR':>12s}{'+rerank MRR':>13s}{'aday R@'+str(POOL):>11s}{'ort ms':>9s}{'p95 ms':>9s}")
    for c, b5, a5, bm, am, pool, avg, p95 in summary:
        print(f"{c:24s}{100 * b5:11.2f}%{100 * a5:12.2f}%{bm:12.3f}{am:13.3f}{100 * pool:10.1f}%{avg:9.0f}{p95:9.0f}")

    print()
   

    out = Path("exports")
    out.mkdir(exist_ok=True)
    path = out / f"experiment_rerank_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    with open(path, "w", encoding="utf-8") as f:
        for row in summary:
            f.write("\t".join(str(x) for x in row) + "\n")
    print("Kayit:", path)


if __name__ == "__main__":
    main()