import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import csv
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean

import psycopg

from benchmark_record import RECORD_CONFIGS, build_chunks, load_records
from chunker import CHUNK_CONFIGS
from db_config import DB_CONFIG
from gold_chunks import COLLECTIONS, load_gold_questions, load_source_positions

ALT_FILE = Path(__file__).with_name("gt_alternatives.json")
EXPORTS = Path("exports")
LATEST_RUNS = 3
KINDS = ["REQ", "TC", "DEF", "DOC"]


def load_alternatives():
    if not ALT_FILE.exists():
        raise SystemExit(f"Bulunamadi: {ALT_FILE}")
    return json.loads(ALT_FILE.read_text(encoding="utf-8"))


def chunk_docs_merged(name):
    return {
        str(c["id"]): {int(d) for d in c["original_doc_ids"]}
        for c in COLLECTIONS.get_source_chunks(name)
    }


def chunk_docs_record(cfg, records):
    return {
        str(c["id"]): {int(c["doc_id"])}
        for c in build_chunks(records, cfg)
    }


def load_runs(conn):
    return conn.execute(
        """
        SELECT e.exp_id, e.config_id, v.name, e.run_no
        FROM experiment e
        JOIN vector_db v ON v.vdb_id = e.vdb_id
        WHERE e.config_id BETWEEN 1 AND 12
          AND e.run_no > (
              SELECT MAX(x.run_no) - %s
              FROM experiment x
              WHERE x.config_id = e.config_id AND x.vdb_id = e.vdb_id
          )
        ORDER BY e.config_id, v.name, e.run_no
        """,
        (LATEST_RUNS - 1,),
    ).fetchall()


def load_results(conn, exp_id):
    rows = conn.execute(
        "SELECT query_id, rank, retrieved_id, is_relevant FROM result WHERE exp_id = %s ORDER BY query_id, rank",
        (exp_id,),
    ).fetchall()
    out = defaultdict(list)
    for qid, rank, rid, rel in rows:
        out[qid].append((rank, str(rid), bool(rel)))
    return out


def first_rank(items, test):
    for rank, rid, rel in items:
        if test(rid, rel):
            return rank
    return None


def main():
    alt = load_alternatives()

    with psycopg.connect(**DB_CONFIG) as conn:
        conn.execute("SET TRANSACTION READ ONLY")
        positions, _ = load_source_positions(conn)
        questions = load_gold_questions(conn, positions)
        records = load_records(conn)
        runs = load_runs(conn)

        title_to_doc = {p["title"]: d for d, p in positions.items()}

        full_sets = {}
        part_sets = {}
        kinds = {}
        for i, q in enumerate(questions, 1):
            info = alt[str(i)]
            if info["gold"] != q["source_id"]:
                raise SystemExit(f"Soru eslesmesi uyusmuyor: no {i}, dosya {info['gold']}, DB {q['source_id']}")
            ids = [q["source_id"]] + info["alt"]
            full_sets[q["query_id"]] = {title_to_doc[t] for t in ids}
            part_sets[q["query_id"]] = {title_to_doc[t] for t in info["partial"]}
            kinds[q["query_id"]] = q["source_id"].split("-")[0]
        print("Soru eslesmesi dogrulandi: 80/80")

        chunk_docs = {}
        names = {}
        for cfg in CHUNK_CONFIGS:
            name = "csv_v2_" + cfg["collection_name"]
            names[cfg["config_id"]] = name
            chunk_docs[cfg["config_id"]] = chunk_docs_merged(name)
        for cfg in RECORD_CONFIGS:
            names[cfg["config_id"]] = "csv_v2_" + cfg["collection_name"]
            chunk_docs[cfg["config_id"]] = chunk_docs_record(cfg, records)

        acc = defaultdict(lambda: defaultdict(list))
        miss = defaultdict(lambda: defaultdict(int))

        for exp_id, config_id, db, run_no in runs:
            cmap = chunk_docs[config_id]
            res = load_results(conn, exp_id)
            if len(res) != 80:
                raise SystemExit(f"exp {exp_id}: 80 soru bekleniyor, {len(res)} var")
            for qid, items in res.items():
                for _, rid, _ in items:
                    if rid not in cmap:
                        raise SystemExit(f"exp {exp_id}: chunk kimligi koleksiyonda yok: {rid}")
                full = full_sets[qid]
                both = full | part_sets[qid]
                r_strict = first_rank(items, lambda rid, rel: rel)
                r_full = first_rank(items, lambda rid, rel: bool(cmap[rid] & full))
                r_both = first_rank(items, lambda rid, rel: bool(cmap[rid] & both))
                for key, r in (("strict", r_strict), ("full", r_full), ("both", r_both)):
                    acc[config_id][(key, "hit")].append(1 if r else 0)
                    acc[config_id][(key, "rr")].append(1 / r if r else 0.0)
                    acc[config_id][(key, db, "hit")].append(1 if r else 0)
                    acc[config_id][(key, kinds[qid], "hit")].append(1 if r else 0)
                if not r_full:
                    miss[config_id][qid] += 1

        print()
        print("Son 3 kosu x 3 DB ortalamasi (toplam kosu: %d)" % len(runs))
        print()
        head = f"{'config':>3} {'koleksiyon':28s}{'siki R@5':>10s}{'onayli R@5':>12s}{'+kismi R@5':>12s}{'siki MRR':>10s}{'onayli MRR':>12s}"
        print(head)
        print("-" * len(head))
        rows = []
        for cid in sorted(acc):
            a = acc[cid]
            row = {
                "config_id": cid,
                "collection": names[cid],
                "strict_recall": 100 * mean(a[("strict", "hit")]),
                "approved_recall": 100 * mean(a[("full", "hit")]),
                "with_partial_recall": 100 * mean(a[("both", "hit")]),
                "strict_mrr": mean(a[("strict", "rr")]),
                "approved_mrr": mean(a[("full", "rr")]),
            }
            for kind in KINDS:
                row["approved_" + kind] = 100 * mean(a[("full", kind, "hit")]) if a[("full", kind, "hit")] else ""
            for db in ("PGVector", "Qdrant", "ChromaDB"):
                row["approved_" + db] = 100 * mean(a[("full", db, "hit")]) if a[("full", db, "hit")] else ""
            rows.append(row)
            print(
                f"{cid:>3} {names[cid]:28s}{row['strict_recall']:10.2f}{row['approved_recall']:12.2f}"
                f"{row['with_partial_recall']:12.2f}{row['strict_mrr']:10.4f}{row['approved_mrr']:12.4f}"
            )

        print()
        print("Onayli olcutte kaynak turune gore R@5 (%)")
        for r in rows:
            parts = "  ".join(f"{k} {r['approved_' + k]:6.2f}" for k in KINDS if r["approved_" + k] != "")
            print(f"  {r['collection']:28s}{parts}")

        print()
        print("Onayli olcutte hala bulunamayan sorular (tum kosularda)")
        qid_to_no = {q["query_id"]: i for i, q in enumerate(questions, 1)}
        qid_to_src = {q["query_id"]: q["source_id"] for q in questions}
        for cid in sorted(miss):
            total_runs = sum(1 for r in runs if r[1] == cid)
            always = sorted(
                (qid_to_no[q] for q, n in miss[cid].items() if n == total_runs)
            )
            if always:
                detail = ", ".join(f"Q{n:03d}({qid_to_src[questions[n - 1]['query_id']]})" for n in always)
                print(f"  {names[cid]:28s}{len(always):3d} soru: {detail}")
            else:
                print(f"  {names[cid]:28s}  0 soru")

    EXPORTS.mkdir(exist_ok=True)
    path = EXPORTS / f"rescore_alt_gold_{datetime.now():%Y%m%d_%H%M%S}.csv"
    cols = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    print()
    print("CSV:", path)


if __name__ == "__main__":
    main()
