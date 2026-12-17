
import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import json
import csv
import copy
import uuid
import random
import logging

from pathlib import Path
from datetime import datetime
from statistics import mean

import psycopg
from psycopg import sql

from runner import load_grouped_csv_documents
from embedder import BGEM3Embedder
from chunker import CHUNK_CONFIGS, chunk_csv_document
from gold_chunks import prepare_gold_maps
from sync_plan import build_document
from sync_vectors import sync_vectors, verify
from vector_dbs import QdrantStore, ChromaStore
from db_config import DB_CONFIG

logging.getLogger(
    "chromadb.telemetry.product.posthog"
).setLevel(logging.CRITICAL)

BASE = "csv_v2_chunks_200_nov"

SELECTION = Path(
    "exports/fr06_selection_20261217_160318.json"
)

REPEATS = 3
K = 5

DATABASES = [
    "PGVector",
    "Qdrant",
    "ChromaDB"
]


def save_csv(path, rows):

    if not rows:
        raise RuntimeError("Bos sonuc.")

    with path.open(
        "x",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


def create_snapshot(docs, selected_ids, stale):

    output = []

    changed = set()

    for original in docs:

        doc = copy.deepcopy(original)

        records = doc["records"]

        affected = any(
            r["doc_id"] in selected_ids
            for r in records
        )

        if stale:

            for record in records:

                if record["doc_id"] in selected_ids:

                    record["body"] = (
                        "Details pending. "
                        "Information has not been provided yet."
                    )

                    changed.add(record["doc_id"])

        group = {
            "doc_id": doc["doc_id"],
            "title": doc["title"],
            "version": (
                original["version"]
                if stale or not affected
                else original["version"] + 1
            ),
            "records": records
        }

        output.append(build_document(group))

    if stale and changed != selected_ids:
        raise RuntimeError("Secilen kaynaklar eksik.")

    return output


def create_gold(snapshot, chunks, questions):

    positions = {}

    for doc in snapshot:

        for record in doc["record_spans"]:

            positions[record["original_doc_id"]] = (
                doc,
                record
            )

    gold = {}

    for q in questions:

        qid = q["query_id"]

        doc, record = positions[q["gold_doc_id"]]

        start = record["start"]
        end = record["end"]

        text = doc["body"][start:end]

        prefix = "[" + record["source_id"] + "] "

        if not text.startswith(prefix):
            raise RuntimeError("Kaynak basligi hatali.")

        content = text[len(prefix):]

        answer = q["gold_text"]

        if answer not in content:
            gold[qid] = set()
            continue

        if content.count(answer) != 1:
            raise RuntimeError("Belirsiz cevap konumu.")

        answer_start = (
            start + len(prefix) + content.index(answer)
        )

        answer_end = answer_start + len(answer)

        candidates = []

        for chunk in chunks:

            if chunk["doc_id"] != doc["doc_id"]:
                continue

            if q["gold_doc_id"] not in chunk["original_doc_ids"]:
                continue

            overlap = max(
                0,
                min(answer_end, chunk["end_char"])
                - max(answer_start, chunk["start_char"])
            )

            if overlap > 0:
                candidates.append(
                    (chunk["id"], overlap)
                )

        if not candidates:
            raise RuntimeError("Cevap parcasi bulunamadi.")

        best = max(length for _, length in candidates)

        gold[qid] = {
            i for i, length in candidates
            if length == best
        }

    return gold


def search(conn, qdrant, chroma, name, db, vector):

    if db == "PGVector":

        vec = "[" + ",".join(
            str(float(v)) for v in vector
        ) + "]"

        rows = conn.execute(
            sql.SQL("""
                SELECT id
                FROM {}
                ORDER BY embedding <=> %s::vector
                LIMIT 5
            """).format(
                sql.Identifier("pg_temp", name)
            ),
            (vec,)
        ).fetchall()

        return [str(r[0]) for r in rows]

    if db == "Qdrant":

        hits, _ = qdrant.search(
            name,
            vector,
            top_k=K
        )

        return [str(h["id"]) for h in hits]

    if db == "ChromaDB":

        result = chroma.client.get_collection(
            name=name
        ).query(
            query_embeddings=[vector],
            n_results=K
        )

        return [
            str(i) for i in result["ids"][0]
        ]

    raise ValueError("Bilinmeyen DB.")


def main():

    print("=" * 70)
    print("FR-06 ESKI VE GUNCEL INDEKS KARSILASTIRMASI")
    print("=" * 70)

    selection = json.loads(
        SELECTION.read_text(encoding="utf-8")
    )

    if selection["collection"] != BASE:
        raise RuntimeError("Konfigurasyon uyusmuyor.")

    selected_ids = {
        item["gold_doc_id"]
        for item in selection["selected"]
    }

    selected_questions = {
        item["query_id"]
        for item in selection["selected"]
    }

    if len(selected_ids) != 8 or len(selected_questions) != 8:
        raise RuntimeError("Secim sayisi hatali.")

    cfg = next(
        c for c in CHUNK_CONFIGS
        if c["collection_name"] == "chunks_200_nov"
    )

    docs = load_grouped_csv_documents()

    questions, original_maps = prepare_gold_maps()

    if len(questions) != 80:
        raise RuntimeError("80 soru bekleniyor.")

    if {
        q["query_id"] for q in questions
        if q["gold_doc_id"] in selected_ids
    } != selected_questions:
        raise RuntimeError("Soru-kaynak eslesmesi degisti.")

    print("Toplam soru:", len(questions))
    print("Secilen kaynak:", len(selected_ids))

    snapshots = {}

    for state in ("STALE", "CURRENT"):

        snapshot = create_snapshot(
            docs,
            selected_ids,
            state == "STALE"
        )

        chunks = []

        for doc in snapshot:
            chunks.extend(
                chunk_csv_document(doc, cfg)
            )

        gold = create_gold(
            snapshot,
            chunks,
            questions
        )

        missing = {
            qid for qid, ids in gold.items()
            if not ids
        }

        if state == "STALE":

            if missing != selected_questions:
                raise RuntimeError(
                    "Eski surum cevap kapsami beklenenden farkli."
                )

        else:

            if missing:
                raise RuntimeError(
                    "Guncel surumde eksik cevap."
                )

            for qid, ids in gold.items():

                original = set(
                    original_maps[BASE][qid]["correct_chunk_ids"]
                )

                if ids != original:
                    raise RuntimeError(
                        f"Ground Truth uyusmazligi: {qid}"
                    )

        snapshots[state] = (
            snapshot, chunks, gold
        )

        print(
            f"{state}: {len(chunks)} chunk, "
            f"{len(missing)} eksik guncel cevap"
        )

    print()
    print("BGE-M3 modeli CPU uzerinde yukleniyor...")

    model = BGEM3Embedder(use_fp16=False)

    vectors, elapsed = model.embed_texts(
        [q["question"] for q in questions],
        batch_size=4
    )

    if len(vectors) != 80:
        raise RuntimeError("Soru embedding sayisi hatali.")

    print("Soru embedding suresi:", elapsed, "sn")

    name = "csv_fr06_" + uuid.uuid4().hex[:12]

    qdrant = QdrantStore()

    chroma = ChromaStore(
        persist_dir="exports/fr06_test_chroma"
    )

    q_created = False
    ch_created = False

    rows = []

    with psycopg.connect(**DB_CONFIG) as conn:

        before = conn.execute("""
            SELECT status, COUNT(*)
            FROM public.csv_vector_sync
            GROUP BY status
            ORDER BY status
        """).fetchall()

        try:

            conn.execute(
                sql.SQL("""
                    CREATE TEMP TABLE {} (
                        LIKE public.csv_v2_chunks_200_nov
                        INCLUDING ALL
                    ) ON COMMIT DROP
                """).format(
                    sql.Identifier(name)
                )
            )

            conn.execute(
                "SET LOCAL hnsw.ef_search = 64"
            )

            conn.execute(
                "SET LOCAL enable_seqscan = off"
            )

            if qdrant.client.collection_exists(name):
                raise RuntimeError("Qdrant test adi mevcut.")

            if name in chroma.client.list_collections():
                raise RuntimeError("Chroma test adi mevcut.")

            qdrant.ensure_collection(name)
            q_created = True

            chroma._get_collection(name)
            ch_created = True

            for state in ("STALE", "CURRENT"):

                print()
                print("=" * 70)
                print("DENEY:", state)
                print("=" * 70)

                snapshot, chunks, gold = snapshots[state]

                for doc in snapshot:

                    group_chunks = [
                        c for c in chunks
                        if c["doc_id"] == doc["doc_id"]
                    ]

                    print(
                        "Senkronizasyon:",
                        doc["title"]
                    )

                    stats = sync_vectors(
                        conn,
                        qdrant,
                        chroma,
                        name,
                        doc["doc_id"],
                        group_chunks,
                        model
                    )

                    print("  Embedding:", stats["embedding"])
                    print("  Silinen:", stats["deleted"])

                print("Uc DB dogrulaniyor...")

                verify(
                    conn,
                    qdrant,
                    chroma,
                    name,
                    chunks
                )

                for repeat in range(REPEATS):

                    order = list(range(80))

                    random.Random(
                        20261217 + repeat
                    ).shuffle(order)

                    db_order = (
                        DATABASES[repeat:]
                        + DATABASES[:repeat]
                    )

                    for db in db_order:

                        print(
                            f"{state} | Tekrar {repeat + 1}/3 "
                            f"| {db}",
                            flush=True
                        )

                        for i in order[:5]:
                            search(
                                conn, qdrant, chroma,
                                name, db, vectors[i]
                            )

                        for i in order:

                            q = questions[i]
                            qid = q["query_id"]

                            hits = search(
                                conn, qdrant, chroma,
                                name, db, vectors[i]
                            )

                            if len(hits) != K:
                                raise RuntimeError(
                                    f"{db}: eksik arama sonucu."
                                )

                            if len(set(hits)) != K:
                                raise RuntimeError(
                                    "Tekrarlanan sonuc."
                                )

                            ranks = [
                                rank
                                for rank, vector_id in enumerate(
                                    hits, start=1
                                )
                                if vector_id in gold[qid]
                            ]

                            rows.append({
                                "state": state,
                                "database": db,
                                "repeat": repeat + 1,
                                "query_id": qid,
                                "affected": (
                                    qid in selected_questions
                                ),
                                "answer_available": bool(gold[qid]),
                                "recall_at_5": int(bool(ranks)),
                                "precision_at_5": len(ranks) / K,
                                "mrr_at_5": (
                                    1 / min(ranks)
                                    if ranks else 0.0
                                ),
                                "retrieved_ids": json.dumps(hits)
                            })

        finally:

            conn.rollback()

            try:
                if q_created:
                    qdrant.client.delete_collection(
                        collection_name=name
                    )
            finally:
                if ch_created:
                    chroma.client.delete_collection(
                        name=name
                    )

        after = conn.execute("""
            SELECT status, COUNT(*)
            FROM public.csv_vector_sync
            GROUP BY status
            ORDER BY status
        """).fetchall()

        if before != after:
            raise RuntimeError("Gercek sync durumlari degisti.")

    if len(rows) != 1440:
        raise RuntimeError("Eksik deney sonucu.")

    summary = []

    print()
    print("=" * 78)
    print("FR-06 DENEY SONUCLARI")
    print("=" * 78)

    for group in ("ALL", "AFFECTED", "OTHER"):

        print()
        print("Soru grubu:", group)

        for db in DATABASES:

            metrics = {}

            for state in ("STALE", "CURRENT"):

                subset = [
                    r for r in rows
                    if r["database"] == db
                    and r["state"] == state
                    and (
                        group == "ALL"
                        or (
                            group == "AFFECTED"
                            and r["affected"]
                        )
                        or (
                            group == "OTHER"
                            and not r["affected"]
                        )
                    )
                ]

                metrics[state] = {
                    key: mean(
                        r[key] for r in subset
                    )
                    for key in (
                        "recall_at_5",
                        "precision_at_5",
                        "mrr_at_5"
                    )
                }

            stale = metrics["STALE"]
            current = metrics["CURRENT"]

            difference = (
                current["recall_at_5"]
                - stale["recall_at_5"]
            ) * 100

            print(
                f"{db:<11} "
                f"Eski: {stale['recall_at_5'] * 100:6.2f}% "
                f"Guncel: {current['recall_at_5'] * 100:6.2f}% "
                f"Fark: {difference:+.2f} puan"
            )

            summary.append({
                "database": db,
                "group": group,
                "stale_recall": stale["recall_at_5"],
                "current_recall": current["recall_at_5"],
                "recall_delta_pp": difference,
                "stale_precision": stale["precision_at_5"],
                "current_precision": current["precision_at_5"],
                "stale_mrr": stale["mrr_at_5"],
                "current_mrr": current["mrr_at_5"]
            })

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    folder = Path("exports") / f"fr06_{stamp}"
    folder.mkdir(exist_ok=False)

    save_csv(folder / "raw.csv", rows)
    save_csv(folder / "summary.csv", summary)

    with (folder / "experiment.json").open(
        "x", encoding="utf-8"
    ) as file:

        json.dump({
            "requirement": "FR-06",
            "historical_data": False,
            "simulation": "missing_current_answer",
            "collection": BASE,
            "repeats": REPEATS,
            "questions": 80,
            "affected_questions": sorted(selected_questions),
            "selection": selection,
            "searches": len(rows),
            "retrieved_results": len(rows) * K,
            "production_sync_unchanged": True
        }, file, indent=2)

    print()
    print("=" * 70)
    print("FR-06 DENEYI TAMAMLANDI")
    print("=" * 70)
    print("Toplam deney: 18")
    print("Toplam arama:", len(rows))
    print("Toplam sonuc:", len(rows) * K)
    print("Etkilenen soru: 8")
    print("Diger soru: 72")
    print("Gercek sync durumu:", after)
    print("Gecici test koleksiyonlari kaldirildi.")
    print("Sonuc klasoru:", folder)
    print("=" * 70)


if __name__ == "__main__":
    main()
