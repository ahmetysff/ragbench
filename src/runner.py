import csv
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import psycopg

from chunker import CHUNK_CONFIGS, chunk_document
from embedder import BGEM3Embedder
from metrics import precision_at_k, recall_at_k, reciprocal_rank
from vector_dbs import ChromaStore, DB_CONFIG, PGVectorStore, QdrantStore

# SmartestQA gerçek verilerinden çıkarılan test soruları
TEST_QUERIES = [
    {"query": "En büyük tablo hangisidir ve boyutu kaç MB?", "match_keyword": "logs"},
    {"query": "Koşular günün hangi saatlerinde zirve yapıyor?", "match_keyword": "yogun_saatler"},
    {"query": "Foreign key tanımı olmayan kaç ilişki kolonu var?", "match_keyword": "veri_kalitesi"},
    {"query": "Veritabanı sürümü ve shared_buffers ayarı nedir?", "match_keyword": "surum_ayarlar"},
    {"query": "Hangi indeksler tanımlanmış?", "match_keyword": "indexler"},
]

RESULTS_CSV = Path("benchmark_results.csv")


def load_grouped_documents() -> List[Dict]:
    """
    PostgreSQL source_document tablosundaki 830 satırı çeker ve
    her Excel sayfasını (title bazında) tek bir anlamlı döküman olarak birleştirir.
    """
    with psycopg.connect(**DB_CONFIG) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT doc_id, version, title, body
                FROM source_document
                ORDER BY doc_id ASC;
                """
            )
            rows = cur.fetchall()

    grouped = defaultdict(list)
    for doc_id, version, title, body in rows:
        sheet_name = title.split(" - Satır")[0].strip()
        grouped[sheet_name].append(body.strip())

    docs = []
    for idx, (title, bodies) in enumerate(sorted(grouped.items()), start=1):
        full_body = f"Sayfa: {title}\n\n" + "\n".join(bodies)
        docs.append(
            {
                "doc_id": idx,
                "version": 1,
                "title": title,
                "body": full_body,
            }
        )
    return docs

def load_grouped_csv_documents() -> List[Dict]:
    """
    CSV kayıtlarını kaynak türüne göre gruplar.
    Gerçek grup kimliklerini PostgreSQL'den alır.
    """

    with psycopg.connect(**DB_CONFIG) as conn:
        with conn.cursor() as cur:

            cur.execute(
                """
                SELECT doc_id, source_table, version
                FROM csv_document_group
                ORDER BY doc_id;
                """
            )

            group_info = {
                source_table: {
                    "doc_id": doc_id,
                    "version": version
                }
                for doc_id, source_table, version in cur.fetchall()
            }

            cur.execute(
                """
                SELECT doc_id, version, title, body, source_table
                FROM source_document
                WHERE source_file = %s
                  AND is_deleted = FALSE
                ORDER BY doc_id ASC;
                """,
                ("ogrenci_metinler_temiz.csv",)
            )

            rows = cur.fetchall()

    grouped = defaultdict(list)

    for doc_id, version, title, body, source_table in rows:
        grouped[source_table].append({
            "doc_id": doc_id,
            "version": version,
            "title": title,
            "body": body.strip()
        })

    docs = []

    for source_table, records in sorted(grouped.items()):

        full_body = ""
        record_spans = []

        for record in records:

            if full_body:
                full_body += "\n"

            start = len(full_body)

            full_body += (
                f"[{record['title']}] {record['body']}"
            )

            end = len(full_body)

            record_spans.append({
                "source_id": record["title"],
                "original_doc_id": record["doc_id"],
                "start": start,
                "end": end
            })

        docs.append({
            "doc_id": group_info[source_table]["doc_id"],
            "version": group_info[source_table]["version"],
            "title": source_table,
            "body": full_body,
            "records": records,
            "record_spans": record_spans,
            "record_count": len(records)
        })

    return docs

def run_full_benchmark():
    print("1) Veritabanındaki 830 satır sayfa bazında birleştiriliyor...")
    docs = load_grouped_documents()
    print(f"   Toplam {len(docs)} sayfa-dökümanı oluşturuldu.")

    # Test sorularının doğru doc_id (gold) kümesini belirle
    for tq in TEST_QUERIES:
        kw = tq["match_keyword"].lower()
        tq["gold_ids"] = {
            d["doc_id"]
            for d in docs
            if kw in d["title"].lower() or kw in d["body"].lower()
        }

    print("2) BAAI/bge-m3 modeli ve test sorusu vektörleri hazırlanıyor...")
    embedder = BGEM3Embedder()
    query_vectors = {}
    for tq in TEST_QUERIES:
        q_vec, _ = embedder.embed_query(tq["query"])
        query_vectors[tq["query"]] = q_vec

    stores = {
        "PGVector": PGVectorStore(),
        "Qdrant": QdrantStore(),
        "ChromaDB": ChromaStore(),
    }

    all_results = []
    k = 5

    for cfg in CHUNK_CONFIGS:
        cfg_id = cfg["config_id"]
        chunk_size = cfg["chunk_size"]
        overlap = cfg["overlap"]
        collection = cfg["collection_name"]
        label = f"{chunk_size}t_ov{overlap}"

        print(f"\n--- Config {cfg_id}/6: {collection} (size={chunk_size}, overlap={overlap}) ---")

        all_chunks = []
        for doc in docs:
            chunks = chunk_document(
                doc_id=doc["doc_id"],
                doc_version=doc["version"],
                body=doc["body"],
                config_id=cfg_id,
                chunk_size=chunk_size,
                overlap=overlap,
            )
            all_chunks.extend(chunks)
        print(f"   Toplam {len(all_chunks)} parça (chunk) üretildi.")

        texts = [c["chunk_text"] for c in all_chunks]
        vectors, emb_time = embedder.embed_texts(texts, batch_size=32)
        print(f"   {len(vectors)} vektör {emb_time} sn'de üretildi.")

        for db_name, store in stores.items():
            write_s = store.upsert_chunks(collection, all_chunks, vectors)

            latencies, p_scores, r_scores, mrr_scores = [], [], [], []
            for tq in TEST_QUERIES:
                if not tq["gold_ids"]:
                    continue
                q_vec = query_vectors[tq["query"]]
                hits, latency_ms = store.search(collection, q_vec, top_k=k)
                retrieved_ids = [h["doc_id"] for h in hits]

                latencies.append(latency_ms)
                p_scores.append(precision_at_k(retrieved_ids, tq["gold_ids"], k))
                r_scores.append(recall_at_k(retrieved_ids, tq["gold_ids"], k))
                mrr_scores.append(reciprocal_rank(retrieved_ids, tq["gold_ids"]))

            row = {
                "Config": label,
                "Collection": collection,
                "Chunk Size": chunk_size,
                "Overlap": overlap,
                "Chunk Count": len(all_chunks),
                "Veritabanı": db_name,
                "Yazma (sn)": write_s,
                "Ort. Arama (ms)": round(sum(latencies) / len(latencies), 2) if latencies else 0,
                "P@5": round(sum(p_scores) / len(p_scores), 4) if p_scores else 0,
                "R@5": round(sum(r_scores) / len(r_scores), 4) if r_scores else 0,
                "MRR": round(sum(mrr_scores) / len(mrr_scores), 4) if mrr_scores else 0,
                "Embed (sn)": emb_time,
            }
            all_results.append(row)
            print(
                f"   [{db_name:<8}] Yazma: {row['Yazma (sn)']:<7} sn | "
                f"Arama: {row['Ort. Arama (ms)']:<6} ms | "
                f"P@5: {row['P@5']} | R@5: {row['R@5']} | MRR: {row['MRR']}"
            )

    if all_results:
        with open(RESULTS_CSV, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_results[0].keys()))
            writer.writeheader()
            writer.writerows(all_results)
        print(f"\nTüm sonuçlar '{RESULTS_CSV}' dosyasına kaydedildi.")


if __name__ == "__main__":
    run_full_benchmark()