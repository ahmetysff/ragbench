import time
import psycopg
from typing import List, Dict

from chunker import chunk_document
from embedder import BGEM3Embedder
from vector_dbs import PGVectorStore, QdrantStore, ChromaStore, DB_CONFIG
from metrics import precision_at_k, recall_at_k, reciprocal_rank

# SmartestQA gerçek verilerinden çıkarılan örnek test soruları
# (anahtar_kelime ile doğru doc_id'ler otomatik eşleştirilir)
TEST_QUERIES = [
    {"query": "En büyük tablo hangisidir ve boyutu kaç MB?", "match_keyword": "logs"},
    {"query": "Koşular günün hangi saatlerinde zirve yapıyor?", "match_keyword": "yogun_saatler"},
    {"query": "Foreign key tanımı olmayan kaç ilişki kolonu var?", "match_keyword": "veri_kalitesi"},
    {"query": "Veritabanı sürümü ve shared_buffers ayarı nedir?", "match_keyword": "surum_ayarlar"},
    {"query": "Hangi indeksler tanımlanmış?", "match_keyword": "indexler"},
]


def load_documents(limit: int = 100) -> List[Dict]:
    """PostgreSQL source_document tablosundan gerçek kayıtları çeker."""
    with psycopg.connect(**DB_CONFIG) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT doc_id, version, title, body
                FROM source_document
                ORDER BY doc_id ASC
                LIMIT %s;
                """,
                (limit,),
            )
            rows = cur.fetchall()
    return [
        {"doc_id": r[0], "version": r[1], "title": r[2], "body": r[3]}
        for r in rows
    ]


def run_benchmark():
    print("1) Veritabanından gerçek dökümanlar çekiliyor...")
    docs = load_documents(limit=150)
    print(f"   {len(docs)} döküman yüklendi.")

    print("2) Dökümanlar parçalanıyor (chunk_size=200, overlap=0)...")
    all_chunks = []
    for doc in docs:
        chunks = chunk_document(
            doc_id=doc["doc_id"],
            doc_version=doc["version"],
            body=doc["body"],
            config_id=1,
            chunk_size=200,
            overlap=0,
        )
        all_chunks.extend(chunks)
    print(f"   Toplam {len(all_chunks)} parça (chunk) üretildi.")

    print("3) BAAI/bge-m3 ile vektörler üretiliyor...")
    embedder = BGEM3Embedder()
    texts = [c["chunk_text"] for c in all_chunks]
    vectors, emb_time = embedder.embed_texts(texts, batch_size=16)
    print(f"   {len(vectors)} vektör {emb_time} saniyede üretildi.")

    # Test sorularının doğru doc_id (gold) kümesini belirle
    for tq in TEST_QUERIES:
        kw = tq["match_keyword"].lower()
        tq["gold_ids"] = {
            d["doc_id"] for d in docs
            if kw in d["title"].lower() or kw in d["body"].lower()
        }

    stores = {
        "PGVector": PGVectorStore(),
        "Qdrant": QdrantStore(),
        "ChromaDB": ChromaStore(),
    }

    print("\n4) Veritabanlarına yazma ve arama testleri başlıyor...\n")
    collection = "chunks_200_nov"
    k = 5

    print(f"{'Veritabanı':<12} | {'Yazma(sn)':<10} | {'Ort.Arama(ms)':<14} | {'P@5':<8} | {'R@5':<8} | {'MRR':<8}")
    print("-" * 74)

    for db_name, store in stores.items():
        write_s = store.upsert_chunks(collection, all_chunks, vectors)

        latencies = []
        p_scores, r_scores, mrr_scores = [], [], []

        for tq in TEST_QUERIES:
            if not tq["gold_ids"]:
                continue
            q_vec, _ = embedder.embed_query(tq["query"])
            hits, latency_ms = store.search(collection, q_vec, top_k=k)
            retrieved_ids = [h["doc_id"] for h in hits]

            latencies.append(latency_ms)
            p_scores.append(precision_at_k(retrieved_ids, tq["gold_ids"], k))
            r_scores.append(recall_at_k(retrieved_ids, tq["gold_ids"], k))
            mrr_scores.append(reciprocal_rank(retrieved_ids, tq["gold_ids"]))

        avg_lat = round(sum(latencies) / len(latencies), 2) if latencies else 0
        avg_p = round(sum(p_scores) / len(p_scores), 4) if p_scores else 0
        avg_r = round(sum(r_scores) / len(r_scores), 4) if r_scores else 0
        avg_mrr = round(sum(mrr_scores) / len(mrr_scores), 4) if mrr_scores else 0

        print(f"{db_name:<12} | {write_s:<10} | {avg_lat:<14} | {avg_p:<8} | {avg_r:<8} | {avg_mrr:<8}")


if __name__ == "__main__":
    run_benchmark()