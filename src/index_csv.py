
import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import time
import math
import csv
from pathlib import Path
from datetime import datetime

from runner import load_grouped_csv_documents
from chunker import CHUNK_CONFIGS, chunk_csv_document
from embedder import BGEM3Embedder
from vector_dbs import PGVectorStore, QdrantStore, ChromaStore


def run_csv_indexing():

    total_start = time.perf_counter()

    print("=" * 60)
    print("SMARTESTQA CSV INDEXING")
    print("=" * 60)

    print("1) PostgreSQL kayitlari okunuyor...")

    docs = load_grouped_csv_documents()

    total_records = sum(d["record_count"] for d in docs)

    print("Grup sayisi:", len(docs))
    print("Kayit sayisi:", total_records)

    if not docs or total_records <= 0:
        raise ValueError("Aktif kaynak verisi bulunamadi.")

    expected_sources = {
        r["original_doc_id"]
        for doc in docs
        for r in doc["record_spans"]
    }

    if len(expected_sources) != total_records:
        raise ValueError("Kaynak kimlikleri tutarsiz.")

    print("2) Chunk kontrolleri yapiliyor...")

    prepared = []

    for cfg in CHUNK_CONFIGS:

        collection = "csv_v2_" + cfg["collection_name"]
        chunks = []

        for doc in docs:
            chunks.extend(chunk_csv_document(doc, cfg))

        source_ids = {
            source_id
            for chunk in chunks
            for source_id in chunk["original_doc_ids"]
        }

        if source_ids != expected_sources:
            raise ValueError(f"Eksik kaynak kaydi: {collection}")

        if not chunks:
            raise ValueError(f"Bos koleksiyon: {collection}")

        if len({c["id"] for c in chunks}) != len(chunks):
            raise ValueError(f"Tekrarlanan chunk kimligi: {collection}")

        print(collection, ":", len(chunks), "chunk - OK")

        prepared.append((collection, chunks))

    print("3) BGE-M3 modeli CPU uzerinde yukleniyor...")

    embedder = BGEM3Embedder(use_fp16=False)

    print("Model yuklendi.")

    stores = {
        "PGVector": PGVectorStore(),
        "Qdrant": QdrantStore(),
        "ChromaDB": ChromaStore(),
    }

    total_chunks = 0
    total_vectors = 0

    output_dir = Path("exports")
    output_dir.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    timing_file = output_dir / f"index_times_v2_{timestamp}.csv"

    with timing_file.open(
        "x", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.writer(f)
        writer.writerow([
            "database",
            "collection",
            "chunk_count",
            "embedding_time_s",
            "write_time_s"
        ])

    for index, (collection, chunks) in enumerate(prepared, 1):

        print("=" * 60)
        print(f"[{index}/6] {collection}")
        print("Chunk sayisi:", len(chunks))
        print("Embedding uretiliyor...")

        texts = [c["chunk_text"] for c in chunks]

        vectors, embedding_time = embedder.embed_texts(
            texts,
            batch_size=4
        )

        if len(vectors) != len(chunks):
            raise ValueError("Vektor sayisi uyusmuyor.")

        if any(
            len(v) != 1024 or not all(math.isfinite(x) for x in v)
            for v in vectors
        ):
            raise ValueError("Gecersiz embedding boyutu veya degeri.")

        print("Embedding suresi:", embedding_time, "sn")
        print("Vektor boyutu:", len(vectors[0]))

        for db_name, store in stores.items():

            print(f"{db_name} yaziliyor...")

            write_time = store.upsert_chunks(
                collection,
                chunks,
                vectors
            )

            print(f"{db_name} yazma suresi: {write_time} sn")

            hits, latency = store.search(
                collection,
                vectors[0],
                top_k=5
            )

            if not hits:
                raise ValueError(f"{db_name} arama sonucu bos.")

            if not any(
                h["id"] == chunks[0]["id"]
                and h.get("source_ids") == chunks[0]["source_ids"]
                for h in hits
            ):
                raise ValueError(
                    f"{db_name} ornek vektor veya metadata dogrulanamadi."
                )

            print(f"{db_name} ornek arama ve metadata kontrolu: OK")

            total_vectors += len(vectors)

            with timing_file.open(
                "a", newline="", encoding="utf-8"
            ) as f:
                writer = csv.writer(f)
                writer.writerow([
                    db_name,
                    collection,
                    len(chunks),
                    embedding_time,
                    write_time
                ])

        total_chunks += len(chunks)

    elapsed = time.perf_counter() - total_start

    print("=" * 60)
    print("INDEXLEME TAMAMLANDI")
    print("Sure dosyasi:", timing_file)
    print("Toplam chunk:", total_chunks)
    print("Toplam yazilan vektor:", total_vectors)
    print("Toplam sure:", round(elapsed, 2), "sn")
    print("=" * 60)


if __name__ == "__main__":
    run_csv_indexing()
