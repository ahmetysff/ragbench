import hashlib
import uuid
from typing import List, Dict
from langchain_text_splitters import RecursiveCharacterTextSplitter


# Veritabanındaki chunk_config tablosu ile birebir eşleşen 6 ayar
CHUNK_CONFIGS = [
    {"config_id": 1, "chunk_size": 200, "overlap": 0, "strategy": "non_overlapping", "collection_name": "chunks_200_nov"},
    {"config_id": 2, "chunk_size": 200, "overlap": 20, "strategy": "overlapping", "collection_name": "chunks_200_ov"},
    {"config_id": 3, "chunk_size": 500, "overlap": 0, "strategy": "non_overlapping", "collection_name": "chunks_500_nov"},
    {"config_id": 4, "chunk_size": 500, "overlap": 50, "strategy": "overlapping", "collection_name": "chunks_500_ov"},
    {"config_id": 5, "chunk_size": 1000, "overlap": 0, "strategy": "non_overlapping", "collection_name": "chunks_1000_nov"},
    {"config_id": 6, "chunk_size": 1000, "overlap": 100, "strategy": "overlapping", "collection_name": "chunks_1000_ov"},
]


def compute_content_hash(text: str) -> str:
    """Metin içeriğinin SHA-256 özetini (64 karakter hex) üretir."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def generate_chunk_id(doc_id: int, config_id: int, chunk_index: int) -> str:
    """Aynı döküman parçası için her zaman aynı UUID'yi üretir (idempotent)."""
    key = f"ragbench:{doc_id}:{config_id}:{chunk_index}"
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, key))


def chunk_document(
    doc_id: int,
    doc_version: int,
    body: str,
    config_id: int,
    chunk_size: int,
    overlap: int,
) -> List[Dict]:
    """
    Verilen döküman metnini belirtilen ayarlara göre parçalar.
    """
    if not body or not body.strip():
        return []

    # Not: Başlangıçta karakter bazlı değil yaklaşık token (kelime) oranıyla
    # hızlı test için length_function olarak len kullanılır.
    # İstenirse AutoTokenizer ile kesin token sayımı eklenebilir.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = splitter.split_text(body)
    results = []

    for idx, text in enumerate(chunks):
        results.append({
            "id": generate_chunk_id(doc_id, config_id, idx),
            "doc_id": doc_id,
            "doc_version": doc_version,
            "chunk_index": idx,
            "chunk_text": text,
            "token_count": len(text.split()),  # Yaklaşık kelime/token sayısı
            "content_hash": compute_content_hash(text),
        })

    return results


if __name__ == "__main__":
    sample_text = (
        "RagBench projesi farklı parçalama stratejilerini ve vektör veritabanlarını "
        "karşılaştırmak için tasarlanmıştır. PostgreSQL 16 ile PGVector, Qdrant ve "
        "ChromaDB üzerinde HNSW indeksleri kullanılarak hız ve doğruluk ölçümleri yapılır."
    ) * 5

    output = chunk_document(doc_id=1, doc_version=1, body=sample_text, config_id=1, chunk_size=200, overlap=0)
    print(f"Toplam parça sayısı: {len(output)}")
    print("İlk parça örneği:", output[0])