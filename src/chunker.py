import hashlib
import uuid
from typing import List, Dict
from transformers import AutoTokenizer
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

_TOKENIZER = None


def get_tokenizer(model_name: str = "BAAI/bge-m3"):
    """BAAI/bge-m3 tokenizer'ını tek seferlik belleğe yükler."""
    global _TOKENIZER
    if _TOKENIZER is None:
        _TOKENIZER = AutoTokenizer.from_pretrained(model_name)
    return _TOKENIZER


def count_tokens(text: str) -> int:
    """Metnin gerçek BGE-M3 token sayısını döner."""
    tokenizer = get_tokenizer()
    return len(tokenizer.encode(text, add_special_tokens=False))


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
    Verilen döküman metnini gerçek token sayısına göre parçalar.
    """
    if not body or not body.strip():
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        length_function=count_tokens,
        separators=["\n\n", "\n", " | ", ". ", " ", ""],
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
            "token_count": count_tokens(text),
            "content_hash": compute_content_hash(text),
        })

    return results


if __name__ == "__main__":
    sample_text = (
        "Kaynak Sayfa: 07_tablo_hacim_kullanim | tablo: logs | satir: 643436 | "
        "boyut: 208 MB | aciklama: Uygulama loglari surekli eklenip siliniyor."
    ) * 15

    output = chunk_document(doc_id=1, doc_version=1, body=sample_text, config_id=1, chunk_size=200, overlap=0)
    print(f"Toplam parça sayısı: {len(output)}")
    print(f"İlk parça token sayısı: {output[0]['token_count']}")
    print("İlk parça örneği:", output[0]["chunk_text"][:120], "...")