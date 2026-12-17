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


def chunk_csv_document(doc: Dict, cfg: Dict) -> List[Dict]:
    """CSV_EXACT_OVERLAP_V1 - BGE-M3 token sliding window."""

    body = doc["body"]
    size = cfg["chunk_size"]
    ov = cfg["overlap"]

    if not body or not body.strip():
        return []

    if size <= 0 or ov < 0 or ov >= size:
        raise ValueError("Invalid chunk configuration.")

    tok = get_tokenizer()

    enc = tok(
        body,
        add_special_tokens=False,
        return_offsets_mapping=True,
        verbose=False
    )

    ids = enc["input_ids"]
    offsets = enc["offset_mapping"]

    n = len(ids)
    chunks = []
    start = 0

    while start < n:

        a = offsets[start][0] if start else 0

        for stop in range(
            min(n, start + size),
            start + ov,
            -1
        ):

            b = (
                len(body)
                if stop == n
                else offsets[stop - 1][1]
            )

            if stop < n:

                j = stop - ov
                pos = offsets[j][0]

                if pos < offsets[j - 1][1]:
                    continue

                if b > offsets[stop][0]:
                    continue

                if body[b:offsets[stop][0]].strip():
                    continue

                if ov:
                    common = tok.encode(
                        body[pos:b],
                        add_special_tokens=False
                    )

                    if common != ids[j:stop]:
                        continue

                else:
                    remaining = tok.encode(
                        body[pos:],
                        add_special_tokens=False,
                        verbose=False
                    )

                    if remaining != ids[j:]:
                        continue

            text = body[a:b]

            actual_ids = tok.encode(
                text,
                add_special_tokens=False
            )

            if actual_ids != ids[start:stop]:
                continue

            break

        else:
            raise ValueError(
                f"Token boundary error: {doc['title']} "
                f"start={start}, overlap={ov}"
            )

        matched_records = [
            record
            for record in doc["record_spans"]
            if record["start"] < b
            and record["end"] > a
        ]

        if not matched_records:
            raise ValueError("No matching source record.")

        idx = len(chunks)

        chunk = {
            "id": generate_chunk_id(
                doc["doc_id"],
                cfg["config_id"],
                idx
            ),
            "doc_id": doc["doc_id"],
            "doc_version": doc["version"],
            "chunk_index": idx,
            "chunk_text": text,
            "token_count": len(actual_ids),
            "content_hash": compute_content_hash(text),
            "source_ids": [
                r["source_id"]
                for r in matched_records
            ],
            "original_doc_ids": [
                r["original_doc_id"]
                for r in matched_records
            ],
            "source_table": doc["title"],
            "start_char": a,
            "end_char": b,
            "start_token": start,
            "end_token": stop,
            "overlap_tokens": ov if idx > 0 else 0
        }

        if chunks:
            previous = chunks[-1]

            actual_overlap = count_tokens(
                body[a:previous["end_char"]]
            )

            if actual_overlap != ov:
                raise ValueError(
                    f"Overlap mismatch: {actual_overlap} != {ov}"
                )

        chunks.append(chunk)

        if stop == n:
            break

        start = stop - ov

    return chunks


if __name__ == "__main__":
    sample_text = (
        "Kaynak Sayfa: 07_tablo_hacim_kullanim | tablo: logs | satir: 643436 | "
        "boyut: 208 MB | aciklama: Uygulama loglari surekli eklenip siliniyor."
    ) * 15

    output = chunk_document(doc_id=1, doc_version=1, body=sample_text, config_id=1, chunk_size=200, overlap=0)
    print(f"Toplam parça sayısı: {len(output)}")
    print(f"İlk parça token sayısı: {output[0]['token_count']}")
    print("İlk parça örneği:", output[0]["chunk_text"][:120], "...")