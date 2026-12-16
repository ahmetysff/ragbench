import os
os.environ["ANONYMIZED_TELEMETRY"] = "False"

import time
import json
from typing import List, Dict, Tuple

import psycopg
import chromadb
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

DB_CONFIG = {
    "host": "localhost",
    "port": 5432,
    "dbname": "ragbench",
    "user": "postgres",
    "password": "password",
}

VECTOR_DIM = 1024


class PGVectorStore:
    def __init__(self, db_config: Dict = DB_CONFIG):
        self.db_config = db_config

    def upsert_chunks(self, collection_name: str, chunks: List[Dict], vectors: List[List[float]]) -> float:
        """Parçaları ve vektörleri PostgreSQL PGVector tablosuna yazar."""
        if not chunks:
            return 0.0
        start = time.perf_counter()
        with psycopg.connect(**self.db_config) as conn:
            with conn.cursor() as cur:
                for chunk, vec in zip(chunks, vectors):
                    vec_str = "[" + ",".join(f"{x:.6f}" for x in vec) + "]"
                    cur.execute(
                        f"""
                        INSERT INTO {collection_name}
                            (id, doc_id, doc_version, chunk_index, chunk_text, token_count, content_hash, metadata, embedding)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
                        ON CONFLICT (id) DO UPDATE SET
                            doc_version = EXCLUDED.doc_version,
                            chunk_text = EXCLUDED.chunk_text,
                            token_count = EXCLUDED.token_count,
                            content_hash = EXCLUDED.content_hash,
                            embedding = EXCLUDED.embedding,
                            indexed_at = now();
                        """,
                        (
                            chunk["id"],
                            chunk["doc_id"],
                            chunk["doc_version"],
                            chunk["chunk_index"],
                            chunk["chunk_text"],
                            chunk["token_count"],
                            chunk["content_hash"],
                            json.dumps({"doc_id": chunk["doc_id"], "chunk_index": chunk["chunk_index"]}),
                            vec_str,
                        ),
                    )
            conn.commit()
        return round(time.perf_counter() - start, 4)

    def search(self, collection_name: str, query_vec: List[float], top_k: int = 5) -> Tuple[List[Dict], float]:
        """Kosinüs benzerliği (<=>) ile en yakın top_k parçayı getirir."""
        vec_str = "[" + ",".join(f"{x:.6f}" for x in query_vec) + "]"
        start = time.perf_counter()
        with psycopg.connect(**self.db_config) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"""
                    SELECT id, doc_id, chunk_text, 1 - (embedding <=> %s::vector) AS score
                    FROM {collection_name}
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s;
                    """,
                    (vec_str, vec_str, top_k),
                )
                rows = cur.fetchall()
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        results = [
            {"id": str(r[0]), "doc_id": r[1], "chunk_text": r[2], "score": round(float(r[3]), 4)}
            for r in rows
        ]
        return results, latency_ms


class QdrantStore:
    def __init__(self, host: str = "localhost", port: int = 6333):
        self.client = QdrantClient(host=host, port=port)

    def ensure_collection(self, collection_name: str):
        if not self.client.collection_exists(collection_name):
            self.client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(size=VECTOR_DIM, distance=Distance.COSINE),
            )

    def upsert_chunks(self, collection_name: str, chunks: List[Dict], vectors: List[List[float]]) -> float:
        if not chunks:
            return 0.0
        self.ensure_collection(collection_name)
        points = [
            PointStruct(
                id=chunk["id"],
                vector=vec,
                payload={
                    "doc_id": chunk["doc_id"],
                    "doc_version": chunk["doc_version"],
                    "chunk_index": chunk["chunk_index"],
                    "chunk_text": chunk["chunk_text"],
                    "token_count": chunk["token_count"],
                    "content_hash": chunk["content_hash"],
                },
            )
            for chunk, vec in zip(chunks, vectors)
        ]
        start = time.perf_counter()
        self.client.upsert(collection_name=collection_name, points=points)
        return round(time.perf_counter() - start, 4)

    def search(self, collection_name: str, query_vec: List[float], top_k: int = 5) -> Tuple[List[Dict], float]:
        start = time.perf_counter()
        hits = self.client.search(collection_name=collection_name, query_vector=query_vec, limit=top_k)
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        results = [
            {
                "id": str(h.id),
                "doc_id": h.payload["doc_id"],
                "chunk_text": h.payload["chunk_text"],
                "score": round(float(h.score), 4),
            }
            for h in hits
        ]
        return results, latency_ms


class ChromaStore:
    def __init__(self, persist_dir: str = "chroma_db"):
        self.client = chromadb.PersistentClient(
            path=persist_dir,
            settings=chromadb.Settings(anonymized_telemetry=False),
        )

    def _get_collection(self, collection_name: str):
        return self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert_chunks(self, collection_name: str, chunks: List[Dict], vectors: List[List[float]]) -> float:
        if not chunks:
            return 0.0
        col = self._get_collection(collection_name)
        start = time.perf_counter()
        col.upsert(
            ids=[c["id"] for c in chunks],
            embeddings=vectors,
            documents=[c["chunk_text"] for c in chunks],
            metadatas=[
                {
                    "doc_id": c["doc_id"],
                    "doc_version": c["doc_version"],
                    "chunk_index": c["chunk_index"],
                    "token_count": c["token_count"],
                    "content_hash": c["content_hash"],
                }
                for c in chunks
            ],
        )
        return round(time.perf_counter() - start, 4)

    def search(self, collection_name: str, query_vec: List[float], top_k: int = 5) -> Tuple[List[Dict], float]:
        col = self._get_collection(collection_name)
        start = time.perf_counter()
        res = col.query(query_embeddings=[query_vec], n_results=top_k)
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        results = []
        if res["ids"] and res["ids"][0]:
            for i in range(len(res["ids"][0])):
                dist = res["distances"][0][i] if res["distances"] else 0.0
                results.append({
                    "id": res["ids"][0][i],
                    "doc_id": res["metadatas"][0][i]["doc_id"],
                    "chunk_text": res["documents"][0][i],
                    "score": round(float(1 - dist), 4),
                })
        return results, latency_ms


if __name__ == "__main__":
    from chunker import chunk_document
    from embedder import BGEM3Embedder

    # Hızlı uçtan uca kayıt + arama testi (1 örnek dökümanla)
    test_text = "Kaynak Sayfa: 07_tablo_hacim_kullanim | tablo: logs | satir: 643436 | boyut: 208 MB"
    chunks = chunk_document(doc_id=1, doc_version=1, body=test_text, config_id=1, chunk_size=200, overlap=0)

    embedder = BGEM3Embedder()
    vecs, emb_time = embedder.embed_texts([c["chunk_text"] for c in chunks])
    q_vec, _ = embedder.embed_query("En büyük tablo hangisi?")

    for name, store in [("PGVector", PGVectorStore()), ("Qdrant", QdrantStore()), ("ChromaDB", ChromaStore())]:
        w_time = store.upsert_chunks("chunks_200_nov", chunks, vecs)
        hits, s_ms = store.search("chunks_200_nov", q_vec, top_k=1)
        print(f"[{name}] Yazma: {w_time} sn | Arama: {s_ms} ms | Skor: {hits[0]['score']}")