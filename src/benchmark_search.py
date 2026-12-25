
import time
import math

import psycopg
import numpy as np
from pgvector.psycopg import register_vector
# BINARY_PGVECTOR_SEARCH
from psycopg import sql

from vector_dbs import (
    DB_CONFIG,
    QdrantStore,
    ChromaStore,
    SearchParams,
    HNSW_EF_SEARCH
)

from gold_chunks import COLLECTIONS


class BenchmarkSearch:

    def __init__(self):

        self.pg = psycopg.connect(
            **DB_CONFIG,
            autocommit=True
        )

        register_vector(self.pg)
        self.pg.execute("SELECT '[1,2,3]'::vector")

        self.pg.execute(
            f"SET hnsw.ef_search = {HNSW_EF_SEARCH}"
        )

        self.pg.execute("SET enable_seqscan = off")

        self.qdrant = None
        self.chroma = None
        self.chroma_collections = {}
        self.active_databases = []
        self.excluded_databases = {}

        self.pg_queries = {}

        for name in COLLECTIONS:

            self.pg_queries[name] = sql.SQL("""
                SELECT id,
                       1 - (embedding <=> %(v)b::vector)
                       AS score
                FROM {}
                ORDER BY embedding <=> %(v)b::vector
                LIMIT %(k)s
            """).format(sql.Identifier(name))


    def check_sync_status(self):

        rows = self.pg.execute("""
            SELECT
                LOWER(d.name),
                s.collection_name,
                COUNT(*) FILTER (
                    WHERE s.status = 'indexed'
                ),
                COUNT(*) FILTER (
                    WHERE s.status = 'stale'
                ),
                COUNT(*) FILTER (
                    WHERE s.status = 'deleted'
                ),
                COUNT(*) FILTER (
                    WHERE s.status = 'failed'
                ),
                COUNT(*) FILTER (
                    WHERE s.doc_version <> g.version
                ),
                COUNT(*) FILTER (
                    WHERE s.collection_name <>
                          'csv_v2_' || c.collection_name
                )
            FROM public.csv_vector_sync s
            JOIN public.vector_db d
              ON d.vdb_id = s.vdb_id
            JOIN public.csv_document_group g
              ON g.doc_id = s.group_id
            JOIN public.chunk_config c
              ON c.config_id = s.config_id
            WHERE s.collection_name = ANY(%s)
            GROUP BY LOWER(d.name), s.collection_name
        """, (list(COLLECTIONS),)).fetchall()

        return self.evaluate_sync_rows(rows)


    @staticmethod
    def evaluate_sync_rows(rows):

        states = {
            (r[0], r[1]): r[2:]
            for r in rows
        }

        errors = {}

        for database in ("PGVector", "Qdrant", "ChromaDB"):

            reasons = []

            for name, expected in COLLECTIONS.items():

                key = (database.lower(), name)

                if key not in states:
                    reasons.append(
                        f"{name}: sync kaydi eksik"
                    )
                    continue

                indexed, stale, deleted, failed, version, config = (
                    states[key]
                )

                if indexed != expected:
                    reasons.append(
                        f"{name}: indexed={indexed}, "
                        f"beklenen={expected}"
                    )

                if stale or deleted or failed or version or config:
                    reasons.append(
                        f"{name}: stale={stale}, "
                        f"deleted={deleted}, failed={failed}, "
                        f"version={version}, config={config}"
                    )

            if reasons:
                errors[database] = reasons

        return errors


    def check_database_indexes(self, database):

        if database == "PGVector":

            ef = self.pg.execute(
                "SHOW hnsw.ef_search"
            ).fetchone()[0]

            seq = self.pg.execute(
                "SHOW enable_seqscan"
            ).fetchone()[0]

            if int(ef) != 64 or seq != "off":
                raise ValueError("HNSW ayarlari hatali.")

        elif database == "Qdrant":

            if self.qdrant is None:
                from qdrant_client import QdrantClient
                self.qdrant = QdrantClient(
                    host="127.0.0.1",
                    port=6333,
                    grpc_port=6334,
                    prefer_grpc=True,
                    timeout=30
                )

        elif database == "ChromaDB":

            if self.chroma is None:
                self.chroma = ChromaStore().client

        for name, count in COLLECTIONS.items():

            expected = {
                str(c["id"]): (
                    c["content_hash"],
                    c["doc_version"]
                )
                for c in COLLECTIONS.get_source_chunks(name)
            }

            if len(expected) != count:
                raise ValueError(
                    f"{name}: kaynak sayisi hatali."
                )

            if database == "PGVector":

                with self.pg.transaction():

                    rows = self.pg.execute(
                        sql.SQL("""
                            SELECT id, content_hash, doc_version
                            FROM {}
                        """).format(
                            sql.Identifier("public", name)
                        )
                    ).fetchall()

                actual = {
                    str(r[0]): (
                        r[1].strip(),
                        r[2]
                    )
                    for r in rows
                }

            elif database == "Qdrant":

                points, offset = self.qdrant.scroll(
                    collection_name=name,
                    limit=count + 1,
                    with_payload=True,
                    with_vectors=False
                )

                if offset is not None:
                    raise ValueError(
                        f"{name}: fazla Qdrant kaydi."
                    )

                actual = {
                    str(p.id): (
                        p.payload["content_hash"],
                        p.payload["doc_version"]
                    )
                    for p in points
                }

            elif database == "ChromaDB":

                collection = self.chroma.get_collection(
                    name=name
                )

                self.chroma_collections[name] = collection

                data = collection.get(
                    include=["metadatas"]
                )

                actual = {
                    str(i): (
                        m["content_hash"],
                        m["doc_version"]
                    )
                    for i, m in zip(
                        data["ids"],
                        data["metadatas"]
                    )
                }

            else:
                raise ValueError("Bilinmeyen DB.")

            if actual != expected:
                raise ValueError(
                    f"{name}: ID, hash veya surum uyusmuyor."
                )

            print(
                f"[OK] {database:<10} "
                f"{name:<28} {count} chunk"
            )


    def check_indexes(self):

        print("=" * 65)
        print("SORGU 3 - DB BAZLI BENCHMARK KONTROLU")
        print("=" * 65)

        self.active_databases = []
        self.excluded_databases = self.check_sync_status()

        for database in ("PGVector", "Qdrant", "ChromaDB"):

            if database in self.excluded_databases:
                continue

            try:

                self.check_database_indexes(database)

            except Exception as exc:

                self.excluded_databases[database] = [
                    f"{type(exc).__name__}: {exc}"
                ]

                continue

            self.active_databases.append(database)

        print()
        print("Aktif DB:", self.active_databases)

        for database, reasons in self.excluded_databases.items():

            print("[HARIC]", database)

            for reason in reasons:
                print("  ", reason)

        if not self.active_databases:
            raise RuntimeError(
                "Benchmark icin uygun veritabani yok."
            )

        return list(self.active_databases)


    def search(self, database, collection, vector, k=5):

        if database not in self.active_databases:
            raise RuntimeError(
                f"Benchmark icin uygun olmayan DB: {database}"
            )

        if collection not in COLLECTIONS:
            raise ValueError("Gecersiz koleksiyon.")

        if len(vector) != 1024:
            raise ValueError("Gecersiz vektor boyutu.")

        if database == "PGVector":

            vector_bin = np.ascontiguousarray(
                vector, dtype=np.float32
            )

            query = self.pg_queries[collection]

            start = time.perf_counter_ns()

            rows = self.pg.execute(
                query,
                {"v": vector_bin, "k": int(k)}
            ).fetchall()

            end = time.perf_counter_ns()

            hits = [
                {
                    "id": str(row[0]),
                    "score": float(row[1])
                }
                for row in rows
            ]

        elif database == "Qdrant":

            params = SearchParams(
                hnsw_ef=HNSW_EF_SEARCH,
                exact=False
            )

            start = time.perf_counter_ns()

            rows = self.qdrant.search(
                collection_name=collection,
                query_vector=vector,
                limit=k,
                search_params=params,
                with_payload=False,
                with_vectors=False
            )

            end = time.perf_counter_ns()

            hits = [
                {
                    "id": str(row.id),
                    "score": float(row.score)
                }
                for row in rows
            ]

        elif database == "ChromaDB":

            col = self.chroma_collections[collection]

            start = time.perf_counter_ns()

            rows = col.query(
                query_embeddings=[vector],
                n_results=k,
                include=["distances"]
            )

            end = time.perf_counter_ns()

            hits = [
                {
                    "id": str(chunk_id),
                    "score": 1.0 - float(distance)
                }
                for chunk_id, distance in zip(
                    rows["ids"][0],
                    rows["distances"][0]
                )
            ]

        else:
            raise ValueError("Gecersiz veritabani.")

        latency_ms = (end - start) / 1_000_000

        if len(hits) != k:
            raise ValueError(
                f"Eksik sonuc: {database}, {collection}"
            )

        if len({h["id"] for h in hits}) != k:
            raise ValueError("Tekrarlanan sonuc ID.")

        if any(
            not math.isfinite(h["score"])
            for h in hits
        ):
            raise ValueError("Gecersiz benzerlik skoru.")

        return hits, latency_ms

    def close(self):
        self.pg.close()

        if self.qdrant is not None:
            self.qdrant.close()


def test_search():

    engine = BenchmarkSearch()

    try:

        engine.check_indexes()

        print()
        print("=" * 60)
        print("ORNEK VEKTOR ARAMA TESTI")

        collection = "csv_v2_chunks_200_nov"

        row = engine.pg.execute(
            sql.SQL(
                "SELECT id, embedding::text FROM {} LIMIT 1"
            ).format(sql.Identifier(collection))
        ).fetchone()

        import json

        original_id = str(row[0])
        vector = json.loads(row[1])

        for database in engine.active_databases:

            hits, latency = engine.search(
                database,
                collection,
                vector,
                k=5
            )

            found = any(
                h["id"] == original_id
                for h in hits
            )

            print()
            print("Database:", database)
            print("Sonuc sayisi:", len(hits))
            print("Orijinal vektor bulundu:", found)
            print("Ilk skor:", round(hits[0]["score"], 6))
            print("Gecikme:", round(latency, 3), "ms")

            if not found:
                raise ValueError(
                    f"Ornek vektor bulunamadi: {database}"
                )

        print()
        print("=" * 60)
        print("BENCHMARK SEARCH TESTI BASARILI")

    finally:
        engine.close()


if __name__ == "__main__":
    test_search()
