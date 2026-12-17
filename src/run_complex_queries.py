import sys

import psycopg

from db_config import DB_CONFIG

BATCH = """
    e.run_no > (
        SELECT MAX(x.run_no) - 3
        FROM experiment x
        WHERE x.config_id = e.config_id
          AND x.vdb_id = e.vdb_id
    )
"""

QUERIES = [
    (
        "SORGU 1: Veritabani x chunk ayari ozeti ve sirket hedefleri (JOIN, GROUP BY, alt sorgu, CASE)",
        f"""
        SELECT v.name AS veritabani,
               c.collection_name AS ayar,
               COUNT(*) AS tekrar,
               ROUND(AVG(e.recall_at_k)::numeric, 4) AS recall5,
               ROUND(AVG(e.mrr)::numeric, 4) AS mrr,
               ROUND(AVG(e.avg_latency_ms)::numeric, 2) AS ort_ms,
               ROUND(MAX(p.p95)::numeric, 2) AS p95_ms,
               CASE WHEN AVG(e.recall_at_k) >= 0.80 THEN 'EVET' ELSE 'HAYIR' END AS recall_hedefi,
               CASE WHEN MAX(p.p95) < 300 THEN 'EVET' ELSE 'HAYIR' END AS p95_hedefi
        FROM experiment e
        JOIN vector_db v ON v.vdb_id = e.vdb_id
        JOIN chunk_config c ON c.config_id = e.config_id
        JOIN (
            SELECT exp_id,
                   percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms) AS p95
            FROM result
            GROUP BY exp_id
        ) p ON p.exp_id = e.exp_id
        WHERE {BATCH}
        GROUP BY v.name, c.collection_name, c.config_id
        ORDER BY AVG(e.recall_at_k) DESC, AVG(e.avg_latency_ms)
        """,
    ),
    (
        "SORGU 2: Recall tutarlilik kontrolu, result tablosundan bagimsiz yeniden hesap (CTE, BOOL_OR)",
        f"""
        WITH per_query AS (
            SELECT r.exp_id, r.query_id,
                   BOOL_OR(r.is_relevant AND r.rank <= 5) AS hit
            FROM result r
            GROUP BY r.exp_id, r.query_id
        ),
        per_exp AS (
            SELECT exp_id, AVG(CASE WHEN hit THEN 1.0 ELSE 0.0 END) AS recall_hesap
            FROM per_query
            GROUP BY exp_id
        )
        SELECT v.name AS veritabani,
               c.collection_name AS ayar,
               ROUND(AVG(pe.recall_hesap)::numeric, 4) AS result_tablosundan,
               ROUND(AVG(e.recall_at_k)::numeric, 4) AS experiment_tablosundan,
               CASE WHEN ABS(AVG(pe.recall_hesap) - AVG(e.recall_at_k)) < 0.0001
                    THEN 'TUTARLI' ELSE 'FARKLI' END AS durum
        FROM experiment e
        JOIN per_exp pe ON pe.exp_id = e.exp_id
        JOIN vector_db v ON v.vdb_id = e.vdb_id
        JOIN chunk_config c ON c.config_id = e.config_id
        WHERE {BATCH}
        GROUP BY v.name, c.collection_name, c.config_id
        ORDER BY c.config_id, v.name
        """,
    ),
    (
        "SORGU 3: Kaynak turune gore isabet orani, 200 token ayari (JOIN zinciri, GROUP BY)",
        f"""
        WITH per_query AS (
            SELECT r.exp_id, r.query_id,
                   BOOL_OR(r.is_relevant AND r.rank <= 5) AS hit
            FROM result r
            GROUP BY r.exp_id, r.query_id
        )
        SELECT s.source_table AS kaynak_turu,
               COUNT(DISTINCT q.query_id) AS soru_sayisi,
               ROUND(100.0 * AVG(CASE WHEN pq.hit THEN 1 ELSE 0 END), 1) AS isabet_yuzde
        FROM per_query pq
        JOIN experiment e ON e.exp_id = pq.exp_id
        JOIN query_set q ON q.query_id = pq.query_id
        JOIN source_document s ON s.doc_id = q.gold_doc_id
        WHERE e.config_id = 1
          AND {BATCH}
        GROUP BY s.source_table
        ORDER BY isabet_yuzde
        """,
    ),
    (
        "SORGU 4: En zor sorular, deneylerin %25'inden azinda bulunanlar (HAVING, FILTER)",
        f"""
        WITH per_query AS (
            SELECT r.exp_id, r.query_id,
                   BOOL_OR(r.is_relevant AND r.rank <= 5) AS hit
            FROM result r
            GROUP BY r.exp_id, r.query_id
        )
        SELECT q.query_id AS soru_no,
               s.title AS kaynak_kaydi,
               COUNT(*) FILTER (WHERE pq.hit) AS bulunan_deney,
               COUNT(*) AS toplam_deney
        FROM per_query pq
        JOIN experiment e ON e.exp_id = pq.exp_id
        JOIN query_set q ON q.query_id = pq.query_id
        JOIN source_document s ON s.doc_id = q.gold_doc_id
        WHERE {BATCH}
        GROUP BY q.query_id, s.title
        HAVING COUNT(*) FILTER (WHERE pq.hit) < 0.25 * COUNT(*)
        ORDER BY bulunan_deney, q.query_id
        LIMIT 15
        """,
    ),
    (
        "SORGU 5: CSV senkronizasyon durumu, veritabani ve koleksiyon bazinda (FILTER)",
        """
        SELECT v.name AS veritabani,
               s.collection_name AS koleksiyon,
               COUNT(*) AS toplam_vektor,
               COUNT(*) FILTER (WHERE s.status = 'indexed') AS guncel,
               COUNT(*) FILTER (WHERE s.status = 'stale') AS eski,
               COUNT(*) FILTER (WHERE s.status = 'deleted') AS silinecek,
               COUNT(*) FILTER (WHERE s.status = 'failed') AS hatali
        FROM csv_vector_sync s
        JOIN vector_db v ON v.vdb_id = s.vdb_id
        GROUP BY v.name, s.collection_name
        ORDER BY v.name, s.collection_name
        """,
    ),
    (
        "SORGU 6: Kaynak grubu surumleri ve aktif/silinmis kayit sayilari (LEFT JOIN, trigger sonucu)",
        """
        SELECT g.source_table AS grup,
               g.version AS surum,
               COUNT(d.doc_id) FILTER (WHERE d.is_deleted = FALSE) AS aktif_kayit,
               COUNT(d.doc_id) FILTER (WHERE d.is_deleted = TRUE) AS silinmis_kayit
        FROM csv_document_group g
        LEFT JOIN source_document d
               ON d.source_table = g.source_table
              AND d.source_file = 'ogrenci_metinler_temiz.csv'
        GROUP BY g.source_table, g.version
        ORDER BY g.source_table
        """,
    ),
]


def show(cur):
    headers = [d.name for d in cur.description]
    rows = cur.fetchall()
    cells = [[("" if v is None else str(v)) for v in r] for r in rows]
    widths = [
        max([len(h)] + [len(r[i]) for r in cells])
        for i, h in enumerate(headers)
    ]
    print("  ".join(h.ljust(w) for h, w in zip(headers, widths)))
    print("  ".join("-" * w for w in widths))
    for r in cells:
        print("  ".join(v.ljust(w) for v, w in zip(r, widths)))
    print(f"({len(cells)} satir)")


def main():
    only = int(sys.argv[1]) if len(sys.argv) > 1 else None

    with psycopg.connect(**DB_CONFIG) as conn:
        conn.execute("SET TRANSACTION READ ONLY")
        for i, (title, sql_text) in enumerate(QUERIES, start=1):
            if only and only != i:
                continue
            print()
            print("=" * 100)
            print(title)
            print("=" * 100)
            cur = conn.execute(sql_text)
            show(cur)


if __name__ == "__main__":
    main()