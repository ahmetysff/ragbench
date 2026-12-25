import csv
import sys
from datetime import datetime
from pathlib import Path

import psycopg

if __package__:
    from .db_config import DB_CONFIG
else:
    from db_config import DB_CONFIG

SOURCE_FILE = "ogrenci_metinler_temiz.csv"
EXPECTED = {"REQ": 231, "TC": 174, "DEF": 26, "DOC": 5}
EXPECTED_QUESTIONS = 80
MIN_BODY_CHARS = 20
EXPORT_DIR = Path(__file__).resolve().parent.parent / "exports"

rows = []


def record(check, value, expected="", status="INFO"):
    rows.append((check, value, expected, status))
    tag = {"OK": "[OK]  ", "FAIL": "[HATA]", "WARN": "[UYARI]", "INFO": "[BILGI]"}[status]
    exp = f"  (beklenen: {expected})" if expected != "" else ""
    print(f"{tag} {check}: {value}{exp}")


def judge(check, value, expected):
    record(check, value, expected, "OK" if value == expected else "FAIL")


def table_exists(conn, name):
    return conn.execute("SELECT to_regclass(%s)", (f"public.{name}",)).fetchone()[0] is not None


def main():
    print("=" * 70)
    print("VERI TEMIZLIGI KONTROLU (yalnizca okuma, ham metin yazdirilmaz)")
    print("=" * 70)

    with psycopg.connect(**DB_CONFIG) as conn:
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")

        print("\n1) Kayit sayilari")
        counts = dict(conn.execute(
            """SELECT source_table, count(*) FROM source_document
               WHERE source_file = %s AND NOT is_deleted GROUP BY 1""",
            (SOURCE_FILE,),
        ).fetchall())
        for kind, expected in EXPECTED.items():
            judge(f"{kind} kayit sayisi", counts.get(kind, 0), expected)
        judge("Toplam aktif kayit", sum(counts.values()), sum(EXPECTED.values()))
        extra = sorted(set(counts) - set(EXPECTED))
        if extra:
            record("Beklenmeyen kaynak turu", ",".join(extra), "yok", "FAIL")
        deleted = conn.execute(
            "SELECT count(*) FROM source_document WHERE source_file = %s AND is_deleted",
            (SOURCE_FILE,),
        ).fetchone()[0]
        judge("Mantiksal silinmis kayit", deleted, 0)

        print("\n2) Bozuk veya eksik alanlar")
        short = conn.execute(
            """SELECT count(*) FROM source_document
               WHERE source_file = %s AND NOT is_deleted AND length(btrim(body)) < %s""",
            (SOURCE_FILE, MIN_BODY_CHARS),
        ).fetchone()[0]
        judge(f"{MIN_BODY_CHARS} karakterden kisa govde", short, 0)
        empty_meta = conn.execute(
            """SELECT count(*) FROM source_document
               WHERE source_file = %s AND NOT is_deleted
                 AND (coalesce(btrim(title), '') = '' OR coalesce(btrim(source_sheet), '') = '')""",
            (SOURCE_FILE,),
        ).fetchone()[0]
        judge("Bos baslik veya alan degeri", empty_meta, 0)
        dup_ids = conn.execute(
            """SELECT count(*) FROM (
                   SELECT title FROM source_document
                   WHERE source_file = %s AND NOT is_deleted
                   GROUP BY title HAVING count(*) > 1) d""",
            (SOURCE_FILE,),
        ).fetchone()[0]
        judge("Yinelenen kayit kimligi", dup_ids, 0)
        untrimmed = conn.execute(
            """SELECT count(*) FROM source_document
               WHERE source_file = %s AND NOT is_deleted AND body <> btrim(body)""",
            (SOURCE_FILE,),
        ).fetchone()[0]
        judge("Basta veya sonda bosluk olan govde", untrimmed, 0)

        print("\n3) HTML kalintisi")
        html_rows = conn.execute(
            """SELECT source_table, count(*) FROM source_document
               WHERE source_file = %s AND NOT is_deleted AND body ~ '<[a-zA-Z/][^>]*>'
               GROUP BY 1 ORDER BY 1""",
            (SOURCE_FILE,),
        ).fetchall()
        for kind, n in html_rows:
            record(f"Aciklama etiketi benzeri yapi iceren {kind} kaydi", n, "", "WARN")
        if not html_rows:
            record("HTML etiketi iceren kayit", 0, 0, "OK")
        tag_rows = conn.execute(
            """SELECT source_table, lower(m[1]) AS tag, count(*)
               FROM source_document,
                    LATERAL regexp_matches(body, '<(/?[a-zA-Z][a-zA-Z0-9_-]{0,20})[^>]*>', 'g') AS m
               WHERE source_file = %s AND NOT is_deleted
               GROUP BY 1, 2 ORDER BY 3 DESC, 1, 2 LIMIT 15""",
            (SOURCE_FILE,),
        ).fetchall()
        for kind, tag, n in tag_rows:
            record(f"Etiket adi <{tag}> ({kind})", n, "", "INFO")
        entity_rows = conn.execute(
            """SELECT source_table, count(*) FROM source_document
               WHERE source_file = %s AND NOT is_deleted AND body ~ '&(gt|lt|amp|nbsp|quot);'
               GROUP BY 1 ORDER BY 1""",
            (SOURCE_FILE,),
        ).fetchall()
        for kind, n in entity_rows:
            record(f"HTML varligi (&gt; &amp; vb.) iceren {kind} kaydi", n, "", "WARN")
        if not entity_rows:
            record("HTML varligi iceren kayit", 0, 0, "OK")

        print("\n4) Birebir ayni metinler (test artigi adayi)")
        dup_rows = conn.execute(
            """SELECT source_table, count(*) AS records, count(DISTINCT body) AS distinct_bodies
               FROM source_document
               WHERE source_file = %s AND NOT is_deleted
               GROUP BY 1 ORDER BY 1""",
            (SOURCE_FILE,),
        ).fetchall()
        for kind, total, distinct in dup_rows:
            record(f"{kind}: kayit / farkli metin / fazla kopya", f"{total} / {distinct} / {total - distinct}", "", "INFO")
        biggest = conn.execute(
            """SELECT source_table, count(*) AS n FROM source_document
               WHERE source_file = %s AND NOT is_deleted
               GROUP BY source_table, body HAVING count(*) > 1
               ORDER BY n DESC LIMIT 5""",
            (SOURCE_FILE,),
        ).fetchall()
        for kind, n in biggest:
            record(f"En buyuk ayni-metin grubu ({kind})", f"{n} kayit", "", "INFO")
        req_total = next((t for k, t, _ in dup_rows if k == "REQ"), None)
        req_distinct = next((d for k, _, d in dup_rows if k == "REQ"), None)
        top_req = sorted((n for kind, n in biggest if kind == "REQ"), reverse=True)[:3]
        judge("REQ test artigi kaydi (en buyuk 3 ayni-metin grubunun toplami)", sum(top_req), 116)
        if req_total is not None:
            judge("Gercek REQ kaydi (toplam - test artigi)", req_total - sum(top_req), 115)
        if req_distinct is not None:
            judge("REQ farkli metin sayisi (115 gercek + 3 artik metin)", req_distinct, 118)

        print("\n5) Soru seti")
        total_q, no_gold, deleted_gold = conn.execute(
            """SELECT count(*),
                      count(*) FILTER (WHERE s.doc_id IS NULL),
                      count(*) FILTER (WHERE s.is_deleted)
               FROM query_set q LEFT JOIN source_document s ON s.doc_id = q.gold_doc_id
               WHERE NOT q.is_impossible""",
        ).fetchone()
        judge("Soru sayisi", total_q, EXPECTED_QUESTIONS)
        judge("Dogru kaydi bulunamayan soru", no_gold, 0)
        judge("Dogru kaydi silinmis soru", deleted_gold, 0)
        per_kind = conn.execute(
            """SELECT s.source_table, count(*) FROM query_set q
               JOIN source_document s ON s.doc_id = q.gold_doc_id
               WHERE NOT q.is_impossible GROUP BY 1 ORDER BY 1""",
        ).fetchall()
        for kind, n in per_kind:
            record(f"{kind} turunde soru", n, "", "INFO")

        print("\n6) Modul kodu kapsami")
        if table_exists(conn, "record_module"):
            covered, unmapped = conn.execute(
                """SELECT count(*) FILTER (WHERE r.modul_kodu <> 'YOK'),
                          count(*) FILTER (WHERE r.modul_kodu = 'YOK')
                   FROM record_module r""",
            ).fetchone()
            record("Modul kodu olan kayit", covered, "", "INFO")
            record("Modul kodu olmayan (YOK) kayit", unmapped, "", "INFO")
            orphans = conn.execute(
                """SELECT count(*) FROM source_document s
                   LEFT JOIN record_module r ON r.doc_id = s.doc_id
                   WHERE s.source_file = %s AND NOT s.is_deleted AND r.doc_id IS NULL""",
                (SOURCE_FILE,),
            ).fetchone()[0]
            judge("record_module tablosunda karsiligi olmayan kayit", orphans, 0)
        else:
            record("record_module tablosu", "yok", "", "WARN")

        print("\n7) Senkronizasyon durumu")
        if table_exists(conn, "csv_vector_sync"):
            statuses = conn.execute(
                "SELECT status, count(*) FROM csv_vector_sync GROUP BY 1 ORDER BY 1"
            ).fetchall()
            for status, n in statuses:
                record(f"csv_vector_sync durumu: {status}", n, "", "INFO")
            bad = sum(n for status, n in statuses if status in ("stale", "failed"))
            record("Bayat veya basarisiz vektor kaydi", bad, 0, "OK" if bad == 0 else "WARN")
        else:
            record("csv_vector_sync tablosu", "yok", "", "WARN")

    fails = sum(1 for r in rows if r[3] == "FAIL")
    warns = sum(1 for r in rows if r[3] == "WARN")
    print("\n" + "=" * 70)
    print(f"SONUC: {sum(1 for r in rows if r[3] == 'OK')} basarili, {fails} hata, {warns} uyari")
    print("=" * 70)

    EXPORT_DIR.mkdir(exist_ok=True)
    path = EXPORT_DIR / f"data_cleanliness_{datetime.now():%Y%m%d_%H%M%S}.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["kontrol", "deger", "beklenen", "durum"])
        writer.writerows(rows)
    print("Rapor:", path)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
