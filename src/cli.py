import argparse
import csv
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_CSV = ROOT_DIR / "benchmark_results.csv"


def get_conn():
    import psycopg
    if __package__:
        from .db_config import DB_CONFIG
    else:
        from db_config import DB_CONFIG
    return psycopg.connect(**DB_CONFIG, autocommit=True)


def cmd_load(args):
    """Excel verisini ve JSON sütun eşlemesini PostgreSQL'e yükler (FR-08, DBR-09)."""
    import pandas as pd

    file_path = Path(args.file)
    if not file_path.exists():
        print(f"[HATA] Dosya bulunamadı: {file_path}")
        sys.exit(1)

    if args.map:
        map_path = Path(args.map)
        if not map_path.exists():
            print(f"[HATA] Eşleme dosyası bulunamadı: {map_path}")
            sys.exit(1)
        mapping = json.loads(map_path.read_text(encoding="utf-8"))
        with get_conn() as conn:
            for excel_col, target in mapping.items():
                if isinstance(target, str) and "." in target:
                    t_table, t_col = target.split(".", 1)
                else:
                    t_table, t_col = "source_document", str(target)
                conn.execute(
                    """
                    INSERT INTO excel_column_map (source_file, excel_column, target_table, target_column)
                    VALUES (%s, %s, %s, %s)
                    ON CONFLICT (source_file, excel_column) DO UPDATE
                    SET target_table = EXCLUDED.target_table,
                        target_column = EXCLUDED.target_column
                    """,
                    (file_path.name, excel_col, t_table, t_col),
                )
        print(f"[OK] Eşleme yüklendi: {map_path.name} -> excel_column_map")

    df = pd.read_excel(file_path)
    loaded, errors = 0, 0
    with get_conn() as conn:
        for idx, row in df.iterrows():
            title = str(row.get("title", f"{file_path.stem} - Satır {idx + 1}"))
            body = str(row.get("body", row.get("description", ""))).strip()
            try:
                conn.execute(
                    "CALL sp_import_document(%s, %s, %s, %s, %s, %s)",
                    ("requirements", [int(idx + 1)], title, body, file_path.name, "Sheet1"),
                )
                loaded += 1
            except Exception as e:
                errors += 1
                print(f"[UYARI] Satır {idx + 1} atlandı: {e}")

    print(f"[TAMAM] {loaded} satır sp_import_document ile işlendi ({errors} hata).")



def import_portable_queries(conn, items):

    if not items:
        raise ValueError("Bos soru listesi.")

    source_file = "ogrenci_metinler_temiz.csv"

    with conn.transaction():

        conn.execute("SET LOCAL lock_timeout = '10s'")

        conn.execute(
            "LOCK TABLE query_set IN SHARE ROW EXCLUSIVE MODE"
        )

        rows = conn.execute("""
            SELECT title, doc_id, body
            FROM source_document
            WHERE source_file = %s
              AND is_deleted = FALSE
        """, (source_file,)).fetchall()

        sources = {
            title: (doc_id, body.strip())
            for title, doc_id, body in rows
        }

        if len(sources) != len(rows):
            raise ValueError("Tekrarlanan kaynak ID.")

        prepared = []
        seen = set()

        for item in items:

            source_ids = item.get("relevant_ids")

            if (
                not isinstance(source_ids, list)
                or len(source_ids) != 1
            ):
                raise ValueError(
                    "Her soru icin tek kaynak bekleniyor."
                )

            if item.get("is_impossible", False):
                raise ValueError(
                    "Bu CSV soru seti cevaplanabilir olmali."
                )

            source_id = source_ids[0].strip()

            if source_id not in sources:
                raise ValueError(
                    f"Kaynak bulunamadi: {source_id}"
                )

            doc_id, body = sources[source_id]

            question = item["question"].strip()
            gold_text = item.get("gold_text")

            if not question or question in seen:
                raise ValueError(
                    "Bos veya tekrarlanan soru."
                )

            seen.add(question)

            if not gold_text or body.count(gold_text) != 1:
                raise ValueError(
                    f"Gold text hatasi: {source_id}"
                )

            prepared.append((
                question,
                doc_id,
                gold_text,
                False
            ))

        existing = conn.execute("""
            SELECT
                q.question,
                q.gold_doc_id,
                q.gold_text,
                q.is_impossible
            FROM query_set q
            JOIN source_document s
              ON s.doc_id = q.gold_doc_id
            WHERE s.source_file = %s
        """, (source_file,)).fetchall()

        normalized = [
            (q.strip(), doc_id, text, impossible)
            for q, doc_id, text, impossible in existing
        ]

        if normalized:

            if (
                len(normalized) == len(prepared)
                and set(normalized) == set(prepared)
            ):
                print(
                    f"[OK] {len(prepared)} soru zaten mevcut. "
                    "Tekrar eklenmedi."
                )

                return 0

            raise ValueError(
                "Mevcut CSV soru seti farkli. "
                "Kayitlar korunuyor."
            )

        with conn.cursor() as cur:

            cur.executemany("""
                INSERT INTO query_set (
                    question,
                    gold_doc_id,
                    gold_text,
                    is_impossible
                )
                VALUES (%s, %s, %s, %s)
            """, prepared)

            if cur.rowcount != len(prepared):
                raise RuntimeError("Eksik soru eklendi.")

    print(
        f"[OK] {len(prepared)} soru "
        "yerel kaynaklara eslestirildi."
    )

    return len(prepared)


def cmd_queries(args):
    """Soru setini JSON veya XLSX dosyasından query_set tablosuna yükler (INT-03)."""
    import pandas as pd

    q_path = Path(args.file)
    if not q_path.exists():
        print(f"[HATA] Soru dosyası bulunamadı: {q_path}")
        sys.exit(1)

    if q_path.suffix.lower() == ".json":
        items = json.loads(q_path.read_text(encoding="utf-8"))
    elif q_path.suffix.lower() in (".xlsx", ".xls"):
        items = pd.read_excel(q_path).to_dict(orient="records")
    else:
        print("[HATA] Yalnızca .json veya .xlsx dosyaları desteklenir.")
        sys.exit(1)

    if (
        isinstance(items, list)
        and items
        and any("relevant_ids" in item for item in items)
    ):

        with get_conn() as conn:
            import_portable_queries(conn, items)

        return

    with get_conn() as conn:
        for item in items:
            conn.execute(
                """
                INSERT INTO query_set (question, gold_doc_id, gold_text, is_impossible)
                VALUES (%s, %s, %s, %s)
                """,
                (
                    item.get("question"),
                    item.get("gold_doc_id"),
                    item.get("gold_text"),
                    bool(item.get("is_impossible", False)),
                ),
            )
    print(f"[OK] {len(items)} soru query_set tablosuna yüklendi.")


def cmd_index(args):
    """Belirtilen ayar ve veritabanları için indeksleme/benchmark hattını çalıştırır."""
    print(f"[INFO] İndeksleme başlatılıyor -> config={args.config}, db={args.db}")
    res = subprocess.run([sys.executable, str(ROOT_DIR / "src" / "runner.py")], cwd=ROOT_DIR)
    if res.returncode == 0:
        print("[OK] İndeksleme ve benchmark tamamlandı.")
    else:
        sys.exit(res.returncode)


def cmd_sync_excel(args):
    """PostgreSQL vector_sync durumunu kontrol eder (Sorgu 3)."""
    since = args.since or "tüm zamanlar"
    print(f"[INFO] Senkronizasyon durumu kontrol ediliyor (since={since})...")
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT v.name AS vector_db, c.collection_name,
                   COUNT(*) FILTER (WHERE s.status = 'indexed') AS guncel,
                   COUNT(*) FILTER (WHERE s.status = 'stale')   AS eski,
                   COUNT(*) FILTER (WHERE s.status = 'deleted') AS silinecek,
                   COUNT(*) FILTER (WHERE s.status = 'failed')  AS hatali
            FROM vector_sync s
            JOIN vector_db v ON v.vdb_id = s.vdb_id
            JOIN chunk_config c ON c.config_id = s.config_id
            GROUP BY v.name, c.collection_name
            ORDER BY v.name, c.collection_name
            """
        ).fetchall()
    if not rows:
        print("[INFO] vector_sync tablosu henüz boş (0 kayıt).")
    else:
        for r in rows:
            print(f"  {r[0]:10s} | {r[1]:16s} | indexed={r[2]} stale={r[3]} deleted={r[4]} failed={r[5]}")



def cmd_sync(args):
    """CSV ve Excel senkronizasyon islemleri - FR-06, FR-11."""

    if args.since is not None:

        if args.excel:
            raise SystemExit(
                "HATA: --since yalnizca CSV icin destekleniyor."
            )

        try:
            parsed = datetime.strptime(
                args.since, "%Y-%m-%d"
            )

            if parsed.strftime("%Y-%m-%d") != args.since:
                raise ValueError()

        except ValueError:
            raise SystemExit(
                "HATA: Tarih formati YYYY-MM-DD olmali."
            )

    if args.excel:
        print("[INFO] Excel senkronizasyon durumu")
        return cmd_sync_excel(args)

    script = ROOT_DIR / "src" / "sync_csv.py"

    if not script.is_file():
        raise SystemExit("HATA: sync_csv.py bulunamadi.")

    mode = "--apply" if args.apply else "--check"

    print("=" * 65, flush=True)
    print("RAGBENCH CSV SYNCHRONIZATION", flush=True)
    print("Mod:", mode, flush=True)
    print("=" * 65, flush=True)

    result = subprocess.run(
        [
            sys.executable,
            "-u",
            "-X",
            "faulthandler",
            str(script),
            mode,
            *(
                ["--since", args.since]
                if args.since else []
            )
        ],
        cwd=ROOT_DIR
    )

    if result.returncode != 0:
        raise SystemExit(result.returncode)

    print("[OK] CLI sync tamamlandi.", flush=True)


def cmd_run(args):
    """Deneyi çalıştırır (FR-05, FR-07)."""
    print(f"[INFO] Deney başlatılıyor -> config={args.config}, db={args.db}, k={args.k}")
    res = subprocess.run([sys.executable, str(ROOT_DIR / "src" / "runner.py")], cwd=ROOT_DIR)
    if res.returncode == 0:
        print("[OK] Deney tamamlandı. Sonuçlar benchmark_results.csv dosyasına yazıldı.")
    else:
        sys.exit(res.returncode)


def cmd_export(args):
    """Sonuçları XLSX, CSV, JSON veya XML formatında dışa aktarır (INT-02)."""
    import pandas as pd

    if not RESULTS_CSV.exists():
        print(f"[HATA] Kaynak sonuç dosyası bulunamadı: {RESULTS_CSV}")
        sys.exit(1)

    df = pd.read_csv(RESULTS_CSV)
    exp_tag = f"exp_{args.exp}" if args.exp else "all"
    out_dir = ROOT_DIR / "exports"
    out_dir.mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    fmt = args.format.lower()
    out_path = out_dir / f"ragbench_{exp_tag}_{ts}.{fmt}"

    if fmt == "csv":
        df.to_csv(out_path, index=False, encoding="utf-8-sig")
    elif fmt == "xlsx":
        df.to_excel(out_path, index=False)
    elif fmt == "json":
        df.to_json(out_path, orient="records", force_ascii=False, indent=2)
    elif fmt == "xml":
        root = ET.Element("results")
        for _, row in df.iterrows():
            rec = ET.SubElement(root, "record")
            for col in df.columns:
                el = ET.SubElement(rec, col.replace(" ", "_").replace("(", "").replace(")", "").replace("@", "_at_"))
                el.text = str(row[col])
        ET.ElementTree(root).write(out_path, encoding="utf-8", xml_declaration=True)
    else:
        print("[HATA] Desteklenen formatlar: xlsx | csv | json | xml")
        sys.exit(1)

    print(f"[OK] Dışa aktarıldı: {out_path}")


def cmd_report(args):
    """Özet raporu ekrana basar ve (SMTP ayarlıysa) e-posta gönderir (INT-01)."""
    import pandas as pd

    recipient = args.notify
    print(f"[INFO] Rapor hazırlanıyor -> alıcı: {recipient}")
    if RESULTS_CSV.exists():
        df = pd.read_csv(RESULTS_CSV)
        best_mrr = df["MRR"].max()
        print(f"[ÖZET] Toplam satır: {len(df)} | En yüksek MRR: {best_mrr}")
    smtp_host = os.getenv("SMTP_HOST")
    if not smtp_host:
        print("[NOT] SMTP ortam değişkenleri tanımlı değil (SMTP_HOST, SMTP_USER, SMTP_PASS). Adım 4'te otomatik e-posta bağlantısını ekleyeceğiz.")
    else:
        print(f"[OK] E-posta gönderimi için hazır: {smtp_host} -> {recipient}")


def build_parser():
    parser = argparse.ArgumentParser(
        prog="ragbench",
        description="RagBench V3.x Komut Satırı Arayüzü",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_load = sub.add_parser("load", help="Excel verisini PostgreSQL'e yükler")
    p_load.add_argument("--file", required=True, help="Excel dosya yolu (.xlsx)")
    p_load.add_argument("--map", help="JSON sütun eşleme dosyası")
    p_load.set_defaults(func=cmd_load)

    p_q = sub.add_parser("queries", help="Soru setini query_set tablosuna yükler")
    p_q.add_argument("--file", required=True, help="JSON veya XLSX soru dosyası")
    p_q.set_defaults(func=cmd_queries)

    p_idx = sub.add_parser("index", help="Vektör indekslemeyi başlatır")
    p_idx.add_argument("--config", default="all", help="all veya config_id")
    p_idx.add_argument("--db", default="chroma,qdrant,pgvector", help="Virgülle ayrılmış DB listesi")
    p_idx.set_defaults(func=cmd_index)

    p_sync = sub.add_parser(
        "sync",
        help="CSV senkronizasyonu ve Excel durum kontrolu"
    )

    sync_mode = p_sync.add_mutually_exclusive_group()

    sync_mode.add_argument(
        "--check",
        action="store_true",
        help="CSV degisikliklerini kontrol eder"
    )

    sync_mode.add_argument(
        "--apply",
        action="store_true",
        help="CSV degisikliklerini uygular"
    )

    sync_mode.add_argument(
        "--excel",
        action="store_true",
        help="Excel vector_sync durumunu listeler"
    )

    p_sync.add_argument(
        "--since",
        default=None,
        help="Baslangic tarihi YYYY-MM-DD, Turkiye saati"
    )

    p_sync.set_defaults(func=cmd_sync)

    p_run = sub.add_parser("run", help="Benchmark deneyini çalıştırır")
    p_run.add_argument("--config", default="all", help="all veya config_id")
    p_run.add_argument("--db", default="all", help="all, pgvector, qdrant veya chroma")
    p_run.add_argument("--k", type=int, default=5, help="Top-K değeri")
    p_run.set_defaults(func=cmd_run)

    p_exp = sub.add_parser("export", help="Sonuçları dışa aktarır")
    p_exp.add_argument("--exp", default=None, help="Deney numarası")
    p_exp.add_argument("--format", default="xlsx", choices=["xlsx", "csv", "json", "xml"])
    p_exp.set_defaults(func=cmd_export)

    p_rep = sub.add_parser("report", help="Özet rapor e-postasını gönderir")
    p_rep.add_argument("--notify", required=True, help="Alıcı e-posta adresi")
    p_rep.set_defaults(func=cmd_report)

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()