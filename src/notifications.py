import os
import smtplib
import time
from email.message import EmailMessage
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_CSV = ROOT_DIR / "benchmark_results.csv"


def _log_error(source: str, error_code: str, message: str, payload: dict | None = None):
    """Hatayı PostgreSQL error_log tablosuna kaydeder (ERR-01 / ERR-02)."""
    try:
        import json
        import psycopg
        try:
            from src.vector_dbs import DB_CONFIG
        except ModuleNotFoundError:
            from vector_dbs import DB_CONFIG

        with psycopg.connect(**DB_CONFIG, autocommit=True) as conn:
            conn.execute(
                """
                INSERT INTO error_log (source, error_code, message, payload)
                VALUES (%s, %s, %s, %s::jsonb)
                """,
                (source, error_code, str(message), json.dumps(payload or {})),
            )
    except Exception as e:
        print(f"[UYARI] error_log tablosuna yazılamadı: {e}")


def retry_vector_op(func, *args, max_retries: int = 3, base_delay: float = 1.0, op_name: str = "vector_op", **kwargs):
    """
    Vektör DB işlemlerini (yazma/arama/senkronizasyon) en fazla 3 kez artan bekleme ile dener (ERR-02).
    Tümü başarısız olursa hatayı error_log tablosuna yazar ve fırlatır.
    """
    last_exc = None
    for attempt in range(1, max_retries + 1):
        try:
            return func(*args, **kwargs)
        except Exception as exc:
            last_exc = exc
            wait = base_delay * (2 ** (attempt - 1))
            print(f"[RETRY {attempt}/{max_retries}] {op_name} başarısız: {exc}")
            if attempt < max_retries:
                time.sleep(wait)

    _log_error(
        source="vector_db",
        error_code="RETRY_EXHAUSTED",
        message=f"{op_name} {max_retries} denemede başarısız: {last_exc}",
        payload={"op_name": op_name, "attempts": max_retries},
    )
    raise last_exc


def send_report_email(recipient: str, subject: str = "RagBench V3.x Deney Özet Raporu") -> bool:
    """
    benchmark_results.csv özetini SMTP üzerinden e-posta ile gönderir (INT-01).
    Ortam değişkenleri: SMTP_HOST, SMTP_PORT (varsayılan 587), SMTP_USER, SMTP_PASS.
    """
    import pandas as pd

    if not RESULTS_CSV.exists():
        print(f"[HATA] Sonuç dosyası bulunamadı: {RESULTS_CSV}")
        return False

    df = pd.read_csv(RESULTS_CSV)
    fastest_search = df.loc[df["Ort. Arama (ms)"].idxmin()]
    fastest_write = df.loc[df["Yazma (sn)"].idxmin()]
    best_mrr = df["MRR"].max()
    best_r5 = df["R@5"].max()

    body = (
        "RagBench V3.x Benchmark Deney Özet Raporu\n"
        "========================================\n"
        f"Toplam Deney Satırı : {len(df)}\n"
        f"En Hızlı Arama      : {fastest_search['Veritabanı']} ({fastest_search['Ort. Arama (ms)']} ms)\n"
        f"En Hızlı Yazma      : {fastest_write['Veritabanı']} ({fastest_write['Yazma (sn)']} sn)\n"
        f"En Yüksek MRR       : {best_mrr:.4f}\n"
        f"En Yüksek Recall@5  : {best_r5:.4f}\n"
    )

    smtp_host = os.getenv("SMTP_HOST")
    smtp_port = int(os.getenv("SMTP_PORT", "587"))
    smtp_user = os.getenv("SMTP_USER")
    smtp_pass = os.getenv("SMTP_PASS")

    if not (smtp_host and smtp_user and smtp_pass):
        print("[BİLGİ] SMTP ayarları tanımlı değil. E-posta önizlemesi:")
        print("-" * 45)
        print(body)
        print("-" * 45)
        print("Gerçek gönderim için ortam değişkenlerini tanımlayın:")
        print("  $env:SMTP_HOST='smtp.gmail.com'; $env:SMTP_USER='...'; $env:SMTP_PASS='...'")
        return False

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = smtp_user
    msg["To"] = recipient
    msg.set_content(body)

    try:
        with smtplib.SMTP(smtp_host, smtp_port, timeout=15) as server:
            server.starttls()
            server.login(smtp_user, smtp_pass)
            server.send_message(msg)
        print(f"[OK] Özet rapor e-postası gönderildi -> {recipient}")
        return True
    except Exception as exc:
        print(f"[HATA] E-posta gönderilemedi: {exc}")
        _log_error(
            source="smtp",
            error_code="EMAIL_SEND_FAILED",
            message=str(exc),
            payload={"recipient": recipient, "host": smtp_host},
        )
        return False