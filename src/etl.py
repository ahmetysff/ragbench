import os
import pandas as pd
import psycopg

DB_CONFIG = {
    "host": "localhost",
    "port": 5432,
    "dbname": "ragbench",
    "user": "postgres",
    "password": "password",
}

EXCEL_PATH = "data/smartestqa_db_odev_1.xlsx"


def row_to_text(sheet_name: str, row: pd.Series) -> str:
    """Bir Excel satırını RAG için anlamlı ve okunabilir metne dönüştürür."""
    parts = [f"Kaynak Sayfa: {sheet_name}"]
    for col, val in row.items():
        if pd.notna(val) and str(val).strip() != "":
            parts.append(f"{col}: {str(val).strip()}")
    return " | ".join(parts)


def import_excel_to_db(excel_path: str = EXCEL_PATH, max_rows_per_sheet: int = 100):
    if not os.path.exists(excel_path):
        print(f"HATA: '{excel_path}' dosyası bulunamadı. Lütfen Excel dosyasını data/ klasörüne koyun.")
        return

    xls = pd.ExcelFile(excel_path)
    print(f"Excel dosyası bulundu. Toplam {len(xls.sheet_names)} sayfa var: {xls.sheet_names}")

    # Test aşamasında hızlı çalışması için her sayfadan en fazla max_rows_per_sheet satır alıyoruz.
    # Tüm veriyi almak istediğinde max_rows_per_sheet=None yapabilirsin.
    total_imported = 0

    with psycopg.connect(**DB_CONFIG) as conn:
        with conn.cursor() as cur:
            for sheet_name in xls.sheet_names:
                # İçindekiler sayfasını atlayabiliriz (varsa)
                if "icindekiler" in sheet_name.lower() or "içindekiler" in sheet_name.lower():
                    continue

                df = pd.read_excel(xls, sheet_name=sheet_name)
                if df.empty:
                    continue

                if max_rows_per_sheet is not None:
                    df = df.head(max_rows_per_sheet)

                for idx, row in df.iterrows():
                    body = row_to_text(sheet_name, row)
                    title = f"{sheet_name} - Satır {idx + 1}"
                    # source_row_id benzersiz olsun diye sayfa sırası + satır no kullanıyoruz
                    row_id = int(idx + 1)

                    cur.execute(
                        "CALL sp_import_document(%s, %s, %s, %s, %s, %s)",
                        (
                            f"smartestqa_{sheet_name.lower()[:30]}",
                            [row_id],
                            title,
                            body,
                            os.path.basename(excel_path),
                            sheet_name,
                        ),
                    )
                    total_imported += 1

        conn.commit()

    print(f"Toplam {total_imported} gerçek kayıt veritabanına (source_document) başarıyla aktarıldı.")


if __name__ == "__main__":
    import_excel_to_db()