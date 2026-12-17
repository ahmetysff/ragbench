from datetime import datetime
from pathlib import Path

import psycopg
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from db_config import DB_CONFIG


def main():
    with psycopg.connect(**DB_CONFIG) as conn:
        rows = conn.execute(
            """
            SELECT q.query_id, q.question, s.title, q.gold_text
            FROM query_set q
            JOIN source_document s ON s.doc_id = q.gold_doc_id
            WHERE s.source_file = %s
              AND s.is_deleted = FALSE
              AND q.is_impossible = FALSE
            ORDER BY q.query_id
            """,
            ("ogrenci_metinler_temiz.csv",),
        ).fetchall()

    if len(rows) != 80:
        raise SystemExit(f"80 soru bekleniyordu, {len(rows)} bulundu.")

    wb = Workbook()
    ws = wb.active
    ws.title = "Dogrulama"

    headers = [
        "Soru no",
        "Soru",
        "Kaynak kayit id",
        "Beklenen cevap (kayit icindeki metin)",
        "Dogru mu? (E/H)",
        "Duzeltme / not",
    ]
    ws.append(headers)

    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.fill = PatternFill("solid", fgColor="DDEBF7")
        cell.alignment = Alignment(wrap_text=True, vertical="center")

    for query_id, question, source_id, gold_text in rows:
        ws.append([query_id, question, source_id, gold_text, "", ""])

    widths = {"A": 9, "B": 55, "C": 16, "D": 60, "E": 16, "F": 40}
    for column, width in widths.items():
        ws.column_dimensions[column].width = width

    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")

    validation = DataValidation(type="list", formula1='"E,H"', allow_blank=True)
    ws.add_data_validation(validation)
    validation.add(f"E2:E{len(rows) + 1}")

    ws.freeze_panes = "A2"

    out = Path("exports")
    out.mkdir(exist_ok=True)
    path = out / f"ground_truth_dogrulama_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
    wb.save(path)

    print("Dosya olusturuldu:", path)
    print("Satir sayisi:", len(rows))


if __name__ == "__main__":
    main()