"""Import the SmartestQA CSV without loading vector database clients."""
import argparse
import csv
from html.parser import HTMLParser
from pathlib import Path

if __package__:
    from .db_config import DB_CONFIG
else:
    from db_config import DB_CONFIG

CSV_PATH = Path(__file__).resolve().parents[1] / "data/ogrenci_metinler_temiz.csv"


class DocumentText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []

    def handle_data(self, data):
        self.parts.append(data)


def read_records():
    records = {}
    with CSV_PATH.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            title, source, sheet, body = (row[k].strip() for k in ("id", "kaynak", "alan", "text"))
            if source == "DOC":
                parser = DocumentText()
                parser.feed(body)
                parser.close()
                body = " ".join(" ".join(parser.parts).split())
            if not all((title, source, sheet, body)) or title in records:
                raise ValueError(f"Missing field or duplicate ID: {title}")
            records[title] = (source, sheet, body)
    if not records:
        raise ValueError("Empty CSV")
    return records


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--check", action="store_true", help="Only compare CSV with PostgreSQL")
    check = args.parse_args().check
    print("CSV:", CSV_PATH, flush=True)
    records = read_records()
    print(f"{len(records)} records. Connecting to PostgreSQL...", flush=True)
    import psycopg

    with psycopg.connect(**DB_CONFIG, connect_timeout=5) as conn:
        conn.execute("SET LOCAL lock_timeout = '5s'")
        if not check:
            conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (CSV_PATH.name,))
        rows = conn.execute(
            """SELECT title, source_table, source_sheet, body, is_deleted
               FROM source_document WHERE source_file = %s""", (CSV_PATH.name,)
        ).fetchall()
        existing = set()
        for title, source, sheet, body, deleted in rows:
            if deleted or title in existing or records.get(title) != (source, sheet, body):
                raise ValueError(f"Unexpected, changed or duplicate database record: {title}")
            existing.add(title)
        missing = [(key, *value, CSV_PATH.name) for key, value in records.items() if key not in existing]
        print(f"Matched: {len(existing)}, missing: {len(missing)}", flush=True)
        if check and missing:
            raise SystemExit(1)
        if missing:
            with conn.cursor() as cur:
                cur.executemany(
                    """INSERT INTO source_document (title, source_table, source_sheet, body, source_file)
                       VALUES (%s, %s, %s, %s, %s)""", missing
                )
        counts = conn.execute(
            """SELECT source_table, count(*) FROM source_document
               WHERE source_file = %s GROUP BY source_table ORDER BY 1""", (CSV_PATH.name,)
        ).fetchall()
        if sum(n for _, n in counts) != len(records):
            raise ValueError("Row count mismatch")
    print(f"Inserted: {len(missing)}. PostgreSQL: {dict(counts)}")


if __name__ == "__main__":
    main()
