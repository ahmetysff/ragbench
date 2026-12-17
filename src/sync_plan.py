
import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import copy
import csv

from collections import Counter
from datetime import datetime
from pathlib import Path

import psycopg
from psycopg import sql

from db_config import DB_CONFIG
from chunker import CHUNK_CONFIGS, chunk_csv_document


def load_group(conn, source_table):

    group = conn.execute(
        """
        SELECT doc_id, version
        FROM csv_document_group
        WHERE source_table = %s
        """,
        (source_table,)
    ).fetchone()

    if group is None:
        raise ValueError("Grup bulunamadi.")

    rows = conn.execute(
        """
        SELECT doc_id, title, body
        FROM source_document
        WHERE source_file = %s
          AND source_table = %s
          AND is_deleted = FALSE
        ORDER BY doc_id
        """,
        (
            "ogrenci_metinler_temiz.csv",
            source_table
        )
    ).fetchall()

    return {
        "doc_id": group[0],
        "version": group[1],
        "title": source_table,
        "records": [
            {
                "doc_id": row[0],
                "title": row[1],
                "body": row[2].strip()
            }
            for row in rows
        ]
    }


def build_document(group):

    body = ""
    spans = []

    for record in group["records"]:

        if body:
            body += chr(10)

        start = len(body)

        body += (
            f"[{record['title']}] "
            f"{record['body']}"
        )

        end = len(body)

        spans.append({
            "source_id": record["title"],
            "original_doc_id": record["doc_id"],
            "start": start,
            "end": end
        })

    return {
        "doc_id": group["doc_id"],
        "version": group["version"],
        "title": group["title"],
        "body": body,
        "record_spans": spans
    }


def load_existing_chunks(conn, group_id, cfg):

    collection = "csv_v2_" + cfg["collection_name"]

    rows = conn.execute(
        sql.SQL("""
            SELECT id,
                   chunk_index,
                   content_hash,
                   doc_version,
                   metadata
            FROM {}
            WHERE doc_id = %s
            ORDER BY chunk_index
        """).format(
            sql.Identifier("public", collection)
        ),
        (group_id,)
    ).fetchall()

    return {
        str(row[0]): {
            "id": str(row[0]),
            "chunk_index": row[1],
            "content_hash": row[2].strip(),
            "doc_version": row[3],
            "metadata": row[4]
        }
        for row in rows
    }


def compare_chunks(existing, new_chunks):

    new_map = {
        chunk["id"]: chunk
        for chunk in new_chunks
    }

    if len(new_map) != len(new_chunks):
        raise ValueError("Tekrarlanan chunk ID.")

    actions = {
        "UNCHANGED": [],
        "METADATA_ONLY": [],
        "UPDATED": [],
        "INSERTED": [],
        "DELETED": []
    }

    for chunk_id, chunk in new_map.items():

        old = existing.get(chunk_id)

        if old is None:
            actions["INSERTED"].append(chunk)
            continue

        if old["content_hash"] != chunk["content_hash"]:
            actions["UPDATED"].append(chunk)
            continue

        old_meta = old["metadata"] or {}

        metadata_changed = (
            old["doc_version"] != chunk["doc_version"]
            or old_meta.get("source_ids")
                != chunk["source_ids"]
            or old_meta.get("original_doc_ids")
                != chunk["original_doc_ids"]
            or old_meta.get("start_char")
                != chunk["start_char"]
            or old_meta.get("end_char")
                != chunk["end_char"]
        )

        if metadata_changed:
            actions["METADATA_ONLY"].append(chunk)
        else:
            actions["UNCHANGED"].append(chunk)

    for chunk_id, old in existing.items():

        if chunk_id not in new_map:
            actions["DELETED"].append(old)

    return actions


def analyze_scenario(
    scenario,
    group,
    existing_by_config
):

    doc = build_document(group)

    rows = []
    totals = Counter()

    for cfg in CHUNK_CONFIGS:

        config_id = cfg["config_id"]

        existing = existing_by_config[config_id]

        chunks = chunk_csv_document(doc, cfg)

        actions = compare_chunks(
            existing,
            chunks
        )

        counts = {
            name: len(values)
            for name, values in actions.items()
        }

        required = (
            counts["UPDATED"]
            + counts["INSERTED"]
        )

        if (
            len(existing)
            + counts["INSERTED"]
            - counts["DELETED"]
            != len(chunks)
        ):
            raise ValueError("Chunk sayisi tutarsiz.")

        rows.append({
            "scenario": scenario,
            "collection": (
                "csv_v2_" + cfg["collection_name"]
            ),
            "old_chunks": len(existing),
            "new_chunks": len(chunks),
            **counts,
            "embedding_required": required
        })

        totals.update(counts)

    total_new = sum(
        row["new_chunks"] for row in rows
    )

    embedding_required = (
        totals["UPDATED"]
        + totals["INSERTED"]
    )

    saving = (
        100 * (
            1 - embedding_required / total_new
        )
        if total_new else 0
    )

    print()
    print("=" * 62)
    print("SENARYO:", scenario)
    print("=" * 62)

    for name in [
        "UNCHANGED",
        "METADATA_ONLY",
        "UPDATED",
        "INSERTED",
        "DELETED"
    ]:
        print(f"{name:<20}: {totals[name]}")

    print("Yeni toplam chunk:", total_new)
    print("Embedding gereken:", embedding_required)

    print(
        "Teorik embedding tasarrufu:",
        round(saving, 2),
        "%"
    )

    return rows


def main():

    print("=" * 62)
    print("CONTENT HASH - INCREMENTAL SYNC ANALYSIS")
    print("=" * 62)

    with psycopg.connect(**DB_CONFIG) as conn:

        conn.execute(
            "SET TRANSACTION ISOLATION LEVEL "
            "REPEATABLE READ, READ ONLY"
        )

        original = load_group(conn, "REQ")

        existing = {
            cfg["config_id"]: load_existing_chunks(
                conn,
                original["doc_id"],
                cfg
            )
            for cfg in CHUNK_CONFIGS
        }

    if len(original["records"]) != 231:
        raise ValueError(
            "231 gereksinim bekleniyor."
        )

    print("REQ kayit sayisi:", len(original["records"]))

    print(
        "Mevcut REQ chunk sayisi:",
        sum(len(v) for v in existing.values())
    )

    results = []

    # Scenario 1 - No change

    baseline = analyze_scenario(
        "NO_CHANGE",
        original,
        existing
    )

    if any(
        r["UPDATED"]
        or r["INSERTED"]
        or r["DELETED"]
        or r["METADATA_ONLY"]
        for r in baseline
    ):
        raise ValueError(
            "Baslangic verileri indekslerle uyusmuyor."
        )

    results.extend(baseline)

    # Scenario 2 - Insert

    inserted = copy.deepcopy(original)

    inserted["version"] += 1

    inserted["records"].append({
        "doc_id": -999999,
        "title": "SYNC-TEST",
        "body": (
            "Password must contain at least "
            "12 characters."
        )
    })

    results.extend(
        analyze_scenario(
            "INSERT",
            inserted,
            existing
        )
    )

    # Scenario 3 - Update last record

    updated = copy.deepcopy(original)

    updated["version"] += 1

    updated["records"][-1]["body"] = (
        "Password must contain at least 12 characters."
    )

    results.extend(
        analyze_scenario(
            "UPDATE",
            updated,
            existing
        )
    )

    # Scenario 4 - Delete last record

    deleted = copy.deepcopy(original)

    deleted["version"] += 1

    deleted["records"].pop()

    results.extend(
        analyze_scenario(
            "DELETE",
            deleted,
            existing
        )
    )

    # Scenario 5 - Update middle record

    middle = copy.deepcopy(original)

    middle["version"] += 1

    middle_index = len(middle["records"]) // 2

    middle["records"][middle_index]["body"] = (
        "Password must contain at least 12 characters."
    )

    results.extend(
        analyze_scenario(
            "UPDATE_MIDDLE",
            middle,
            existing
        )
    )

    if len(results) != 30:
        raise ValueError("30 sonuc bekleniyor.")

    output_dir = Path("exports")
    output_dir.mkdir(exist_ok=True)

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    output = output_dir / (
        f"sync_plan_{stamp}.csv"
    )

    with output.open(
        "x",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys())
        )

        writer.writeheader()
        writer.writerows(results)

    print()
    print("=" * 62)
    print("SYNC PLAN ANALIZI TAMAMLANDI")
    print("=" * 62)
    print("Senaryo sayisi: 5")
    print("Konfigurasyon: 6")
    print("Toplam analiz:", len(results))
    print("Embedding uretilmedi.")
    print("Veritabani degistirilmedi.")
    print("Dosya:", output)


if __name__ == "__main__":
    main()
