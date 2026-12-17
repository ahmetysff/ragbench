
import psycopg
from psycopg import sql

if __package__:
    from .db_config import DB_CONFIG
else:
    from db_config import DB_CONFIG


from collections.abc import Mapping


def calculate_collection_counts(docs=None, chunk_cache=None):

    import os

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    if __package__:
        from .chunker import CHUNK_CONFIGS, chunk_csv_document
    else:
        from chunker import CHUNK_CONFIGS, chunk_csv_document

    if docs is None:

        if __package__:
            from .runner import load_grouped_csv_documents
        else:
            from runner import load_grouped_csv_documents

        docs = load_grouped_csv_documents()

    if not docs:
        raise ValueError("Aktif CSV dokumani bulunamadi.")

    expected_sources = {
        r["original_doc_id"]
        for doc in docs
        for r in doc["record_spans"]
    }

    if not expected_sources:
        raise ValueError("Aktif kaynak kaydi bulunamadi.")

    collections = {}

    for cfg in CHUNK_CONFIGS:

        name = "csv_v2_" + cfg["collection_name"]

        chunks = []

        for doc in docs:
            chunks.extend(
                chunk_csv_document(doc, cfg)
            )

        chunk_ids = {
            c["id"] for c in chunks
        }

        covered_sources = {
            source_id
            for c in chunks
            for source_id in c["original_doc_ids"]
        }

        if len(chunk_ids) != len(chunks):
            raise ValueError(
                f"Tekrarlanan chunk ID: {name}"
            )

        if covered_sources != expected_sources:
            raise ValueError(
                f"Eksik kaynak kapsami: {name}"
            )

        if not chunks:
            raise ValueError(
                f"Bos koleksiyon: {name}"
            )

        collections[name] = len(chunks)

        if chunk_cache is not None:
            chunk_cache[name] = chunks

    return collections


class DynamicCollections(Mapping):

    def __init__(self):
        self._counts = None
        self._chunks = {}

    def refresh(self):

        new_chunks = {}

        new_counts = calculate_collection_counts(
            chunk_cache=new_chunks
        )

        self._counts = new_counts
        self._chunks = new_chunks

        return dict(self._counts)

    def get_source_chunks(self, name):

        self._load()

        if name not in self._chunks:
            raise ValueError("Bilinmeyen koleksiyon.")

        return self._chunks[name]

    def _load(self):

        if self._counts is None:
            self.refresh()

        return self._counts

    def __getitem__(self, key):
        return self._load()[key]

    def __iter__(self):
        return iter(self._load())

    def __len__(self):
        return len(self._load())


COLLECTIONS = DynamicCollections()


def load_source_positions(conn):

    rows = conn.execute(
        """
        SELECT doc_id, title, body, source_table
        FROM source_document
        WHERE source_file = %s
          AND is_deleted = FALSE
        ORDER BY doc_id
        """,
        ("ogrenci_metinler_temiz.csv",)
    ).fetchall()

    groups = {}
    positions = {}

    for doc_id, title, body, source_table in rows:

        body = body.strip()
        prefix = f"[{title}] "

        current = groups.get(source_table, "")

        if current:
            current += chr(10)

        start = len(current) + len(prefix)

        groups[source_table] = current + prefix + body

        positions[doc_id] = {
            "title": title,
            "body": body,
            "source_table": source_table,
            "start": start,
            "end": start + len(body)
        }

    if not positions:
        raise ValueError("Aktif kaynak kaydi bulunamadi.")

    if len(positions) != len(rows):
        raise ValueError("Tekrarlanan kaynak kimligi.")

    return positions, groups


def load_gold_questions(conn, positions):

    rows = conn.execute(
        """
        SELECT q.query_id,
               q.question,
               q.gold_doc_id,
               q.gold_text
        FROM query_set q
        JOIN source_document s
            ON q.gold_doc_id = s.doc_id
        WHERE s.source_file = %s
          AND s.is_deleted = FALSE
          AND q.is_impossible = FALSE
        ORDER BY q.query_id
        """,
        ("ogrenci_metinler_temiz.csv",)
    ).fetchall()

    questions = []

    for qid, question, doc_id, gold_text in rows:

        source = positions[doc_id]
        body = source["body"]

        if not gold_text:
            raise ValueError(f"Bos gold text: {qid}")

        if body.count(gold_text) != 1:
            raise ValueError(
                f"Gold text konumu belirsiz: {qid}"
            )

        relative_start = body.index(gold_text)
        start = source["start"] + relative_start
        end = start + len(gold_text)

        questions.append({
            "query_id": qid,
            "question": question,
            "gold_doc_id": doc_id,
            "gold_text": gold_text,
            "source_id": source["title"],
            "source_table": source["source_table"],
            "gold_start": start,
            "gold_end": end
        })

    if len(questions) != 80:
        raise ValueError("80 soru bekleniyor.")

    return questions


def build_gold_map(conn, collection, questions, groups):

    if collection not in COLLECTIONS:
        raise ValueError("Gecersiz koleksiyon.")

    chunks = sorted(
        [
            (
                c["id"],
                c["chunk_text"],
                c
            )
            for c in COLLECTIONS.get_source_chunks(collection)
        ],
        key=lambda row: (
            row[2]["doc_id"],
            row[2]["chunk_index"]
        )
    )

    if len(chunks) != COLLECTIONS[collection]:
        raise ValueError(
            f"Chunk sayisi uyusmuyor: {collection}"
        )

    for chunk_id, text, meta in chunks:

        source_table = meta["source_table"]
        a = meta["start_char"]
        b = meta["end_char"]

        if groups[source_table][a:b] != text:
            raise ValueError(
                f"Chunk icerigi uyusmuyor: {chunk_id}"
            )

    gold_map = {}

    for q in questions:

        candidates = []

        gold_start = q["gold_start"]
        gold_end = q["gold_end"]
        gold_length = gold_end - gold_start

        for chunk_id, text, meta in chunks:

            if meta["source_table"] != q["source_table"]:
                continue

            if q["gold_doc_id"] not in meta["original_doc_ids"]:
                continue

            chunk_start = meta["start_char"]
            chunk_end = meta["end_char"]

            overlap = max(
                0,
                min(gold_end, chunk_end)
                - max(gold_start, chunk_start)
            )

            if overlap > 0:
                candidates.append(
                    (str(chunk_id), overlap)
                )

        if not candidates:
            raise ValueError(
                f"Eslesen chunk bulunamadi: {q['query_id']}"
            )

        best = max(length for _, length in candidates)

        correct_ids = [
            chunk_id
            for chunk_id, length in candidates
            if length == best
        ]

        gold_map[q["query_id"]] = {
            "correct_chunk_ids": correct_ids,
            "match_type": (
                "full" if best == gold_length else "partial"
            ),
            "coverage": best / gold_length,
            "matched_chars": best,
            "gold_chars": gold_length,
            "source_id": q["source_id"]
        }

    return gold_map


def prepare_gold_maps():

    maps = {}

    with psycopg.connect(**DB_CONFIG) as conn:

        conn.execute("SET TRANSACTION READ ONLY")

        positions, groups = load_source_positions(conn)

        questions = load_gold_questions(
            conn,
            positions
        )

        for collection in COLLECTIONS:

            maps[collection] = build_gold_map(
                conn,
                collection,
                questions,
                groups
            )

    return questions, maps


def main():

    questions, maps = prepare_gold_maps()

    print("=" * 60)
    print("UC-03 GOLD CHUNK DOGRULAMA")
    print("=" * 60)

    total = 0
    total_partial = 0
    total_correct = 0

    for name, gold_map in maps.items():

        full = sum(
            x["match_type"] == "full"
            for x in gold_map.values()
        )

        partial = sum(
            x["match_type"] == "partial"
            for x in gold_map.values()
        )

        multiple = sum(
            len(x["correct_chunk_ids"]) > 1
            for x in gold_map.values()
        )

        correct_count = sum(
            len(x["correct_chunk_ids"])
            for x in gold_map.values()
        )

        print()
        print("Koleksiyon:", name)
        print("Tam cevap:", full)
        print("Bolunmus cevap:", partial)
        print("Coklu dogru chunk:", multiple)
        print("Toplam dogru chunk:", correct_count)
        print("Eslesen soru:", len(gold_map), "/ 80")

        if len(gold_map) != 80:
            raise ValueError("Eksik soru eslesmesi.")

        total += len(gold_map)
        total_partial += partial
        total_correct += correct_count

    print()
    print("=" * 60)
    print("UC-03 DOGRULAMA TAMAMLANDI")
    print("Toplam soru:", len(questions))
    print("Toplam konfigurasyon:", len(maps))
    print("Toplam eslesme:", total)
    print("Bolunmus cevap eslesmesi:", total_partial)
    print("Toplam dogru chunk:", total_correct)
    print("=" * 60)


if __name__ == "__main__":
    main()
