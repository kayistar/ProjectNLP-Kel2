"""Buat pool target untuk Q_052 (bukti/silsilah) dari index structure_aware.

Skor chunk = BM25(query) + bonus kata kunci:
  silsilah +10, bukti +5, penetapan ahli waris +3, keterangan saksi +3.
Satu chunk terbaik per dokumen diambil, lalu 15 dokumen teratas ditulis sebagai
lembar anotasi A/B kosong (belum berlabel).

Contoh:
    python src/eval/generate_q052_pool.py
"""

from __future__ import annotations

import csv
import json
import pickle
import re
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
BENCH_DIR = BASE_DIR / "benchmark"
INDEX_DIR = BASE_DIR / "warisai_dataset" / "indexes" / "structure_aware"
QUERY_ID = "Q_052"
TOP_DOCS = 15
FIELDS = [
    "query_id",
    "category",
    "query",
    "rank",
    "chunk_id",
    "doc_id",
    "document_type",
    "heading",
    "page_start",
    "passage_preview",
    "relevance_label",
    "notes",
]


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    chunks = [json.loads(line) for line in (INDEX_DIR / "chunks_meta.jsonl").open(encoding="utf-8") if line.strip()]
    with (INDEX_DIR / "bm25.pkl").open("rb") as f:
        bm25 = pickle.load(f)

    query = next(
        json.loads(line)
        for line in (BENCH_DIR / "queries_100.jsonl").open(encoding="utf-8")
        if line.strip() and json.loads(line)["query_id"] == QUERY_ID
    )
    scores = bm25.get_scores(tokenize(query["query"]))

    best_by_doc: dict[str, tuple[tuple[int, int, int, int], float, dict]] = {}
    for idx, chunk in enumerate(chunks):
        text = chunk["text"].lower()
        has_silsilah = "silsilah" in text
        has_bukti = "bukti" in text
        has_penetapan = "penetapan ahli waris" in text
        has_saksi = "keterangan saksi" in text
        bonus = 10 * has_silsilah + 5 * has_bukti + 3 * has_penetapan + 3 * has_saksi
        score = float(scores[idx]) + bonus
        priority = (int(has_silsilah), int(has_bukti), int(has_penetapan), int(has_saksi))
        doc_id = chunk["doc_id"]
        if doc_id not in best_by_doc or (priority, score) > (best_by_doc[doc_id][0], best_by_doc[doc_id][1]):
            best_by_doc[doc_id] = (priority, score, chunk)

    ranked_all = sorted(best_by_doc.values(), key=lambda item: item[1], reverse=True)
    ranked = ranked_all[:TOP_DOCS]

    # Pastikan dokumen yang eksplisit memuat "silsilah" + "bukti" ikut masuk.
    must_include = [
        item for item in ranked_all
        if item[0][0] and item[0][1] and item not in ranked
    ][:5]
    ranked = ranked + must_include

    rows = []
    for rank, (_priority, score, chunk) in enumerate(ranked, 1):
        rows.append({
            "query_id": query["query_id"],
            "category": query["category"],
            "query": query["query"],
            "rank": rank,
            "chunk_id": chunk["chunk_id"],
            "doc_id": chunk["doc_id"],
            "document_type": chunk["document_type"],
            "heading": chunk["heading"],
            "page_start": chunk["page_start"],
            "passage_preview": chunk["text"][:400].replace("\n", " "),
            "relevance_label": "",
            "notes": "",
        })

    for suffix in ["A", "B"]:
        path = BENCH_DIR / f"q052_deep_annotator_{suffix}.csv"
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        print(f"{path}: {len(rows)} kandidat")

    master = BENCH_DIR / "q052_deep_master.csv"
    with master.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["query_id", "query", "rank", "chunk_id", "doc_id", "score", "heading"],
        )
        writer.writeheader()
        for rank, (_priority, score, chunk) in enumerate(ranked, 1):
            writer.writerow({
                "query_id": QUERY_ID,
                "query": query["query"],
                "rank": rank,
                "chunk_id": chunk["chunk_id"],
                "doc_id": chunk["doc_id"],
                "score": round(score, 2),
                "heading": chunk["heading"],
            })
    print(f"{master}: {len(ranked)} dokumen")


if __name__ == "__main__":
    main()
