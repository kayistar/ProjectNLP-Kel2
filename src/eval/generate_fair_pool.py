"""Bangun fair pooling lintas strategi chunking dan retriever.

Untuk setiap query, kandidat diambil dari:
  - 4 strategi chunking: fixed, heading, structure_aware, hierarchical
  - 3 retriever: BM25, dense, hybrid RRF
lalu digabung pada level dokumen. Label lama (dari anotasi + adjudikasi) dipakai
ulang; baris yang belum pernah dinilai dibiarkan kosong untuk dianotasi.

Contoh:
    # Fair pool dev, top-5 per sistem
    python src/eval/generate_fair_pool.py --prefix fairpool_dev --top-k 5

    # Pool lebih dalam untuk Q_052
    python src/eval/generate_fair_pool.py --query-ids Q_052 --top-k 12 --prefix q052_deep
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import re
import sys
from collections import defaultdict
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parents[2]
BENCH_DIR = BASE_DIR / "benchmark"
INDEX_ROOT = BASE_DIR / "warisai_dataset" / "indexes"

STRATEGIES = ["fixed", "heading", "structure_aware", "hierarchical"]
MODES = ["bm25", "dense", "hybrid"]
ANNOTATION_FIELDS = [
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
MASTER_FIELDS = [
    "query_id",
    "category",
    "query",
    "doc_id",
    "representative_chunk_id",
    "document_type",
    "heading",
    "page_start",
    "existing_label",
    "needs_annotation",
    "pool_sources",
]


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def load_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_existing_labels() -> dict[tuple[str, str], int]:
    """Label final level dokumen: (query_id, doc_id) -> 0/1/2 (maksimum)."""
    labels: dict[tuple[str, str], int] = {}
    pairs = [
        ("annotation_annotator_A.csv", "annotation_annotator_B.csv", "disagreement_log.csv"),
        ("pooling_annotator_A.csv", "pooling_annotator_B.csv", "disagreement_log_pooling.csv"),
    ]
    for file_a, file_b, file_log in pairs:
        rows_a = load_csv(BENCH_DIR / file_a)
        rows_b = {(r["query_id"], r["chunk_id"]): r for r in load_csv(BENCH_DIR / file_b)}
        logs = {(r["query_id"], r["chunk_id"]): r for r in load_csv(BENCH_DIR / file_log)}
        for row_a in rows_a:
            key = (row_a["query_id"], row_a["chunk_id"])
            row_b = rows_b.get(key)
            if not row_b:
                continue
            label = None
            if row_a["relevance_label"] == row_b["relevance_label"]:
                label = row_a["relevance_label"]
            else:
                log = logs.get(key)
                if log and log.get("status") == "RESOLVED":
                    label = log.get("adjudicated_label")
            if label not in ("0", "1", "2"):
                continue
            doc_key = (row_a["query_id"], row_a["doc_id"])
            labels[doc_key] = max(labels.get(doc_key, 0), int(label))
    return labels


class StrategyIndex:
    def __init__(self, strategy: str):
        self.strategy = strategy
        folder = INDEX_ROOT / strategy
        self.chunks = load_jsonl(folder / "chunks_meta.jsonl")
        with (folder / "bm25.pkl").open("rb") as f:
            self.bm25 = pickle.load(f)
        self.dense = faiss.read_index(str(folder / "dense.faiss"))
        self.doc_chunks: dict[str, list[int]] = defaultdict(list)
        for idx, chunk in enumerate(self.chunks):
            self.doc_chunks[chunk["doc_id"]].append(idx)


def rank_query(index: StrategyIndex, query: str, query_emb: np.ndarray, top_k: int) -> dict[str, list[int]]:
    # Fusion RRF memakai daftar yang lebih dalam (30), lalu dipotong ke top_k.
    depth = max(top_k, 30)
    bm = np.argsort(index.bm25.get_scores(tokenize(query)))[::-1][:depth]
    _, dense_ids = index.dense.search(query_emb.reshape(1, -1), depth)
    dn = dense_ids[0]

    rrf: dict[int, float] = defaultdict(float)
    for rank, ci in enumerate(bm, 1):
        rrf[int(ci)] += 1.0 / (60 + rank)
    for rank, ci in enumerate(dn, 1):
        if ci >= 0:
            rrf[int(ci)] += 1.0 / (60 + rank)
    hy = sorted(rrf, key=lambda ci: rrf[ci], reverse=True)[:top_k]
    return {
        "bm25": [int(x) for x in bm[:top_k]],
        "dense": [int(x) for x in dn[:top_k] if x >= 0],
        "hybrid": hy,
    }


def select_queries(query_ids: list[str] | None) -> list[dict]:
    if query_ids:
        wanted = set(query_ids)
        queries = [q for q in load_jsonl(BENCH_DIR / "queries_100.jsonl") if q["query_id"] in wanted]
        missing = wanted - {q["query_id"] for q in queries}
        if missing:
            raise SystemExit(f"Query tidak ditemukan: {sorted(missing)}")
        return queries
    return [
        q for q in load_jsonl(BENCH_DIR / "dev.jsonl")
        if q["answerability"] == "answerable"
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Bangun fair pool lintas strategi chunking/retriever.")
    parser.add_argument("--prefix", default="fairpool_dev", help="Prefix nama file output.")
    parser.add_argument("--top-k", type=int, default=5, help="Kandidat per strategi per retriever.")
    parser.add_argument("--query-ids", nargs="+", help="Query tertentu, mis. Q_052.")
    args = parser.parse_args()

    queries = select_queries(args.query_ids)
    existing = load_existing_labels()
    print(f"Query          : {len(queries)}")
    print(f"Top-k per sistem: {args.top_k}")
    print(f"Label lama     : {len(existing)} pasangan (query, doc)")

    model = SentenceTransformer("intfloat/multilingual-e5-small", local_files_only=True)
    q_embs = np.asarray(
        model.encode(["query: " + q["query"] for q in queries], normalize_embeddings=True),
        dtype="float32",
    )

    indexes = {strategy: StrategyIndex(strategy) for strategy in STRATEGIES}
    print("Index siap      :", ", ".join(f"{s}={len(i.chunks)}" for s, i in indexes.items()))

    annotation_rows = []
    master_rows = []
    per_query_new = {}

    for qi, query in enumerate(queries):
        pool: dict[str, dict] = {}
        for strategy in STRATEGIES:
            index = indexes[strategy]
            ranked = rank_query(index, query["query"], q_embs[qi], args.top_k)
            for mode in MODES:
                for rank, ci in enumerate(ranked[mode], 1):
                    chunk = index.chunks[ci]
                    doc_id = chunk["doc_id"]
                    source = f"{strategy}:{mode}:{rank}"
                    if doc_id not in pool:
                        pool[doc_id] = {
                            "best": (rank, STRATEGIES.index(strategy), MODES.index(mode)),
                            "chunk": chunk,
                            "sources": [source],
                        }
                    else:
                        pool[doc_id]["sources"].append(source)
                        if (rank, STRATEGIES.index(strategy), MODES.index(mode)) < pool[doc_id]["best"]:
                            pool[doc_id]["best"] = (rank, STRATEGIES.index(strategy), MODES.index(mode))
                            pool[doc_id]["chunk"] = chunk

        ordered = sorted(pool.items(), key=lambda item: (item[1]["best"], item[0]))
        sa = indexes["structure_aware"]
        sa_scores = sa.bm25.get_scores(tokenize(query["query"]))
        new_count = 0
        for rank, (doc_id, info) in enumerate(ordered, 1):
            # Passage bukti: pilih chunk structure_aware yang paling relevan
            # dengan query di dalam dokumen tersebut.
            if doc_id in sa.doc_chunks:
                best_ci = max(sa.doc_chunks[doc_id], key=lambda ci: sa_scores[ci])
                chunk = sa.chunks[best_ci]
            else:
                chunk = info["chunk"]
            key = (query["query_id"], doc_id)
            old_label = existing.get(key)
            needs = old_label is None
            if needs:
                new_count += 1
            master_rows.append({
                "query_id": query["query_id"],
                "category": query["category"],
                "query": query["query"],
                "doc_id": doc_id,
                "representative_chunk_id": chunk["chunk_id"],
                "document_type": chunk["document_type"],
                "heading": chunk["heading"],
                "page_start": chunk["page_start"],
                "existing_label": "" if old_label is None else str(old_label),
                "needs_annotation": "1" if needs else "0",
                "pool_sources": "; ".join(info["sources"]),
            })
            annotation_rows.append({
                "query_id": query["query_id"],
                "category": query["category"],
                "query": query["query"],
                "rank": rank,
                "chunk_id": chunk["chunk_id"],
                "doc_id": doc_id,
                "document_type": chunk["document_type"],
                "heading": chunk["heading"],
                "page_start": chunk["page_start"],
                "passage_preview": chunk["text"][:400].replace("\n", " "),
                "relevance_label": "" if old_label is None else str(old_label),
                "notes": "",
            })
        per_query_new[query["query_id"]] = new_count

    master_path = BENCH_DIR / f"{args.prefix}_master.csv"
    a_path = BENCH_DIR / f"{args.prefix}_annotator_A.csv"
    b_path = BENCH_DIR / f"{args.prefix}_annotator_B.csv"

    for path, rows, fields in [
        (master_path, master_rows, MASTER_FIELDS),
        (a_path, annotation_rows, ANNOTATION_FIELDS),
        (b_path, annotation_rows, ANNOTATION_FIELDS),
    ]:
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    total_new = sum(per_query_new.values())
    print(f"Pool dokumen   : {len(annotation_rows)}")
    print(f"Sudah berlabel : {len(annotation_rows) - total_new}")
    print(f"Baru           : {total_new}")
    print("Per query baru :", dict(per_query_new))
    print(f"Master         : {master_path}")
    print(f"Anotator A     : {a_path}")
    print(f"Anotator B     : {b_path}")


if __name__ == "__main__":
    main()
