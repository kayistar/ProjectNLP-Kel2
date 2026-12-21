"""Generate targeted pooling sheets (20 zero-relevant queries x top-3 structure_aware Hybrid RRF)."""

import csv
import json
import pickle
import re
from collections import defaultdict
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parents[2]
BENCH_DIR = BASE_DIR / "benchmark"
SA_IDX_DIR = BASE_DIR / "warisai_dataset" / "indexes" / "structure_aware"


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def main() -> None:
    qrels_qids = set()
    with (BENCH_DIR / "qrels.tsv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if int(r["relevance"]) > 0:
                qrels_qids.add(r["query_id"])

    all_queries = [json.loads(l) for l in (BENCH_DIR / "queries_100.jsonl").open(encoding="utf-8")]
    missing = [q for q in all_queries if q["answerability"] == "answerable" and q["query_id"] not in qrels_qids]
    print(f"Answerable queries with 0 relevant in qrels.tsv: {len(missing)}")

    chunks = [json.loads(l) for l in (SA_IDX_DIR / "chunks_meta.jsonl").open(encoding="utf-8")]
    with (SA_IDX_DIR / "bm25.pkl").open("rb") as f:
        bm25 = pickle.load(f)
    fidx = faiss.read_index(str(SA_IDX_DIR / "dense.faiss"))
    model = SentenceTransformer("intfloat/multilingual-e5-small", local_files_only=True)

    q_embs = np.asarray(model.encode(["query: " + q["query"] for q in missing], normalize_embeddings=True), dtype="float32")
    _, dense_ids = fidx.search(q_embs, 20)

    rows = []
    for qi, q in enumerate(missing):
        bm_top = np.argsort(bm25.get_scores(tokenize(q["query"])))[::-1][:20]
        dn_top = dense_ids[qi]
        rrf = defaultdict(float)
        for rank, ci in enumerate(bm_top, 1):
            rrf[int(ci)] += 1.0 / (60 + rank)
        for rank, ci in enumerate(dn_top, 1):
            if ci >= 0:
                rrf[int(ci)] += 1.0 / (60 + rank)
        top3 = sorted(rrf.keys(), key=lambda c: rrf[c], reverse=True)[:3]

        for rank, ci in enumerate(top3, 1):
            c = chunks[ci]
            rows.append({
                "query_id": q["query_id"],
                "category": q["category"],
                "query": q["query"],
                "rank": rank,
                "chunk_id": c["chunk_id"],
                "doc_id": c["doc_id"],
                "document_type": c["document_type"],
                "heading": c["heading"],
                "page_start": c["page_start"],
                "passage_preview": c["text"][:400].replace("\n", " "),
                "relevance_label": "",
                "notes": "",
            })

    fieldnames = list(rows[0].keys())
    for suffix in ["A", "B"]:
        out = BENCH_DIR / f"pooling_annotator_{suffix}.csv"
        with out.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)
    print(f"Generated pooling_annotator_A.csv and B.csv ({len(rows)} rows each)")


if __name__ == "__main__":
    main()
