"""Merge beberapa file qrels pada level dokumen (ambil relevance maksimum).

Dipakai setelah adjudikasi untuk menggabungkan qrels lama dengan qrels pooling /
structure-aware. Baris dengan pasangan (query_id, doc_id) yang sama digabung
menjadi satu, memakai relevance tertinggi. chunk_id dari baris dengan relevance
tertinggi dipertahankan.

Contoh:
    python src/eval/merge_qrels.py
    python src/eval/merge_qrels.py --inputs benchmark/qrels.tsv benchmark/qrels_pooling.tsv --out benchmark/qrels_all.tsv
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
BENCH_DIR = BASE_DIR / "benchmark"


def load_qrels(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        required = {"query_id", "chunk_id", "doc_id", "relevance"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Kolom qrels tidak lengkap di {path}: {sorted(missing)}")
        return list(reader)


def main() -> None:
    parser = argparse.ArgumentParser(description="Gabungkan file qrels pada level dokumen.")
    parser.add_argument(
        "--inputs",
        nargs="+",
        type=Path,
        default=[BENCH_DIR / "qrels.tsv", BENCH_DIR / "qrels_pooling.tsv"],
        help="File qrels input (default: qrels.tsv dan qrels_pooling.tsv).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=BENCH_DIR / "qrels_all.tsv",
        help="File qrels output (default: benchmark/qrels_all.tsv).",
    )
    args = parser.parse_args()

    inputs = [p if p.is_absolute() else BASE_DIR / p for p in args.inputs]
    out_path = args.out if args.out.is_absolute() else BASE_DIR / args.out

    merged: dict[tuple[str, str], tuple[int, str]] = {}
    raw_rows = 0
    duplicates = 0
    queries = set()

    for path in inputs:
        rows = load_qrels(path)
        raw_rows += len(rows)
        for row in rows:
            try:
                rel = int(row["relevance"])
            except (TypeError, ValueError):
                continue
            if rel <= 0:
                continue
            key = (row["query_id"], row["doc_id"])
            queries.add(row["query_id"])
            if key in merged:
                duplicates += 1
                old_rel, old_chunk = merged[key]
                if rel > old_rel:
                    merged[key] = (rel, row["chunk_id"])
            else:
                merged[key] = (rel, row["chunk_id"])

    out_rows = [
        {
            "query_id": qid,
            "chunk_id": chunk_id,
            "doc_id": doc_id,
            "relevance": str(rel),
        }
        for (qid, doc_id), (rel, chunk_id) in sorted(merged.items())
    ]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["query_id", "chunk_id", "doc_id", "relevance"],
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(out_rows)
    os.replace(tmp_path, out_path)

    dist = Counter(row["relevance"] for row in out_rows)
    print(f"Input files      : {', '.join(str(p) for p in inputs)}")
    print(f"Baris input      : {raw_rows}")
    print(f"Duplikat (q,doc) : {duplicates}")
    print(f"Output           : {out_path}")
    print(f"Baris unik       : {len(out_rows)} | query: {len(queries)}")
    print(f"Distribusi label : 1={dist.get('1', 0)} | 2={dist.get('2', 0)}")


if __name__ == "__main__":
    main()
