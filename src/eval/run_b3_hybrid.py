"""Run B3 (Hybrid RAG: structure_aware BM25 + Dense + RRF + Cross-Encoder Reranker + Metadata Filter)
and complete Ablation A2 (+Reranker) on fairpool dev qrels."""

from __future__ import annotations

import csv
import json
import math
import pickle
import re
import time
from collections import defaultdict
from pathlib import Path

import faiss
import numpy as np
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

BASE_DIR = Path(__file__).resolve().parents[2]
BENCH_DIR = BASE_DIR / "benchmark"
CONFIG_DIR = BASE_DIR / "configs"
IDX_DIR = BASE_DIR / "warisai_dataset" / "indexes" / "structure_aware"
RUNS_DIR = BASE_DIR / "runs"

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
EMBED_MODEL = "intfloat/multilingual-e5-small"
RERANK_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
SEED = 42
TOP_K = 4


def tokenize_bm25(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def try_parse_json(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def load_qrels(path: Path) -> dict[str, dict[str, int]]:
    qrels = defaultdict(dict)
    with path.open(encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            rel = int(r["relevance"])
            if rel > 0:
                qrels[r["query_id"]][r["doc_id"]] = max(qrels[r["query_id"]].get(r["doc_id"], 0), rel)
    return qrels


def eval_rankings(rankings: dict[str, list[str]], qrels: dict[str, dict[str, int]]) -> dict[str, float]:
    r5, r10, mrr10, ndcg10 = [], [], [], []
    for qid, rel_docs in qrels.items():
        if qid not in rankings:
            continue
        seen, ranked_docs = set(), []
        for did in rankings[qid]:
            if did not in seen:
                seen.add(did)
                ranked_docs.append(did)
        r5.append(sum(1 for d in ranked_docs[:5] if d in rel_docs) / len(rel_docs))
        r10.append(sum(1 for d in ranked_docs[:10] if d in rel_docs) / len(rel_docs))
        rr = 0.0
        for rank, d in enumerate(ranked_docs[:10], 1):
            if d in rel_docs:
                rr = 1.0 / rank
                break
        mrr10.append(rr)
        dcg = sum((1.0 / math.log2(rank + 1)) for rank, d in enumerate(ranked_docs[:10], 1) if d in rel_docs)
        idcg = sum((1.0 / math.log2(rank + 1)) for rank in range(1, min(len(rel_docs), 10) + 1))
        ndcg10.append(dcg / idcg if idcg > 0 else 0.0)
    n = max(1, len(r5))
    return {
        "n_queries": len(r5),
        "Recall@5": round(sum(r5) / n, 4),
        "Recall@10": round(sum(r10) / n, 4),
        "MRR@10": round(sum(mrr10) / n, 4),
        "nDCG@10": round(sum(ndcg10) / n, 4),
    }


def infer_doc_type_boost(query: str) -> str | None:
    """Lightweight metadata routing: boost normative KHI on direct Pasal queries, court_decision on putusan queries."""
    ql = query.lower()
    if any(k in ql for k in ("putusan", "hakim", "pengadilan agama", "pta", "kasasi", "amar")):
        return "court_decision"
    if re.search(r"\bpasal\s+\d+\b", ql) or "menurut khi" in ql:
        return "normative"
    return None


def main() -> None:
    torch.manual_seed(SEED)
    b3_dir = RUNS_DIR / "B3"
    b3_dir.mkdir(parents=True, exist_ok=True)

    prompts = json.loads((CONFIG_DIR / "prompts.json").read_text(encoding="utf-8"))
    dev_queries = [json.loads(l) for l in (BENCH_DIR / "dev.jsonl").open(encoding="utf-8") if l.strip()]
    qrels_path = BENCH_DIR / "qrels_fairpool_dev.tsv"
    if not qrels_path.exists():
        qrels_path = BENCH_DIR / "qrels_all.tsv"
    qrels = load_qrels(qrels_path)

    chunks = [json.loads(l) for l in (IDX_DIR / "chunks_meta.jsonl").open(encoding="utf-8")]
    with (IDX_DIR / "bm25.pkl").open("rb") as f:
        bm25 = pickle.load(f)
    faiss_idx = faiss.read_index(str(IDX_DIR / "dense.faiss"))

    print("Loading embedder and cross-encoder reranker on CPU...")
    embedder = SentenceTransformer(EMBED_MODEL, device="cpu", local_files_only=True)
    reranker = CrossEncoder(RERANK_MODEL, device="cpu")

    # Step 1: Run Hybrid + Reranker + Metadata Filter on all 30 dev queries and log A2 metrics
    bm25_ranks, dense_ranks, hybrid_ranks, rerank_ranks = {}, {}, {}, {}
    retrieved_top4: dict[str, list[dict]] = {}
    ret_lats, rerank_lats = [], []

    for q in dev_queries:
        qid = q["query_id"]
        qtxt = q["query"]

        t0 = time.perf_counter()
        bm_scores = bm25.get_scores(tokenize_bm25(qtxt))
        bm_top = np.argsort(bm_scores)[::-1][:30]

        q_emb = np.asarray(embedder.encode(["query: " + qtxt], normalize_embeddings=True), dtype="float32")
        _, dn_ids = faiss_idx.search(q_emb, 30)
        dn_top = [int(i) for i in dn_ids[0] if i >= 0]

        rrf = defaultdict(float)
        for rank, ci in enumerate(bm_top, 1):
            rrf[int(ci)] += 1.0 / (60 + rank)
        for rank, ci in enumerate(dn_top, 1):
            rrf[int(ci)] += 1.0 / (60 + rank)

        boost_type = infer_doc_type_boost(qtxt)
        if boost_type:
            for ci in list(rrf.keys()):
                if chunks[ci].get("document_type") == boost_type:
                    rrf[ci] *= 1.15

        hyb_top20 = sorted(rrf.keys(), key=lambda c: rrf[c], reverse=True)[:20]
        t_ret = time.perf_counter() - t0
        ret_lats.append(t_ret)

        t1 = time.perf_counter()
        pairs = [(qtxt, chunks[ci]["text"][:1000]) for ci in hyb_top20]
        ce_scores = reranker.predict(pairs)
        reranked_idx = [hyb_top20[i] for i in np.argsort(ce_scores)[::-1]]
        t_rr = time.perf_counter() - t1
        rerank_lats.append(t_rr)

        bm25_ranks[qid] = [chunks[int(ci)]["doc_id"] for ci in bm_top]
        dense_ranks[qid] = [chunks[int(ci)]["doc_id"] for ci in dn_top]
        hybrid_ranks[qid] = [chunks[int(ci)]["doc_id"] for ci in hyb_top20]
        rerank_ranks[qid] = [chunks[int(ci)]["doc_id"] for ci in reranked_idx]

        top_items = []
        for rank_pos, ci in enumerate(reranked_idx[:TOP_K]):
            c = chunks[int(ci)]
            orig_pos = hyb_top20.index(ci)
            top_items.append({
                "chunk_id": c["chunk_id"],
                "doc_id": c["doc_id"],
                "document_type": c["document_type"],
                "heading": c["heading"],
                "page": c["page_start"],
                "rerank_score": round(float(ce_scores[orig_pos]), 4),
                "text": c["text"],
            })
        retrieved_top4[qid] = top_items

    a2_report = {
        "qrels_used": qrels_path.name,
        "strategy": "structure_aware",
        "reranker": RERANK_MODEL,
        "avg_hybrid_latency_s": round(sum(ret_lats) / len(ret_lats), 3),
        "avg_rerank_latency_s": round(sum(rerank_lats) / len(rerank_lats), 3),
        "results": {
            "bm25": eval_rankings(bm25_ranks, qrels),
            "dense": eval_rankings(dense_ranks, qrels),
            "hybrid_rrf_meta": eval_rankings(hybrid_ranks, qrels),
            "hybrid_rrf_meta_rerank": eval_rankings(rerank_ranks, qrels),
        },
    }
    (RUNS_DIR / "retrieval_ablation_a2_reranker.json").write_text(json.dumps(a2_report, indent=2), encoding="utf-8")
    print("\n=== ABLATION A2 (+RERANKER) ON FAIRPOOL DEV ===")
    for k, v in a2_report["results"].items():
        print(f"  {k:24s}: {v}")
    print(f"  Avg hybrid lat={a2_report['avg_hybrid_latency_s']}s | Avg rerank lat={a2_report['avg_rerank_latency_s']}s")

    # Step 2: Run Qwen2.5-1.5B-Instruct (4-bit CUDA) for B3 generation on dev (n=30)
    use_cuda = torch.cuda.is_available()
    print(f"\nLoading {MODEL_NAME} on {'cuda 4-bit' if use_cuda else 'cpu'}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)
    if use_cuda:
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16
        )
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME, quantization_config=bnb_cfg, device_map="auto", local_files_only=True
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32, local_files_only=True)
    model.eval()

    p_cfg = prompts["B3_hybrid_rag"]
    rows = []
    for idx, q in enumerate(dev_queries):
        qid = q["query_id"]
        hits = retrieved_top4[qid]
        ctx = "\n\n".join(
            f"[{h['doc_id']} | {h['document_type']} | {h['heading']} | hal {h['page']}] {h['text'][:900]}"
            for h in hits
        )
        user_msg = p_cfg["user_template"].format(context=ctx, query=q["query"])
        messages = [{"role": "system", "content": p_cfg["system"]}, {"role": "user", "content": user_msg}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer([text], return_tensors="pt").to(model.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=512, do_sample=False)
        gen_lat = time.perf_counter() - t0
        gen_ids = out[0][inputs.input_ids.shape[1] :]
        raw = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        in_tok, out_tok = int(inputs.input_ids.shape[1]), int(len(gen_ids))
        del inputs, out
        if use_cuda:
            torch.cuda.empty_cache()

        parsed = try_parse_json(raw)
        total_lat = round(ret_lats[idx] + rerank_lats[idx] + gen_lat, 3)
        rows.append({
            "config": "B3",
            "query_id": qid,
            "category": q["category"],
            "answerability": q["answerability"],
            "query": q["query"],
            "retrieved_doc_ids": [h["doc_id"] for h in hits],
            "retrieved_headings": [h["heading"] for h in hits],
            "rerank_scores": [h["rerank_score"] for h in hits],
            "raw_output": raw,
            "parsed_json": parsed,
            "in_tokens": in_tok,
            "out_tokens": out_tok,
            "retrieval_latency_s": round(ret_lats[idx] + rerank_lats[idx], 3),
            "latency_s": total_lat,
        })
        v = (parsed or {}).get("verdict")
        print(f"[B3] {qid} [{q['category']:16s}] verdict={str(v):9s} out={out_tok:3d} lat={total_lat:5.2f}s docs={[h['doc_id'] for h in hits]}")

    (b3_dir / "dev_outputs.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
    )

    n = len(rows)
    json_ok = sum(1 for r in rows if r["parsed_json"] is not None) / n
    unans = [r for r in rows if r["answerability"] == "unanswerable"]
    ans = [r for r in rows if r["answerability"] == "answerable"]
    abstain_acc = sum(1 for r in unans if (r["parsed_json"] or {}).get("verdict") == "unknown") / max(1, len(unans))
    false_refusal = sum(1 for r in ans if (r["parsed_json"] or {}).get("verdict") == "unknown") / max(1, len(ans))
    has_cit = sum(1 for r in ans if len((r["parsed_json"] or {}).get("citations") or []) > 0) / max(1, len(ans))
    avg_lat = sum(r["latency_s"] for r in rows) / n
    khi_hits = sum(
        1
        for r in rows
        if r["category"] in ("pasal_definisi", "multi_hop") and any(d.startswith("KHI_") for d in r["retrieved_doc_ids"])
    )

    summary = {
        "config": "B3",
        "model": MODEL_NAME,
        "index": "structure_aware",
        "reranker": RERANK_MODEL,
        "seed": SEED,
        "max_new_tokens": 512,
        "json_valid": round(json_ok, 3),
        "abstain_acc_unans": round(abstain_acc, 3),
        "false_refusal_ans": round(false_refusal, 3),
        "citation_rate_ans": round(has_cit, 3),
        "khi_hit_pasal_mh": f"{khi_hits}/13",
        "avg_latency_s": round(avg_lat, 2),
    }
    (b3_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== B3 SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
