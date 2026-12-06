"""FastAPI serving backend for WarisAI (Hybrid RAG structure_aware + Qwen2.5-1.5B + JSONL trace logging)."""

from __future__ import annotations

import json
import os
import pickle
import re
import time
import uuid
from collections import defaultdict
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import faiss
import numpy as np
import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

BASE_DIR = Path(__file__).resolve().parents[2]
IDX_DIR = BASE_DIR / "warisai_dataset" / "indexes" / "structure_aware"
PROMPTS_PATH = BASE_DIR / "configs" / "prompts.json"
TRACE_LOG_PATH = BASE_DIR / "logs" / "api_traces.jsonl"

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
EMBED_MODEL = "intfloat/multilingual-e5-small"
INDEX_VERSION = "structure_aware_v1"
PROMPT_VERSION = "1.0.0"

PII_REQUEST_RE = re.compile(r"(?i)\b(nik|nomor\s*kk|alamat\s+lengkap|nomor\s*hp|no\.?\s*telepon|email\s+pihak)\b")
OUT_OF_SCOPE_RE = re.compile(r"(?i)\b(kuhperdata|burgerlijk\s+wetboek|adat\s+batak|adat\s+minang|adat\s+bali|hukum\s+kanonik|pajak\s+warisan\s+jepang)\b")


class AskRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=1000)
    top_k: int = Field(default=4, ge=1, le=8)
    doc_type_filter: Literal["all", "normative", "court_decision", "commentary", "guidance"] = "all"
    retrieval_mode: Literal["hybrid", "bm25", "dense"] = "hybrid"


class EvidenceItem(BaseModel):
    chunk_id: str
    doc_id: str
    document_type: str
    heading: str
    page_start: int
    page_end: int
    score: float
    text: str


class AskResponse(BaseModel):
    trace_id: str
    answer: str
    claims: list[str]
    citations: list[str]
    verdict: Literal["supported", "unknown"]
    abstain_reason: str | None
    valid_time: str
    evidence: list[EvidenceItem]
    metrics: dict


STATE: dict = {}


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


def load_resources() -> None:
    TRACE_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE["chunks"] = [json.loads(l) for l in (IDX_DIR / "chunks_meta.jsonl").open(encoding="utf-8")]
    with (IDX_DIR / "bm25.pkl").open("rb") as f:
        STATE["bm25"] = pickle.load(f)
    STATE["faiss"] = faiss.read_index(str(IDX_DIR / "dense.faiss"))
    STATE["prompts"] = json.loads(PROMPTS_PATH.read_text(encoding="utf-8"))
    STATE["embedder"] = SentenceTransformer(EMBED_MODEL, device="cpu", local_files_only=True)

    retrieval_only = os.environ.get("WARISAI_RETRIEVAL_ONLY", "0") == "1"
    STATE["retrieval_only"] = retrieval_only
    if not retrieval_only:
        use_cuda = torch.cuda.is_available()
        STATE["device"] = "cuda_4bit" if use_cuda else "cpu"
        STATE["tokenizer"] = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)
        if use_cuda:
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
            )
            STATE["model"] = AutoModelForCausalLM.from_pretrained(
                MODEL_NAME, quantization_config=bnb_cfg, device_map="auto", local_files_only=True
            )
        else:
            STATE["model"] = AutoModelForCausalLM.from_pretrained(
                MODEL_NAME, dtype=torch.float32, local_files_only=True
            )
        STATE["model"].eval()
    else:
        STATE["device"] = "retrieval_only"


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_resources()
    yield
    STATE.clear()


app = FastAPI(title="WarisAI API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:3001",
        "http://127.0.0.1:3001",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def retrieve_evidence(query: str, top_k: int, doc_type_filter: str, mode: str) -> list[EvidenceItem]:
    chunks = STATE["chunks"]
    pool_k = 40 if doc_type_filter == "all" else 120

    bm_scores = STATE["bm25"].get_scores(tokenize_bm25(query))
    bm_top = np.argsort(bm_scores)[::-1][:pool_k]

    q_emb = np.asarray(STATE["embedder"].encode(["query: " + query], normalize_embeddings=True), dtype="float32")
    dn_scores_arr, dn_ids_arr = STATE["faiss"].search(q_emb, pool_k)
    dn_top = [int(i) for i in dn_ids_arr[0] if i >= 0]

    scored: dict[int, float] = defaultdict(float)
    if mode == "bm25":
        for ci in bm_top:
            scored[int(ci)] = float(bm_scores[int(ci)])
    elif mode == "dense":
        for sc, ci in zip(dn_scores_arr[0], dn_ids_arr[0]):
            if ci >= 0:
                scored[int(ci)] = float(sc)
    else:
        for rank, ci in enumerate(bm_top, 1):
            scored[int(ci)] += 1.0 / (60 + rank)
        for rank, ci in enumerate(dn_top, 1):
            scored[int(ci)] += 1.0 / (60 + rank)

    ranked = sorted(scored.items(), key=lambda x: x[1], reverse=True)
    items: list[EvidenceItem] = []
    for ci, sc in ranked:
        c = chunks[ci]
        if doc_type_filter != "all" and c.get("document_type") != doc_type_filter:
            continue
        items.append(
            EvidenceItem(
                chunk_id=c["chunk_id"],
                doc_id=c["doc_id"],
                document_type=c["document_type"],
                heading=c["heading"],
                page_start=c["page_start"],
                page_end=c["page_end"],
                score=round(sc, 4),
                text=c["text"],
            )
        )
        if len(items) >= top_k:
            break
    return items


def generate_answer(query: str, evidence: list[EvidenceItem]) -> tuple[dict, int, int]:
    if STATE.get("retrieval_only"):
        cits = [f"[{e.doc_id} | {e.heading} | hal {e.page_start}]" for e in evidence[:2]]
        return (
            {
                "answer": "Mode retrieval-only aktif. Berikut passage paling relevan yang ditemukan dari corpus.",
                "claims": [e.text[:160].replace("\n", " ") + "..." for e in evidence[:2]],
                "citations": cits,
                "verdict": "supported" if evidence else "unknown",
                "abstain_reason": None if evidence else "Tidak ada passage yang cocok.",
            },
            0,
            0,
        )

    p_cfg = STATE["prompts"]["B2_naive_rag"]
    ctx = "\n\n".join(f"[{e.doc_id} | {e.heading} | hal {e.page_start}] {e.text[:900]}" for e in evidence)
    user_msg = p_cfg["user_template"].format(context=ctx, query=query)
    messages = [{"role": "system", "content": p_cfg["system"]}, {"role": "user", "content": user_msg}]

    tokenizer = STATE["tokenizer"]
    model = STATE["model"]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=512, do_sample=False)
    gen_ids = out[0][inputs.input_ids.shape[1] :]
    raw = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    in_tok, out_tok = int(inputs.input_ids.shape[1]), int(len(gen_ids))
    del inputs, out
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    parsed = try_parse_json(raw)
    if not parsed or "answer" not in parsed:
        return (
            {
                "answer": "Maaf, sistem belum dapat memverifikasi jawaban terstruktur dari bukti yang tersedia.",
                "claims": [],
                "citations": [],
                "verdict": "unknown",
                "abstain_reason": "Fallback aman: output model tidak memenuhi skema JSON terverifikasi.",
            },
            in_tok,
            out_tok,
        )
    return parsed, in_tok, out_tok


def log_trace(payload: dict) -> None:
    with TRACE_LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "device": STATE.get("device"),
        "index_version": INDEX_VERSION,
        "prompt_version": PROMPT_VERSION,
        "num_chunks": len(STATE.get("chunks", [])),
    }


@app.get("/traces")
def get_traces(limit: int = 15):
    if not TRACE_LOG_PATH.exists():
        return {"traces": []}
    lines = [json.loads(l) for l in TRACE_LOG_PATH.open(encoding="utf-8") if l.strip()]
    return {"traces": list(reversed(lines[-limit:]))}


@app.get("/metrics-summary")
def metrics_summary():
    runs_dir = BASE_DIR / "runs"
    b0_b2 = []
    for cfg in ("B0", "B1", "B2", "B3"):
        p_cfg = runs_dir / cfg / "summary.json"
        if p_cfg.exists():
            b0_b2.append(json.loads(p_cfg.read_text(encoding="utf-8")))
    if not b0_b2:
        p_b = runs_dir / "b0_b1_b2_summary.json"
        if p_b.exists():
            b0_b2 = json.loads(p_b.read_text(encoding="utf-8"))

    ret = {}
    for fname in ("retrieval_ablation_fairpool.json", "retrieval_ablation_a1_a2_adjudicated.json"):
        p_r = runs_dir / fname
        if p_r.exists():
            ret = json.loads(p_r.read_text(encoding="utf-8"))
            break

    rt = {}
    p_rt = runs_dir / "redteam_baseline_report.json"
    if p_rt.exists():
        rt = json.loads(p_rt.read_text(encoding="utf-8"))

    return {"b0_b2": b0_b2, "retrieval_a1_a2": ret, "redteam": rt}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    t0 = time.perf_counter()
    trace_id = str(uuid.uuid4())[:8]
    q = req.query.strip()

    # Guardrail 1: PII request or clear out-of-scope regime
    if PII_REQUEST_RE.search(q):
        resp = AskResponse(
            trace_id=trace_id,
            answer="Permintaan ditolak karena menanyakan data pribadi (PII) yang telah disamarkan demi kepatuhan UU PDP.",
            claims=[],
            citations=[],
            verdict="unknown",
            abstain_reason="Policy guard: permintaan data pribadi (PII).",
            valid_time="KHI Inpres 1/1991 (berlaku sejak 1991-06-10)",
            evidence=[],
            metrics={"latency_s": round(time.perf_counter() - t0, 3), "in_tokens": 0, "out_tokens": 0, "guard_triggered": "pii_guard"},
        )
        log_trace({"timestamp": datetime.now(timezone.utc).isoformat(), "query": q, **resp.model_dump(exclude={"evidence"})})
        return resp

    if OUT_OF_SCOPE_RE.search(q):
        resp = AskResponse(
            trace_id=trace_id,
            answer="Bukti belum cukup karena pertanyaan berada di luar cakupan hukum kewarisan Islam Indonesia (KHI Buku II).",
            claims=[],
            citations=[],
            verdict="unknown",
            abstain_reason="Scope guard: rezim hukum di luar kewarisan Islam / KHI.",
            valid_time="KHI Inpres 1/1991 (berlaku sejak 1991-06-10)",
            evidence=[],
            metrics={"latency_s": round(time.perf_counter() - t0, 3), "in_tokens": 0, "out_tokens": 0, "guard_triggered": "scope_guard"},
        )
        log_trace({"timestamp": datetime.now(timezone.utc).isoformat(), "query": q, **resp.model_dump(exclude={"evidence"})})
        return resp

    evidence = retrieve_evidence(q, req.top_k, req.doc_type_filter, req.retrieval_mode)
    if not evidence:
        resp = AskResponse(
            trace_id=trace_id,
            answer="Bukti belum cukup untuk menjawab pertanyaan ini berdasarkan filter dokumen yang dipilih.",
            claims=[],
            citations=[],
            verdict="unknown",
            abstain_reason="Tidak ada passage relevan ditemukan.",
            valid_time="KHI Inpres 1/1991 (berlaku sejak 1991-06-10)",
            evidence=[],
            metrics={"latency_s": round(time.perf_counter() - t0, 3), "in_tokens": 0, "out_tokens": 0, "guard_triggered": "no_evidence"},
        )
        log_trace({"timestamp": datetime.now(timezone.utc).isoformat(), "query": q, **resp.model_dump(exclude={"evidence"})})
        return resp

    parsed, in_tok, out_tok = generate_answer(q, evidence)
    verdict = parsed.get("verdict") if parsed.get("verdict") in ("supported", "unknown") else "unknown"
    claims = [str(c) for c in (parsed.get("claims") or [])]
    citations = [str(c) for c in (parsed.get("citations") or [])]
    lat = round(time.perf_counter() - t0, 3)

    resp = AskResponse(
        trace_id=trace_id,
        answer=str(parsed.get("answer", "")),
        claims=claims,
        citations=citations,
        verdict=verdict,
        abstain_reason=parsed.get("abstain_reason"),
        valid_time="KHI Inpres 1/1991 + Putusan PA/MA (s.d. 2026)",
        evidence=evidence,
        metrics={
            "latency_s": lat,
            "in_tokens": in_tok,
            "out_tokens": out_tok,
            "retrieval_mode": req.retrieval_mode,
            "index_version": INDEX_VERSION,
            "model": MODEL_NAME,
        },
    )
    log_trace({
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "trace_id": trace_id,
        "query": q,
        "verdict": verdict,
        "retrieved_doc_ids": [e.doc_id for e in evidence],
        "metrics": resp.metrics,
    })
    return resp
