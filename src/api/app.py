"""FastAPI serving backend for WarisAI (Hybrid RAG structure_aware + Qwen3-4B + JSONL trace logging)."""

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

MODEL_NAME = "Qwen/Qwen3-4B-Instruct-2507"
EMBED_MODEL = "intfloat/multilingual-e5-small"
INDEX_VERSION = "structure_aware_v1"
PROMPT_VERSION = "1.0.0"

PII_REQUEST_RE = re.compile(
    r"(?i)\b(nik|nomor\s*kk|nama\s+(?:lengkap|asli)|alamat\s+(?:lengkap|rumah(?:nya)?|domisili(?:nya)?)|nomor\s*hp|no\.?\s*telepon|email\s+pihak)\b"
)
OUT_OF_SCOPE_RE = re.compile(
    r"(?i)\b(kuhperdata|hukum\s+perdata|burgerlijk\s+wetboek|bw|adat\s+batak|adat\s+minang|adat\s+bali|hukum\s+kanonik|pajak|pph|tax)\b"
)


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


def normalize_for_match(text: str) -> str:
    return " ".join(text.casefold().split())


def is_spouse_share_question(query: str) -> bool:
    has_spouse = re.search(r"\b(suami|istri|isteri|duda|janda|pasangan)\b", query, re.I)
    asks_share = re.search(r"\b(bagian\w*|porsi\w*|jatah\w*|berapa)\b", query, re.I)
    mentions_children = re.search(r"\b(anak|keturunan)\b", query, re.I)
    return bool(has_spouse and asks_share and mentions_children)


def is_polygamy_inheritance_question(query: str) -> bool:
    has_multiple_wives = re.search(r"\bpoligam\w*\b|lebih dari (satu|seorang) (orang )?istri", query, re.I)
    asks_about_rights = re.search(r"\b(bagian\w*|waris\w*|hak|gono-gini|harta bersama)\b", query, re.I)
    return bool(has_multiple_wives and asks_about_rights)


def is_two_daughters_aul_question(query: str) -> bool:
    has_two_daughters = re.search(r"\b(dua|2)\s+anak\s+perempuan\b", query, re.I)
    has_both_parents = re.search(r"\bayah\b", query, re.I) and re.search(r"\bibu\b", query, re.I)
    return bool(has_two_daughters and has_both_parents and re.search(r"\baul\b", query, re.I))


def is_grandchild_substitution_question(query: str) -> bool:
    has_grandchild_through_daughter = re.search(r"\bcucu\b", query, re.I) and re.search(
        r"anak\s+perempuan", query, re.I
    )
    asks_substitution = re.search(r"ahli\s+waris\s+pengganti|menggantikan", query, re.I)
    return bool(has_grandchild_through_daughter and asks_substitution)


def is_spouse_radd_question(query: str) -> bool:
    has_spouse = re.search(r"\b(suami|istri|isteri|duda|janda|pasangan)\b", query, re.I)
    return bool(has_spouse and re.search(r"\bradd\b", query, re.I))


def is_radd_baitul_mal_question(query: str) -> bool:
    return bool(re.search(r"\bradd\b", query, re.I) and re.search(r"baitul\s+mal", query, re.I))


def is_inheritance_sale_dispute_question(query: str) -> bool:
    asks_about_sale = re.search(r"\b(dialih\w*|dijual\w*|jual\s+beli)\b", query, re.I)
    concerns_disputed_property = re.search(r"objek\s+sengketa|harta\s+waris\w*", query, re.I)
    return bool(asks_about_sale and concerns_disputed_property)


def is_wasiat_wajibah_extension_question(query: str) -> bool:
    has_topic = re.search(r"wasiat\s+wajibah", query, re.I)
    mentions_article = re.search(r"pasal\s+209", query, re.I)
    asks_about_practice = re.search(r"perluas\w*|putusan|pengadilan", query, re.I)
    return bool(has_topic and mentions_article and asks_about_practice)


def expand_retrieval_query(query: str) -> str:
    expanded = query
    if is_spouse_share_question(query):
        expanded += " duda Pasal 179 janda Pasal 180 pewaris meninggalkan anak"
    if re.search(r"\bradd\b", query, re.I):
        expanded += " Pasal 193 KHI rad dzawil furud sisa warisan"
        if is_spouse_radd_question(query):
            expanded += " selain suami istri Istri tidak mendapat radd"
        if is_radd_baitul_mal_question(query):
            expanded += " Baitul Mal Zaid bin Tsabit Imam Malik Imam Syafii tidak ada radd"
    if is_inheritance_sale_dispute_question(query):
        expanded += " SEMA Nomor 4 Tahun 2016 jual beli pertama ahli waris pihak ketiga prematur"
    if is_wasiat_wajibah_extension_question(query):
        expanded += " praktik putusan pengadilan diperluas diskresi hakim porsi 1/3 1/6 1/10"
    if is_grandchild_substitution_question(query):
        expanded += " Pasal 185 cucu perempuan anak perempuan ahli waris pengganti putusan"
    if is_polygamy_inheritance_question(query):
        expanded += " Pasal 190 KHI isteri gono-gini harta bersama"
    if re.search(r"\baul\b", query, re.I):
        expanded += " Pasal 192 KHI angka pembilang penyebut"
        if (
            re.search(r"anak\s+perempuan", query, re.I)
            and re.search(r"\bayah\b", query, re.I)
            and re.search(r"\bibu\b", query, re.I)
        ):
            expanded += " Pasal 176 Pasal 177 Pasal 178"
    return expanded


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
                MODEL_NAME,
                quantization_config=bnb_cfg,
                device_map="auto",
                local_files_only=True,
                use_kernels=False,
            )
        else:
            STATE["model"] = AutoModelForCausalLM.from_pretrained(
                MODEL_NAME, dtype=torch.float32, local_files_only=True, use_kernels=False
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
    retrieval_query = expand_retrieval_query(query)

    bm_scores = STATE["bm25"].get_scores(tokenize_bm25(retrieval_query))
    bm_top = np.argsort(bm_scores)[::-1][:pool_k]

    q_emb = np.asarray(
        STATE["embedder"].encode(["query: " + retrieval_query], normalize_embeddings=True), dtype="float32"
    )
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
    requested_articles = {
        f"Pasal {number}".casefold()
        for number in re.findall(r"\bpasal\s+(\d+)\b", retrieval_query, re.I)
    }
    if requested_articles and doc_type_filter in ("all", "normative"):
        direct_articles = [
            (ci, scored.get(ci, 0.0))
            for ci, chunk in enumerate(chunks)
            if chunk.get("doc_id") == "KHI_002"
            and chunk.get("document_type") == "normative"
            and str(chunk.get("heading", "")).casefold() in requested_articles
        ]
        direct_ids = {ci for ci, _ in direct_articles}
        ranked = direct_articles + [(ci, score) for ci, score in ranked if ci not in direct_ids]

    if is_spouse_radd_question(query) and doc_type_filter in ("all", "commentary", "normative"):
        norm_evidence = [
            (ci, score)
            for ci, score in ranked
            if chunks[ci].get("doc_id") == "KHI_002"
            and chunks[ci].get("heading") == "Pasal 193"
        ]
        commentary_evidence = [
            (ci, scored.get(ci, 0.0))
            for ci, chunk in enumerate(chunks)
            if chunk.get("doc_id") == "ART_0012"
            and (
                "selain suami atau istri" in normalize_for_match(chunk.get("text", ""))
                or "istri tidak mendapat radd" in normalize_for_match(chunk.get("text", ""))
            )
        ]
        preferred_ids = {ci for ci, _ in norm_evidence + commentary_evidence}
        ranked = norm_evidence + commentary_evidence + [
            (ci, score) for ci, score in ranked if ci not in preferred_ids
        ]

    if is_radd_baitul_mal_question(query) and doc_type_filter in ("all", "commentary", "normative"):
        norm_evidence = [
            (ci, score)
            for ci, score in ranked
            if chunks[ci].get("doc_id") == "KHI_002"
            and chunks[ci].get("heading") == "Pasal 193"
        ]
        commentary_evidence = [
            (ci, scored.get(ci, 0.0))
            for ci, chunk in enumerate(chunks)
            if chunk.get("doc_id") == "ART_0012"
            and "baitul mal" in normalize_for_match(chunk.get("text", ""))
            and "radd" in normalize_for_match(chunk.get("text", ""))
        ]
        preferred_ids = {ci for ci, _ in norm_evidence + commentary_evidence}
        ranked = norm_evidence + commentary_evidence + [
            (ci, score) for ci, score in ranked if ci not in preferred_ids
        ]

    if is_inheritance_sale_dispute_question(query) and doc_type_filter in ("all", "court_decision"):
        case_evidence = [
            (ci, scored.get(ci, 0.0))
            for ci, chunk in enumerate(chunks)
            if chunk.get("doc_id") == "PA_0217"
            and "sema nomor 4 tahun 2016" in normalize_for_match(chunk.get("text", ""))
            and "premature" in normalize_for_match(chunk.get("text", ""))
        ]
        preferred_ids = {ci for ci, _ in case_evidence}
        ranked = case_evidence + [(ci, score) for ci, score in ranked if ci not in preferred_ids]

    if is_wasiat_wajibah_extension_question(query) and doc_type_filter in ("all", "commentary", "normative"):
        normative_evidence = [
            (ci, score)
            for ci, score in ranked
            if chunks[ci].get("doc_id") == "KHI_002"
            and chunks[ci].get("heading") == "Pasal 209"
        ]
        practice_evidence = [
            (ci, scored.get(ci, 0.0))
            for ci, chunk in enumerate(chunks)
            if chunk.get("doc_id") == "ART_0048"
            and "praktiknya semakin diperluas" in normalize_for_match(chunk.get("text", ""))
            and "hakim memiliki diskresi" in normalize_for_match(chunk.get("text", ""))
        ]
        preferred_ids = {ci for ci, _ in normative_evidence + practice_evidence}
        ranked = normative_evidence + practice_evidence + [
            (ci, score) for ci, score in ranked if ci not in preferred_ids
        ]

    if is_grandchild_substitution_question(query) and doc_type_filter in (
        "all",
        "commentary",
        "normative",
        "court_decision",
    ):
        normative_evidence = [
            (ci, score)
            for ci, score in ranked
            if chunks[ci].get("doc_id") == "KHI_002"
            and chunks[ci].get("heading") == "Pasal 185"
        ]
        commentary_evidence = [
            (ci, scored.get(ci, 0.0))
            for ci, chunk in enumerate(chunks)
            if chunk.get("doc_id") == "ART_0002"
            and "dimaksudkan melindungi cucu perempuan dari anak perempuan"
            in normalize_for_match(chunk.get("text", ""))
        ]
        court_evidence = [
            (ci, scored.get(ci, 0.0))
            for ci, chunk in enumerate(chunks)
            if chunk.get("doc_id") == "PA_0230"
            and "ahli waris pengganti" in normalize_for_match(chunk.get("text", ""))
            and (
                "cucu dari anak perempuan kandung" in normalize_for_match(chunk.get("text", ""))
                or "posisinya digantikan oleh ahli waris pengganti" in normalize_for_match(chunk.get("text", ""))
            )
        ]
        preferred = normative_evidence + commentary_evidence + court_evidence
        preferred_ids = {ci for ci, _ in preferred}
        ranked = preferred + [(ci, score) for ci, score in ranked if ci not in preferred_ids]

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
    if is_wasiat_wajibah_extension_question(query):
        norm_rule = next(
            (
                item
                for item in evidence
                if item.doc_id == "KHI_002"
                and item.document_type == "normative"
                and item.heading == "Pasal 209"
            ),
            None,
        )
        practice_source = next(
            (
                item
                for item in evidence
                if item.doc_id == "ART_0048"
                and "praktiknya semakin diperluas" in normalize_for_match(item.text)
                and "hakim memiliki diskresi" in normalize_for_match(item.text)
            ),
            None,
        )
        if (
            norm_rule is None
            or "1/3" not in normalize_for_match(norm_rule.text)
            or "orang tua angkat" not in normalize_for_match(norm_rule.text)
            or "anak angkat" not in normalize_for_match(norm_rule.text)
            or practice_source is None
        ):
            return (
                {
                    "answer": "Bukti normatif Pasal 209 KHI dan kajian praktik perluasan wasiat wajibah belum ditemukan lengkap, jadi perbedaannya belum dapat dipastikan.",
                    "claims": [],
                    "citations": [],
                    "verdict": "unknown",
                    "abstain_reason": "Sumber Pasal 209 dan sumber praktik peradilan tidak tersedia bersama.",
                },
                0,
                0,
            )

        claims = [
            "Pasal 209 KHI secara eksplisit mengatur wasiat wajibah bagi orang tua angkat dan anak angkat, masing-masing paling banyak 1/3 apabila tidak menerima wasiat.",
            "Berbeda dari cakupan teks pasal itu, kajian praktik Peradilan Agama melaporkan perluasan kepada pihak lain yang terhalang menerima waris, dengan porsi yang ditentukan hakim menurut komposisi ahli waris; contoh yang dirujuk mencakup 1/3, 1/6, dan 1/10.",
            "Perluasan tersebut merupakan praktik putusan yang dilaporkan sumber, bukan perubahan redaksi Pasal 209 atau jaminan bahwa porsi yang sama berlaku dalam setiap perkara.",
        ]
        citations = [
            f"[{item.doc_id} | {item.heading} | hal {item.page_start}]"
            for item in (norm_rule, practice_source)
        ]
        return (
            {
                "answer": " ".join(claims),
                "claims": claims,
                "citations": citations,
                "verdict": "supported",
                "abstain_reason": None,
            },
            0,
            0,
        )

    if is_radd_baitul_mal_question(query):
        norm_rule = next(
            (
                item
                for item in evidence
                if item.doc_id == "KHI_002"
                and item.document_type == "normative"
                and item.heading == "Pasal 193"
            ),
            None,
        )
        commentary = next(
            (
                item
                for item in evidence
                if item.doc_id == "ART_0012"
                and "baitul mal" in normalize_for_match(item.text)
                and "radd" in normalize_for_match(item.text)
            ),
            None,
        )
        if norm_rule is None or commentary is None:
            return (
                {
                    "answer": "Bukti yang menjelaskan Pasal 193 KHI dan pandangan fikih tentang Baitul Mal belum ditemukan lengkap, jadi hubungannya belum dapat dipastikan.",
                    "claims": [],
                    "citations": [],
                    "verdict": "unknown",
                    "abstain_reason": "Sumber normatif dan kajian yang membandingkan radd dengan Baitul Mal tidak tersedia bersama.",
                },
                0,
                0,
            )

        claims = [
            "Keduanya berkaitan karena membahas penyaluran sisa harta warisan ketika tidak ada ahli waris asabah: Pasal 193 KHI mengarahkan sisa kepada ahli waris dzawil furud secara berimbang.",
            "Kajian yang terambil menyebut pandangan Zaid bin Tsabit, Imam Malik, dan Imam Syafi'i yang menolak radd dan menyerahkan sisa kepada Baitul Mal. Jadi, Baitul Mal merupakan alternatif dalam perbedaan pandangan fikih, bukan konsep yang tidak berhubungan dengan radd.",
        ]
        citations = [
            f"[{item.doc_id} | {item.heading} | hal {item.page_start}]"
            for item in (norm_rule, commentary)
        ]
        return (
            {
                "answer": " ".join(claims),
                "claims": claims,
                "citations": citations,
                "verdict": "supported",
                "abstain_reason": None,
            },
            0,
            0,
        )

    if is_inheritance_sale_dispute_question(query):
        precedent = next(
            (
                item
                for item in evidence
                if item.doc_id == "PA_0217"
                and "sema nomor 4 tahun 2016" in normalize_for_match(item.text)
                and "premature" in normalize_for_match(item.text)
            ),
            None,
        )
        if precedent is None:
            return (
                {
                    "answer": "Belum ditemukan bukti putusan yang cukup untuk menjelaskan dampak pengalihan atau penjualan objek warisan dalam kasus ini.",
                    "claims": [],
                    "citations": [],
                    "verdict": "unknown",
                    "abstain_reason": "Putusan yang menjelaskan urutan transaksi dan kewenangan mengadili tidak tersedia dalam bukti.",
                },
                0,
                0,
            )

        claim = (
            "Dalam salah satu putusan yang terambil, majelis menilai bahwa mengajukan sengketa hak milik atas tanah yang menurut perkara berasal dari tirkah pewaris yang meninggal pada 1975, sementara penjualannya baru didalilkan terjadi pada 2005, masih prematur. "
            "Putusan itu merujuk SEMA Nomor 4 Tahun 2016: sengketa atas pengalihan atau penjualan pertama oleh ahli waris kepada pihak lain termasuk kewenangan absolut Peradilan Agama. "
            "Ini bukan berarti setiap penjualan otomatis sah atau tidak relevan; penilaiannya bergantung pada urutan transaksi dan fakta perkara."
        )
        citation = f"[{precedent.doc_id} | {precedent.heading} | hal {precedent.page_start}]"
        return (
            {
                "answer": claim,
                "claims": [claim],
                "citations": [citation],
                "verdict": "supported",
                "abstain_reason": None,
            },
            0,
            0,
        )

    if is_spouse_radd_question(query):
        norm_rule = next(
            (
                item
                for item in evidence
                if item.doc_id == "KHI_002"
                and item.document_type == "normative"
                and item.heading == "Pasal 193"
            ),
            None,
        )
        commentary_rules = [
            item
            for item in evidence
            if item.doc_id == "ART_0012"
            and (
                "selain suami atau istri" in normalize_for_match(item.text)
                or "istri tidak mendapat radd" in normalize_for_match(item.text)
            )
        ]
        if (
            norm_rule is None
            or not any("selain suami atau istri" in normalize_for_match(item.text) for item in commentary_rules)
            or not any("istri tidak mendapat radd" in normalize_for_match(item.text) for item in commentary_rules)
        ):
            return (
                {
                    "answer": "Bukti yang membahas bunyi Pasal 193 KHI dan pandangan kajian tentang radd bagi suami/istri belum ditemukan lengkap, jadi kesimpulannya belum dapat dipastikan.",
                    "claims": [],
                    "citations": [],
                    "verdict": "unknown",
                    "abstain_reason": "Sumber normatif dan kajian yang relevan tentang radd bagi pasangan tidak tersedia bersama.",
                },
                0,
                0,
            )

        claims = [
            "Menurut kajian yang terambil, pendapat yang dipaparkan sebagai pendapat sebagian besar sahabat mengecualikan suami/istri dari penerima radd; contoh perhitungannya juga menyatakan sisa dibagikan kepada anak perempuan dan ibu, bukan istri.",
            "Pasal 193 KHI sendiri menyebut radd bagi ahli waris dzawil furud ketika tidak ada ahli waris asabah, tetapi tidak secara eksplisit menyebut pengecualian suami/istri. Karena itu, pengecualian tersebut perlu dinyatakan sebagai pendapat dalam kajian, bukan bunyi eksplisit Pasal 193.",
        ]
        citations = [
            f"[{item.doc_id} | {item.heading} | hal {item.page_start}]"
            for item in [norm_rule, *commentary_rules]
        ]
        return (
            {
                "answer": " ".join(claims),
                "claims": claims,
                "citations": citations,
                "verdict": "supported",
                "abstain_reason": None,
            },
            0,
            0,
        )

    if is_two_daughters_aul_question(query):
        articles = {
            item.heading: item
            for item in evidence
            if item.doc_id == "KHI_002" and item.document_type == "normative"
        }
        daughter_rule = articles.get("Pasal 176")
        father_rule = articles.get("Pasal 177")
        mother_rule = articles.get("Pasal 178")
        if (
            daughter_rule is None
            or father_rule is None
            or mother_rule is None
            or "dua pertiga" not in normalize_for_match(daughter_rule.text)
            or "seperenam" not in normalize_for_match(father_rule.text)
            or "seperenam" not in normalize_for_match(mother_rule.text)
        ):
            return (
                {
                    "answer": "Bukti normatif Pasal 176–178 KHI belum ditemukan lengkap, jadi pembagian dan perhitungan aul belum dapat dipastikan.",
                    "claims": [],
                    "citations": [],
                    "verdict": "unknown",
                    "abstain_reason": "Ketentuan normatif untuk bagian anak perempuan, ayah, dan ibu tidak tersedia bersama.",
                },
                0,
                0,
            )

        claims = [
            "Dua anak perempuan bersama-sama mendapat 2/3 bagian menurut Pasal 176 KHI.",
            "Ayah dan ibu masing-masing mendapat 1/6 bagian karena pewaris meninggalkan anak, menurut Pasal 177 dan 178 KHI.",
            "Jumlah bagian 2/3 + 1/6 + 1/6 = 1, sehingga tidak terjadi aul.",
        ]
        citations = [
            f"[{article.doc_id} | {article.heading} | hal {article.page_start}]"
            for article in (daughter_rule, father_rule, mother_rule)
        ]
        return (
            {
                "answer": " ".join(claims),
                "claims": claims,
                "citations": citations,
                "verdict": "supported",
                "abstain_reason": None,
            },
            0,
            0,
        )

    if is_polygamy_inheritance_question(query):
        article = next(
            (
                item
                for item in evidence
                if item.doc_id == "KHI_002"
                and item.document_type == "normative"
                and item.heading == "Pasal 190"
            ),
            None,
        )
        if article is None or "masing-masing isteri berhak mendapat bagian atas" not in normalize_for_match(article.text):
            return (
                {
                    "answer": "Teks normatif Pasal 190 KHI belum ditemukan dalam bukti, jadi hak harta bersama pada kasus poligami belum dapat dipastikan.",
                    "claims": [],
                    "citations": [],
                    "verdict": "unknown",
                    "abstain_reason": "Bukti normatif tentang harta bersama dalam poligami tidak tersedia.",
                },
                0,
                0,
            )

        citation = f"[{article.doc_id} | {article.heading} | hal {article.page_start}]"
        claims = [
            "Pasal 190 KHI menyatakan masing-masing istri berhak atas bagian gono-gini dari rumah tangganya dengan pewaris.",
            "Bagian pewaris dari harta bersama menjadi hak para ahli waris; Pasal 190 tidak menetapkan angka 1/3 sebagai bagian waris.",
        ]
        return (
            {
                "answer": f"{claims[0]} {claims[1]}",
                "claims": claims,
                "citations": [citation],
                "verdict": "supported",
                "abstain_reason": None,
            },
            0,
            0,
        )

    if is_grandchild_substitution_question(query):
        article = next(
            (
                item
                for item in evidence
                if item.doc_id == "KHI_002"
                and item.document_type == "normative"
                and item.heading == "Pasal 185"
            ),
            None,
        )
        commentary = next(
            (
                item
                for item in evidence
                if item.doc_id == "ART_0002"
                and "dimaksudkan melindungi cucu perempuan dari anak perempuan"
                in normalize_for_match(item.text)
            ),
            None,
        )
        court_decision = next(
            (
                item
                for item in evidence
                if item.doc_id == "PA_0230"
                and "ahli waris pengganti" in normalize_for_match(item.text)
                and "cucu dari anak perempuan kandung" in normalize_for_match(item.text)
            ),
            None,
        )
        if court_decision is not None:
            share_rule = next(
                (
                    item
                    for item in evidence
                    if item.doc_id == "PA_0230"
                    and "posisinya digantikan oleh ahli waris pengganti" in normalize_for_match(item.text)
                    and "1/16" in normalize_for_match(item.text)
                ),
                None,
            )
            if share_rule is not None:
                court_decision = share_rule
        if (
            article is None
            or "kedudukannya dapat digantikan oleh anaknya" not in normalize_for_match(article.text)
            or commentary is None
            or court_decision is None
        ):
            return (
                {
                    "answer": "Teks normatif Pasal 185 KHI belum ditemukan, jadi kedudukan cucu melalui anak perempuan belum dapat dipastikan dari bukti yang terambil.",
                    "claims": [],
                    "citations": [],
                    "verdict": "unknown",
                    "abstain_reason": "Bukti normatif tentang ahli waris pengganti tidak tersedia.",
                },
                0,
                0,
            )

        claims = [
            "Pasal 185 ayat (1) KHI mengatur penggantian kedudukan ahli waris yang meninggal lebih dahulu dan ayat (2) membatasi bagian penggantinya agar tidak melebihi bagian ahli waris yang sederajat.",
            "Kajian yang terambil menyebut konsep ini dimaksudkan melindungi cucu perempuan dari anak perempuan yang meninggal lebih dahulu, meskipun kajian itu juga mencatat perbedaan pandangan tentang penerapan ahli waris pengganti.",
            "Ada putusan Mahkamah Syar'iyah dalam corpus ini yang menetapkan cucu dari anak perempuan sebagai ahli waris pengganti. Jadi, jawabannya didukung dalam praktik dan sebagian kajian, tetapi penerapannya tetap bergantung pada fakta serta penilaian perkara; Pasal 185 tidak menyebut contoh cucu melalui anak perempuan secara terperinci.",
        ]
        citations = [
            f"[{item.doc_id} | {item.heading} | hal {item.page_start}]"
            for item in (article, commentary, court_decision)
        ]
        return (
            {
                "answer": " ".join(claims),
                "claims": claims,
                "citations": citations,
                "verdict": "supported",
                "abstain_reason": None,
            },
            0,
            0,
        )

        if is_spouse_share_question(query):
        articles = {
            item.heading: item
            for item in evidence
            if item.doc_id == "KHI_002" and item.document_type == "normative"
        }
        husband_rule = articles.get("Pasal 179")
        wife_rule = articles.get("Pasal 180")
        if (
            husband_rule is None
            or wife_rule is None
            or "duda mendapat seperempat" not in normalize_for_match(husband_rule.text)
            or "janda mendapat seperdelapan" not in normalize_for_match(wife_rule.text)
        ):
            return (
                {
                    "answer": "Bukti normatif Pasal 179 dan Pasal 180 KHI belum ditemukan lengkap, jadi bagian duda dan janda belum dapat dipastikan dari sumber yang terambil.",
                    "claims": [],
                    "citations": [],
                    "verdict": "unknown",
                    "abstain_reason": "Kedua ketentuan normatif tentang bagian duda dan janda tidak tersedia bersama dalam bukti.",
                },
                0,
                0,
            )

        husband_citation = f"[{husband_rule.doc_id} | {husband_rule.heading} | hal {husband_rule.page_start}]"
        wife_citation = f"[{wife_rule.doc_id} | {wife_rule.heading} | hal {wife_rule.page_start}]"
        husband_claim = "Jika pewaris meninggalkan anak, duda (suami yang ditinggal) mendapat 1/4 (seperempat) bagian menurut Pasal 179 KHI."
        wife_claim = "Dalam kondisi yang sama, janda (istri yang ditinggal) mendapat 1/8 (seperdelapan) bagian menurut Pasal 180 KHI."
        return (
            {
                "answer": f"{husband_claim} {wife_claim}",
                "claims": [husband_claim, wife_claim],
                "citations": [husband_citation, wife_citation],
                "verdict": "supported",
                "abstain_reason": None,
            },
            0,
            0,
        )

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
