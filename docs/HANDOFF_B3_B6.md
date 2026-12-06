# Panduan Handoff Eksperimen Lanjutan (B3 – B6 & Ablation A3 – A7)

Dokumen ini merangkum fondasi yang sudah selesai (Data Governance, Indexing, Qrels Fairpool, B0–B2, Red-Team Baseline, & Serving API/UI) serta aturan wajib agar eksperimen **B3–B6** sah dibandingkan dengan **B0–B2**.

---

## 1. Aturan Wajib (`NLP_IR.pdf`)
1. **Base Model Identik (B0–B5):** WAJIB tetap memakai **`Qwen/Qwen2.5-1.5B-Instruct`** (jangan diganti ke model 7B/API).
2. **Jangan Sentuh `benchmark/test_locked.jsonl` Saat Tuning:** Seluruh pengembangan prompt, threshold sufficiency, reranker, LoRA, dan ablation **A3–A7** dilakukan di `benchmark/dev.jsonl` (`train.jsonl` untuk few-shot / SFT LoRA).
3. **Perbandingan B6:** `B6 (Guarded Agent)` WAJIB dibandingkan dengan parent terkuatnya di `dev` (`B4` atau `B5`), bukan hanya dengan `B0`.
4. **Perbaikan Wajib dari Temuan Error B2:**
   - Gunakan index pemenang A1 & A2: **`warisai_dataset/indexes/structure_aware/`** (`nDCG@10 = 0.7608` pada fairpool dev).
   - Naikkan **`max_new_tokens=512`** (di B2, 5/30 gagal JSON murni karena terpotong di 320 token).

---

## 2. Baseline Pembanding yang Sudah Siap di Repo
- **B0–B2 (`dev.jsonl`, n=30):** `runs/b0_b1_b2_summary.json` dan `runs/B0|B1|B2/dev_outputs.jsonl`
  - B0: `json_valid=0.000`, `avg_latency=14.34s`
  - B1: `json_valid=0.900`, `abstain_acc=0.333`, `false_refusal=0.125`, `avg_latency=8.23s`
  - B2: `json_valid=0.833`, `abstain_acc=0.333`, `false_refusal=0.042`, `avg_latency=11.97s`
- **Retrieval A1 & A2 (Fairpool Dev, n=24):** `runs/retrieval_ablation_fairpool.json` (`qrels_fairpool_dev.tsv`)
- **Red-Team Baseline (20 kasus):** `runs/redteam_baseline_report.json` (`B1=60%`, `B2=55%`) — dipakai sebagai kolom `baseline_outcome` untuk dibandingkan dengan `mitigation_outcome` di B4/B6.

---

## 3. Target Implementasi B3 – B6
- **B3 (Hybrid RAG + Reranker + Metadata Filter):**
  - Pakai `structure_aware` (BM25 + Dense + RRF) + Cross-Encoder Reranker (mis. `BAAI/bge-reranker-v2-m3` atau `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`) + filter/prioritas `document_type == normative` untuk soal pasal KHI.
  - Catat hasil A2 (+reranker) pada `qrels_fairpool_dev.tsv`.
- **B4 (Adaptive / Self-Corrective RAG — Ablation A3, A6, A7):**
  - Tambahkan: Query Planner (dekomposisi multi-hop), Evidence Sufficiency Score + retry terbatas (maks 2×), Independent Claim Verifier + bounded repair (maks 1×), dan abstain gate.
  - Uji **A3** (tanpa vs dengan verifier), **A6** (fixed vs adaptive per slice), dan **A7** (2 level budget konteks, mis. 2k vs 6k token).
- **B5 (B4 + LoRA/QLoRA — Ablation A4):**
  - Latih adapter LoRA/QLoRA pada `Qwen/Qwen2.5-1.5B-Instruct` di Kaggle T4 menggunakan dataset SFT berizin dari `benchmark/train.jsonl` + pasal KHI (JANGAN pakai teks putusan mentah tanpa izin dan JANGAN bocorkan `dev`/`test_locked`).
  - Simpan adapter & training logs; bandingkan B4 vs B5 dengan index & prompt budget identik.
- **B6 (Guarded Agentic LLM — Ablation A5):**
  - Parent = pemenang B4 vs B5 di `dev`.
  - Tambahkan tools tervalidasi Pydantic (`search_pasal`, `check_sufficiency`, `rule_checker`) + **Tool Guard** (authorization, temporal check, budget panggilan).
  - Uji **A5** (tanpa vs dengan tool calling) + jalankan ulang **20 kasus `benchmark/red_team_20.jsonl`** untuk mengisi `mitigation_outcome`.

---

## 4. Penutupan Bersama (Setelah B3–B6 Selesai)
1. Selesaikan 20 baris `q052_deep_annotator_A/B.csv` + `adjudikasi_q052.bat` agar `qrels_all.tsv` genap 80/80.
2. Jalankan **3-run repeatability** pada `benchmark/test_locked.jsonl` untuk semua konfigurasi final + laporkan mean & variansi.
3. Sambungkan pipeline terbaik (B6) ke `src/api/app.py` (kontrak `/ask` sudah siap) dan jalankan demo Next.js (`http://localhost:3001`).
