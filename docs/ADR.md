# Architecture Decision Record (ADR) — WarisAI

Dokumen ini mencatat keputusan arsitektur dan pemilihan *tools* berstatus **SETARA** sesuai ketentuan `NLP_IR.pdf` (*TBP: Frontier LLM Research & Engineering*).

---

## ADR-001: Base Generator Kompak — `Qwen/Qwen2.5-1.5B-Instruct`
- **Status:** Diterima (Wajib konsisten pada B0–B5)
- **Konteks:** Tugas mewajibkan satu base generator yang sama pada B0–B5 menggunakan kelas model open-weight kompak (`0.5B–3B`) yang dapat dijalankan pada GPU laptop (RTX 3050 4 GB VRAM) maupun Kaggle T4 (16 GB).
- **Keputusan:** Memilih `Qwen/Qwen2.5-1.5B-Instruct` (FP16 di Kaggle T4; 4-bit NF4 via `bitsandbytes` untuk inferensi lokal 4 GB VRAM).
- **Alasan:** Dukungan bahasa Indonesia dan kepatuhan skema JSON (`90%` di B1) lebih kuat dibanding kelas `0.5B`, sementara ukurannya tetap cukup ringan untuk GPU 4 GB (4-bit ~1,3 GB VRAM) dan QLoRA di Kaggle T4.
- **Alternatif dipertimbangkan:** `Llama-3.2-3B-Instruct`, `Gemma-2-2B-IT` (keduanya lebih berat di VRAM 4 GB saat konteks RAG >1.500 token).

## ADR-002: Strategi Chunking — `structure_aware` (Pasal / Section / Blok `Menimbang`)
- **Status:** Diterima (Pemenang resmi Ablation A1 pada Fairpool Dev)
- **Konteks:** Chunking `fixed` dan `heading` awal memotong pasal KHI di tengah, gagal menangkap *typo* OCR (`Pasall82` → `Pasal 182`), serta memasukkan header identitas pihak (`Xxxxxxxxx`) ke index.
- **Keputusan:** Membangun [chunker_structure_aware.py](../src/retrieval/chunker_structure_aware.py) dengan normalisasi OCR KHI (1 Pasal = 1 chunk, median 55 kata), pemecahan putusan berdasarkan heading kapital berdiri sendiri + blok `Menimbang, bahwa...` (maks 260 kata, selalu di batas kalimat/paragraf), serta penyematan *breadcrumb* konteks.
- **Bukti Eksperimen (`qrels_fairpool_dev.tsv`, n=24):** `structure_aware` + Hybrid RRF mencapai `nDCG@10 = 0.7608`, `MRR@10 = 0.8532`, `Recall@10 = 0.8611`, mengungguli `fixed` (`0.5917`), `heading` lama (`0.5941`), dan `hierarchical` (`0.5739`).

## ADR-003: Dual Retrieval — `BM25Okapi` + `FAISS` (`intfloat/multilingual-e5-small`) + Hybrid RRF
- **Status:** Diterima (Pemenang resmi Ablation A2 pada Fairpool Dev)
- **Konteks:** Pertanyaan hukum kewarisan Islam memadukan rujukan nomor pasal persis (mis. *Pasal 176*, *Pasal 182 KHI*) dan parafrase bahasa awam.
- **Keputusan:** Menggabungkan **BM25 (`rank_bm25`)** dan **Dense Vector (`FAISS IndexFlatIP` + `intfloat/multilingual-e5-small`, dim=384)** dengan **Reciprocal Rank Fusion (RRF, k=60)**.
- **Alasan:** `multilingual-e5-small` open-weight, mendukung bahasa Indonesia, cepat di CPU, dan offline-ready; `FAISS` lokal tanpa perlu server database terpisah; RRF bebas pelatihan dan terbukti mengalahkan BM25 tunggal (`0.6579`) maupun Dense tunggal (`0.5927`) pada fairpool (`nDCG@10 = 0.7608`).
- **Alternatif dipertimbangkan:** `Qdrant` / `Elasticsearch` / `BAAI/bge-m3` (lebih berat untuk laptop 4 GB; dapat disubstitusi tanpa mengubah kontrak retrieval).

## ADR-004: De-identifikasi PII Berlapis sebelum Indexing
- **Status:** Diterima
- **Konteks:** Corpus memuat 250 Putusan Peradilan Agama yang mengandung data pribadi pihak (NIK, Nomor KK 16-digit, nomor HP, email, alamat) di bawah cakupan UU No. 27 Tahun 2022 (UU PDP) dan SK KMA 2-144/2022.
- **Keputusan:** Menerapkan [deidentify_and_clean.py](../src/ingestion/deidentify_and_clean.py) (masking NIK, 16-digit KK, nomor rekening, telepon, email, alamat) + penamaan file anonim (`PA_0001..PA_0250`) + pengecualian folder mentah (`Dataset/`, `warisai_dataset/raw/`, `warisai_dataset/processed/`) di `.gitignore`. Total **11.208 span PII** ter-masking dan diverifikasi `0` sisa angka 16-digit/HP/email mentah pada 250 putusan.

## ADR-005: Serving Stack — FastAPI + Next.js (Port 3001) + JSONL Trace Logging
- **Status:** Diterima
- **Konteks:** Tugas mewajibkan API & UI yang dapat didemokan secara langsung, menampilkan bukti/sitasi, opsi *abstain*/fallback aman, serta log/trace per request.
- **Keputusan:** Menggunakan **FastAPI** (`src/api/app.py`, port `8000`) dengan skema validasi **Pydantic**, trace append-only ke `logs/api_traces.jsonl`, serta frontend **Next.js 15 + React 19 + TypeScript** (`frontend/`, port `3001`) bergaya bento dashboard.
- **Alasan:** FastAPI menyediakan validasi skema otomatis dan dokumentasi OpenAPI; Next.js memberikan kontrol penuh atas tampilan bukti passage, klaim atomik, status verdict, dan panel metrik/trace dibanding antarmuka prototipe generik seperti Streamlit/Gradio.
