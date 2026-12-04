# ProjectNLP-Kel2-

## Anotasi Relevansi (CLI)

Program CLI untuk mengisi `relevance_label` pada CSV anotator tanpa membuka
Excel/editor. Setiap kandidat passage ditampilkan lengkap dengan query, lalu
anotator memilih label memakai angka.

```bash
# Anotator A (interaktif memilih A/B jika --annotator tidak diisi)
python src/eval/annotate_cli.py --annotator A

# Anotator B
python src/eval/annotate_cli.py --annotator B

# Revisi label yang sudah ada
python src/eval/annotate_cli.py --annotator A --review

# Fokus ke satu query saja
python src/eval/annotate_cli.py --annotator A --query Q_001
```

Label:

| Angka | Arti |
|---|---|
| `0` | tidak relevan |
| `1` | relevan sebagian |
| `2` | sangat relevan |

Kontrol saat anotasi:

| Input | Fungsi |
|---|---|
| `0` / `1` / `2` | simpan label lalu lanjut |
| `s` | lewati kandidat |
| `b` | kembali ke kandidat sebelumnya |
| `n` | tambah/ubah catatan |
| `q` | simpan dan keluar |
| `?` | bantuan |

Label disimpan langsung ke `benchmark/annotation_annotator_A.csv` atau
`benchmark/annotation_annotator_B.csv` setelah setiap input, jadi anotasi bisa
dilanjutkan kapan saja. Secara default program mulai dari baris pertama yang
belum berlabel dan melewati baris yang sudah berlabel.

Teks passage penuh diambil dari
`warisai_dataset/indexes/heading/chunks_meta.jsonl` jika tersedia; jika tidak,
program memakai `passage_preview` dari CSV. Tidak ada dependensi eksternal.

## Adjudikasi Disagreement (CLI)

Setelah anotator A dan B selesai, jalankan ajudikator untuk memutuskan baris
yang labelnya berbeda. Hanya baris disagreement yang ditampilkan; label A dan B
yang sama otomatis dipakai.

```bash
# Mulai ajudikasi (default: benchmark/annotation_annotator_A.csv dan B.csv)
python src/eval/adjudicate_cli.py

# Revisi keputusan yang sudah dibuat
python src/eval/adjudicate_cli.py --review

# Hanya query tertentu
python src/eval/adjudicate_cli.py --query Q_001

# Hanya cek statistik dan tulis output, tanpa interaksi
python src/eval/adjudicate_cli.py --report-only
```

Kontrol saat adjudikasi:

| Input | Fungsi |
|---|---|
| `0` / `1` / `2` | tetapkan label akhir lalu lanjut |
| `a` | ikuti label anotator A |
| `b` | ikuti label anotator B |
| `p` | kembali ke disagreement sebelumnya |
| `s` | lewati (tetap `PENDING`) |
| `n` | tambah/ubah catatan keputusan |
| `q` | simpan dan keluar |
| `?` | bantuan |

Output:

- `benchmark/disagreement_log.csv` — semua disagreement beserta label A/B,
  keputusan akhir, status (`RESOLVED`/`PENDING`), dan catatan.
- `benchmark/qrels.tsv` — hanya ditulis jika **seluruh baris** sudah berlabel
  A+B dan semua disagreement sudah diputuskan.
- `benchmark/qrels_partial.tsv` — hasil sementara selama masih ada baris yang
  belum final; `qrels.tsv` lama tidak ditimpa.
- `--allow-partial` — tetap tulis `qrels.tsv` walau belum lengkap, untuk
  evaluasi subset/dev. Gunakan dengan sadar, bukan untuk benchmark final.

Program juga menampilkan jumlah pasangan lengkap, persentase kesepakatan, dan
**Cohen's kappa** antara anotator A dan B. Keputusan disimpan setelah setiap
input sehingga adjudikasi bisa dilanjutkan kapan saja.

`src/eval/adjudicate_qrels.py` tetap tersedia sebagai alias kompatibilitas dan
sekarang menjalankan CLI yang sama.

## Gabung Qrels & Evaluasi Retrieval

Setelah qrels lama dan qrels pooling sama-sama final:

```bash
# Gabung pada level dokumen, relevance maksimum, duplikat dihapus
python src/eval/merge_qrels.py

# Evaluasi A1/A2 dengan qrels gabungan
python src/eval/eval_retrieval.py \
  --qrels benchmark/qrels_all.tsv \
  --out runs/retrieval_ablation_a1_a2_adjudicated.json
```

`merge_qrels.py` menghasilkan `benchmark/qrels_all.tsv`; `eval_retrieval.py`
mendukung `--qrels`, `--out`, dan `--strategies` agar hasil eksperimen lama
tidak tertimpa.

## Fair Pooling Lintas Strategi

Untuk perbandingan chunking yang adil, kandidat dev diambil dari semua strategi
(`fixed`, `heading`, `structure_aware`, `hierarchical`) dan semua retriever
(BM25, dense, hybrid RRF), lalu digabung per dokumen. Label lama dipertahankan;
hanya pasangan baru yang perlu dianotasi.

```bash
# Buat fair pool dev, top-5 per sistem
python src/eval/generate_fair_pool.py --prefix fairpool_dev --top-k 5

# Anotasi A dan B
python src/eval/annotate_cli.py --file benchmark/fairpool_dev_annotator_A.csv
python src/eval/annotate_cli.py --file benchmark/fairpool_dev_annotator_B.csv

# Adjudikasi
python src/eval/adjudicate_cli.py \
  --file-a benchmark/fairpool_dev_annotator_A.csv \
  --file-b benchmark/fairpool_dev_annotator_B.csv \
  --log benchmark/disagreement_log_fairpool_dev.csv \
  --qrels benchmark/qrels_fairpool_dev.tsv

# Evaluasi pada qrels fair pool
python src/eval/eval_retrieval.py \
  --qrels benchmark/qrels_fairpool_dev.tsv \
  --out runs/retrieval_ablation_fairpool.json
```

Pool lebih dalam untuk Q_052 (fokus bukti/silsilah):

```bash
python src/eval/generate_q052_pool.py
```

Script itu memilih chunk structure-aware yang paling cocok (BM25 + bonus kata
“silsilah”, “bukti”, “penetapan ahli waris”, “keterangan saksi”), satu chunk
terbaik per dokumen, lalu menulis 20 kandidat ke
`benchmark/q052_deep_annotator_A.csv` dan `B.csv`.
