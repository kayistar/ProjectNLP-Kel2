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

Setelah anotator A dan B selesai:

```bash
python src/eval/adjudicate_qrels.py
```
