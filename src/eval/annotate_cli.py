"""CLI anotasi relevansi WarisAI.

Menampilkan query dan kandidat passage satu per satu, lalu anotator memilih
label dengan angka:
    0 = tidak relevan
    1 = relevan sebagian
    2 = sangat relevan

Label langsung disimpan ke CSV anotator (A atau B) setelah setiap input,
sehingga anotasi bisa dilanjutkan kapan saja tanpa kehilangan progres.

Contoh pemakaian:
    python src/eval/annotate_cli.py --annotator A
    python src/eval/annotate_cli.py --annotator B --review
    python src/eval/annotate_cli.py --annotator A --query Q_001

Catatan:
    - Secara default program mulai dari baris pertama yang belum berlabel dan
      melewati baris yang sudah berlabel.
    - Gunakan --review untuk menampilkan/merevisi semua baris.
    - Teks passage penuh diambil dari indexes/heading/chunks_meta.jsonl bila
      tersedia; jika tidak, dipakai passage_preview dari CSV.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import sys
import textwrap
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
BENCH_DIR = BASE_DIR / "benchmark"
INDEX_ROOT = BASE_DIR / "warisai_dataset" / "indexes"
CHUNKS_PATH = INDEX_ROOT / "heading" / "chunks_meta.jsonl"

# Suffix chunk_id -> folder index, dipakai untuk mengambil teks penuh.
INDEX_BY_SUFFIX = {
    "_fix_": "fixed",
    "_hdg_": "heading",
    "_hrc_": "hierarchical",
    "_sa_": "structure_aware",
}

VALID_LABELS = {"0", "1", "2"}
LABEL_NAMES = {
    "0": "tidak relevan",
    "1": "relevan sebagian",
    "2": "sangat relevan",
}

HELP_TEXT = """\
Kontrol input:
  0 / 1 / 2  simpan label lalu lanjut ke kandidat berikutnya
  s          lewati kandidat ini (label tidak diubah)
  b          kembali ke kandidat sebelumnya (bisa untuk revisi)
  n          tambah/ubah catatan untuk kandidat ini
  q          simpan dan keluar
  ?          tampilkan bantuan ini
"""


def configure_console() -> None:
    """Pastikan karakter Unicode (mis. tanda kutip/titik) tidak error di Windows."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def terminal_width() -> int:
    width = shutil.get_terminal_size(fallback=(100, 30)).columns
    return max(60, min(width, 100))


def wrap(text: str, indent: str = "  ") -> str:
    return textwrap.fill(
        " ".join(text.split()),
        width=terminal_width(),
        initial_indent=indent,
        subsequent_indent=indent,
    )


def line(char: str = "-") -> str:
    return char * min(terminal_width(), 100)


def load_rows(path: Path) -> tuple[list[dict], list[str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"CSV tidak memiliki header: {path}")
        fieldnames = list(reader.fieldnames)
        required = {"query_id", "query", "chunk_id", "relevance_label"}
        missing = required - set(fieldnames)
        if missing:
            raise ValueError(f"Kolom wajib tidak ditemukan di {path}: {sorted(missing)}")
        rows = list(reader)
    return rows, fieldnames


def save_rows(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    """Tulis CSV secara atomik agar data tidak rusak jika proses terhenti."""
    tmp_path = path.with_name(path.name + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp_path, path)


def detect_indexes(chunk_ids: set[str]) -> list[str]:
    """Tentukan folder index yang perlu dibaca dari suffix chunk_id."""
    strategies = set()
    for chunk_id in chunk_ids:
        for suffix, strategy in INDEX_BY_SUFFIX.items():
            if suffix in chunk_id:
                strategies.add(strategy)
                break
    return sorted(strategies) or ["heading"]


def load_full_texts(chunk_ids: set[str], chunks_path: Path | None = None) -> dict[str, str]:
    """Ambil teks chunk penuh dari index yang sesuai (heading/fixed/hierarchical/structure_aware)."""
    if not chunk_ids:
        return {}
    if chunks_path is not None:
        paths = [chunks_path]
    else:
        paths = [INDEX_ROOT / strategy / "chunks_meta.jsonl" for strategy in detect_indexes(chunk_ids)]

    texts: dict[str, str] = {}
    for path in paths:
        if not path.exists():
            continue
        try:
            with path.open(encoding="utf-8") as f:
                for raw in f:
                    try:
                        rec = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    cid = rec.get("chunk_id")
                    if cid in chunk_ids:
                        texts[cid] = rec.get("text", "")
        except OSError:
            continue
        if len(texts) == len(chunk_ids):
            break
    return texts


SENTENCE_END_RE = re.compile(r"""[.!?…](?:["'”’)\]]*)\s*$""")
SENTENCE_BOUNDARY_RE = re.compile(r"""[.!?…](?:["'”’)\]]*)(?=\s+(?:[A-Z0-9(\[])|$)""")
CHUNK_CRUMB_RE = re.compile(r"^\s*\[[^\]]+\]\s*\n?")
CHUNK_NUMBER_RE = re.compile(r"_(\d+)$")
PAGE_TAIL_RE = re.compile(
    r"(?im)^\s*(?:(?:page|hal(?:aman)?\.?)\s*)?\d+(?:\s*(?:dari|of)\s*\d+)?\s*$"
    r"|^\s*\d+\s*\|\s*P\s*a\s*g\s*e\s*$"
)
MAX_EXTRA_WORDS = 300
BOILERPLATE_PATTERNS = (
    "disclaimer",
    "mahkamah agung republik indonesia",
    "pelaksanaan fungsi peradilan",
    "transparansi dan akuntabilitas",
    "keterkinian informasi",
    "kepaniteraan mahkamah agung",
    "hubungi kepaniteraan",
    "informasi yang termuat pada situs",
)
BOILERPLATE_MARKERS = (
    "disclaimer kepaniteraan",
    "pelaksanaan fungsi peradilan",
    "transparansi dan akuntabilitas",
    "keterkinian informasi",
    "hubungi kepaniteraan",
    "mahkamah agung republik indonesia berusaha",
    "informasi yang termuat pada situs",
    "harap segera hubungi",
    "kepaniteraan mahkamah agung ri melalui",
)
TRAILING_PAGE_RE = re.compile(r"(?i)\s*(?:halaman|hal\.?)\s*\d+(?:\s*dari\s*\d+)?\s*$")
LEADING_PAGE_RE = re.compile(r"(?i)^\s*(?:\d{1,4}|page\s*\d+|halaman\s*\d+)\s*\n")
FOOTNOTE_RE = re.compile(r"((?<=[A-Za-z])[”’\"']?[.!?][”’\"']?)\d{1,3}\s*$")
CONTINUATION_WORDS_RE = re.compile(
    r"^(?:dan|atau|serta|yang|untuk|dengan|dalam|pada|oleh|karena|sebagaimana|"
    r"yaitu|yakni|adalah|tidak|belum|masih|akan|dapat|harus|tetapi|namun)\b",
    re.IGNORECASE,
)


def ends_sentence(text: str) -> bool:
    return bool(SENTENCE_END_RE.search(text.rstrip()))


def strip_chunk_crumb(text: str) -> str:
    return CHUNK_CRUMB_RE.sub("", text, count=1).strip()


def strip_trailing_page_noise(text: str) -> str:
    text = text.replace("\ufeff", "")
    lines = text.rstrip().splitlines()
    while lines and PAGE_TAIL_RE.match(lines[-1].strip()):
        lines.pop()
    text = "\n".join(lines).rstrip()
    text = TRAILING_PAGE_RE.sub("", text).rstrip()
    return FOOTNOTE_RE.sub(r"\1", text).rstrip()


def strip_trailing_boilerplate(text: str) -> str:
    """Buang ekor disclaimer/footer administratif di akhir chunk."""
    lowered = text.lower()
    cut = len(text)
    for marker in BOILERPLATE_MARKERS:
        idx = lowered.rfind(marker)
        if idx > 80 and idx >= int(len(text) * 0.55):
            cut = min(cut, idx)
    if cut < len(text):
        text = text[:cut].rstrip()
    return text


def strip_leading_page_noise(text: str) -> str:
    return LEADING_PAGE_RE.sub("", text.lstrip(), count=1).strip()


def is_boilerplate(text: str) -> bool:
    lowered = text.lower()
    hits = sum(1 for pattern in BOILERPLATE_PATTERNS if pattern in lowered)
    return hits >= 2 or lowered.lstrip().startswith("disclaimer")


def looks_like_continuation(base: str, piece: str, same_section: bool) -> bool:
    """Heuristik: apakah potongan berikutnya melanjutkan kalimat yang sama?"""
    piece = strip_leading_page_noise(piece)
    if not piece:
        return False
    first = piece[0]
    if first.islower() or first in ",;:)-–—":
        return True
    if CONTINUATION_WORDS_RE.match(piece):
        return True
    if same_section and not re.match(r"^(?:\d+\.|[A-Z]\.|BAB\b|Pasal\b|Menimbang\b|DUDUK\b|PERTIMBANGAN\b|AMAR\b)", piece):
        return True
    return False


def finalize_display(text: str) -> str:
    """Rapikan akhir tampilan; jangan biarkan berhenti di tengah kalimat."""
    text = text.rstrip()
    if ends_sentence(text):
        return text
    if is_boilerplate(text) and len(text.split()) < 100:
        return "[Teks chunk hanya berisi disclaimer/footer administratif.]"
    if text.endswith((";", ",", ":")):
        return text[:-1].rstrip() + "."
    return text + " …"


def chunk_sort_key(rec: dict) -> tuple[int, str]:
    match = CHUNK_NUMBER_RE.search(rec.get("chunk_id", ""))
    return (int(match.group(1)) if match else 0, rec.get("chunk_id", ""))


def load_display_texts(chunk_ids: set[str], chunks_path: Path | None = None) -> dict[str, str]:
    """Teks chunk + sambungan chunk berikutnya sampai akhir kalimat (khusus tampilan).

    Tidak mengubah data chunk/index. Jika teks chunk berakhir di tengah kalimat,
    chunk berikutnya dari dokumen yang sama disambungkan sampai ditemukan . ? !
    dengan batas tambahan MAX_EXTRA_WORDS kata.
    """
    if not chunk_ids:
        return {}
    if chunks_path is not None:
        paths = [chunks_path]
    else:
        paths = [INDEX_ROOT / strategy / "chunks_meta.jsonl" for strategy in detect_indexes(chunk_ids)]

    requested = set(chunk_ids)
    by_doc: dict[str, list[dict]] = {}
    for path in paths:
        if not path.exists():
            continue

        # Pass 1: dokumen mana saja yang perlu diambil seluruh chunk-nya.
        wanted_docs: set[str] = set()
        try:
            with path.open(encoding="utf-8") as f:
                for raw in f:
                    try:
                        rec = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    if rec.get("chunk_id") in requested:
                        wanted_docs.add(rec.get("doc_id", ""))
        except OSError:
            continue
        if not wanted_docs:
            continue

        # Pass 2: simpan semua chunk dari dokumen tersebut agar urutannya utuh.
        try:
            with path.open(encoding="utf-8") as f:
                for raw in f:
                    try:
                        rec = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    doc_id = rec.get("doc_id", "")
                    if doc_id in wanted_docs:
                        by_doc.setdefault(doc_id, []).append(rec)
        except OSError:
            continue

    for doc_chunks in by_doc.values():
        doc_chunks.sort(key=chunk_sort_key)

    texts: dict[str, str] = {}
    for doc_chunks in by_doc.values():
        for pos, rec in enumerate(doc_chunks):
            cid = rec.get("chunk_id", "")
            if cid not in requested:
                continue
            base = strip_trailing_boilerplate(strip_trailing_page_noise(rec.get("text", "")))
            text = base
            if not ends_sentence(base):
                base_words = len(base.split())
                continuation = ""
                completed = False
                for nxt in doc_chunks[pos + 1:]:
                    piece = strip_leading_page_noise(strip_trailing_boilerplate(
                        strip_trailing_page_noise(strip_chunk_crumb(nxt.get("text", "")))
                    ))
                    if not piece or is_boilerplate(piece):
                        continue
                    same_section = nxt.get("heading", "") == rec.get("heading", "")
                    if not looks_like_continuation(base, piece, same_section):
                        break
                    continuation = f"{continuation} {piece}".strip()
                    combined = f"{base} {continuation}".strip()
                    match = SENTENCE_BOUNDARY_RE.search(combined, pos=len(base))
                    if match:
                        text = combined[: match.end()].strip()
                        completed = True
                        break
                    if len(continuation.split()) >= MAX_EXTRA_WORDS or len(combined.split()) - base_words >= MAX_EXTRA_WORDS:
                        break
                if not completed and not base.endswith((";", ",", ":")):
                    # Fallback: lanjutkan saja ke chunk berikutnya (tetap lewati
                    # boilerplate) sampai batas kalimat, walau awal chunk
                    # berikutnya berupa huruf kapital/heading.
                    for nxt in doc_chunks[pos + 1:]:
                        piece = strip_leading_page_noise(strip_trailing_boilerplate(
                            strip_trailing_page_noise(strip_chunk_crumb(nxt.get("text", "")))
                        ))
                        if not piece or is_boilerplate(piece):
                            continue
                        continuation = f"{continuation} {piece}".strip()
                        combined = f"{base} {continuation}".strip()
                        match = SENTENCE_BOUNDARY_RE.search(combined, pos=len(base))
                        if match:
                            text = combined[: match.end()].strip()
                            completed = True
                            break
                        if len(continuation.split()) >= MAX_EXTRA_WORDS:
                            break
                if not completed:
                    text = finalize_display(base)
            texts[cid] = text
    return texts


def get_label(row: dict) -> str:
    return (row.get("relevance_label") or "").strip()


def is_labeled(row: dict) -> bool:
    return get_label(row) in VALID_LABELS


def count_labeled(rows: list[dict]) -> int:
    return sum(1 for r in rows if is_labeled(r))


def print_summary(rows: list[dict], path: Path) -> None:
    total = len(rows)
    labeled = count_labeled(rows)
    remaining = total - labeled
    dist = Counter(get_label(r) for r in rows if is_labeled(r))
    pct = (labeled / total * 100) if total else 0.0

    print()
    print(line("="))
    print(f"Progres anotasi: {labeled}/{total} baris ({pct:.1f}%) | sisa {remaining}")
    print(
        "Distribusi label: "
        f"0={dist.get('0', 0)} | 1={dist.get('1', 0)} | 2={dist.get('2', 0)}"
    )
    print(f"File: {path}")
    if remaining == 0:
        print("Semua baris pada file ini sudah berlabel.")
        print("Setelah anotator A dan B selesai, jalankan: python src/eval/adjudicate_cli.py")
    print(line("="))


def choose_annotator() -> str:
    print("Pilih anotator:")
    print("  1. Anotator A")
    print("  2. Anotator B")
    while True:
        try:
            choice = input("Pilihan [1/2] > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            raise SystemExit(1)
        if choice == "1":
            return "A"
        if choice == "2":
            return "B"
        print("Masukkan 1 atau 2.")


def prompt_label(row: dict) -> str:
    current = get_label(row)
    if current in VALID_LABELS:
        print(f"Label tersimpan saat ini: {current} ({LABEL_NAMES[current]})")
    return input(
        "Pilih [0/1/2, s=lewati, b=kembali, n=catatan, q=keluar, ?=bantuan] > "
    ).strip().lower()


def prompt_note(row: dict) -> None:
    current = (row.get("notes") or "").strip()
    if current:
        print(f"Catatan saat ini: {current}")
    print("Ketik catatan baru (Enter=batal, '-'=hapus catatan).")
    note = input("Catatan > ").strip()
    if note == "-":
        row["notes"] = ""
        print("Catatan dihapus.")
    elif note:
        row["notes"] = note
        print("Catatan disimpan.")


def render(row: dict, total_queries: int, full_text: dict[str, str], show_note: bool = True) -> None:
    qid = row.get("query_id", "?")
    category = row.get("category", "-")
    q_pos = row.get("_query_pos", "?")
    q_total = row.get("_query_total", "?")
    rank = row.get("rank", "?")
    doc_id = row.get("doc_id", "?")
    doc_type = row.get("document_type", "-")
    heading = (row.get("heading") or "-").strip()
    page = row.get("page_start", "-")

    print()
    print(line("="))
    print(
        f"Query {row.get('_query_index', '?')}/{total_queries} | {qid} | {category}"
        f" | kandidat {q_pos}/{q_total}"
    )
    print(line("="))
    print(wrap(f"Pertanyaan: {row.get('query', '')}"))
    print()
    print(f"Kandidat rank {rank} | {doc_id} ({doc_type}) | halaman {page}")
    print(wrap(f"Heading: {heading}"))
    print()
    print("Teks passage:")
    text = full_text.get(row.get("chunk_id", ""), "")
    if not text:
        text = row.get("passage_preview", "")
        print("  (teks penuh tidak tersedia; memakai passage_preview dari CSV)")
    print(wrap(text))
    if show_note and (row.get("notes") or "").strip():
        print()
        print(wrap(f"Catatan: {row['notes'].strip()}"))
    print()
    print("Label: 0 = tidak relevan | 1 = relevan sebagian | 2 = sangat relevan")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Anotasi relevansi query-passage WarisAI lewat terminal.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=HELP_TEXT,
    )
    target = parser.add_mutually_exclusive_group()
    target.add_argument(
        "--annotator",
        choices=["A", "B", "a", "b"],
        help="Pilih file anotator A atau B (default: ditanya interaktif).",
    )
    target.add_argument(
        "--file",
        type=Path,
        help="Path CSV kustom (alternatif --annotator).",
    )
    parser.add_argument(
        "--review",
        action="store_true",
        help="Tampilkan semua baris, termasuk yang sudah berlabel (untuk revisi).",
    )
    parser.add_argument(
        "--query",
        metavar="QID",
        help="Hanya anotasi query tertentu, misalnya Q_001.",
    )
    parser.add_argument(
        "--no-fulltext",
        action="store_true",
        help="Jangan baca chunks_meta.jsonl; cukup pakai passage_preview dari CSV.",
    )
    parser.add_argument(
        "--chunks",
        type=Path,
        help="Path chunks_meta.jsonl kustom (default: deteksi otomatis dari suffix chunk_id).",
    )
    return parser.parse_args()


def main() -> None:
    configure_console()
    args = parse_args()

    if args.file is not None:
        path = args.file if args.file.is_absolute() else (BASE_DIR / args.file)
    else:
        annotator = (args.annotator or choose_annotator()).upper()
        path = BENCH_DIR / f"annotation_annotator_{annotator}.csv"
    if args.chunks is not None and not args.chunks.is_absolute():
        args.chunks = BASE_DIR / args.chunks

    if not path.exists():
        print(f"Error: file tidak ditemukan: {path}")
        raise SystemExit(1)

    try:
        rows, fieldnames = load_rows(path)
    except (OSError, ValueError) as exc:
        print(f"Error membaca CSV: {exc}")
        raise SystemExit(1)

    if not rows:
        print("CSV kosong; tidak ada yang bisa dianotasi.")
        return

    # Filter opsional berdasarkan query_id.
    if args.query:
        qid_filter = args.query.strip()
        available = sorted({r["query_id"] for r in rows})
        if qid_filter not in available:
            print(f"Query '{qid_filter}' tidak ada. Query yang tersedia: {', '.join(available[:10])} ...")
            raise SystemExit(1)
        active_rows = [r for r in rows if r["query_id"] == qid_filter]
    else:
        active_rows = rows

    # Metadata internal untuk tampilan (tidak ikut ditulis ke CSV).
    query_order: list[str] = []
    groups: dict[str, list[dict]] = {}
    for row in active_rows:
        qid = row["query_id"]
        if qid not in groups:
            groups[qid] = []
            query_order.append(qid)
        groups[qid].append(row)
    for q_index, qid in enumerate(query_order, start=1):
        for pos, row in enumerate(groups[qid], start=1):
            row["_query_index"] = q_index
            row["_query_pos"] = pos
            row["_query_total"] = len(groups[qid])

    full_text: dict[str, str] = {}
    if not args.no_fulltext:
        chunk_ids = {r["chunk_id"] for r in active_rows if r.get("chunk_id")}
        full_text = load_display_texts(chunk_ids, args.chunks)
        if not full_text:
            print("Catatan: teks penuh tidak tersedia; memakai passage_preview dari CSV.")

    total = len(active_rows)
    labeled_before = count_labeled(active_rows)
    print()
    print(line("="))
    print("Anotasi Relevansi WarisAI")
    print(line("="))
    print(f"File      : {path}")
    print(f"Baris     : {total} | sudah berlabel: {labeled_before} | sisa: {total - labeled_before}")
    print("Label     : 0 = tidak relevan | 1 = relevan sebagian | 2 = sangat relevan")
    print("Kontrol   : s=lewati, b=kembali, n=catatan, q=simpan & keluar, ?=bantuan")
    print(line("="))

    # Default: mulai dari baris pertama yang belum berlabel.
    if args.review:
        start = 0
    else:
        start = next((i for i, r in enumerate(active_rows) if not is_labeled(r)), total)

    if start >= total:
        print()
        print("Semua baris pada pilihan ini sudah berlabel.")
        print("Gunakan --review untuk menampilkan dan merevisi label yang sudah ada.")
        print_summary(rows, path)
        return

    index = start
    force_show = True
    try:
        while index < total:
            row = active_rows[index]

            # Saat melanjutkan, lewati baris yang sudah berlabel.
            if not args.review and not force_show and is_labeled(row):
                index += 1
                continue
            force_show = False

            render(row, len(query_order), full_text)
            action = prompt_label(row)

            if action == "?":
                print()
                print(HELP_TEXT)
                force_show = True
                continue

            if action in VALID_LABELS:
                row["relevance_label"] = action
                save_rows(path, rows, fieldnames)
                print(f"Tersimpan: {action} ({LABEL_NAMES[action]})")
                index += 1
                continue

            if action == "s":
                index += 1
                continue

            if action == "b":
                if index == 0:
                    print("Sudah berada di kandidat pertama.")
                else:
                    index -= 1
                force_show = True
                continue

            if action == "n":
                prompt_note(row)
                save_rows(path, rows, fieldnames)
                force_show = True
                continue

            if action == "q":
                print("\nKeluar. Progres sudah disimpan.")
                print_summary(rows, path)
                return

            if action == "":
                print("Input kosong. Masukkan 0, 1, 2, atau salah satu kontrol.")
            else:
                print(f"Input '{action}' tidak dikenal. Masukkan 0, 1, 2, atau ? untuk bantuan.")
            force_show = True

    except (KeyboardInterrupt, EOFError):
        print("\n\nDihentikan. Progres sudah disimpan setelah setiap label.")
        print_summary(rows, path)
        return

    print("\nSelesai menjelajahi semua kandidat pada pilihan ini.")
    print_summary(rows, path)


if __name__ == "__main__":
    main()
