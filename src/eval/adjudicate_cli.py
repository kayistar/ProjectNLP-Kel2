"""CLI adjudikasi label relevansi WarisAI.

Program ini membandingkan label dari anotator A dan B, menampilkan baris yang
berbeda pendapat, lalu meminta keputusan akhir (0/1/2). Hasilnya disimpan ke
`benchmark/disagreement_log.csv` dan `benchmark/qrels.tsv`.

Alur:
    1. Anotator A dan B mengisi CSV masing-masing lewat annotate_cli.py.
    2. Jalankan adjudicate_cli.py.
    3. Untuk setiap disagreement, pilih label akhir dengan angka.
    4. qrels.tsv dipakai oleh eval_retrieval.py.

Contoh:
    python src/eval/adjudicate_cli.py
    python src/eval/adjudicate_cli.py --review
    python src/eval/adjudicate_cli.py --query Q_001
    python src/eval/adjudicate_cli.py --report-only

Catatan:
    - Baris yang label A dan B sama tidak perlu diputuskan; otomatis masuk qrels.
    - Baris yang salah satu labelnya kosong belum bisa masuk qrels final.
    - qrels.tsv hanya ditulis jika SELURUH baris sudah lengkap dan semua
      disagreement sudah diputuskan. Jika belum, hasil sementara ditulis ke
      qrels_partial.tsv agar qrels.tsv lama tidak tertimpa data setengah jadi.
    - --allow-partial memaksa qrels.tsv ditulis walau belum lengkap, untuk
      evaluasi subset/dev.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from annotate_cli import (  # noqa: E402
    BASE_DIR,
    BENCH_DIR,
    LABEL_NAMES,
    VALID_LABELS,
    configure_console,
    line,
    load_display_texts,
    load_rows,
    save_rows,
    wrap,
)

DEFAULT_A = BENCH_DIR / "annotation_annotator_A.csv"
DEFAULT_B = BENCH_DIR / "annotation_annotator_B.csv"
DEFAULT_LOG = BENCH_DIR / "disagreement_log.csv"
DEFAULT_QRELS = BENCH_DIR / "qrels.tsv"

CORE_FIELDS = [
    "query_id",
    "chunk_id",
    "doc_id",
    "query",
    "label_A",
    "label_B",
    "adjudicated_label",
    "resolution_notes",
]
EXTRA_FIELDS = [
    "status",
    "category",
    "rank",
    "document_type",
    "heading",
    "page_start",
    "notes_A",
    "notes_B",
]
LOG_FIELDS = CORE_FIELDS + EXTRA_FIELDS

HELP_TEXT = """\
Kontrol adjudikasi:
  0 / 1 / 2  tetapkan label akhir lalu lanjut
  a          ikuti label anotator A
  b          ikuti label anotator B
  p          kembali ke disagreement sebelumnya
  s          lewati (tetap PENDING)
  n          tambah/ubah catatan keputusan
  q          simpan dan keluar
  ?          tampilkan bantuan ini
"""


def parse_label(raw: object) -> str | None:
    """Normalisasi label; terima 0/1/2, termasuk '1.0' hasil ekspor Excel."""
    text = str(raw if raw is not None else "").strip()
    if text in VALID_LABELS:
        return text
    try:
        number = float(text)
    except ValueError:
        return None
    if number.is_integer() and str(int(number)) in VALID_LABELS:
        return str(int(number))
    return None


def key_of(row: dict) -> tuple[str, str]:
    return (str(row.get("query_id", "")), str(row.get("chunk_id", "")))


def load_decisions(path: Path) -> dict[tuple[str, str], dict]:
    """Baca keputusan sebelumnya agar adjudikasi bisa dilanjutkan."""
    if not path.exists():
        return {}
    try:
        with path.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            return {key_of(row): row for row in reader if key_of(row) != ("", "")}
    except OSError:
        return {}


def align_rows(a_rows: list[dict], b_rows: list[dict]) -> dict[tuple[str, str], dict]:
    a_keys_list = [key_of(row) for row in a_rows]
    if len(a_keys_list) != len(set(a_keys_list)):
        raise ValueError("Ada baris duplikat di CSV A.")
    a_keys = set(a_keys_list)

    b_by_key: dict[tuple[str, str], dict] = {}
    duplicates: list[tuple[str, str]] = []
    for row in b_rows:
        key = key_of(row)
        if key in b_by_key:
            duplicates.append(key)
        b_by_key[key] = row
    if duplicates:
        raise ValueError(f"Ada {len(duplicates)} baris duplikat di CSV B, contoh: {duplicates[:3]}")

    missing = a_keys - set(b_by_key)
    extra = set(b_by_key) - a_keys
    if missing or extra:
        raise ValueError(
            "CSV A dan B tidak sinkron: "
            f"{len(missing)} baris hanya di A, {len(extra)} baris hanya di B. "
            f"Contoh A saja: {sorted(missing)[:3]} | B saja: {sorted(extra)[:3]}"
        )
    return b_by_key


def cohen_kappa(y_a: list[str], y_b: list[str]) -> float | None:
    if not y_a:
        return None
    n = len(y_a)
    observed = sum(1 for a, b in zip(y_a, y_b) if a == b) / n
    labels = sorted(set(y_a) | set(y_b))
    expected = sum((y_a.count(label) / n) * (y_b.count(label) / n) for label in labels)
    if expected >= 1.0:
        return 1.0
    return (observed - expected) / (1.0 - expected)


def decision_for(
    key: tuple[str, str], label_a: str, label_b: str, decisions: dict[tuple[str, str], dict]
) -> str | None:
    """Kembalikan label akhir hanya jika keputusan tersimpan cocok dengan A/B saat ini."""
    entry = decisions.get(key)
    if not entry:
        return None
    if parse_label(entry.get("label_A")) != label_a or parse_label(entry.get("label_B")) != label_b:
        return None
    if str(entry.get("status", "")).strip().upper() != "RESOLVED":
        return None
    return parse_label(entry.get("adjudicated_label"))


def collect(
    a_rows: list[dict],
    b_by_key: dict[tuple[str, str], dict],
    decisions: dict[tuple[str, str], dict],
) -> tuple[dict, list[dict]]:
    stats = {
        "total": len(a_rows),
        "labeled_a": 0,
        "labeled_b": 0,
        "complete_pairs": 0,
        "agreements": 0,
        "disagreements": 0,
        "resolved": 0,
        "pending": 0,
        "missing": 0,
        "invalid_a": 0,
        "invalid_b": 0,
        "kappa": None,
        "agreement_pct": None,
    }
    complete: list[tuple[str, str]] = []
    disagreements: list[dict] = []

    for row_a in a_rows:
        key = key_of(row_a)
        row_b = b_by_key[key]
        raw_a = (row_a.get("relevance_label") or "").strip()
        raw_b = (row_b.get("relevance_label") or "").strip()
        label_a = parse_label(raw_a)
        label_b = parse_label(raw_b)

        if label_a is not None:
            stats["labeled_a"] += 1
        elif raw_a:
            stats["invalid_a"] += 1
        if label_b is not None:
            stats["labeled_b"] += 1
        elif raw_b:
            stats["invalid_b"] += 1

        if label_a is None or label_b is None:
            stats["missing"] += 1
            continue

        stats["complete_pairs"] += 1
        complete.append((label_a, label_b))

        if label_a == label_b:
            stats["agreements"] += 1
            continue

        stats["disagreements"] += 1
        final = decision_for(key, label_a, label_b, decisions)
        if final is None:
            stats["pending"] += 1
        else:
            stats["resolved"] += 1
        disagreements.append({
            "key": key,
            "row_a": row_a,
            "row_b": row_b,
            "label_a": label_a,
            "label_b": label_b,
            "resolved_label": final,
        })

    if complete:
        y_a = [pair[0] for pair in complete]
        y_b = [pair[1] for pair in complete]
        stats["kappa"] = cohen_kappa(y_a, y_b)
        stats["agreement_pct"] = stats["agreements"] / stats["complete_pairs"] * 100
    return stats, disagreements


def make_log_rows(disagreements: list[dict], decisions: dict[tuple[str, str], dict]) -> list[dict]:
    rows: list[dict] = []
    for item in disagreements:
        key = item["key"]
        row_a = item["row_a"]
        row_b = item["row_b"]
        label_a = item["label_a"]
        label_b = item["label_b"]
        entry = decisions.get(key)
        same_labels = bool(
            entry
            and parse_label(entry.get("label_A")) == label_a
            and parse_label(entry.get("label_B")) == label_b
        )
        final = decision_for(key, label_a, label_b, decisions)
        notes = (entry.get("resolution_notes") or "").strip() if same_labels else ""
        if notes.upper() == "NEEDS_ADJUDICATION":
            notes = ""

        rows.append({
            "query_id": row_a.get("query_id", ""),
            "chunk_id": row_a.get("chunk_id", ""),
            "doc_id": row_a.get("doc_id", ""),
            "query": row_a.get("query", ""),
            "label_A": label_a,
            "label_B": label_b,
            "adjudicated_label": final or "",
            "resolution_notes": notes,
            "status": "RESOLVED" if final is not None else "PENDING",
            "category": row_a.get("category", ""),
            "rank": row_a.get("rank", ""),
            "document_type": row_a.get("document_type", ""),
            "heading": row_a.get("heading", ""),
            "page_start": row_a.get("page_start", ""),
            "notes_A": (row_a.get("notes") or "").strip(),
            "notes_B": (row_b.get("notes") or "").strip(),
        })
    return rows


def write_qrels(path: Path, rows: list[list[str]]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["query_id", "chunk_id", "doc_id", "relevance"])
        writer.writerows(rows)
    os.replace(tmp, path)


def build_qrels(
    a_rows: list[dict],
    b_by_key: dict[tuple[str, str], dict],
    decisions: dict[tuple[str, str], dict],
) -> tuple[list[list[str]], bool, int]:
    """Bangun qrels; kembalikan (rows, lengkap, jumlah baris belum final)."""
    rows: list[list[str]] = []
    unresolved = 0
    missing = 0

    for row_a in a_rows:
        key = key_of(row_a)
        row_b = b_by_key[key]
        label_a = parse_label(row_a.get("relevance_label"))
        label_b = parse_label(row_b.get("relevance_label"))

        if label_a is None or label_b is None:
            missing += 1
            continue

        if label_a == label_b:
            final = label_a
        else:
            final = decision_for(key, label_a, label_b, decisions)
            if final is None:
                unresolved += 1
                continue

        if final != "0":
            rows.append([
                row_a.get("query_id", ""),
                row_a.get("chunk_id", ""),
                row_a.get("doc_id", ""),
                final,
            ])

    complete = missing == 0 and unresolved == 0
    return rows, complete, missing + unresolved


def write_outputs(
    a_rows: list[dict],
    b_by_key: dict[tuple[str, str], dict],
    decisions: dict[tuple[str, str], dict],
    log_path: Path,
    qrels_path: Path,
    allow_partial: bool = False,
) -> dict:
    stats, disagreements = collect(a_rows, b_by_key, decisions)
    log_rows = make_log_rows(disagreements, decisions)

    if log_rows or log_path.exists():
        save_rows(log_path, log_rows, LOG_FIELDS)

    qrels_rows, complete, not_final = build_qrels(a_rows, b_by_key, decisions)
    written_path = None
    partial_path = qrels_path.with_name(f"{qrels_path.stem}_partial{qrels_path.suffix}")
    if complete or (allow_partial and stats["complete_pairs"] > 0):
        write_qrels(qrels_path, qrels_rows)
        written_path = qrels_path
        if partial_path.exists():
            try:
                partial_path.unlink()
            except OSError:
                pass
    elif stats["complete_pairs"] > 0:
        write_qrels(partial_path, qrels_rows)
        written_path = partial_path

    return {
        "stats": stats,
        "log_path": log_path,
        "qrels_path": written_path,
        "qrels_complete": complete,
        "qrels_forced_partial": bool(allow_partial and not complete),
        "qrels_rows": len(qrels_rows),
        "not_final": not_final,
        "partial_path": partial_path,
        "final_qrels_path": qrels_path,
    }


def print_stats(stats: dict) -> None:
    print()
    print(line("="))
    print("Ringkasan adjudikasi")
    print(line("="))
    print(f"Baris CSV A / B        : {stats['total']} / {stats['total']}")
    print(f"Berlabel A / B         : {stats['labeled_a']} / {stats['labeled_b']}")
    print(f"Pasangan lengkap       : {stats['complete_pairs']}")
    if stats["agreement_pct"] is None:
        print("Setuju                 : -")
    else:
        print(
            f"Setuju                 : {stats['agreements']} "
            f"({stats['agreement_pct']:.1f}% dari pasangan lengkap)"
        )
    print(f"Beda pendapat          : {stats['disagreements']}")
    print(f"  sudah diputuskan     : {stats['resolved']}")
    print(f"  masih PENDING        : {stats['pending']}")
    print(f"Belum lengkap          : {stats['missing']}")
    if stats["invalid_a"] or stats["invalid_b"]:
        print(
            f"Label tidak valid      : A={stats['invalid_a']} | B={stats['invalid_b']} "
            "(dianggap belum berlabel)"
        )
    if stats["kappa"] is None:
        print("Cohen's kappa A vs B   : n/a (belum ada pasangan lengkap)")
    else:
        print(f"Cohen's kappa A vs B   : {stats['kappa']:.4f}")


def print_outputs(info: dict) -> None:
    print()
    if info["qrels_path"] is None:
        print("Qrels belum dibuat: belum ada pasangan label A+B yang lengkap.")
        print("eval_retrieval.py akan memakai qrels_draft.tsv jika qrels.tsv tidak ada.")
    elif info["qrels_complete"]:
        print(f"Qrels LENGKAP          : {info['qrels_path']} ({info['qrels_rows']} baris relevan)")
        print("File ini siap dipakai oleh src/eval/eval_retrieval.py.")
    elif info.get("qrels_forced_partial"):
        print(
            f"Qrels SUBSET           : {info['qrels_path']} ({info['qrels_rows']} baris relevan)"
        )
        print(
            f"Ditulis dengan --allow-partial; masih ada {info['not_final']} baris belum final. "
            "Gunakan hanya untuk evaluasi subset/dev, bukan benchmark final."
        )
    else:
        print(
            f"Qrels BELUM LENGKAP    : {info['qrels_path']} ({info['qrels_rows']} baris relevan)"
        )
        print(
            f"{info['final_qrels_path'].name} tidak diperbarui karena masih ada {info['not_final']} baris "
            "yang belum final (label kosong atau disagreement belum diputuskan)."
        )
        print("eval_retrieval.py akan memakai qrels.tsv lama (atau qrels_draft.tsv) jika ada.")
    if info["log_path"].exists():
        print(f"Log disagreement       : {info['log_path']}")
    else:
        print("Log disagreement       : - (tidak ada disagreement)")


def render(
    item: dict,
    current_index: int,
    total: int,
    full_text: dict[str, str],
    decisions: dict[tuple[str, str], dict],
    q_meta: dict[tuple[str, str], tuple[int, int]],
) -> None:
    row_a = item["row_a"]
    row_b = item["row_b"]
    label_a = item["label_a"]
    label_b = item["label_b"]
    key = item["key"]
    q_pos, q_total = q_meta.get(key, (0, 0))

    print()
    print(line("="))
    print(
        f"Adjudikasi {current_index}/{total} | {row_a.get('query_id', '?')}"
        f" | {row_a.get('category', '-')} | kandidat {q_pos}/{q_total}"
    )
    print(line("="))
    print(wrap(f"Pertanyaan: {row_a.get('query', '')}"))
    print()
    print(
        f"Kandidat rank {row_a.get('rank', '?')} | {row_a.get('doc_id', '?')}"
        f" ({row_a.get('document_type', '-')}) | halaman {row_a.get('page_start', '-')}"
    )
    print(wrap(f"Heading: {(row_a.get('heading') or '-').strip()}"))
    print()
    print("Teks passage:")
    text = full_text.get(row_a.get("chunk_id", ""), "")
    if not text:
        text = row_a.get("passage_preview", "")
        print("  (teks penuh tidak tersedia; memakai passage_preview dari CSV)")
    print(wrap(text))
    print()
    print(line("-"))
    print(f"Label A: {label_a} ({LABEL_NAMES[label_a]})")
    note_a = (row_a.get("notes") or "").strip()
    if note_a:
        print(wrap(f"Catatan A: {note_a}"))
    print(f"Label B: {label_b} ({LABEL_NAMES[label_b]})")
    note_b = (row_b.get("notes") or "").strip()
    if note_b:
        print(wrap(f"Catatan B: {note_b}"))

    entry = decisions.get(key)
    final = decision_for(key, label_a, label_b, decisions)
    if final is None:
        print("Keputusan akhir: - (PENDING)")
    else:
        print(f"Keputusan akhir: {final} ({LABEL_NAMES[final]}) [RESOLVED]")
    if (
        entry
        and parse_label(entry.get("label_A")) == label_a
        and parse_label(entry.get("label_B")) == label_b
    ):
        note = (entry.get("resolution_notes") or "").strip()
        if note and note.upper() != "NEEDS_ADJUDICATION":
            print(wrap(f"Catatan keputusan: {note}"))
    print(line("-"))
    print("Kontrol: 0/1/2=pilih akhir | a=ikut A | b=ikut B | p=sebelumnya | s=lewati | n=catatan | q=keluar | ?=bantuan")


def set_decision(
    decisions: dict[tuple[str, str], dict],
    item: dict,
    final: str | None,
    note: str | None = None,
) -> None:
    key = item["key"]
    old = decisions.get(key, {})
    old_matches = bool(
        old
        and parse_label(old.get("label_A")) == item["label_a"]
        and parse_label(old.get("label_B")) == item["label_b"]
    )
    notes = (old.get("resolution_notes") or "").strip() if old_matches else ""
    if note is not None:
        notes = note
    decisions[key] = {
        "query_id": item["row_a"].get("query_id", ""),
        "chunk_id": item["row_a"].get("chunk_id", ""),
        "label_A": item["label_a"],
        "label_B": item["label_b"],
        "adjudicated_label": final or "",
        "resolution_notes": notes,
        "status": "RESOLVED" if final is not None else "PENDING",
    }


def prompt_note(
    decisions: dict[tuple[str, str], dict],
    item: dict,
) -> None:
    key = item["key"]
    entry = decisions.get(key, {})
    current = (entry.get("resolution_notes") or "").strip()
    if current and (
        parse_label(entry.get("label_A")) == item["label_a"]
        and parse_label(entry.get("label_B")) == item["label_b"]
    ):
        print(f"Catatan keputusan saat ini: {current}")
    print("Ketik catatan baru (Enter=batal, '-'=hapus catatan).")
    note = input("Catatan > ").strip()
    final = decision_for(key, item["label_a"], item["label_b"], decisions)
    if note == "-":
        set_decision(decisions, item, final, note="")
        print("Catatan dihapus.")
    elif note:
        set_decision(decisions, item, final, note=note)
        print("Catatan disimpan.")


def prompt_action() -> str:
    return input(
        "Pilih [0/1/2, a=ikut A, b=ikut B, p=kembali, s=lewati, n=catatan, q=keluar, ?=bantuan] > "
    ).strip().lower()


def build_q_meta(a_rows: list[dict]) -> dict[tuple[str, str], tuple[int, int]]:
    groups: dict[str, list[str]] = {}
    for row in a_rows:
        groups.setdefault(str(row.get("query_id", "")), []).append(str(row.get("chunk_id", "")))
    meta: dict[tuple[str, str], tuple[int, int]] = {}
    for qid, chunk_ids in groups.items():
        for pos, chunk_id in enumerate(chunk_ids, start=1):
            meta[(qid, chunk_id)] = (pos, len(chunk_ids))
    return meta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Adjudikasi label A/B WarisAI lewat terminal dan bangun qrels.tsv.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=HELP_TEXT,
    )
    parser.add_argument("--file-a", "--a", dest="file_a", type=Path, default=DEFAULT_A,
                        help=f"CSV anotator A (default: {DEFAULT_A})")
    parser.add_argument("--file-b", "--b", dest="file_b", type=Path, default=DEFAULT_B,
                        help=f"CSV anotator B (default: {DEFAULT_B})")
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG,
                        help=f"CSV log keputusan (default: {DEFAULT_LOG})")
    parser.add_argument("--qrels", type=Path, default=DEFAULT_QRELS,
                        help=f"Output qrels final (default: {DEFAULT_QRELS})")
    parser.add_argument("--review", action="store_true",
                        help="Tampilkan juga disagreement yang sudah diputuskan (untuk revisi).")
    parser.add_argument("--query", metavar="QID",
                        help="Hanya adjudikasi query tertentu, misalnya Q_001.")
    parser.add_argument("--no-fulltext", action="store_true",
                        help="Jangan baca chunks_meta.jsonl; cukup pakai passage_preview.")
    parser.add_argument("--chunks", type=Path,
                        help="Path chunks_meta.jsonl kustom (default: deteksi otomatis dari suffix chunk_id).")
    parser.add_argument("--report-only", action="store_true",
                        help="Hitung statistik dan tulis output tanpa mode interaktif.")
    parser.add_argument("--allow-partial", action="store_true",
                        help="Tetap tulis qrels.tsv walau belum semua baris final (untuk subset/dev).")
    return parser.parse_args()


def main() -> None:
    configure_console()
    args = parse_args()
    args.file_a = args.file_a if args.file_a.is_absolute() else BASE_DIR / args.file_a
    args.file_b = args.file_b if args.file_b.is_absolute() else BASE_DIR / args.file_b
    args.log = args.log if args.log.is_absolute() else BASE_DIR / args.log
    args.qrels = args.qrels if args.qrels.is_absolute() else BASE_DIR / args.qrels
    if args.chunks is not None and not args.chunks.is_absolute():
        args.chunks = BASE_DIR / args.chunks
    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.qrels.parent.mkdir(parents=True, exist_ok=True)

    try:
        a_rows, _ = load_rows(args.file_a)
        b_rows, _ = load_rows(args.file_b)
        b_by_key = align_rows(a_rows, b_rows)
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}")
        raise SystemExit(1)

    decisions = load_decisions(args.log)
    stats, disagreements = collect(a_rows, b_by_key, decisions)

    def persist() -> dict:
        return write_outputs(
            a_rows,
            b_by_key,
            decisions,
            args.log,
            args.qrels,
            allow_partial=args.allow_partial,
        )

    print()
    print(line("="))
    print("Adjudikasi Relevansi WarisAI")
    print(line("="))
    print(f"CSV A   : {args.file_a}")
    print(f"CSV B   : {args.file_b}")
    print_stats(stats)

    if args.query:
        qid_filter = args.query.strip()
        available = sorted({str(r.get("query_id", "")) for r in a_rows})
        if qid_filter not in available:
            print(f"Query '{qid_filter}' tidak ada. Contoh yang tersedia: {', '.join(available[:10])}")
            raise SystemExit(1)
    else:
        qid_filter = None

    pending = [d for d in disagreements if d["resolved_label"] is None]
    resolved = [d for d in disagreements if d["resolved_label"] is not None]
    active = (pending + resolved) if args.review else pending
    if qid_filter:
        active = [d for d in active if str(d["row_a"].get("query_id", "")) == qid_filter]

    if args.report_only or not active:
        info = persist()
        print_outputs(info)
        if args.report_only:
            print("\nMode --report-only: tidak ada input interaktif.")
        elif stats["complete_pairs"] == 0:
            print("\nBelum ada pasangan label A+B yang lengkap.")
            print("Selesaikan anotasi A dan B terlebih dahulu (annotate_cli.py).")
        elif disagreements and not pending:
            print("\nSemua disagreement sudah diputuskan.")
        elif not disagreements:
            print("\nTidak ada disagreement; label A dan B sama.")
        else:
            print("\nTidak ada disagreement pada filter query ini.")
            if stats["missing"]:
                print(f"Masih ada {stats['missing']} baris yang belum berlabel lengkap.")
        return

    full_text: dict[str, str] = {}
    if not args.no_fulltext:
        chunk_ids = {str(d["row_a"].get("chunk_id", "")) for d in active}
        full_text = load_display_texts(chunk_ids, args.chunks)
        if not full_text:
            print("\nCatatan: teks penuh tidak tersedia; memakai passage_preview dari CSV.")
    q_meta = build_q_meta(a_rows)

    print()
    print(line("="))
    print(f"Disagreement yang perlu diputuskan: {len(active)}")
    print("Label akhir: 0=tidak relevan | 1=relevan sebagian | 2=sangat relevan")
    print(line("="))

    index = 0
    try:
        while index < len(active):
            item = active[index]
            render(item, index + 1, len(active), full_text, decisions, q_meta)
            action = prompt_action()

            if action == "?":
                print()
                print(HELP_TEXT)
                continue

            if action in VALID_LABELS:
                set_decision(decisions, item, action)
                persist()
                print(f"Tersimpan: {action} ({LABEL_NAMES[action]})")
                index += 1
                continue

            if action == "a":
                set_decision(decisions, item, item["label_a"], note=None)
                # Isi catatan otomatis hanya jika belum ada catatan.
                entry = decisions[item["key"]]
                if not (entry.get("resolution_notes") or "").strip():
                    entry["resolution_notes"] = "Mengikuti anotator A."
                persist()
                print(f"Tersimpan: mengikuti A = {item['label_a']}")
                index += 1
                continue

            if action == "b":
                set_decision(decisions, item, item["label_b"], note=None)
                entry = decisions[item["key"]]
                if not (entry.get("resolution_notes") or "").strip():
                    entry["resolution_notes"] = "Mengikuti anotator B."
                persist()
                print(f"Tersimpan: mengikuti B = {item['label_b']}")
                index += 1
                continue

            if action == "s":
                index += 1
                continue

            if action == "p":
                if index == 0:
                    print("Sudah berada di disagreement pertama.")
                else:
                    index -= 1
                continue

            if action == "n":
                prompt_note(decisions, item)
                persist()
                continue

            if action == "q":
                info = persist()
                print("\nKeluar. Semua keputusan sudah disimpan.")
                print_stats(info["stats"])
                print_outputs(info)
                return

            if action == "":
                print("Input kosong. Masukkan 0, 1, 2, atau salah satu kontrol.")
            else:
                print(f"Input '{action}' tidak dikenal. Masukkan 0, 1, 2, atau ? untuk bantuan.")

    except (KeyboardInterrupt, EOFError):
        info = persist()
        print("\n\nDihentikan. Semua keputusan sudah disimpan.")
        print_stats(info["stats"])
        print_outputs(info)
        return

    info = persist()
    print("\nSelesai menjelajahi semua disagreement pada pilihan ini.")
    print_stats(info["stats"])
    print_outputs(info)


if __name__ == "__main__":
    main()
