"""Structure-aware chunker for WarisAI (KHI per-Pasal, Putusan per-Section/Menimbang, Articles per-Paragraph).

Produces compact, sentence-boundary chunks (target <= 260 words) so they fit well inside
embedding limits (512 tokens) and stay fast to read during human annotation.
"""

import csv
import json
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
CLEAN_DIR = BASE_DIR / "warisai_dataset" / "processed" / "cleaned"
CHUNKS_DIR = BASE_DIR / "warisai_dataset" / "processed" / "chunks"
META_DIR = BASE_DIR / "metadata"

MAX_WORDS = 260
MIN_WORDS = 25

PAGE_FOOTER_RE = re.compile(
    r"(?im)^\s*(?:Hal(?:aman)?\.?\s*\d+\s*dari\s*\d+[^\n]*|Disclaimer\s+Kepaniteraan[^\n]*)$"
)
EXCESS_MASK_RE = re.compile(r"(?:[Xx]{5,}[\s,.;:/-]*){2,}")


def load_canonical_docs() -> list[dict]:
    """Load cleaned docs, skipping exact SHA-256 duplicates and low-text scans."""
    reg = {
        r["doc_id"]: r
        for r in csv.DictReader((META_DIR / "source_register.csv").open(encoding="utf-8"))
    }
    dedup = json.loads((META_DIR / "dedup_report.json").read_text(encoding="utf-8"))
    skip_ids = set()
    for group in dedup.get("exact_sha256_duplicates", []):
        skip_ids.update(group[1:])

    docs = []
    for doc_id, meta in sorted(reg.items()):
        if doc_id in skip_ids or meta["extraction_status"] != "ok":
            continue
        rec = json.loads((CLEAN_DIR / f"{doc_id}.json").read_text(encoding="utf-8"))
        rec["meta"] = meta
        docs.append(rec)
    return docs


def normalize_khi_ocr(text: str) -> str:
    """Fix common OCR typos on KHI headings (e.g. Pasall82 -> Pasal 182, BUKU Ill -> BUKU III)."""
    def fix_pasal(m: re.Match) -> str:
        raw_num = m.group(1)
        fixed = raw_num.replace("l", "1").replace("I", "1").replace("O", "0").replace("o", "0")
        # Handle OCR double-l artifact like Pasall17 -> Pasal 117 or Pasall70 -> Pasal 170
        if len(fixed) == 4 and fixed.startswith("11"):
            fixed = fixed[1:]
        return f"Pasal {fixed}"

    out_lines = []
    for line in text.splitlines():
        s = line.strip()
        if re.match(r"^BUKU\s+[IVXl1]{1,4}\s*$", s):
            roman = re.sub(r"[l1]", "I", s.split()[-1].upper())
            out_lines.append(f"BUKU {roman}")
            continue
        if re.match(r"^BAB\s+[IVXl1]{1,5}\s*$", s):
            roman = re.sub(r"[l1]", "I", s.split()[-1].upper())
            out_lines.append(f"BAB {roman}")
            continue
        m_p = re.match(r"^Pasal\s*([0-9lIOo]{1,4})\s*$", s)
        if m_p:
            out_lines.append(fix_pasal(m_p))
            continue
        out_lines.append(line)
    return "\n".join(out_lines)


def clean_court_page(text: str) -> str:
    """Strip repetitive page footers and collapse long Xxxxx redaction chains."""
    text = PAGE_FOOTER_RE.sub("", text)
    text = EXCESS_MASK_RE.sub("[REDACTED] ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def doc_with_page_offsets(doc: dict, is_court: bool = False, is_khi: bool = False) -> tuple[str, list[tuple[int, int, int]]]:
    parts, spans, pos = [], [], 0
    for pg in doc.get("pages", []):
        txt = pg["text"].strip()
        if is_court:
            txt = clean_court_page(txt)
        elif is_khi:
            txt = normalize_khi_ocr(txt)
        if not txt:
            continue
        start = pos
        parts.append(txt)
        pos += len(txt) + 2
        spans.append((start, pos, pg["page"]))
    return "\n\n".join(parts), spans


def pages_for_span(spans: list[tuple[int, int, int]], start: int, end: int) -> tuple[int, int]:
    hit = [p for s, e, p in spans if e >= start and s <= end]
    return (hit[0], hit[-1]) if hit else (1, 1)


def split_sentences_pack(text: str, max_words: int = MAX_WORDS) -> list[str]:
    """Pack paragraphs/sentences cleanly without ever cutting mid-sentence."""
    if len(text.split()) <= max_words:
        return [text.strip()] if text.strip() else []

    # Split on paragraphs first, then sentences if a single paragraph exceeds max_words
    units = []
    for para in re.split(r"\n\s*\n", text.strip()):
        para = para.strip()
        if not para:
            continue
        if len(para.split()) <= max_words:
            units.append(para)
        else:
            sents = re.split(r"(?<=[.!?;])\s+(?=[A-Z0-9(\[])", para)
            for s in sents:
                s = s.strip()
                if not s:
                    continue
                if len(s.split()) <= max_words:
                    units.append(s)
                else:
                    # Hard fallback only if a single sentence has no punctuation > max_words
                    words = s.split()
                    for i in range(0, len(words), max_words):
                        units.append(" ".join(words[i : i + max_words]))

    chunks, cur, cur_w = [], [], 0
    for u in units:
        uw = len(u.split())
        if cur and cur_w + uw > max_words:
            chunks.append("\n".join(cur).strip())
            cur, cur_w = [u], uw
        else:
            cur.append(u)
            cur_w += uw
    if cur:
        chunks.append("\n".join(cur).strip())
    return chunks


def make_chunk(doc: dict, cid: str, heading: str, section: str, p_s: int, p_e: int, body: str, **extra) -> dict:
    m = doc["meta"]
    rec = {
        "chunk_id": cid,
        "doc_id": doc["doc_id"],
        "document_type": doc["document_type"],
        "court": m.get("court", ""),
        "case_date": m.get("case_date", ""),
        "case_class": m.get("case_class", ""),
        "section": section,
        "heading": heading,
        "page_start": p_s,
        "page_end": p_e,
        "word_count": len(body.split()),
        "text": body,
    }
    rec.update(extra)
    return rec


def chunk_khi(doc: dict) -> list[dict]:
    """Chunk KHI per Pasal with Buku/Bab breadcrumb metadata."""
    full_text, spans = doc_with_page_offsets(doc, is_khi=True)
    # Track BUKU / BAB / Pasal standalone lines
    token_re = re.compile(r"(?m)^(BUKU\s+[IVX]+|BAB\s+[IVX]+|Pasal\s+\d+)\s*$")
    matches = list(token_re.finditer(full_text))
    if not matches:
        return chunk_article(doc)

    cur_buku, cur_bab = "", ""
    pasal_blocks = []
    for i, m in enumerate(matches):
        label = m.group(1).strip()
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(full_text)
        if label.startswith("BUKU"):
            cur_buku = label
            cur_bab = ""
            continue
        if label.startswith("BAB"):
            cur_bab = label
            continue
        body = full_text[start:end].strip()
        p_s, p_e = pages_for_span(spans, start, end)
        pasal_blocks.append((cur_buku, cur_bab, label, body, p_s, p_e))

    chunks = []
    idx = 0
    for buku, bab, pasal, body, p_s, p_e in pasal_blocks:
        if len(body.split()) < 8:
            continue
        crumb = " | ".join(x for x in ["KHI", buku, bab, pasal] if x)
        # Split long Pasal on ayat/letter boundaries if > MAX_WORDS
        if len(body.split()) > MAX_WORDS:
            sub_units = re.split(r"(?m)(?=^(?:\(\d+\)|[a-z]\.\s))", body)
            pieces, cur, cw = [], [], 0
            for su in [x.strip() for x in sub_units if x.strip()]:
                w = len(su.split())
                if cur and cw + w > MAX_WORDS:
                    pieces.append("\n".join(cur))
                    cur, cw = [su], w
                else:
                    cur.append(su)
                    cw += w
            if cur:
                pieces.append("\n".join(cur))
        else:
            pieces = [body]

        for pi, piece in enumerate(pieces, 1):
            idx += 1
            text_with_crumb = f"[{crumb}]\n{piece}"
            pasal_num = re.search(r"\d+", pasal).group(0)
            chunks.append(
                make_chunk(
                    doc,
                    f"{doc['doc_id']}_sa_{idx:04d}",
                    pasal,
                    f"{buku} {bab}".strip() or "KHI",
                    p_s,
                    p_e,
                    text_with_crumb,
                    pasal=pasal_num,
                    buku=buku,
                    bab=bab,
                )
            )
    return chunks


def chunk_court(doc: dict) -> list[dict]:
    """Chunk court decisions by ALL-CAPS sections + Menimbang blocks, skipping noisy party headers."""
    full_text, spans = doc_with_page_offsets(doc, is_court=True)
    # Match standalone ALL-CAPS section headers only
    sec_re = re.compile(
        r"(?m)^[ \t]*(TENTANG\s+DUDUK\s+PERKARA(?:NYA)?|DUDUK\s+PERKARA|"
        r"TENTANG\s+(?:PERTIMBANGAN\s+)?HUKUM(?:NYA)?|PERTIMBANGAN\s+HUKUM|"
        r"M\s*E\s*N\s*G\s*A\s*D\s*I\s*L\s*I|M\s*E\s*N\s*E\s*T\s*A\s*P\s*K\s*A\s*N)[ \t:]*$"
    )
    matches = list(sec_re.finditer(full_text))
    m_meta = doc["meta"]
    court_lbl = m_meta.get("court") or "Peradilan Agama"
    year_lbl = m_meta.get("case_date") or ""
    base_crumb = " | ".join(x for x in [f"Putusan {doc['doc_id']}", court_lbl, year_lbl] if x)

    sections = []
    if not matches:
        # Fallback: skip first 250 chars if mostly redacted header, pack rest cleanly
        p_s, p_e = pages_for_span(spans, 0, len(full_text))
        sections.append(("ISI PUTUSAN", full_text, p_s, p_e))
    else:
        # Keep only a short metadata summary of header (skip noisy party address lists)
        for i, m in enumerate(matches):
            raw_sec = re.sub(r"\s+", " ", m.group(1)).strip()
            if "M E N G A D I L I" in raw_sec or raw_sec == "MENGADILI":
                sec_name = "AMAR PUTUSAN (MENGADILI)"
            elif "M E N E T A P K A N" in raw_sec or raw_sec == "MENETAPKAN":
                sec_name = "AMAR PENETAPAN"
            elif "HUKUM" in raw_sec:
                sec_name = "PERTIMBANGAN HUKUM"
            else:
                sec_name = "DUDUK PERKARA"
            start = m.start()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(full_text)
            body = full_text[start:end].strip()
            p_s, p_e = pages_for_span(spans, start, end)
            sections.append((sec_name, body, p_s, p_e))

    chunks = []
    idx = 0
    for sec_name, body, p_s, p_e in sections:
        if sec_name == "PERTIMBANGAN HUKUM":
            # Split cleanly on Menimbang, bahwa blocks first
            blocks = [b.strip() for b in re.split(r"(?m)(?=^\s*Menimbang\s*,?\s*bahwa\b)", body) if b.strip()]
            packed, cur, cw = [], [], 0
            for b in blocks:
                bw = len(b.split())
                if bw > MAX_WORDS:
                    if cur:
                        packed.append("\n\n".join(cur))
                        cur, cw = [], 0
                    packed.extend(split_sentences_pack(b, MAX_WORDS))
                elif cur and cw + bw > MAX_WORDS:
                    packed.append("\n\n".join(cur))
                    cur, cw = [b], bw
                else:
                    cur.append(b)
                    cw += bw
            if cur:
                packed.append("\n\n".join(cur))
        else:
            packed = split_sentences_pack(body, MAX_WORDS)

        for piece in packed:
            if len(piece.split()) < MIN_WORDS and "AMAR" not in sec_name:
                continue
            # Skip chunks that are mostly [REDACTED] noise
            if piece.count("[REDACTED]") > 6 and len(piece.split()) < 80:
                continue
            idx += 1
            text_with_crumb = f"[{base_crumb} | {sec_name}]\n{piece}"
            chunks.append(
                make_chunk(doc, f"{doc['doc_id']}_sa_{idx:04d}", sec_name, sec_name, p_s, p_e, text_with_crumb)
            )
    return chunks


def chunk_article(doc: dict) -> list[dict]:
    """Chunk Badilag articles and Kemenag guidance by subheadings & clean paragraph/sentence boundaries."""
    full_text, spans = doc_with_page_offsets(doc)
    title = doc["meta"].get("title", doc["doc_id"])[:70]
    sub_re = re.compile(r"(?m)^([A-Z]\.\s+[^\n]{3,80}|[1-9]\.\s+[A-Z][^\n]{3,80}|BAB\s+[IVX]+[^\n]{0,60})$")
    matches = list(sub_re.finditer(full_text))

    sections = []
    if not matches:
        p_s, p_e = pages_for_span(spans, 0, len(full_text))
        sections.append(("Isi", full_text, p_s, p_e))
    else:
        if matches[0].start() > 60:
            p_s, p_e = pages_for_span(spans, 0, matches[0].start())
            sections.append(("Pendahuluan", full_text[: matches[0].start()].strip(), p_s, p_e))
        for i, m in enumerate(matches):
            start = m.start()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(full_text)
            hdg = m.group(1).strip()[:70]
            p_s, p_e = pages_for_span(spans, start, end)
            sections.append((hdg, full_text[start:end].strip(), p_s, p_e))

    chunks = []
    idx = 0
    for hdg, body, p_s, p_e in sections:
        for piece in split_sentences_pack(body, MAX_WORDS):
            if len(piece.split()) < MIN_WORDS:
                continue
            idx += 1
            text_with_crumb = f"[{doc['doc_id']} | {title} | {hdg}]\n{piece}"
            chunks.append(
                make_chunk(doc, f"{doc['doc_id']}_sa_{idx:04d}", hdg, doc["document_type"], p_s, p_e, text_with_crumb)
            )
    return chunks


def main() -> None:
    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
    docs = load_canonical_docs()
    all_chunks = []
    by_type = {}

    for doc in docs:
        dt = doc["document_type"]
        if doc["doc_id"] == "KHI_002":
            cs = chunk_khi(doc)
        elif dt == "court_decision":
            cs = chunk_court(doc)
        else:
            cs = chunk_article(doc)
        all_chunks.extend(cs)
        by_type.setdefault(dt, []).extend(cs)

    out_path = CHUNKS_DIR / "chunks_structure_aware.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    print(f"Total docs processed: {len(docs)}")
    print(f"Saved {out_path.name}: {len(all_chunks)} chunks")
    for dt, cs in by_type.items():
        ws = sorted(c["word_count"] for c in cs)
        avg = sum(ws) / max(1, len(ws))
        p50 = ws[len(ws) // 2]
        p95 = ws[min(len(ws) - 1, int(0.95 * len(ws)))]
        print(f"  {dt:15s}: {len(cs):5d} chunks | min={ws[0]:3d} | p50={p50:3d} | avg={avg:5.1f} | p95={p95:3d} | max={ws[-1]:3d}")


if __name__ == "__main__":
    main()
