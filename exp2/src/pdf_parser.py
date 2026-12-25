"""Page-aware PDF text extraction, title/abstract parsing, and chunking via PyMuPDF."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List

import pymupdf


@dataclass
class PaperChunk:
    chunk_id: str
    doc_id: str
    filename: str
    file_path: str
    title: str
    page_num: int
    chunk_idx: int
    text: str


@dataclass
class ParsedPaper:
    doc_id: str
    filename: str
    file_path: str
    title: str
    abstract: str
    summary_text: str
    num_pages: int
    chunks: List[PaperChunk]


def compute_doc_id(pdf_path: Path) -> str:
    """Stable SHA-1 content prefix so moving a PDF keeps the exact same document ID."""
    h = hashlib.sha1()
    with open(pdf_path, "rb") as f:
        while True:
            blk = f.read(1024 * 1024)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()[:16]


def clean_text(raw: str) -> str:
    if not raw:
        return ""
    # Fix common PDF soft/end-of-line hyphenation
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", raw)
    text = text.replace("\x00", " ").replace("\r", "\n")
    # Preserve paragraph breaks while collapsing single line wraps
    text = re.sub(r"\n{2,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    text = re.sub(r" {2,}", " ", text)
    return text.strip()


def _infer_title(doc: pymupdf.Document, pdf_path: Path, first_page_raw: str) -> str:
    meta_title = (doc.metadata or {}).get("title") or ""
    meta_title = re.sub(r"\s+", " ", meta_title).strip()
    bad_meta = re.compile(
        r"^(arxiv:|microsoft word|untitled|latex|powerpoint|provided proper|published as)",
        re.I,
    )
    if 6 <= len(meta_title) <= 220 and not bad_meta.match(meta_title):
        return meta_title

    # Rank first-page title candidates by font size.
    bad_line = re.compile(
        r"(arxiv:|preprint|published as a conference|under review|proceedings|copyright|"
        r"grants permission|attribution is provided|journalistic|scholarly works|http|@|doi:)",
        re.I,
    )
    if len(doc) > 0:
        try:
            page_dict = doc[0].get_text("dict")
            spans_info = []
            for block in page_dict.get("blocks", []):
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    line_txt = "".join(sp.get("text", "") for sp in line.get("spans", [])).strip()
                    line_txt = re.sub(r"\s+", " ", line_txt)
                    if not line_txt or len(line_txt) < 3 or bad_line.search(line_txt):
                        continue
                    max_sz = max((float(sp.get("size", 0.0)) for sp in line.get("spans", [])), default=0.0)
                    y0 = float(line.get("bbox", [0, 0, 0, 0])[1])
                    # Ignore footer / lower half headers
                    if y0 < doc[0].rect.height * 0.55 and max_sz > 0:
                        spans_info.append((max_sz, y0, line_txt))
            if spans_info:
                top_sz = max(s[0] for s in spans_info)
                title_lines = [s for s in spans_info if s[0] >= top_sz - 1.0]
                title_lines.sort(key=lambda s: s[1])
                # Stop at large vertical gap if a secondary big heading appears later
                picked = [title_lines[0][2]]
                prev_y = title_lines[0][1]
                for _, y0, txt in title_lines[1:4]:
                    if y0 - prev_y > top_sz * 3.0:
                        break
                    picked.append(txt)
                    prev_y = y0
                cand = re.sub(r"\s+", " ", " ".join(picked)).strip()
                if 4 <= len(cand) <= 220:
                    return cand
        except Exception:
            pass

    # Fallback: pick first substantial non-boilerplate lines from page 1
    lines = [ln.strip() for ln in first_page_raw.splitlines() if ln.strip()]
    good: List[str] = []
    for ln in lines[:16]:
        if bad_line.search(ln) or len(ln) <= 3:
            continue
        good.append(ln)
        if len(" ".join(good)) >= 120 or len(good) >= 2:
            break
    if good:
        return re.sub(r"\s+", " ", " ".join(good))[:200]
    return pdf_path.stem.replace("_", " ")


def _extract_abstract(pages_clean: List[str]) -> str:
    head = "\n\n".join(pages_clean[:2])
    m = re.search(
        r"\babstract\b[\s:.\-—]*\n*(.{120,2400}?)(?=\n\s*(?:1[\s.]|I[\s.]|introduction\b|keywords\b|index terms\b)|\Z)",
        head,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if m:
        return re.sub(r"\s+", " ", m.group(1)).strip()[:1800]
    return head[:1500].strip()


def split_into_chunks(text: str, chunk_size: int = 1000, overlap: int = 180) -> List[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks: List[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            # Prefer snapping to a sentence or whitespace boundary near the end
            window = text[start + int(chunk_size * 0.6) : end]
            split_pos = max(window.rfind(". "), window.rfind("。"), window.rfind("\n"), window.rfind(" "))
            if split_pos > 0:
                end = start + int(chunk_size * 0.6) + split_pos + 1
        piece = text[start:end].strip()
        if len(piece) >= 40:
            chunks.append(piece)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return chunks


def parse_pdf(
    pdf_path: Path,
    chunk_size: int = 1000,
    overlap: int = 180,
    max_pages: int | None = None,
) -> ParsedPaper:
    pdf_path = Path(pdf_path).resolve()
    with open(pdf_path, "rb") as _fh:
        _head = _fh.read(1024)
    if b"%PDF-" not in _head:
        raise ValueError(f"Not a valid PDF file (missing %PDF- header): {pdf_path.name}")
    doc_id = compute_doc_id(pdf_path)
    pymupdf.TOOLS.mupdf_display_errors(False)

    with pymupdf.open(pdf_path) as doc:
        num_pages = len(doc)
        limit = min(num_pages, max_pages) if max_pages else num_pages
        first_raw = doc[0].get_text("text") if num_pages > 0 else ""
        title = _infer_title(doc, pdf_path, first_raw)

        pages_clean: List[str] = []
        chunks: List[PaperChunk] = []
        global_idx = 0
        for p_idx in range(limit):
            raw = doc[p_idx].get_text("text")
            cleaned = clean_text(raw)
            pages_clean.append(cleaned)
            if not cleaned:
                continue
            for piece in split_into_chunks(cleaned, chunk_size=chunk_size, overlap=overlap):
                chunks.append(
                    PaperChunk(
                        chunk_id=f"{doc_id}_p{p_idx + 1:03d}_c{global_idx:04d}",
                        doc_id=doc_id,
                        filename=pdf_path.name,
                        file_path=str(pdf_path),
                        title=title,
                        page_num=p_idx + 1,
                        chunk_idx=global_idx,
                        text=piece,
                    )
                )
                global_idx += 1

    abstract = _extract_abstract(pages_clean)
    lead_excerpt = " ".join(pages_clean[:2])[:2600]
    summary_text = f"Title: {title}\n\nAbstract: {abstract}\n\nExcerpt: {lead_excerpt}"

    return ParsedPaper(
        doc_id=doc_id,
        filename=pdf_path.name,
        file_path=str(pdf_path),
        title=title,
        abstract=abstract,
        summary_text=summary_text,
        num_pages=num_pages,
        chunks=chunks,
    )
