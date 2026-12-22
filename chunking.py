"""
Structure-aware chunking for automotive service manuals (Step 1).
Splits PDF pages on section headings and paragraph boundaries into 300-500 token
chunks with ~15% overlap, carrying metadata: source, page, section_title, car_model.
Does not modify app.py, notebooks, or the baseline faiss_index_mechanic index.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Iterable

from langchain_core.documents import Document
from pypdf import PdfReader
from transformers import AutoTokenizer

# Known PDF converter boilerplate lines to strip
BOILERPLATE_PATTERNS = [
    re.compile(r"^\s*This version of Total HTML Converter is unregistered\.?\s*$", re.IGNORECASE),
]

# Nissan N16 section/figure reference codes (e.g. NJEC0072, SEF594K, BR-6, EC-187)
NISSAN_CODE_LINE = re.compile(r"^(?:[A-Z]{2,5}\d{3,5}[A-Z]{0,2}|[A-Z]{2,3}-\d{1,4})$")

# Common service-manual section heading keywords
HEADING_PREFIX_RE = re.compile(
    r"^(?:"
    r"SPECIFICATIONS?|GENERAL SPECIFICATIONS?|SERVICE DATA(?:\s+AND\s+SPECIFICATIONS?)?|"
    r"PREPARATION(?:\s+[A-Z0-9]+)?|TROUBLE DIAGNOSIS|DIAGNOSTIC(?:S| PROCEDURE)?|"
    r"COMPONENT DESCRIPTION|DESCRIPTION|INSPECTION(?:\s+AND\s+ADJUSTMENT)?|"
    r"REMOVAL(?:\s+AND\s+INSTALLATION)?|INSTALLATION|DISASSEMBLY|ASSEMBLY|"
    r"ADJUSTMENT|CHECKING|PRECAUTIONS?|TESTING|TEST|OPERATION|MAINTENANCE|"
    r"TIGHTENING TORQUE|TORQUE SPECIFICATIONS?|WIRING DIAGRAM|DTC\s+[A-Z0-9-]+|"
    r"CONSULT-II|SPECIAL SERVICE TOOLS?|COMMERCIAL SERVICE TOOLS?|"
    r"ON-VEHICLE SERVICE|OVERHAUL|REPAIR|SYSTEM DESCRIPTION|BASIC INSPECTION|"
    r"FAILURE|SYMPTOM|CAUSE|REMEDY|CIRCUIT"
    r")\b",
    re.IGNORECASE,
)

NUMBERED_HEADING_RE = re.compile(r"^\d{1,2}(?:\.\d{1,2}){0,2}\s+[A-Z][A-Za-z0-9 /&(),:-]{2,65}$")
BRACKET_HEADING_RE = re.compile(r"^\[[A-Za-z0-9 /&(),.:-]{2,50}\]$")


def detect_car_model_from_source(source_path: str) -> str:
    norm = source_path.replace("\\", "/").lower()
    if "hyundai" in norm or "elantra" in norm:
        return "Hyundai Elantra 2012"
    if "n16" in norm or "pulsar" in norm or "almera" in norm:
        return "Nissan N16"
    return "Unknown"


def is_section_heading(line: str) -> bool:
    s = line.strip()
    if not s or len(s) < 3 or len(s) > 75:
        return False
    if NISSAN_CODE_LINE.match(s):
        return False
    # Reject table-like data rows or lines ending with sentence punctuation
    if s.endswith((".", ";", ",")) and not s.endswith("etc."):
        return False
    digit_ratio = sum(ch.isdigit() for ch in s) / len(s)
    if digit_ratio > 0.35 and not s.upper().startswith("DTC"):
        return False

    if BRACKET_HEADING_RE.match(s):
        return True
    if HEADING_PREFIX_RE.match(s) and len(s.split()) <= 9:
        return True
    if NUMBERED_HEADING_RE.match(s):
        return True
    # Standalone ALL-CAPS heading with >= 2 alpha chars and <= 8 words
    alpha = [c for c in s if c.isalpha()]
    if len(alpha) >= 4 and len(s.split()) <= 8 and s == s.upper() and not re.search(r"[~±=<>]", s):
        return True
    # Short Title-Case line (at least 2 words, mostly capitalized)
    words = s.split()
    if 2 <= len(words) <= 7 and not re.search(r"[:=<>~±()]", s):
        cap_words = sum(1 for w in words if w[0].isupper() or w.lower() in {"and", "or", "of", "the", "to", "for", "in", "on", "with", "at", "by"})
        if cap_words == len(words) and any(w[0].isupper() for w in words):
            # Avoid matching proper-noun tool/part table cells with units
            if not re.search(r"\b(?:mm|cm|kg|kPa|psi|rpm|volts?|ohm|deg)\b", s, re.IGNORECASE):
                return True
    return False


def clean_page_text(raw: str) -> str:
    lines = raw.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    cleaned = []
    for ln in lines:
        if any(pat.match(ln) for pat in BOILERPLATE_PATTERNS):
            continue
        cleaned.append(ln.rstrip())
    return "\n".join(cleaned).strip()


def split_page_into_sections(text: str, carry_section: str) -> list[tuple[str, list[str]]]:
    """
    Returns list of (section_title, paragraphs) within a single page.
    Preserves paragraph boundaries; groups contiguous non-heading lines as paragraphs,
    breaking also on blank lines and logical bullet/step boundaries when blocks get long.
    """
    lines = text.split("\n")
    sections: list[tuple[str, list[str]]] = []
    current_title = carry_section
    current_lines: list[str] = []

    def flush():
        if current_lines:
            block = "\n".join(current_lines).strip()
            if block:
                # Split on blank lines into paragraphs
                paras = [p.strip() for p in re.split(r"\n\s*\n", block) if p.strip()]
                if paras:
                    sections.append((current_title, paras))
            current_lines.clear()

    for ln in lines:
        stripped = ln.strip()
        if not stripped:
            current_lines.append("")
            continue
        if is_section_heading(stripped):
            # If we already accumulated real body lines, start a new section block
            if any(x.strip() for x in current_lines):
                flush()
            current_title = stripped
            current_lines.append(stripped)
        else:
            current_lines.append(ln)
    flush()
    return sections


def split_long_block_into_lines(text: str, tokenizer, max_tokens: int) -> list[str]:
    """Split an oversized paragraph on line boundaries, falling back to token slices."""
    toks = tokenizer.encode(text, add_special_tokens=False)
    if len(toks) <= max_tokens:
        return [text]

    lines = [ln for ln in text.split("\n") if ln.strip()]
    units: list[str] = []
    buf: list[str] = []
    buf_toks = 0

    for ln in lines:
        ln_toks = len(tokenizer.encode(ln, add_special_tokens=False))
        if ln_toks > max_tokens:
            if buf:
                units.append("\n".join(buf))
                buf, buf_toks = [], 0
            # Hard token slice with 15% overlap for rare single giant lines
            ids = tokenizer.encode(ln, add_special_tokens=False)
            step = max(1, int(max_tokens * 0.85))
            for i in range(0, len(ids), step):
                units.append(tokenizer.decode(ids[i : i + max_tokens]))
            continue
        if buf_toks + ln_toks > max_tokens and buf:
            units.append("\n".join(buf))
            buf, buf_toks = [ln], ln_toks
        else:
            buf.append(ln)
            buf_toks += ln_toks
    if buf:
        units.append("\n".join(buf))
    return units


def take_trailing_overlap_lines(text: str, tokenizer, overlap_tokens: int) -> tuple[str, int]:
    """Take trailing whole lines up to ~overlap_tokens so chunk overlap respects line boundaries."""
    if overlap_tokens <= 0:
        return "", 0
    lines = [ln for ln in text.split("\n") if ln.strip()]
    selected: list[str] = []
    total = 0
    for ln in reversed(lines):
        n = len(tokenizer.encode(ln, add_special_tokens=False))
        if total + n > overlap_tokens and selected:
            break
        selected.append(ln)
        total += n
        if total >= overlap_tokens:
            break
    selected.reverse()
    return "\n".join(selected), total


def chunk_pdf_file(
    pdf_path: Path,
    repo_root: Path,
    tokenizer,
    target_tokens: int = 400,
    min_tokens: int = 300,
    max_tokens: int = 500,
    overlap_tokens: int = 60,
    use_backslash_for_nissan: bool = False,
) -> tuple[list[Document], int]:
    """Chunk one PDF file into structure-aware LangChain Documents."""
    rel = os.path.relpath(pdf_path, repo_root)
    if use_backslash_for_nissan and "N16-pulsar-almera" in rel:
        source_str = rel.replace("/", "\\")
    else:
        source_str = rel.replace("\\", "/")

    car_model = detect_car_model_from_source(source_str)
    reader = PdfReader(str(pdf_path))
    n_pages = len(reader.pages)
    docs: list[Document] = []
    carry_section = pdf_path.stem.upper()

    for page_idx, page in enumerate(reader.pages):
        raw = page.extract_text() or ""
        text = clean_page_text(raw)
        if not text or len(text.strip()) < 20:
            continue

        total_page_toks = len(tokenizer.encode(text, add_special_tokens=False))
        sections = split_page_into_sections(text, carry_section)
        if not sections:
            continue
        # Update carry-over section for subsequent pages
        carry_section = sections[-1][0]

        # If the whole page fits within max_tokens, keep it intact (preserves table integrity & page provenance)
        if total_page_toks <= max_tokens:
            # Choose the most specific heading found on the page
            page_title = sections[0][0]
            if len(sections) > 1 and sections[0][0] == pdf_path.stem.upper():
                page_title = sections[1][0]
            docs.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": source_str,
                        "page": page_idx,
                        "section_title": page_title,
                        "car_model": car_model,
                        "chunk_index": 0,
                        "token_count": total_page_toks,
                    },
                )
            )
            continue

        # Build atomic paragraph/sub-block units tagged with their section heading
        units: list[tuple[str, str, int]] = []  # (section_title, text, token_count)
        for sec_title, paras in sections:
            for p in paras:
                for sub in split_long_block_into_lines(p, tokenizer, max_tokens):
                    nt = len(tokenizer.encode(sub, add_special_tokens=False))
                    if nt > 0:
                        units.append((sec_title, sub, nt))

        # Pack units into 300-500 token chunks with ~15% overlap (~60 tokens)
        chunk_idx = 0
        cur_parts: list[str] = []
        cur_toks = 0
        cur_title = units[0][0] if units else carry_section

        i = 0
        while i < len(units):
            sec_title, u_text, u_toks = units[i]

            if not cur_parts:
                cur_title = sec_title
                cur_parts.append(u_text)
                cur_toks = u_toks
                i += 1
                continue

            # Prefer splitting on a new section heading once we reached min_tokens
            new_heading = sec_title != cur_title and cur_toks >= min_tokens
            would_exceed = cur_toks + u_toks > max_tokens

            if new_heading or would_exceed:
                chunk_text = "\n\n".join(cur_parts).strip()
                actual_toks = len(tokenizer.encode(chunk_text, add_special_tokens=False))
                docs.append(
                    Document(
                        page_content=chunk_text,
                        metadata={
                            "source": source_str,
                            "page": page_idx,
                            "section_title": cur_title,
                            "car_model": car_model,
                            "chunk_index": chunk_idx,
                            "token_count": actual_toks,
                        },
                    )
                )
                chunk_idx += 1

                # Apply ~15% trailing overlap if next unit fits comfortably with it
                ov_text, ov_toks = take_trailing_overlap_lines(chunk_text, tokenizer, overlap_tokens)
                if ov_text and ov_toks + u_toks <= max_tokens:
                    cur_parts = [ov_text, u_text]
                    cur_toks = ov_toks + u_toks
                    cur_title = sec_title
                else:
                    cur_parts = [u_text]
                    cur_toks = u_toks
                    cur_title = sec_title
                i += 1
            else:
                cur_parts.append(u_text)
                cur_toks += u_toks
                i += 1

        if cur_parts:
            chunk_text = "\n\n".join(cur_parts).strip()
            actual_toks = len(tokenizer.encode(chunk_text, add_special_tokens=False))
            docs.append(
                Document(
                    page_content=chunk_text,
                    metadata={
                        "source": source_str,
                        "page": page_idx,
                        "section_title": cur_title,
                        "car_model": car_model,
                        "chunk_index": chunk_idx,
                        "token_count": actual_toks,
                    },
                )
            )

    return docs, n_pages


def load_and_chunk_all_manuals(
    repo_root: Path,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    target_tokens: int = 400,
    min_tokens: int = 300,
    max_tokens: int = 500,
    overlap_tokens: int = 60,
) -> tuple[list[Document], dict]:
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    hyundai_pdf = repo_root / "data" / "2012 Hyundai Elantra Workshop Manual.pdf"
    nissan_dir = repo_root / "data" / "N16-pulsar-almera"
    pdf_paths = [hyundai_pdf] + sorted(nissan_dir.glob("*.pdf"))

    all_docs: list[Document] = []
    total_pages = 0
    for p in pdf_paths:
        docs, n_pg = chunk_pdf_file(
            p,
            repo_root,
            tokenizer,
            target_tokens=target_tokens,
            min_tokens=min_tokens,
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
        )
        all_docs.extend(docs)
        total_pages += n_pg
        print(f"  Chunked {p.name}: {n_pg} pages -> {len(docs)} chunks")

    toks = sorted(d.metadata["token_count"] for d in all_docs)
    unique_pages = set((d.metadata["source"], d.metadata["page"]) for d in all_docs)
    stats = {
        "n_pdfs": len(pdf_paths),
        "total_pdf_pages": total_pages,
        "unique_indexed_pages": len(unique_pages),
        "n_chunks": len(all_docs),
        "token_min": toks[0] if toks else 0,
        "token_p50": toks[len(toks) // 2] if toks else 0,
        "token_p95": toks[int(len(toks) * 0.95)] if toks else 0,
        "token_mean": round(sum(toks) / len(toks), 1) if toks else 0,
        "token_max": toks[-1] if toks else 0,
        "params": {
            "tokenizer": model_name,
            "target_tokens": target_tokens,
            "min_tokens": min_tokens,
            "max_tokens": max_tokens,
            "overlap_tokens": overlap_tokens,
            "overlap_pct": round(100.0 * overlap_tokens / target_tokens, 1),
        },
    }
    return all_docs, stats


if __name__ == "__main__":
    import json
    root = Path(__file__).resolve().parent
    docs, stats = load_and_chunk_all_manuals(root)
    print("\n=== CHUNKING STATS ===")
    print(json.dumps(stats, indent=2))
    print("\n=== SAMPLE CHUNKS ===")
    for idx in [20, 100, 1000, 2500]:
        if idx < len(docs):
            d = docs[idx]
            print(f"--- [{idx}] meta={d.metadata} ---")
            print(d.page_content[:260].replace("\n", " | "))
