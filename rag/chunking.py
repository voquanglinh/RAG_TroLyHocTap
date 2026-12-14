"""Hai chiến lược chunking để so sánh (CH-01, CH-02).

* fixed     – Fixed-size theo số từ, cửa sổ trượt có overlap, KHÔNG quan tâm
              ranh giới câu/đoạn. Dùng làm baseline.
* recursive – Recursive character splitting: ưu tiên cắt ở ranh giới đoạn,
              rồi câu, rồi mệnh đề, cuối cùng mới tới từ; có overlap.

Cả hai đều chạy trên từng `SectionUnit` (một mục của tài liệu) nên chunk không
bao giờ vắt qua 2 mục khác nhau, và luôn biết chính xác trang bắt đầu/kết thúc.
"""
from __future__ import annotations

import re
from statistics import mean, median

from .pdf_loader import SectionUnit

Span = tuple[int, int]


# ---------------------------------------------------------------------------
# Fixed-size
# ---------------------------------------------------------------------------
def fixed_spans(text: str, chunk_words: int, overlap_words: int) -> list[Span]:
    words = [m.span() for m in re.finditer(r"\S+", text)]
    if not words:
        return []
    step = max(1, chunk_words - overlap_words)
    spans = []
    for i in range(0, len(words), step):
        window = words[i : i + chunk_words]
        spans.append((window[0][0], window[-1][1]))
        if i + chunk_words >= len(words):
            break
    return spans


# ---------------------------------------------------------------------------
# Recursive
# ---------------------------------------------------------------------------
DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " "]


def _split_by(text: str, span: Span, sep: str) -> list[Span]:
    """Tách span theo sep, giữ sep ở cuối mảnh trước."""
    s, e = span
    pieces, cur = [], s
    idx = text.find(sep, s, e)
    while idx != -1:
        end = idx + len(sep)
        pieces.append((cur, end))
        cur = end
        idx = text.find(sep, cur, e)
    if cur < e:
        pieces.append((cur, e))
    return pieces


def _merge(pieces: list[Span], size: int, overlap: int) -> list[Span]:
    """Gộp các mảnh liên tiếp thành chunk <= size, lùi lại `overlap` ký tự."""
    chunks: list[Span] = []
    window: list[Span] = []
    for p in pieces:
        cur_len = (window[-1][1] - window[0][0]) if window else 0
        if window and cur_len + (p[1] - p[0]) > size:
            chunks.append((window[0][0], window[-1][1]))
            # giữ lại các mảnh cuối làm overlap
            while window and (window[-1][1] - window[0][0] > overlap or
                              window[-1][1] - window[0][0] + (p[1] - p[0]) > size):
                window.pop(0)
        window.append(p)
    if window:
        chunks.append((window[0][0], window[-1][1]))
    return chunks


def recursive_spans(
    text: str, size: int, overlap: int, separators: list[str] | None = None, span: Span | None = None
) -> list[Span]:
    separators = DEFAULT_SEPARATORS if separators is None else separators
    span = span or (0, len(text))
    if span[1] - span[0] <= size:
        return [span]
    sep_idx = next((i for i, s in enumerate(separators) if text.find(s, *span) != -1), None)
    if sep_idx is None:  # không còn dấu phân tách -> cắt cứng
        return [(i, min(i + size, span[1])) for i in range(span[0], span[1], size - overlap)]
    sep, rest = separators[sep_idx], separators[sep_idx + 1 :]
    pieces: list[Span] = []
    for p in _split_by(text, span, sep):
        if p[1] - p[0] > size:
            pieces.extend(recursive_spans(text, size, overlap, rest, p))
        else:
            pieces.append(p)
    return _merge(pieces, size, overlap)


# ---------------------------------------------------------------------------
# Tạo chunk + metadata
# ---------------------------------------------------------------------------
def _strip_span(text: str, span: Span) -> Span:
    s, e = span
    while s < e and text[s].isspace():
        s += 1
    while e > s and text[e - 1].isspace():
        e -= 1
    return s, e


def make_chunks(units: list[SectionUnit], strategy: str, cfg) -> list[dict]:
    chunks: list[dict] = []
    for unit in units:
        if strategy == "fixed":
            spans = fixed_spans(unit.text, cfg.FIXED_CHUNK_WORDS, cfg.FIXED_OVERLAP_WORDS)
        elif strategy == "recursive":
            spans = recursive_spans(unit.text, cfg.RECURSIVE_CHUNK_CHARS, cfg.RECURSIVE_OVERLAP_CHARS)
        else:
            raise ValueError(f"Chiến lược chunking không hỗ trợ: {strategy}")

        doc, ch = unit.doc, unit.chapter
        for span in spans:
            s, e = _strip_span(unit.text, span)
            text = unit.text[s:e]
            if len(text) < cfg.MIN_CHUNK_CHARS:
                continue
            pages = unit.pages_for(s, e)
            if not pages:
                continue
            main_page = max(pages, key=lambda x: x[1])[0]
            start_page, end_page = min(p for p, _ in pages), max(p for p, _ in pages)
            chunks.append(
                {
                    "chunk_id": len(chunks),
                    "text": text,
                    "source": doc.path.name if doc.path else doc.file,
                    "document_id": doc.document_id,
                    "document_title": doc.document_title,
                    "short_name": doc.short_name,
                    "author": doc.author,
                    "year": doc.year,
                    "course": doc.course,
                    "chapter_number": ch.number if ch else None,
                    "chapter_title": ch.title if ch else None,
                    "section": unit.section or (f"Mở đầu chương {ch.number}" if ch else None),
                    "page": main_page,  # trang PDF chứa phần lớn chunk
                    "start_page": start_page,
                    "end_page": end_page,
                    "printed_page": doc.printed_page(main_page),
                    "printed_start_page": doc.printed_page(start_page),
                    "printed_end_page": doc.printed_page(end_page),
                    "strategy": strategy,
                    "n_chars": len(text),
                    "n_words": len(text.split()),
                }
            )
    return chunks


def chunk_stats(chunks: list[dict], small: int = 300, large: int = 1500) -> dict:
    """Thống kê cho FR-09 / CH-03 / CH-04."""
    if not chunks:
        return {"n_chunks": 0}
    lens = [c["n_chars"] for c in chunks]
    words = [c["n_words"] for c in chunks]
    multi_page = sum(c["start_page"] != c["end_page"] for c in chunks)
    by_doc: dict[str, int] = {}
    for c in chunks:
        by_doc[c["short_name"]] = by_doc.get(c["short_name"], 0) + 1
    return {
        "n_chunks": len(chunks),
        "avg_chars": round(mean(lens), 1),
        "median_chars": median(lens),
        "min_chars": min(lens),
        "max_chars": max(lens),
        "avg_words": round(mean(words), 1),
        "pct_small(<%d chars)" % small: round(100 * sum(l < small for l in lens) / len(lens), 1),
        "pct_large(>%d chars)" % large: round(100 * sum(l > large for l in lens) / len(lens), 1),
        "pct_multi_page": round(100 * multi_page / len(chunks), 1),
        "chunks_per_document": by_doc,
    }


def format_location(c: dict, with_pdf_page: bool = True) -> str:
    """Chuỗi trích dẫn: tên tài liệu, chương/mục, trang (FR-06)."""
    parts = [c["short_name"]]
    if c.get("chapter_number") is not None and c.get("chapter_title"):
        parts.append(f"Chương {c['chapter_number']}: {c['chapter_title']}")
    if c.get("section") and not str(c["section"]).startswith("Mở đầu"):
        parts.append(f"Mục {c['section']}")
    ps, pe = c.get("printed_start_page"), c.get("printed_end_page")
    if ps:
        page_txt = f"trang {ps}" if ps == pe or not pe else f"trang {ps}–{pe}"
        if with_pdf_page and c["start_page"] != ps:
            pdf = c["start_page"] if c["start_page"] == c["end_page"] else f"{c['start_page']}–{c['end_page']}"
            page_txt += f" (PDF tr. {pdf})"
    else:
        page_txt = f"trang PDF {c['page']}"
    parts.append(page_txt)
    return ", ".join(parts)
