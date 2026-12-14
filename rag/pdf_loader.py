"""Đọc PDF theo từng trang, làm sạch văn bản và gắn metadata chương/mục.

Yêu cầu liên quan: DATA-05 (đọc theo trang), DATA-06 (làm sạch), MD-01/MD-02.

Kết quả cuối cùng là danh sách `SectionUnit`: mỗi unit là một mục (section)
liên tục của tài liệu, có thể trải qua nhiều trang, kèm bản đồ ký tự -> trang
để các chiến lược chunking luôn biết một chunk nằm ở trang nào.
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from pypdf import PdfReader


# ---------------------------------------------------------------------------
# Metadata tài liệu
# ---------------------------------------------------------------------------
@dataclass
class Chapter:
    number: int
    title: str
    start_page: int  # trang PDF (1-based)


@dataclass
class DocumentMeta:
    document_id: str
    file: str
    document_title: str
    short_name: str
    author: str
    year: int
    course: str
    page_offset: int = 0  # trang in trên sách = trang PDF - page_offset
    content_pages: tuple[int, int] | None = None
    chapters: list[Chapter] = field(default_factory=list)
    path: Path | None = None

    def printed_page(self, pdf_page: int) -> int | None:
        p = pdf_page - self.page_offset
        return p if p >= 1 else None

    def chapter_at(self, pdf_page: int) -> Chapter | None:
        current = None
        for ch in self.chapters:
            if ch.start_page <= pdf_page:
                current = ch
            else:
                break
        return current


def _find_pdf(pdf_dir: Path, file_name: str) -> Path | None:
    exact = pdf_dir / file_name
    if exact.exists():
        return exact
    # Cho phép tên file có tiền tố (vd. "046b6ae1-COS324_Course_Notes.pdf")
    for p in sorted(pdf_dir.glob("*.pdf")):
        if p.name.lower().endswith(file_name.lower()):
            return p
    return None


def load_corpus_meta(corpus_file: Path, pdf_dir: Path) -> list[DocumentMeta]:
    raw = json.loads(Path(corpus_file).read_text(encoding="utf-8"))
    docs = []
    for d in raw["documents"]:
        chapters = sorted(
            (Chapter(c["number"], c["title"], c["start_page"]) for c in d.get("chapters", [])),
            key=lambda c: c.start_page,
        )
        meta = DocumentMeta(
            document_id=d["document_id"],
            file=d["file"],
            document_title=d["document_title"],
            short_name=d.get("short_name", d["document_title"]),
            author=d.get("author", ""),
            year=d.get("year", 0),
            course=d.get("course", ""),
            page_offset=d.get("page_offset", 0),
            content_pages=tuple(d["content_pages"]) if d.get("content_pages") else None,
            chapters=chapters,
        )
        meta.path = _find_pdf(pdf_dir, meta.file)
        docs.append(meta)
    return docs


# ---------------------------------------------------------------------------
# Làm sạch văn bản (DATA-06)
# ---------------------------------------------------------------------------
_LIGATURES = {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl"}
_HEADER_NUM_FIRST = re.compile(r"^\s*(\d{1,3})\s+(.*\S)\s*$")
_HEADER_NUM_LAST = re.compile(r"^\s*(.*\S)\s+(\d{1,3})\s*$")
_HEADING = re.compile(r"^\s*(\d{1,2})\.(\d{1,2})(?:\.(\d{1,2}))?\.?\s+(\S.{2,90}?)\s*$")
_GLUED_HEADING = re.compile(r"(?<![\d.])([.!?)%\]])(\d{1,2}\.\d{1,2}(?:\.\d{1,2})?\s+(?:[A-Z]|[a-z]-[A-Z])[^\n]{2,90})$", re.M)
_BAD_HEADING_END = {"the", "of", "a", "an", "and", "to", "is", "in", "for", "with", "that", "by", "or"}


_SMALL_WORDS = {"a", "an", "the", "of", "and", "or", "to", "in", "on", "for", "with", "by", "as", "at",
                "via", "from", "vs", "vs.", "is", "its", "into"}


def _lowercase_words(words: list[str]) -> int:
    return sum(1 for w in words[1:] if w[:1].islower() and w.lower() not in _SMALL_WORDS and "-" not in w)


def normalize_text(text: str) -> str:
    for k, v in _LIGATURES.items():
        text = text.replace(k, v)
    text = unicodedata.normalize("NFC", text)
    text = text.replace(" ", " ").replace("­", "").replace("\t", " ")
    return text


def _case_ratio(s: str) -> tuple[float, float]:
    letters = [c for c in s if c.isalpha()]
    if not letters:
        return 0.0, 0.0
    up = sum(c.isupper() for c in letters) / len(letters)
    return up, 1 - up


def _is_running_header(line: str, printed_page: int | None, pdf_page: int) -> bool:
    """Dòng đầu trang dạng '22  MACHINE LEARNING' hoặc 'optimization via gradient descent 37'."""
    if len(line) > 130:
        return False
    for rx, num_group, text_group in ((_HEADER_NUM_FIRST, 1, 2), (_HEADER_NUM_LAST, 2, 1)):
        m = rx.match(line)
        if not m:
            continue
        num = int(m.group(num_group))
        expected = [p for p in (printed_page, pdf_page) if p]
        if not any(abs(num - e) <= 2 for e in expected):
            continue
        up, low = _case_ratio(m.group(text_group))
        if up >= 0.8 or low >= 0.85:
            return True
    return False


def _dehyphenate(text: str) -> str:
    # "comput-\ners" -> "computers" (chỉ khi phần sau viết thường)
    return re.sub(r"(\w)-[ \t]*\n[ \t]*([a-z])", r"\1\2", text)


def _lines_to_paragraphs(lines: list[str]) -> str:
    """Ghép các dòng bị ngắt cứng thành đoạn văn; giữ ranh giới đoạn bằng '\n\n'."""
    lines = [re.sub(r"[ ]{2,}", " ", ln).strip() for ln in lines]
    non_empty = [ln for ln in lines if ln]
    if not non_empty:
        return ""
    lengths = sorted(len(ln) for ln in non_empty)
    typical = lengths[int(len(lengths) * 0.75)] if lengths else 80
    out: list[str] = []
    buf: list[str] = []
    for ln in lines:
        if not ln:  # dòng trống -> kết thúc đoạn
            if buf:
                out.append(" ".join(buf))
                buf = []
            continue
        buf.append(ln)
        if re.search(r"[.!?:]['\")\]]?$", ln) and len(ln) < 0.8 * typical:
            out.append(" ".join(buf))
            buf = []
    if buf:
        out.append(" ".join(buf))
    text = "\n\n".join(p for p in out if p)
    text = re.sub(r"[ ]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ---------------------------------------------------------------------------
# Đọc PDF theo trang + nhận diện mục
# ---------------------------------------------------------------------------
@dataclass
class PageBlock:
    """Một phần văn bản thuộc đúng 1 trang và 1 mục."""

    page: int
    chapter: Chapter | None
    section: str | None
    text: str


@dataclass
class SectionUnit:
    """Một mục liên tục (có thể nhiều trang) - đầu vào của chunking."""

    doc: DocumentMeta
    chapter: Chapter | None
    section: str | None
    text: str
    page_spans: list[tuple[int, int, int]]  # (start_char, end_char, page)

    def pages_for(self, start: int, end: int) -> list[tuple[int, int]]:
        """Trả về [(page, số ký tự giao nhau)] cho đoạn [start, end)."""
        res = []
        for s, e, p in self.page_spans:
            overlap = min(end, e) - max(start, s)
            if overlap > 0:
                res.append((p, overlap))
        return res


def _title_case(title: str) -> str:
    title = title.strip(" .:")
    up, _ = _case_ratio(title)
    if up > 0.8:
        small = {"and", "of", "the", "a", "an", "to", "in", "for", "on", "with", "by", "or", "as"}
        words = title.lower().split()
        title = " ".join(
            w if (i and w in small) else w[:1].upper() + w[1:] for i, w in enumerate(words)
        )
    return title


def read_pdf_pages(doc: DocumentMeta) -> list[tuple[int, str]]:
    """Đọc từng trang (DATA-05). Trả về [(trang PDF 1-based, text thô)]."""
    if doc.path is None:
        raise FileNotFoundError(f"Không tìm thấy file PDF '{doc.file}' cho tài liệu {doc.document_id}")
    reader = PdfReader(str(doc.path))
    first, last = doc.content_pages or (1, len(reader.pages))
    pages = []
    for i in range(first - 1, min(last, len(reader.pages))):
        try:
            raw = reader.pages[i].extract_text() or ""
        except Exception:  # trang hỏng -> bỏ qua thay vì dừng cả pipeline
            raw = ""
        pages.append((i + 1, raw))
    return pages


def extract_blocks(doc: DocumentMeta, pages: Iterable[tuple[int, str]]) -> list[PageBlock]:
    blocks: list[PageBlock] = []
    current_chapter: Chapter | None = None
    current_section: str | None = None
    last_key: tuple[int, ...] = ()

    for pdf_page, raw in pages:
        text = _dehyphenate(normalize_text(raw))
        # pypdf đôi khi dính tiêu đề mục vào cuối dòng trước: "...80.7%.4.3 Support Vector Machines"
        text = _GLUED_HEADING.sub(r"\1\n\2", text)
        lines = text.split("\n")
        # Bỏ running header ở 1-2 dòng đầu trang
        printed = doc.printed_page(pdf_page)
        for _ in range(2):
            idx = next((i for i, ln in enumerate(lines) if ln.strip()), None)
            if idx is not None and _is_running_header(lines[idx], printed, pdf_page):
                lines = lines[idx + 1 :]
            else:
                break

        chapter = doc.chapter_at(pdf_page)
        if chapter is not current_chapter:
            current_chapter = chapter
            current_section = None
            last_key = ()

        buf: list[str] = []

        def flush():
            body = _lines_to_paragraphs(buf)
            if body:
                blocks.append(PageBlock(pdf_page, current_chapter, current_section, body))
            buf.clear()

        for ln in lines:
            m = _HEADING.match(ln)
            if m and current_chapter is not None:
                major = int(m.group(1))
                key = tuple(int(g) for g in m.groups()[:3] if g is not None)
                # Lỗi OCR mất dấu chấm: "1.23 Choosing..." thực ra là "1.2.3"
                if (
                    len(key) == 2
                    and 10 <= key[1] <= 99
                    and len(last_key) >= 2
                    and key[1] - last_key[1] > 3
                ):
                    key = (key[0], key[1] // 10, key[1] % 10)
                title = m.group(4)
                words = title.split()
                ok = (
                    major == current_chapter.number
                    and (title[:1].isupper() or re.match(r"[a-z]-[A-Z]", title))
                    and "=" not in title
                    and len(words) <= 12
                    and _lowercase_words(words) <= 2  # loại câu bài tập "4.10 Consider the ..."
                    and words[-1].lower().strip(",.") not in _BAD_HEADING_END
                    and not title.rstrip().endswith(",")
                    and key > last_key
                )
                if ok:
                    flush()
                    last_key = key
                    number = ".".join(str(k) for k in key)
                    current_section = f"{number} {_title_case(title)}"
                    buf.append(current_section)
                    buf.append("")
                    continue
            buf.append(ln)
        flush()
    return blocks


def blocks_to_units(doc: DocumentMeta, blocks: list[PageBlock]) -> list[SectionUnit]:
    units: list[SectionUnit] = []
    cur: SectionUnit | None = None
    for b in blocks:
        same = (
            cur is not None
            and cur.chapter is b.chapter
            and cur.section == b.section
        )
        if not same:
            cur = SectionUnit(doc, b.chapter, b.section, "", [])
            units.append(cur)
        if cur.text:
            # Nối qua ranh giới trang: nếu câu chưa kết thúc thì nối bằng dấu cách
            sep = "\n\n" if re.search(r"[.!?:]['\")\]]?$", cur.text) else " "
            cur.text += sep
        start = len(cur.text)
        cur.text += b.text
        cur.page_spans.append((start, len(cur.text), b.page))
    return [u for u in units if u.text.strip()]


def load_documents(docs: list[DocumentMeta]) -> list[SectionUnit]:
    units: list[SectionUnit] = []
    for doc in docs:
        pages = read_pdf_pages(doc)
        blocks = extract_blocks(doc, pages)
        units.extend(blocks_to_units(doc, blocks))
    return units
