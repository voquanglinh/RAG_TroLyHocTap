"""Metric đánh giá Retrieval (EVAL-03) và citation.

Ground truth của mỗi câu hỏi là một danh sách "đơn vị bằng chứng" (evidence unit).
Định dạng trong CSV (cột `ground_truth`):

    cos324_notes:48-52 ; cos324_notes:53-54 ; mitchell_ml:385-388 | cos324_notes:196-199

* `;` ngăn cách các đơn vị BẮT BUỘC (câu nhiều thành phần có nhiều đơn vị).
* `|` ngăn cách các phương án THAY THẾ trong cùng một đơn vị (thông tin có ở cả 2 tài liệu).
* Trang là trang PDF (1-based), khoảng đóng a-b.

Một chunk được coi là LIÊN QUAN nếu trùng tài liệu và khoảng trang [start_page, end_page]
giao với một khoảng trang trong ground truth.

* Precision@k = số chunk liên quan trong top-k / k
* Recall@k    = số đơn vị bằng chứng được phủ bởi top-k / tổng số đơn vị
* Hit@k       = 1 nếu có ít nhất một chunk liên quan trong top-k
* MRR         = 1 / thứ hạng của chunk liên quan đầu tiên
* nDCG@k      = DCG nhị phân / IDCG
"""
from __future__ import annotations

import math
import re

Range = tuple[str, int, int]


def parse_ground_truth(s: str) -> list[list[Range]]:
    units = []
    for unit in str(s or "").split(";"):
        alts = []
        for alt in unit.split("|"):
            alt = alt.strip()
            if not alt:
                continue
            m = re.match(r"^([\w\-]+)\s*:\s*(\d+)(?:\s*-\s*(\d+))?$", alt)
            if not m:
                raise ValueError(f"Ground truth không hợp lệ: '{alt}'")
            a = int(m.group(2))
            b = int(m.group(3) or a)
            alts.append((m.group(1), a, b))
        if alts:
            units.append(alts)
    return units


def _overlaps(chunk: dict, r: Range) -> bool:
    doc, a, b = r
    return chunk["document_id"] == doc and chunk["start_page"] <= b and chunk["end_page"] >= a


def chunk_is_relevant(chunk: dict, units: list[list[Range]]) -> bool:
    return any(_overlaps(chunk, r) for alts in units for r in alts)


def units_covered(chunks: list[dict], units: list[list[Range]]) -> int:
    return sum(any(_overlaps(c, r) for c in chunks for r in alts) for alts in units)


def retrieval_metrics(chunks: list[dict], units: list[list[Range]], k: int = 3) -> dict:
    top = chunks[:k]
    rel = [chunk_is_relevant(c, units) for c in chunks]
    first = next((i + 1 for i, r in enumerate(rel) if r), None)
    dcg = sum(1 / math.log2(i + 2) for i, r in enumerate(rel[:k]) if r)
    n_ideal = min(k, max(len(units), sum(rel)))
    idcg = sum(1 / math.log2(i + 2) for i in range(n_ideal)) or 1.0
    return {
        f"precision@{k}": sum(rel[:k]) / k,
        f"recall@{k}": units_covered(top, units) / len(units) if units else 0.0,
        f"hit@{k}": 1.0 if any(rel[:k]) else 0.0,
        "mrr": 1 / first if first else 0.0,
        f"ndcg@{k}": dcg / idcg,
    }


def citation_precision(cited_chunks: list[dict], units: list[list[Range]]) -> float | None:
    """Tỉ lệ nguồn được trích dẫn thực sự nằm trong ground truth."""
    if not cited_chunks:
        return None
    return sum(chunk_is_relevant(c, units) for c in cited_chunks) / len(cited_chunks)


def redundancy(chunks: list[dict], min_shared: int = 3) -> float:
    """Tỉ lệ cặp chunk trong top-k có đoạn văn bị lặp lại (chung >= `min_shared`
    5-gram từ, tức là trùng ít nhất ~7 từ liên tiếp). Đây thường là phần overlap
    giữa 2 chunk kề nhau -> tốn token context mà không thêm thông tin (CH-04)."""

    def shingles(t: str) -> set:
        w = t.lower().split()
        return {" ".join(w[i : i + 5]) for i in range(max(1, len(w) - 4))}

    sh = [shingles(c["text"]) for c in chunks]
    pairs = dup = 0
    for i in range(len(sh)):
        for j in range(i + 1, len(sh)):
            pairs += 1
            if len(sh[i] & sh[j]) >= min_shared:
                dup += 1
    return dup / pairs if pairs else 0.0
