"""Pipeline RAG: câu hỏi -> Semantic Search (FAISS) -> context -> Gemini -> câu trả lời có trích dẫn."""
from __future__ import annotations

import re
import time
import unicodedata
from dataclasses import dataclass, field

from .chunking import format_location
from .vector_store import FaissStore, Hit

INSUFFICIENT_TAG = "[KHÔNG ĐỦ THÔNG TIN]"

SYSTEM_PROMPT = f"""Bạn là trợ lý học tập, giúp sinh viên hiểu giáo trình môn Machine Learning.
Bạn CHỈ được dùng thông tin trong các đoạn tài liệu được cung cấp (đánh số [1], [2], ...).

Quy tắc bắt buộc:
1. Không dùng kiến thức bên ngoài các đoạn tài liệu. Không bịa công thức, số liệu, ví dụ.
2. Sau mỗi ý hoặc câu quan trọng, ghi trích dẫn số đoạn đã dùng, ví dụ: "... [2]" hoặc "... [1][3]".
   Chỉ trích dẫn đoạn thực sự chứa thông tin đó.
3. Nếu các đoạn tài liệu hoàn toàn không chứa thông tin để trả lời, hãy bắt đầu câu trả lời bằng
   đúng chuỗi {INSUFFICIENT_TAG} rồi nói ngắn gọn rằng tài liệu hiện có không đề cập.
   Nếu chỉ trả lời được một phần, hãy trả lời phần đó và nói rõ phần nào tài liệu không đề cập.
4. Trả lời bằng tiếng Việt, rõ ràng, có cấu trúc. Giữ thuật ngữ tiếng Anh trong ngoặc khi cần,
   ví dụ: "hạ gradient (gradient descent)". Công thức viết bằng LaTeX trong dấu $...$.
5. Theo loại câu hỏi:
   - Định nghĩa: nêu định nghĩa ngắn gọn trước, sau đó giải thích.
   - Giải thích: trình bày ý tưởng, cách hoạt động, công thức chính (nếu có trong tài liệu).
   - Ví dụ: nêu ví dụ có trong tài liệu và giải thích ngắn.
   - So sánh: dùng bảng Markdown so sánh theo từng tiêu chí, kèm trích dẫn.
   - Câu hỏi nhiều phần: trả lời lần lượt từng phần với tiêu đề con.
   - Hỏi theo chương/trang/mục: tóm tắt nội dung tại vị trí đó.
6. KHÔNG tự viết danh sách nguồn ở cuối – hệ thống sẽ tự thêm."""


@dataclass
class Answer:
    question: str
    answer: str
    hits: list[Hit]
    cited: list[tuple[int, Hit]] = field(default_factory=list)
    insufficient: bool = False
    filters: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)
    context_tokens: int = 0
    model: str | None = None

    def sources_markdown(self) -> str:
        if not self.cited:
            return ""
        lines = [f"- [{n}] {format_location(h.chunk)}" for n, h in self.cited]
        return "**Nguồn:**\n" + "\n".join(lines)

    def full_markdown(self) -> str:
        src = self.sources_markdown()
        return self.answer + ("\n\n" + src if src else "")


# ---------------------------------------------------------------------------
# Lọc theo vị trí: "chương 3", "trang 27", "mục 3.2.1", "sách Mitchell"
# ---------------------------------------------------------------------------
def _fold(s: str) -> str:
    s = unicodedata.normalize("NFD", s.lower())
    return "".join(c for c in s if unicodedata.category(c) != "Mn").replace("đ", "d")


DOC_ALIASES = {
    "mitchell_ml": ["mitchell", "tom mitchell"],
    "cos324_notes": ["cos 324", "cos324", "princeton", "course notes", "lecture notes"],
}


def parse_location_filters(question: str) -> dict:
    q = _fold(question)
    f: dict = {}
    if m := re.search(r"\b(?:chuong|chapter|ch\.)\s*(\d{1,2})\b", q):
        f["chapter"] = int(m.group(1))
    if m := re.search(r"\b(?:muc|section|phan|tieu muc)\s*(\d{1,2}(?:\.\d{1,2}){1,2})\b", q):
        f["section"] = m.group(1)
    if m := re.search(r"\b(?:trang|page|tr\.)\s*(\d{1,3})\b", q):
        f["page"] = int(m.group(1))
    docs = [d for d, names in DOC_ALIASES.items() if any(n in q for n in names)]
    if len(docs) == 1:
        f["document_id"] = docs[0]
    return f


def _chunk_matches(c: dict, f: dict) -> bool:
    if f.get("document_ids") and c["document_id"] not in f["document_ids"]:
        return False
    if f.get("document_id") and c["document_id"] != f["document_id"]:
        return False
    if f.get("chapter") is not None and c.get("chapter_number") != f["chapter"]:
        return False
    if f.get("section"):
        sec = str(c.get("section") or "")
        if not (sec == f["section"] or sec.startswith(f["section"] + " ") or sec.startswith(f["section"] + ".")):
            return False
    if f.get("page") is not None:
        s = c.get("printed_start_page") or c["start_page"]
        e = c.get("printed_end_page") or c["end_page"]
        if not (s <= f["page"] <= e):
            return False
    return True


class RAGPipeline:
    def __init__(self, store: FaissStore, embedder, llm=None, top_k: int = 5, min_score: float = 0.0):
        self.store = store
        self.embedder = embedder
        self.llm = llm
        self.top_k = top_k
        self.min_score = min_score

    # ------------------------------------------------------------ retrieval
    def retrieve(self, question: str, top_k: int | None = None, ui_filters: dict | None = None,
                 auto_filters: bool = True) -> tuple[list[Hit], dict, dict]:
        k = top_k or self.top_k
        t0 = time.perf_counter()
        qvec = self.embedder.embed_query(question)
        t1 = time.perf_counter()

        filters = dict(ui_filters or {})
        if auto_filters:
            for key, val in parse_location_filters(question).items():
                filters.setdefault(key, val)
        allowed = None
        applied = {}
        if any(v not in (None, [], "") for v in filters.values()):
            allowed = {c["chunk_id"] for c in self.store.chunks if _chunk_matches(c, filters)}
            if allowed:
                applied = filters
            else:  # bộ lọc quá chặt (vd. sai số trang) -> bỏ lọc, tìm trên toàn corpus
                allowed = None
                applied = {"ignored_filters": filters}
        hits = self.store.search(qvec, k, allowed)
        t2 = time.perf_counter()
        timings = {"embed_query_ms": round((t1 - t0) * 1000, 1), "search_ms": round((t2 - t1) * 1000, 1),
                   "retrieval_ms": round((t2 - t0) * 1000, 1)}
        return hits, applied, timings

    # -------------------------------------------------------------- context
    @staticmethod
    def build_context(hits: list[Hit]) -> str:
        parts = []
        for i, h in enumerate(hits, 1):
            parts.append(f"[{i}] ({format_location(h.chunk, with_pdf_page=False)})\n{h.chunk['text']}")
        return "\n\n---\n\n".join(parts)

    # --------------------------------------------------------------- answer
    @staticmethod
    def build_prompt(question: str, hits: list[Hit]) -> str:
        context = RAGPipeline.build_context(hits)
        return f"CÁC ĐOẠN TÀI LIỆU:\n\n{context}\n\n=====\nCÂU HỎI: {question}\n\nTRẢ LỜI:"

    def _no_hits_answer(self, question, hits, applied, timings) -> Answer | None:
        if not hits or (self.min_score and hits[0].score < self.min_score):
            return Answer(question, f"{INSUFFICIENT_TAG} Không tìm thấy đoạn tài liệu nào đủ liên quan.",
                          hits, insufficient=True, filters=applied, timings=timings)
        if self.llm is None:
            raise RuntimeError("Chưa cấu hình LLM (Gemini).")
        return None

    def make_answer(self, question: str, hits: list[Hit], text: str, timings: dict, applied: dict,
                    prompt: str) -> Answer:
        text = text.strip()
        timings["total_ms"] = round(timings.get("retrieval_ms", 0) + timings.get("generation_ms", 0), 1)
        insufficient = text.startswith(INSUFFICIENT_TAG)
        cited_nums = sorted({int(n) for n in re.findall(r"\[(\d{1,2})\]", text) if 1 <= int(n) <= len(hits)})
        usage = getattr(self.llm, "last_usage", {}) or {}
        return Answer(
            question=question,
            answer=text,
            hits=hits,
            cited=[(n, hits[n - 1]) for n in cited_nums],
            insufficient=insufficient,
            filters=applied,
            timings=timings,
            context_tokens=usage.get("prompt_tokens") or len(prompt) // 4,
            model=getattr(self.llm, "last_model", None),
        )

    def answer(self, question: str, top_k: int | None = None, ui_filters: dict | None = None,
               hits: list[Hit] | None = None) -> Answer:
        """Sinh câu trả lời một lần (dùng cho script đánh giá)."""
        timings: dict = {}
        applied: dict = {}
        if hits is None:
            hits, applied, timings = self.retrieve(question, top_k, ui_filters)
        if (early := self._no_hits_answer(question, hits, applied, timings)) is not None:
            return early
        prompt = self.build_prompt(question, hits)
        t0 = time.perf_counter()
        text = self.llm.generate(prompt, system=SYSTEM_PROMPT)
        timings["generation_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        return self.make_answer(question, hits, text, timings, applied, prompt)

    def answer_stream(self, question: str, hits: list[Hit], timings: dict | None = None,
                      applied: dict | None = None) -> "AnswerStream":
        """Sinh câu trả lời dạng streaming (dùng cho app).

        Duyệt qua đối tượng trả về để nhận từng đoạn chữ; sau khi duyệt xong,
        `.answer` chứa `Answer` đầy đủ (trích dẫn, thời gian, token...)."""
        return AnswerStream(self, question, hits, dict(timings or {}), dict(applied or {}))


class AnswerStream:
    def __init__(self, pipe: RAGPipeline, question: str, hits: list[Hit], timings: dict, applied: dict):
        self.pipe, self.question, self.hits = pipe, question, hits
        self.timings, self.applied = timings, applied
        self.answer: Answer | None = None

    def __iter__(self):
        early = self.pipe._no_hits_answer(self.question, self.hits, self.applied, self.timings)
        if early is not None:
            self.answer = early
            yield early.answer
            return
        prompt = self.pipe.build_prompt(self.question, self.hits)
        parts: list[str] = []
        t0 = time.perf_counter()
        for piece in self.pipe.llm.stream(prompt, system=SYSTEM_PROMPT):
            if not parts:
                self.timings["first_token_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            parts.append(piece)
            yield piece
        self.timings["generation_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        self.answer = self.pipe.make_answer(self.question, self.hits, "".join(parts), self.timings,
                                            self.applied, prompt)
