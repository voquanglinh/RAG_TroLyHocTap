"""Cấu hình chung của project, đọc từ biến môi trường / file .env."""
from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv là tùy chọn
    pass

ROOT = Path(__file__).resolve().parent


def _env(name: str, default: str) -> str:
    value = os.getenv(name)
    return value if value not in (None, "") else default


# --- Đường dẫn ---------------------------------------------------------------
PDF_DIR = Path(_env("PDF_DIR", str(ROOT / "data" / "pdfs")))
CORPUS_FILE = Path(_env("CORPUS_FILE", str(ROOT / "data" / "corpus.json")))
INDEX_DIR = Path(_env("INDEX_DIR", str(ROOT / "indexes")))
EVAL_DIR = ROOT / "eval"
CACHE_DIR = Path(_env("CACHE_DIR", str(ROOT / ".cache")))

# --- Gemini ------------------------------------------------------------------
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""

# Mô hình embedding dùng cho Semantic Search.
#   sentence-transformers -> chạy local trên máy, KHÔNG tốn quota API (mặc định, đúng RET-01)
#   gemini                -> Gemini Embedding qua API (free tier giới hạn 1.000 request/ngày)
EMBEDDING_PROVIDER = _env("EMBEDDING_PROVIDER", "sentence-transformers").lower()
GEMINI_EMBED_MODEL = _env("GEMINI_EMBED_MODEL", "gemini-embedding-001")
EMBED_DIM = int(_env("EMBED_DIM", "768"))
EMBED_BATCH_SIZE = int(_env("EMBED_BATCH_SIZE", "50"))
ST_MODEL = _env("ST_MODEL", "intfloat/multilingual-e5-base")
ST_DEVICE = _env("ST_DEVICE", "") or None  # None = tự chọn (cuda/mps/cpu); có thể đặt "cpu"
ST_BATCH_SIZE = int(_env("ST_BATCH_SIZE", "32"))

# LLM sinh câu trả lời. Danh sách dự phòng dùng khi model chính không khả dụng
# (hết quota, model bị đổi tên/ngừng hỗ trợ...).
GEMINI_LLM_MODEL = _env("GEMINI_LLM_MODEL", "gemini-3.8-flash")
GEMINI_LLM_FALLBACKS = [
    m.strip()
    for m in _env(
        "GEMINI_LLM_FALLBACKS", "gemini-3.5-flash-lite,gemini-3.6-flash,gemini-2.5-flash"
    ).split(",")
    if m.strip()
]
LLM_TEMPERATURE = float(_env("LLM_TEMPERATURE", "0.2"))
# Mức "suy nghĩ" trước khi trả lời: minimal | low | medium | high | default.
# Thấp hơn = nhanh hơn. Hỏi đáp dựa trên context có sẵn không cần suy luận sâu -> "low".
LLM_THINKING_LEVEL = _env("LLM_THINKING_LEVEL", "low").lower()
# Hiển thị câu trả lời dạng streaming trong app (chữ hiện dần)
LLM_STREAMING = _env("LLM_STREAMING", "true").lower() in ("1", "true", "yes")
LLM_MAX_OUTPUT_TOKENS = int(_env("LLM_MAX_OUTPUT_TOKENS", "2048"))

# --- Retrieval ---------------------------------------------------------------
TOP_K = int(_env("TOP_K", "5"))
# Ngưỡng cosine tối thiểu; dưới ngưỡng này coi như "không tìm thấy" (0 = tắt)
MIN_SCORE = float(_env("MIN_SCORE", "0.0"))

# --- Chunking ----------------------------------------------------------------
# Fixed-size: cắt theo số từ, bỏ qua ranh giới câu/đoạn (baseline)
FIXED_CHUNK_WORDS = int(_env("FIXED_CHUNK_WORDS", "150"))
FIXED_OVERLAP_WORDS = int(_env("FIXED_OVERLAP_WORDS", "25"))
# Recursive: ưu tiên cắt theo đoạn -> dòng -> câu -> từ
RECURSIVE_CHUNK_CHARS = int(_env("RECURSIVE_CHUNK_CHARS", "1000"))
RECURSIVE_OVERLAP_CHARS = int(_env("RECURSIVE_OVERLAP_CHARS", "150"))
# Bỏ chunk quá ngắn (thường là rác: số trang, chú thích hình rời rạc)
MIN_CHUNK_CHARS = int(_env("MIN_CHUNK_CHARS", "80"))

STRATEGIES = ["fixed", "recursive"]
