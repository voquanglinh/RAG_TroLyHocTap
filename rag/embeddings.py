"""Tạo embedding cho chunk và câu hỏi (RET-01).

Hai provider, cùng giao diện `embed_documents` / `embed_query`:
* GeminiEmbedder              – Gemini Embedding API (mặc định của project)
* SentenceTransformerEmbedder – SentenceTransformer chạy local (tùy chọn)

Mọi vector đều được chuẩn hóa L2 để tích vô hướng = cosine similarity.
Có cache trên đĩa theo hash nội dung để build lại index không phải gọi API lại
(rất quan trọng khi dùng Gemini free tier).
"""
from __future__ import annotations

import hashlib
import pickle
import time
from pathlib import Path

import numpy as np


def l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype="float32")
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0
    return x / norms


def chunk_embedding_text(chunk: dict) -> str:
    """Văn bản đem đi embed: thêm tiêu đề tài liệu/chương/mục làm ngữ cảnh."""
    header = [chunk.get("short_name") or ""]
    if chunk.get("chapter_title"):
        header.append(f"Chapter {chunk.get('chapter_number')}: {chunk['chapter_title']}")
    if chunk.get("section"):
        header.append(str(chunk["section"]))
    return " | ".join(h for h in header if h) + "\n" + chunk["text"]


class EmbeddingCache:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.data: dict[str, np.ndarray] = {}
        if self.path.exists():
            try:
                self.data = pickle.loads(self.path.read_bytes())
            except Exception:
                self.data = {}

    @staticmethod
    def key(text: str) -> str:
        return hashlib.sha1(text.encode("utf-8")).hexdigest()

    def get(self, text: str):
        return self.data.get(self.key(text))

    def put(self, text: str, vec) -> None:
        self.data[self.key(text)] = np.asarray(vec, dtype="float32")

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps(self.data))
        tmp.replace(self.path)


def _is_retryable(err: Exception) -> bool:
    code = getattr(err, "code", None) or getattr(err, "status_code", None)
    if code in (408, 429, 500, 502, 503, 504):
        return True
    msg = str(err).upper()
    return any(s in msg for s in ("RESOURCE_EXHAUSTED", "UNAVAILABLE", "DEADLINE", "429", "503", "TIMEOUT"))


class BaseEmbedder:
    name = "base"
    dim = 0

    def __init__(self, cache_dir: Path | None = None):
        self.cache = EmbeddingCache(Path(cache_dir) / f"emb_{self.cache_name()}.pkl") if cache_dir else None

    def cache_name(self) -> str:
        return self.name.replace("/", "_")

    # Các lớp con cài đặt 2 hàm này (trả về ma trận chưa chuẩn hóa)
    def _embed_docs(self, texts: list[str]) -> np.ndarray: ...
    def _embed_queries(self, texts: list[str]) -> np.ndarray: ...

    def embed_documents(self, texts: list[str], batch_size: int = 50, progress=None) -> np.ndarray:
        out: list = [None] * len(texts)
        todo = []
        for i, t in enumerate(texts):
            v = self.cache.get(t) if self.cache else None
            if v is not None:
                out[i] = v
            else:
                todo.append(i)
        done = len(texts) - len(todo)
        try:
            for b, start in enumerate(range(0, len(todo), batch_size)):
                idx = todo[start : start + batch_size]
                vecs = self._embed_docs([texts[i] for i in idx])
                for i, v in zip(idx, vecs):
                    out[i] = v
                    if self.cache:
                        self.cache.put(texts[i], v)
                done += len(idx)
                if progress:
                    progress(done, len(texts))
                if self.cache and b % 10 == 9:
                    self.cache.save()
        finally:
            if self.cache and todo:
                self.cache.save()
        return l2_normalize(np.vstack(out))

    def embed_query(self, text: str) -> np.ndarray:
        return l2_normalize(self._embed_queries([text]))[0]


class GeminiEmbedder(BaseEmbedder):
    """Gemini Embedding. Với gemini-embedding-001 dùng task_type
    RETRIEVAL_DOCUMENT / RETRIEVAL_QUERY; với gemini-embedding-2 (không nhận
    task_type) thì dùng tiền tố nhiệm vụ trong văn bản theo hướng dẫn của Google."""

    def __init__(self, api_key: str, model: str = "gemini-embedding-001", dim: int = 768,
                 cache_dir: Path | None = None, max_retries: int = 8):
        if not api_key:
            raise ValueError("Thiếu GEMINI_API_KEY (đặt trong file .env hoặc biến môi trường).")
        from google import genai  # import muộn để module vẫn dùng được khi chưa cài

        self.client = genai.Client(api_key=api_key)
        self.model = model
        self.dim = dim
        self.max_retries = max_retries
        self.name = f"gemini_{model}_{dim}"
        self.uses_task_type = "embedding-2" not in model
        super().__init__(cache_dir)

    def _call(self, texts: list[str], task_type: str) -> np.ndarray:
        from google.genai import types

        cfg = {"output_dimensionality": self.dim}
        if self.uses_task_type:
            cfg["task_type"] = task_type
        delay = 2.0
        for attempt in range(self.max_retries):
            try:
                res = self.client.models.embed_content(
                    model=self.model,
                    contents=[t[:8000] for t in texts],
                    config=types.EmbedContentConfig(**cfg),
                )
                return np.array([e.values for e in res.embeddings], dtype="float32")
            except Exception as err:  # noqa: BLE001
                if attempt == self.max_retries - 1 or not _is_retryable(err):
                    raise
                time.sleep(delay)
                delay = min(delay * 2, 60)
        raise RuntimeError("unreachable")

    def _embed_docs(self, texts):
        if not self.uses_task_type:
            texts = [f"title: none | text: {t}" for t in texts]
        return self._call(texts, "RETRIEVAL_DOCUMENT")

    def _embed_queries(self, texts):
        if not self.uses_task_type:
            texts = [f"task: question answering | query: {t}" for t in texts]
        return self._call(texts, "RETRIEVAL_QUERY")


class SentenceTransformerEmbedder(BaseEmbedder):
    """SentenceTransformer chạy local (CPU / GPU NVIDIA / Apple MPS) – không cần API key.
    Lần chạy đầu sẽ tải mô hình từ Hugging Face (~1 GB với e5-base), các lần sau dùng bản đã tải."""

    def __init__(self, model_name: str, cache_dir: Path | None = None, device: str | None = None,
                 batch_size: int = 32):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise ImportError("Chưa cài sentence-transformers. Chạy: pip install sentence-transformers") from e

        self.model = SentenceTransformer(model_name, device=device)
        self.batch_size = batch_size
        self.name = f"st_{model_name}"
        # Họ mô hình E5 cần tiền tố "query: " / "passage: "
        self.e5 = "e5" in model_name.lower()
        get_dim = getattr(self.model, "get_sentence_embedding_dimension", None) or \
            getattr(self.model, "get_embedding_dimension", None)
        self.dim = (get_dim() if get_dim else None) or len(self._encode(["dim"])[0])
        super().__init__(cache_dir)

    @property
    def device(self) -> str:
        return str(getattr(self.model, "device", "cpu"))

    def _encode(self, texts):
        return self.model.encode(texts, batch_size=self.batch_size, convert_to_numpy=True,
                                 show_progress_bar=False)

    def _embed_docs(self, texts):
        if self.e5:
            texts = [f"passage: {t}" for t in texts]
        return self._encode(texts)

    def _embed_queries(self, texts):
        if self.e5:
            texts = [f"query: {t}" for t in texts]
        return self._encode(texts)


def get_embedder(cfg, provider: str | None = None) -> BaseEmbedder:
    provider = (provider or cfg.EMBEDDING_PROVIDER).lower()
    if provider == "gemini":
        return GeminiEmbedder(cfg.GEMINI_API_KEY, cfg.GEMINI_EMBED_MODEL, cfg.EMBED_DIM, cfg.CACHE_DIR)
    if provider in ("sentence-transformers", "st", "sentence_transformers"):
        return SentenceTransformerEmbedder(cfg.ST_MODEL, cfg.CACHE_DIR, cfg.ST_DEVICE, cfg.ST_BATCH_SIZE)
    raise ValueError(f"EMBEDDING_PROVIDER không hợp lệ: {provider}")
