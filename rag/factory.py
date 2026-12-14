"""Tiện ích khởi tạo pipeline từ index đã build (dùng chung cho app và script đánh giá)."""
from __future__ import annotations

from pathlib import Path

from .embeddings import get_embedder
from .llm import GeminiLLM
from .rag_pipeline import RAGPipeline
from .vector_store import FaissStore


def available_strategies(index_dir: Path) -> list[str]:
    index_dir = Path(index_dir)
    if not index_dir.exists():
        return []
    return sorted(p.name for p in index_dir.iterdir() if (p / "index.faiss").exists())


def provider_of(store: FaissStore) -> str:
    return "gemini" if str(store.meta.get("embedding", "")).startswith("gemini") else "sentence-transformers"


def make_llm(cfg) -> GeminiLLM:
    return GeminiLLM(cfg.GEMINI_API_KEY, cfg.GEMINI_LLM_MODEL, cfg.GEMINI_LLM_FALLBACKS,
                     cfg.LLM_TEMPERATURE, cfg.LLM_MAX_OUTPUT_TOKENS,
                     thinking_level=cfg.LLM_THINKING_LEVEL)


def load_pipeline(cfg, strategy: str, with_llm: bool = True, embedder=None, llm=None) -> RAGPipeline:
    store = FaissStore.load(Path(cfg.INDEX_DIR) / strategy)
    if embedder is None:
        # Câu hỏi phải được embed bằng đúng mô hình đã dùng khi build index
        embedder = get_embedder(cfg, provider_of(store))
    if embedder.name != store.meta.get("embedding"):
        raise ValueError(
            f"Index '{strategy}' được build bằng {store.meta.get('embedding')} nhưng embedder hiện tại là "
            f"{embedder.name}. Hãy build lại index hoặc sửa cấu hình embedding trong .env."
        )
    if with_llm and llm is None:
        llm = make_llm(cfg)
    return RAGPipeline(store, embedder, llm, cfg.TOP_K, cfg.MIN_SCORE)
