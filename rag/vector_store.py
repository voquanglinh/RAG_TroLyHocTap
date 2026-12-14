"""FAISS index cho Semantic Search (RET-02, phương án 1).

* Index: IndexIDMap2(IndexFlatIP) – tìm kiếm chính xác (exact) bằng tích vô
  hướng trên vector đã chuẩn hóa L2, tức là cosine similarity. Với ~2.000 chunk
  mỗi chiến lược, exact search chỉ mất vài mili-giây nên không cần index xấp xỉ
  (IVF/HNSW) và không mất độ chính xác.
* ID trong FAISS chính là `chunk_id` của chunk -> kết quả tra cứu trả về đúng
  metadata (source/page/section) để trích dẫn.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Hit:
    chunk: dict
    score: float
    rank: int


class FaissStore:
    def __init__(self, chunks: list[dict], vectors: np.ndarray, meta: dict | None = None):
        import faiss

        self.chunks = chunks
        self.by_id = {c["chunk_id"]: c for c in chunks}
        self.vectors = np.ascontiguousarray(vectors, dtype="float32")
        self.meta = meta or {}
        self.dim = self.vectors.shape[1]
        self.index = faiss.IndexIDMap2(faiss.IndexFlatIP(self.dim))
        ids = np.array([c["chunk_id"] for c in chunks], dtype="int64")
        self.index.add_with_ids(self.vectors, ids)
        self._row = {cid: i for i, cid in enumerate(ids.tolist())}

    # ------------------------------------------------------------------ I/O
    def save(self, folder: Path) -> None:
        import faiss

        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(folder / "index.faiss"))
        np.save(folder / "embeddings.npy", self.vectors)
        with open(folder / "chunks.jsonl", "w", encoding="utf-8") as f:
            for c in self.chunks:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        (folder / "meta.json").write_text(json.dumps(self.meta, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, folder: Path) -> "FaissStore":
        folder = Path(folder)
        chunks = [json.loads(l) for l in open(folder / "chunks.jsonl", encoding="utf-8") if l.strip()]
        vectors = np.load(folder / "embeddings.npy")
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        return cls(chunks, vectors, meta)

    # --------------------------------------------------------------- search
    def search(self, qvec: np.ndarray, k: int, allowed_ids: set[int] | None = None) -> list[Hit]:
        q = np.asarray(qvec, dtype="float32").reshape(1, -1)
        if allowed_ids is not None:
            # Lọc theo metadata (tài liệu / chương / trang / mục): chấm điểm trên tập con
            ids = [cid for cid in allowed_ids if cid in self._row]
            if not ids:
                return []
            rows = np.array([self._row[cid] for cid in ids])
            scores = self.vectors[rows] @ q[0]
            order = np.argsort(-scores)[:k]
            return [Hit(self.by_id[ids[i]], float(scores[i]), r + 1) for r, i in enumerate(order)]
        scores, ids = self.index.search(q, min(k, len(self.chunks)))
        return [
            Hit(self.by_id[int(cid)], float(s), r + 1)
            for r, (s, cid) in enumerate(zip(scores[0], ids[0]))
            if cid != -1
        ]


def build_store(chunks: list[dict], embedder, batch_size: int = 50, progress=None, extra_meta=None) -> FaissStore:
    from .chunking import chunk_stats
    from .embeddings import chunk_embedding_text

    t0 = time.time()
    vectors = embedder.embed_documents([chunk_embedding_text(c) for c in chunks], batch_size, progress)
    meta = {
        "embedding": embedder.name,
        "dim": int(vectors.shape[1]),
        "faiss_index": "IndexIDMap2(IndexFlatIP) – cosine (vector chuẩn hóa L2)",
        "embed_seconds": round(time.time() - t0, 1),
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "stats": chunk_stats(chunks),
    }
    meta.update(extra_meta or {})
    return FaissStore(chunks, vectors, meta)
