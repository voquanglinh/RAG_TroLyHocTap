"""Đọc PDF -> làm sạch -> chunking -> embedding (Gemini) -> FAISS, cho từng chiến lược.

Ví dụ:
    python scripts/build_index.py                      # build cả fixed và recursive
    python scripts/build_index.py --strategies recursive
    python scripts/build_index.py --dry-run            # chỉ chunking + thống kê, không gọi API
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# Terminal Windows (cp1252) không in được tiếng Việt -> ép UTF-8
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

import config  # noqa: E402
from rag.chunking import chunk_stats, make_chunks  # noqa: E402
from rag.pdf_loader import load_corpus_meta, load_documents  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--strategies", nargs="+", default=config.STRATEGIES, choices=config.STRATEGIES)
    ap.add_argument("--provider", default=None, help="gemini | sentence-transformers (mặc định theo .env)")
    ap.add_argument("--dry-run", action="store_true", help="Chỉ chunking và in thống kê")
    args = ap.parse_args()

    docs = load_corpus_meta(config.CORPUS_FILE, config.PDF_DIR)
    missing = [d.file for d in docs if d.path is None]
    if missing:
        sys.exit(f"Thiếu file PDF trong {config.PDF_DIR}: {missing}")

    t0 = time.time()
    units = load_documents(docs)
    n_pages = len({(u.doc.document_id, p) for u in units for *_, p in u.page_spans})
    print(f"Đã đọc {len(docs)} tài liệu, {n_pages} trang có nội dung, {len(units)} mục ({time.time() - t0:.1f}s)")

    embedder = None
    if not args.dry_run:
        from rag.embeddings import get_embedder

        print("Đang tải mô hình embedding (lần đầu sẽ tải từ Hugging Face, có thể mất vài phút)...")
        embedder = get_embedder(config, args.provider)
        device = getattr(embedder, "device", "API")
        print(f"Embedding: {embedder.name} · thiết bị: {device}")

    all_stats = {}
    for strategy in args.strategies:
        chunks = make_chunks(units, strategy, config)
        stats = chunk_stats(chunks)
        all_stats[strategy] = stats
        print(f"\n=== {strategy}: {json.dumps(stats, ensure_ascii=False)}")
        if args.dry_run:
            continue

        from rag.vector_store import build_store

        def progress(done, total):
            print(f"\r  embedding {done}/{total}", end="", flush=True)

        params = (
            {"chunk_words": config.FIXED_CHUNK_WORDS, "overlap_words": config.FIXED_OVERLAP_WORDS}
            if strategy == "fixed"
            else {"chunk_chars": config.RECURSIVE_CHUNK_CHARS, "overlap_chars": config.RECURSIVE_OVERLAP_CHARS}
        )
        batch = config.EMBED_BATCH_SIZE if embedder.name.startswith("gemini") else 256
        store = build_store(chunks, embedder, batch, progress,
                            {"strategy": strategy, "chunk_params": params,
                             "documents": [d.short_name for d in docs]})
        out = config.INDEX_DIR / strategy
        store.save(out)
        print(f"\n  -> đã lưu index vào {out}")

    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    (config.INDEX_DIR / "chunk_stats.json").write_text(
        json.dumps(all_stats, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
