"""Giao diện Streamlit – Trợ lý hỏi đáp tài liệu học tập (Project 1).

Chạy:  streamlit run app.py
"""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st
import inspect
import json

import config
from rag.chunking import format_location
from rag.embeddings import get_embedder
from rag.factory import available_strategies, make_llm, provider_of
from rag.rag_pipeline import INSUFFICIENT_TAG, RAGPipeline
from rag.vector_store import FaissStore

STRATEGY_LABELS = {"fixed": "Fixed-size (theo số từ)", "recursive": "Recursive (đoạn → câu → từ)"}
EXAMPLES = {
    "Định nghĩa": "Concept learning là gì?",
    "Giải thích": "Giải thích cách thuật toán k-means hoạt động.",
    "Ví dụ": "Cho một ví dụ về bài toán học được mô tả bằng task T, performance P và experience E.",
    "So sánh": "So sánh logistic regression và support vector machine.",
    "Theo chương/trang": "Mục 3.2.1 trong COS 324 nói về điều gì?",
}

st.set_page_config(page_title="Trợ lý hỏi đáp tài liệu học tập", page_icon="📚", layout="wide")
# Tắt ô gõ/tìm kiếm (và xoá bằng Backspace) trong các dropdown: chỉ cho chọn từ danh sách.
# filter_mode=None chỉ có ở Streamlit bản mới -> kiểm tra trước để bản cũ vẫn chạy được.
NO_TYPING = {"filter_mode": None} if "filter_mode" in inspect.signature(st.selectbox).parameters else {}


# ---------------------------------------------------------------------------
# Tài nguyên dùng chung (cache để không load lại mỗi lần tương tác)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Đang tải index...")
def get_store(strategy: str) -> FaissStore:
    return FaissStore.load(config.INDEX_DIR / strategy)


@st.cache_resource(show_spinner=False)
def get_embedder_cached(provider: str):
    return get_embedder(config, provider)


@st.cache_resource(show_spinner=False)
def get_llm_cached():
    return make_llm(config)


def get_pipeline(strategy: str) -> RAGPipeline:
    store = get_store(strategy)
    embedder = get_embedder_cached(provider_of(store))
    if embedder.name != store.meta.get("embedding"):
        st.error(f"Index '{strategy}' được build bằng {store.meta.get('embedding')}, "
                 f"nhưng cấu hình hiện tại là {embedder.name}. Hãy build lại index.")
        st.stop()
    return RAGPipeline(store, embedder, None, config.TOP_K, config.MIN_SCORE)


def ensure_llm(pipe):
    if pipe.llm is None:
        pipe.llm = get_llm_cached()  # dùng chung 1 client -> nhớ model chạy được giữa các lần hỏi
    return pipe


def generate_and_store(pipe, question, hits, timings, applied, strategy) -> bool:
    """Sinh câu trả lời (streaming nếu bật), lưu vào lịch sử. Trả về True nếu thành công."""
    ensure_llm(pipe)
    try:
        if config.LLM_STREAMING:
            st.markdown(f"**🙋 {question}**")
            stream = pipe.answer_stream(question, hits, timings, applied)
            st.write_stream(piece.replace(INSUFFICIENT_TAG, "") for piece in stream)
            ans = stream.answer
        else:
            with st.spinner("Gemini đang trả lời..."):
                ans = pipe.answer(question, hits=hits)
            ans.timings = {**timings, **ans.timings}
            ans.timings["total_ms"] = timings.get("retrieval_ms", 0) + ans.timings.get("generation_ms", 0)
            ans.filters = applied
    except Exception as e:  # noqa: BLE001
        st.error(f"Lỗi khi gọi Gemini: {e}")
        return False
    st.session_state.history.insert(0, {"answer": ans, "strategy": strategy})
    return True


# ---------------------------------------------------------------------------
# Hàm hiển thị
# ---------------------------------------------------------------------------
def show_hits(hits, nested: bool = False):
    """Hiển thị Top-K đoạn. nested=True khi đã nằm trong một expander (Streamlit không cho lồng expander)."""
    for h in hits:
        c = h.chunk
        title = f"#{h.rank} · cosine {h.score:.3f} · {format_location(c)}"
        box = st.container(border=True) if nested else st.expander(title)
        with box:
            if nested:
                st.markdown(f"**{title}**")
            st.caption(f"chunk_id={c['chunk_id']} · {c['n_words']} từ · chiến lược {c['strategy']} · file {c['source']}")
            st.text(c["text"])


def show_answer(item: dict):
    ans = item["answer"]
    st.markdown(f"**🙋 {ans.question}**")
    if ans.insufficient:
        st.warning("Tài liệu không có đủ thông tin để trả lời câu hỏi này.")
    st.markdown(ans.answer.replace(INSUFFICIENT_TAG, "").strip())
    src = ans.sources_markdown()
    if src:
        st.info(src)
    t = ans.timings
    cols = st.columns(6)
    cols[0].metric("Truy vấn (retrieval)", f"{t.get('retrieval_ms', 0):.0f} ms")
    cols[1].metric("Chữ đầu tiên", f"{t['first_token_ms'] / 1000:.1f} s" if t.get("first_token_ms") else "-")
    cols[2].metric("Sinh câu trả lời", f"{t.get('generation_ms', 0) / 1000:.1f} s")
    cols[3].metric("Token context", f"{ans.context_tokens:,}")
    cols[4].metric("Chunking", item["strategy"])
    if ans.filters:
        st.caption(f"Bộ lọc vị trí: {json.dumps(ans.filters, ensure_ascii=False)}")
    with st.expander(f"📄 Top-{len(ans.hits)} đoạn liên quan đã dùng làm context"):
        show_hits(ans.hits, nested=True)


# ---------------------------------------------------------------------------
# Kiểm tra cấu hình
# ---------------------------------------------------------------------------
st.title("📚 Trợ lý hỏi đáp tài liệu học tập")
strategies = available_strategies(config.INDEX_DIR)
if not strategies:
    st.error("Chưa có index. Hãy chạy `python scripts/build_index.py` trước (xem README).")
    st.stop()

_emb = str(get_store(strategies[0]).meta.get("embedding", ""))
_emb_label = "Gemini Embedding" if _emb.startswith("gemini") else f"SentenceTransformer ({_emb.removeprefix('st_')})"

# Không có API key vẫn tìm kiếm được (embedding chạy local), chỉ tắt phần sinh câu trả lời
LLM_OK = bool(config.GEMINI_API_KEY)
if not LLM_OK:
    st.warning("Chưa có GEMINI_API_KEY trong file `.env` → chỉ chạy chế độ tìm kiếm (xem Top-K đoạn liên quan), "
               "chưa sinh câu trả lời được.")

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Cấu hình")
    strategy = st.selectbox("Chiến lược chunking", strategies,
                            format_func=lambda s: STRATEGY_LABELS.get(s, s), **NO_TYPING)
    top_k = st.slider("Top-K đoạn liên quan", 1, 10, config.TOP_K)
    mode = st.radio("Xem các đoạn liên quan", ["Sau khi trả lời", "Trước khi trả lời"],
                    help="'Trước khi trả lời': xem Top-K đoạn tìm được rồi mới bấm sinh câu trả lời.")

    store = get_store(strategy)
    docs = sorted({(c["document_id"], c["short_name"]) for c in store.chunks})
    doc_names = dict(docs)
    doc_pick = st.selectbox("Giới hạn tài liệu", [None] + [d[0] for d in docs],
                            format_func=lambda d: "Tất cả tài liệu" if d is None else doc_names[d], **NO_TYPING)
    doc_choice = [doc_pick] if doc_pick else []
    chapters = sorted({(c["short_name"], c["chapter_number"], c["chapter_title"]) for c in store.chunks
                       if c["chapter_number"] is not None and (not doc_choice or c["document_id"] in doc_choice)},
                      key=lambda x: (x[0], x[1]))
    chap_choice = st.selectbox("Giới hạn chương", [None] + chapters,
                               format_func=lambda x: "Tất cả" if x is None else f"{x[0]} – Ch.{x[1]}: {x[2]}", **NO_TYPING)

    s = store.meta.get("stats", {})
    st.divider()
    st.subheader("📊 Index hiện tại")
    st.write(f"**{s.get('n_chunks', len(store.chunks)):,}** chunk · TB **{s.get('avg_chars', 0):.0f}** ký tự "
             f"(~{s.get('avg_words', 0):.0f} từ)")
    st.caption(f"Embedding: {store.meta.get('embedding')} · {store.meta.get('faiss_index')}")
    if st.button("🗑️ Xóa lịch sử hỏi đáp"):
        st.session_state.history = []
        st.session_state.pending = None

ui_filters = {}
if doc_choice:
    ui_filters["document_ids"] = doc_choice
if chap_choice:
    ui_filters["chapter"] = chap_choice[1]
    ui_filters["document_ids"] = [d for d, n in docs if n == chap_choice[0]]

st.session_state.setdefault("history", [])
st.session_state.setdefault("pending", None)
st.session_state.setdefault("question", "")

tab_qa, tab_cmp, tab_stats = st.tabs(["💬 Hỏi đáp", "⚖️ So sánh chunking", "📊 Thống kê"])

# ---------------------------------------------------------------------------
# Tab 1: Hỏi đáp
# ---------------------------------------------------------------------------
with tab_qa:
    st.write("Câu hỏi mẫu:")
    cols = st.columns(len(EXAMPLES))
    for col, (label, q) in zip(cols, EXAMPLES.items()):
        if col.button(label, use_container_width=True):
            st.session_state.question = q

    with st.form("ask", clear_on_submit=False):
        question = st.text_area("Câu hỏi của bạn (tiếng Việt hoặc tiếng Anh)", key="question", height=80,
                                placeholder="Ví dụ: Information gain được tính như thế nào trong ID3?")
        submitted = st.form_submit_button("🔎 Hỏi", type="primary")

    pipe = get_pipeline(strategy)
    if submitted and question.strip():
        try:
            hits, applied, timings = pipe.retrieve(question, top_k, ui_filters)
        except Exception as e:  # noqa: BLE001
            st.error(f"Lỗi khi tìm kiếm: {e}")
            hits = None
        if hits is not None:
            if mode == "Trước khi trả lời" or not LLM_OK:
                st.session_state.pending = {"question": question, "hits": hits, "filters": applied,
                                            "timings": timings, "strategy": strategy}
            else:
                st.session_state.pending = None
                if generate_and_store(pipe, question, hits, timings, applied, strategy):
                    st.rerun()

    pending = st.session_state.pending
    if pending:
        st.subheader(f"Top-{len(pending['hits'])} đoạn tìm được ({pending['timings']['retrieval_ms']:.0f} ms)")
        if pending["filters"]:
            st.caption(f"Bộ lọc vị trí: {json.dumps(pending['filters'], ensure_ascii=False)}")
        show_hits(pending["hits"])
        if LLM_OK and st.button("✨ Sinh câu trả lời từ các đoạn này", type="primary"):
            ok = generate_and_store(get_pipeline(pending["strategy"]), pending["question"], pending["hits"],
                                    pending["timings"], pending["filters"], pending["strategy"])
            if ok:
                st.session_state.pending = None
                st.rerun()

    for item in st.session_state.history:
        st.divider()
        show_answer(item)

# ---------------------------------------------------------------------------
# Tab 2: So sánh 2 chiến lược chunking trên cùng câu hỏi
# ---------------------------------------------------------------------------
with tab_cmp:
    if len(strategies) < 2:
        st.info("Cần build ít nhất 2 index (fixed và recursive) để so sánh.")
    else:
        cq = st.text_input("Câu hỏi để so sánh", value="Stochastic gradient descent là gì?")
        gen = LLM_OK and st.checkbox("Sinh câu trả lời cho mỗi chiến lược (tốn thêm lượt gọi Gemini)")
        if st.button("So sánh", type="primary") and cq.strip():
            cols = st.columns(len(strategies))
            for col, strat in zip(cols, strategies):
                with col:
                    st.subheader(STRATEGY_LABELS.get(strat, strat))
                    try:
                        p = get_pipeline(strat)
                        hits, applied, timings = p.retrieve(cq, top_k, ui_filters)
                        st.caption(f"Retrieval: {timings['retrieval_ms']:.0f} ms · "
                                   f"{sum(h.chunk['n_words'] for h in hits)} từ context")
                        if gen:
                            with st.spinner("Đang sinh câu trả lời..."):
                                a = ensure_llm(p).answer(cq, hits=hits)
                            st.markdown(a.full_markdown().replace(INSUFFICIENT_TAG, ""))
                        show_hits(hits)
                    except Exception as e:  # noqa: BLE001
                        st.error(f"Lỗi: {e}")

# ---------------------------------------------------------------------------
# Tab 3: Thống kê
# ---------------------------------------------------------------------------
with tab_stats:
    rows = []
    for strat in strategies:
        m = get_store(strat).meta
        s = m.get("stats", {})
        rows.append({"Chiến lược": strat, "Số chunk": s.get("n_chunks"), "Độ dài TB (ký tự)": s.get("avg_chars"),
                     "Trung vị": s.get("median_chars"), "Min": s.get("min_chars"), "Max": s.get("max_chars"),
                     "TB (từ)": s.get("avg_words"), "% chunk < 300 ký tự": s.get("pct_small(<300 chars)"),
                     "% chunk nhiều trang": s.get("pct_multi_page"),
                     "Tham số": json.dumps(m.get("chunk_params", {})), "Embedding": m.get("embedding")})
    st.subheader("Thống kê chunk")
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.subheader("Phân bố độ dài chunk (ký tự)")
    bins = list(range(0, 1600, 100))
    dist = {}
    for strat in strategies:
        lens = pd.Series([c["n_chars"] for c in get_store(strat).chunks])
        dist[strat] = pd.cut(lens, bins=bins + [10_000]).value_counts().sort_index().values
    st.bar_chart(pd.DataFrame(dist, index=[f"{b}–{b + 99}" for b in bins[:-1]] + ["≥1500"]))

    summary = config.EVAL_DIR / "results" / "summary.csv"
    if summary.exists():
        st.subheader("Kết quả đánh giá Retrieval (scripts/evaluate.py)")
        st.dataframe(pd.read_csv(summary), use_container_width=True, hide_index=True)
    else:
        st.caption("Chạy `python scripts/evaluate.py` để có bảng Precision@3 / Recall@3 tại đây.")
