# 📚 Trợ lý hỏi đáp tài liệu học tập (Project 1)

Ứng dụng RAG giúp sinh viên hỏi đáp trên giáo trình Machine Learning, trả lời **có căn cứ** và chỉ rõ
**tài liệu – chương/mục – trang**.

- **Retrieval:** Phương án 1 – *Semantic Search*: SentenceTransformer `intfloat/multilingual-e5-base`
  chạy **local** (không tốn quota API) + FAISS
- **LLM:** Gemini (thư viện `google-genai`) – chỉ dùng để sinh câu trả lời
- **Chunking:** 2 chiến lược để so sánh – `fixed` (baseline) và `recursive`
- **Giao diện:** Streamlit
- **Dữ liệu:** *Machine Learning* (Tom M. Mitchell, 1997) và *Introduction to Machine Learning – Lecture
  Notes for COS 324* (Princeton, 2024) – tổng cộng ~640 trang nội dung

```
câu hỏi ──► e5 "query: ..." ──► FAISS Top-K ──► context [1..K] ──► Gemini ──► câu trả lời + trích dẫn
                                    ▲
PDF ─► đọc theo trang ─► làm sạch ─► nhận diện chương/mục ─► chunking ─► e5 "passage: ..." (local)
```

## 1. Cấu trúc thư mục

```
rag_hoc_tap/
├── .vscode/                # Cấu hình Run & Debug, task cài đặt cho VS Code
├── app.py                  # Giao diện Streamlit
├── config.py               # Cấu hình (đọc từ .env)
├── requirements.txt
├── .env.example            # Mẫu cấu hình + API key
├── data/
│   ├── corpus.json         # Metadata tài liệu: tên, tác giả, năm, học phần, chương, độ lệch trang
│   └── pdfs/               # Đặt 2 file PDF vào đây
├── rag/
│   ├── pdf_loader.py       # Đọc PDF theo trang, làm sạch, bỏ header, nhận diện chương/mục
│   ├── chunking.py         # Fixed-size & Recursive chunking, metadata, thống kê, định dạng trích dẫn
│   ├── embeddings.py       # SentenceTransformer local (mặc định) / Gemini Embedding (tùy chọn) + cache
│   ├── vector_store.py     # FAISS index (cosine), lưu/đọc, lọc theo metadata
│   ├── llm.py              # Gọi Gemini, retry + model dự phòng
│   ├── rag_pipeline.py     # Retrieval -> context -> prompt -> câu trả lời có trích dẫn
│   ├── metrics.py          # Precision@k, Recall@k, Hit@k, MRR, nDCG, citation precision, redundancy
│   └── factory.py          # Khởi tạo pipeline từ index đã build
├── scripts/
│   ├── build_index.py      # Chunking + embedding + FAISS cho từng chiến lược
│   └── evaluate.py         # Đánh giá trên eval/questions.csv, xuất CSV/XLSX
├── eval/questions.csv      # 24 câu hỏi đánh giá + ground truth (tài liệu/trang/mục)
└── notebooks/colab_run.ipynb  # Chạy toàn bộ trên Google Colab (kèm Cloudflare Tunnel)
```

## 2. Chạy trên VS Code

**Chuẩn bị:** Python **3.10–3.12** (khuyến nghị 3.11), VS Code với extension *Python* (VS Code sẽ gợi ý cài
khi mở thư mục). Cần khoảng 3 GB trống cho thư viện và mô hình.

1. **Mở thư mục** `rag_hoc_tap` trong VS Code (*File → Open Folder*).
2. **Tạo môi trường ảo** – mở Terminal (*Terminal → New Terminal*) và chạy:
   ```bash
   # Windows
   py -3.11 -m venv .venv
   .venv\Scripts\activate
   # macOS / Linux
   python3 -m venv .venv && source .venv/bin/activate
   ```
   Rồi `Ctrl+Shift+P` → *Python: Select Interpreter* → chọn `.venv`.
3. **Cài thư viện:**
   ```bash
   pip install -r requirements.txt
   ```
   Máy Linux không có GPU NVIDIA có thể cài torch bản CPU trước cho nhẹ:
   `pip install torch --index-url https://download.pytorch.org/whl/cpu`
4. **Tạo file `.env`:** sao chép `.env.example` thành `.env`, điền `GEMINI_API_KEY` (lấy tại
   https://aistudio.google.com/apikey). Không có key vẫn chạy được chế độ tìm kiếm, chỉ không sinh câu trả lời.
5. **Đặt 2 file PDF** vào `data/pdfs/` (tên có tiền tố như `046b6ae1-COS324_Course_Notes.pdf` vẫn nhận).
6. **Chạy** – vào tab *Run and Debug* (`Ctrl+Shift+D`), chọn cấu hình trong danh sách rồi bấm ▶:

   | Cấu hình | Lệnh tương đương | Ghi chú |
   |---|---|---|
   | 1. Build index (fixed + recursive) | `python scripts/build_index.py` | Lần đầu tải mô hình ~1 GB; embed ~4.000 chunk mất khoảng 5–15 phút trên CPU, 1–2 phút nếu có GPU |
   | 1b. Xem thống kê chunk | `python scripts/build_index.py --dry-run` | Không embed |
   | 2. Chạy giao diện Streamlit | `streamlit run app.py` | Mở http://localhost:8501 |
   | 3. Đánh giá Retrieval | `python scripts/evaluate.py` | Không gọi Gemini |
   | 3b. Đánh giá + câu trả lời | `python scripts/evaluate.py --answers` | Mỗi câu hỏi 1 lượt gọi Gemini |

   Có thể đặt breakpoint trong `rag/*.py` để debug từng bước của pipeline.

**Máy yếu / build quá lâu:** đổi `ST_MODEL=intfloat/multilingual-e5-small` trong `.env` (nhanh gấp 2–3 lần),
rồi build lại. Embedding đã tính được cache trong `.cache/`, nên lần build sau chỉ tính các chunk mới.

> Sau khi đổi `ST_MODEL` hoặc `EMBEDDING_PROVIDER`, phải build lại index – app sẽ báo lỗi nếu index và mô hình
> embedding không khớp.

**Chạy trên Colab:** upload `rag_hoc_tap.zip`, thêm secret `GEMINI_API_KEY`, mở `notebooks/colab_run.ipynb`
và chạy lần lượt các ô (nên chọn runtime T4 GPU).

> API key chỉ nằm trong `.env` (đã có trong `.gitignore`), không có trong mã nguồn.

## 3. Thiết kế theo từng yêu cầu

| Mã yêu cầu | Cách đáp ứng | File |
|---|---|---|
| DATA-01/02 | 2 PDF, ~640 trang nội dung, nguồn ghi trong `corpus.json` (COS 324: CC BY-NC-ND 2.0) | `data/corpus.json` |
| DATA-05 | `pypdf` đọc **từng trang**; chỉ lấy khoảng trang nội dung (bỏ bìa, mục lục, index) | `pdf_loader.read_pdf_pages` |
| DATA-06 | Chuẩn hóa Unicode/ligature, bỏ running header ("22 MACHINE LEARNING"), nối từ bị ngắt dòng (`comput-\ners`), ghép dòng thành đoạn, bỏ khoảng trắng/dòng trống thừa | `pdf_loader` |
| MD-01/02 | Mỗi chunk có `chunk_id, text, source, page, section, strategy` + `document_title, course, author, year, chapter_number, chapter_title, start_page, end_page, printed_page` | `chunking.make_chunks` |
| CH-01..03 | `fixed` (150 từ, overlap 25) vs `recursive` (1.000 ký tự, overlap 150; tách theo đoạn → câu → từ); thống kê số chunk, độ dài TB/trung vị/min/max, % chunk nhỏ, % chunk nhiều trang | `chunking.py` |
| RET-01 | SentenceTransformer `intfloat/multilingual-e5-base` (768 chiều, đa ngôn ngữ), tiền tố `query:`/`passage:`, chuẩn hóa L2. Tùy chọn Gemini Embedding qua `.env` | `embeddings.py` |
| RET-02 | Semantic Search: FAISS `IndexFlatIP` (cosine), Top-K mặc định 5 | `vector_store.py` |
| RET-04 | Prompt: chỉ dùng context, ghi `[n]` sau mỗi ý, báo `[KHÔNG ĐỦ THÔNG TIN]` khi thiếu | `rag_pipeline.SYSTEM_PROMPT` |
| FR-01..05 | Hỏi định nghĩa / giải thích / ví dụ / so sánh (bảng) / theo chương-trang-mục (tự lọc khi câu hỏi có "chương 6", "trang 22", "mục 3.2.1", "Mitchell", "COS 324") | `rag_pipeline`, `app.py` |
| FR-06 | Danh sách nguồn do **hệ thống** sinh từ metadata của các đoạn `[n]` được LLM trích dẫn, không để LLM tự bịa nguồn | `Answer.sources_markdown` |
| FR-07 | Xem Top-K đoạn **trước** (chế độ "Trước khi trả lời") hoặc **sau** khi sinh câu trả lời | `app.py` |
| FR-08 | Chọn chiến lược chunking ở sidebar; tab "So sánh chunking" chạy cùng câu hỏi trên 2 index | `app.py` |
| FR-09 | Số chunk, độ dài TB, phân bố độ dài; thời gian retrieval/generation, số token context | `app.py` |
| EVAL-01..03 | 24 câu: 5 keyword, 5 semantic, 5 synthesis (4 câu nhiều thành phần) + 3 theo vị trí, 2 ví dụ, 1 so sánh, 1 định nghĩa, 2 ngoài phạm vi; P@3, R@3, Hit@3, MRR, nDCG@3, R@5, thời gian, token | `eval/`, `metrics.py` |
| EVAL-04 | Citation precision tự động, tỉ lệ từ chối đúng với câu ngoài phạm vi, Gemini chấm 0–2 (`--judge`), cột chấm tay | `evaluate.py` |
| EVAL-05/CH-04 | `case_candidates.md` gợi ý case tốt/thất bại/khác biệt; `redundancy@5` đo overlap gây trùng lặp | `evaluate.py` |

### Vì sao chọn các tham số này
- **SentenceTransformer `multilingual-e5-base`:** câu hỏi tiếng Việt, tài liệu tiếng Anh nên cần mô hình
  đa ngôn ngữ; e5 được huấn luyện cho truy hồi (query ↔ passage). Chạy local nên không bị giới hạn quota
  (Gemini Embedding free tier chỉ 1.000 request/ngày, không đủ cho ~4.000 chunk). Vẫn có thể chuyển sang
  Gemini Embedding bằng `EMBEDDING_PROVIDER=gemini` để so sánh.
- **`IndexFlatIP` (exact):** dữ liệu chỉ vài nghìn vector nên tìm chính xác chỉ mất vài ms; index xấp xỉ
  (IVF/HNSW) không cần thiết và có thể làm giảm recall.
- **Top-K = 5:** metric báo cáo ở @3 theo đề bài, nhưng câu hỏi tổng hợp cần nhiều đoạn hơn nên context lấy 5 đoạn.
- **Tiêu đề trong embedding:** mỗi chunk được embed kèm "tài liệu | chương | mục" để câu hỏi theo chủ đề
  khớp tốt hơn; phần hiển thị và context vẫn là văn bản gốc.

## 4. Đánh giá

Ground truth (`eval/questions.csv`, cột `ground_truth`) dùng **trang PDF**:
`cos324_notes:48-52 ; cos324_notes:53-54` = câu cần 2 đơn vị bằng chứng; dấu `|` là phương án thay thế
(thông tin có ở cả 2 tài liệu). Một chunk được tính là liên quan khi đúng tài liệu và giao khoảng trang.

- `Precision@3` = số chunk liên quan trong top 3 / 3
- `Recall@3` = số đơn vị bằng chứng được phủ trong top 3 / tổng đơn vị

Kết quả nằm trong `eval/results/` (CSV + `eval_results.xlsx` để nộp). Khi viết kết luận chiến lược chunking
(CH-05), hãy dựa trên `summary.csv`, `by_type.csv` và điểm câu trả lời, không dựa vào cảm nhận.

## 5. Tốc độ sinh câu trả lời

| Cách | Cấu hình | Tác dụng |
|---|---|---|
| Giảm mức thinking | `LLM_THINKING_LEVEL=low` (mặc định). Có thể thử `minimal` để nhanh hơn nữa, hoặc `medium` nếu câu trả lời cho câu hỏi tổng hợp quá sơ sài | Giảm thời gian model "suy nghĩ" trước khi trả lời. Model không nhận tham số này thì code tự bỏ đi |
| Streaming | `LLM_STREAMING=true` | Chữ hiện dần ngay khi model bắt đầu trả lời; app hiển thị thêm chỉ số "Chữ đầu tiên" |
| Nhớ model chạy được | tự động | Model báo không tồn tại bị loại sau lần đầu; model chạy được được thử trước ở các lần sau |

Nếu ô **Model** dưới câu trả lời khác `GEMINI_LLM_MODEL` trong `.env`, hãy đặt thẳng tên model đó vào
`GEMINI_LLM_MODEL` để lần đầu mở app cũng không phải thử model hỏng.

## 6. Hạn chế đã biết
- File Mitchell là bản scan + OCR nên có lỗi ký tự ("CHAFER", "e x a ~ t h e"), làm giảm chất lượng một số chunk.
- Gemini free tier giới hạn số lượt gọi mỗi phút/ngày: dùng `--answers` có chọn lọc; khi đánh giá có `--sleep`.
- Tên model Gemini thay đổi theo thời gian. Nếu model trong `.env` không còn, code tự thử các model dự phòng
  trong `GEMINI_LLM_FALLBACKS`. Xem danh sách hiện tại tại https://ai.google.dev/gemini-api/docs/models
- Công thức toán trong PDF bị mất định dạng khi trích xuất văn bản.
#   R A G _ T r o L y H o c T a p  
 