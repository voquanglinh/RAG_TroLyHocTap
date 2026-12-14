# 📚 Trợ lý hỏi đáp tài liệu học tập (RAG)

Ứng dụng hỏi đáp trên giáo trình Machine Learning: tìm đoạn liên quan bằng FAISS và trả lời bằng Gemini,
có trích dẫn tài liệu, chương và trang. Giao diện chạy bằng Streamlit.

> ⚠️ **Bắt buộc: cần tải 2 file PDF tài liệu.** Repo **không** chứa file PDF. Nếu thiếu 2 file này,
> bước build index sẽ lỗi và app không chạy được. Xem [Bước 4](#bước-4-tải-2-file-pdf-tài-liệu).

---

## Lần đầu chạy project

### Bước 1: Chuẩn bị

- Python **3.10–3.12** (khuyến nghị 3.11)
- Khoảng **3 GB** ổ cứng trống cho thư viện và mô hình embedding
- (Tùy chọn) Gemini API key miễn phí tại https://aistudio.google.com/apikey

### Bước 2: Tải code và tạo môi trường ảo

```bash
git clone https://github.com/voquanglinh/RAG_TroLyHocTap.git
cd RAG_TroLyHocTap

# Windows
py -3.11 -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

Nếu dùng VS Code: `Ctrl+Shift+P` → *Python: Select Interpreter* → chọn `.venv`.

### Bước 3: Cài thư viện

```bash
pip install -r requirements.txt
```

### Bước 4: Tải 2 file PDF tài liệu

Tải 2 file sau và đặt vào thư mục `data/pdfs/`, **giữ đúng tên file**:

| Tên file cần đặt | Tài liệu |
|---|---|
| `MachineLearning_TomMitchell.pdf` | *Machine Learning*, Tom M. Mitchell (McGraw-Hill, 1997) | Link tải file: https://www.cs.cmu.edu/~tom/files/MachineLearningTomMitchell.pdf |
| `COS324_Course_Notes.pdf` | *Introduction to Machine Learning – Lecture Notes for COS 324*, Princeton University (2024) | Link tải file: https://princeton-introml.github.io/files/COS324_Course_Notes.pdf |

Kết quả:

```
data/pdfs/
├── MachineLearning_TomMitchell.pdf
└── COS324_Course_Notes.pdf
```

### Bước 5: Tạo file `.env`

Sao chép file mẫu rồi điền API key:

```bash
# Windows
copy .env.example .env
# macOS / Linux
cp .env.example .env
```

Mở `.env` và điền `GEMINI_API_KEY=...`. Không có key app vẫn tìm được đoạn liên quan, chỉ không sinh câu trả lời.

> Không commit file `.env` lên Git (đã có trong `.gitignore`).

### Bước 6: Build index (chỉ cần làm 1 lần)

```bash
python scripts/build_index.py
```

Lần đầu sẽ tải mô hình embedding (~1 GB) và mất khoảng **5–15 phút** trên CPU (1–2 phút nếu có GPU).
Máy yếu có thể đặt `ST_MODEL=intfloat/multilingual-e5-small` trong `.env` trước khi build để chạy nhanh hơn.

### Bước 7: Chạy app

```bash
streamlit run app.py
```

Trình duyệt sẽ mở http://localhost:8501.

---

## Các lần chạy sau

Index đã được build nên chỉ cần kích hoạt môi trường ảo và chạy app:

```bash
cd RAG_TroLyHocTap

# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

streamlit run app.py
```

Trong VS Code có thể vào tab *Run and Debug* (`Ctrl+Shift+D`), chọn **"2. Chạy giao diện Streamlit"** rồi bấm ▶.

**Chỉ cần build lại index** (`python scripts/build_index.py`) khi:
- thay đổi file PDF trong `data/pdfs/`, hoặc
- đổi `ST_MODEL` / `EMBEDDING_PROVIDER` hoặc tham số chunking trong `.env`.

Embedding đã tính được lưu trong `.cache/`, nên những lần build lại sẽ nhanh hơn.

---

## Lỗi thường gặp

| Hiện tượng | Cách xử lý |
|---|---|
| Build index báo không tìm thấy PDF | Kiểm tra 2 file đã nằm trong `data/pdfs/` và đúng tên như Bước 4 |
| App báo chưa có index | Chạy `python scripts/build_index.py` trước |
| App báo index và mô hình embedding không khớp | Bạn đã đổi `ST_MODEL`/`EMBEDDING_PROVIDER`: build lại index |
| Không sinh câu trả lời | Kiểm tra `GEMINI_API_KEY` trong `.env`; free tier có giới hạn số lượt gọi mỗi phút |
| `streamlit` không được nhận diện | Chưa kích hoạt `.venv`: chạy lệnh activate ở trên |
