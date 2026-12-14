"""Đánh giá Retrieval và câu trả lời trên tập câu hỏi (EVAL-01 ... EVAL-06).

Ví dụ:
    python scripts/evaluate.py                       # chỉ đánh giá Retrieval (rẻ, nhanh)
    python scripts/evaluate.py --answers             # + sinh câu trả lời bằng Gemini
    python scripts/evaluate.py --answers --judge     # + Gemini chấm điểm câu trả lời (0-2)

Kết quả ghi vào eval/results/:
    results_<strategy>.csv   chi tiết từng câu hỏi
    summary.csv              trung bình theo chiến lược (P@3, R@3, Hit@3, MRR, nDCG@3, ...)
    by_type.csv              trung bình theo loại câu hỏi
    eval_results.xlsx        tất cả các bảng trên + tập câu hỏi (nộp kèm báo cáo)
    case_candidates.md       gợi ý các case tốt / thất bại / khác biệt giữa 2 chiến lược (EVAL-05)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# Terminal Windows (cp1252) không in được tiếng Việt -> ép UTF-8
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

import config  # noqa: E402
from rag.chunking import format_location  # noqa: E402
from rag.embeddings import get_embedder  # noqa: E402
from rag.factory import available_strategies, load_pipeline, make_llm, provider_of  # noqa: E402
from rag.metrics import (citation_precision, parse_ground_truth, redundancy,  # noqa: E402
                         retrieval_metrics)
from rag.vector_store import FaissStore  # noqa: E402

JUDGE_PROMPT = """Bạn là giám khảo chấm câu trả lời của một hệ thống hỏi đáp tài liệu học tập.
Chấm theo thang 0-2 cho từng tiêu chí:
- correctness (tính đúng): 2 = đúng hoàn toàn, 1 = đúng một phần, 0 = sai
- completeness (đầy đủ): 2 = trả lời đủ mọi phần của câu hỏi, 1 = thiếu một phần, 0 = thiếu phần lớn
- faithfulness (bám nguồn): 2 = mọi khẳng định đều có trong CONTEXT, 1 = có ít chi tiết ngoài context, 0 = nhiều nội dung bịa
Dùng GỢI Ý ĐÁP ÁN (nếu có) để kiểm tra tính đúng. Nếu câu hỏi nằm ngoài tài liệu mà hệ thống từ chối trả lời
thì correctness = completeness = faithfulness = 2.

CÂU HỎI: {question}
GỢI Ý ĐÁP ÁN: {notes}
CONTEXT:
{context}

CÂU TRẢ LỜI CẦN CHẤM:
{answer}

Chỉ trả về một dòng JSON: {{"correctness": x, "completeness": y, "faithfulness": z, "comment": "nhận xét ngắn"}}"""


def judge(llm, question, notes, context, answer) -> dict:
    raw = llm.generate(JUDGE_PROMPT.format(question=question, notes=notes or "(không có)",
                                           context=context[:12000], answer=answer), temperature=0.0)
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        d = {}
    return {f"judge_{k}": d.get(k) for k in ("correctness", "completeness", "faithfulness", "comment")}


def evaluate_strategy(strategy, questions, args, embedder, llm) -> pd.DataFrame:
    pipe = load_pipeline(config, strategy, with_llm=False, embedder=embedder, llm=llm)
    rows = []
    for _, q in questions.iterrows():
        units = parse_ground_truth(q.get("ground_truth") or "")
        hits, applied, timings = pipe.retrieve(q["question"], args.top_k)
        chunks = [h.chunk for h in hits]
        row = {
            "id": q["id"], "type": q["type"], "multi_part": q["multi_part"], "question": q["question"],
            "ground_truth": q.get("ground_truth") or "", "strategy": strategy,
            "retrieval_ms": timings["retrieval_ms"],
            "context_words": sum(c["n_words"] for c in chunks),
            "context_tokens_est": sum(c["n_chars"] for c in chunks) // 4,
            f"redundancy@{args.top_k}": round(redundancy(chunks), 3),
            "filters": json.dumps(applied, ensure_ascii=False) if applied else "",
            "top_score": round(hits[0].score, 4) if hits else None,
            "retrieved": " || ".join(f"#{h.rank} ({h.score:.3f}) {format_location(c)}"
                                     for h, c in zip(hits, chunks)),
            "retrieved_pages": "; ".join(f"{c['document_id']}:{c['start_page']}-{c['end_page']}" for c in chunks),
        }
        if units:
            row.update(retrieval_metrics(chunks, units, k=3))
            row[f"recall@{args.top_k}"] = retrieval_metrics(chunks, units, k=args.top_k)[f"recall@{args.top_k}"]

        if args.answers:
            try:
                ans = pipe.answer(q["question"], hits=hits)
                cited = [h.chunk for _, h in ans.cited]
                row.update({
                    "answer": ans.answer,
                    "sources": "; ".join(format_location(c) for c in cited),
                    "refused": int(ans.insufficient),
                    "n_citations": len(cited),
                    "citation_precision": citation_precision(cited, units) if units else None,
                    "generation_ms": ans.timings.get("generation_ms"),
                    "prompt_tokens": ans.context_tokens,
                    "llm_model": ans.model,
                })
                if q["type"] == "out_of_scope":
                    row["correct_refusal"] = int(ans.insufficient)
                if args.judge:
                    time.sleep(args.sleep)
                    row.update(judge(llm, q["question"], q.get("notes"), pipe.build_context(hits), ans.answer))
            except Exception as e:  # noqa: BLE001
                row["answer"] = f"LỖI: {e}"
            time.sleep(args.sleep)
        # Cột để người đánh giá chấm tay (EVAL-04)
        row.update({"manual_correctness(0-2)": "", "manual_completeness(0-2)": "",
                    "manual_faithfulness(0-2)": "", "manual_citation_ok(0/1)": ""})
        rows.append(row)
        print(f"  [{strategy}] {q['id']}: P@3={row.get('precision@3', '-')} R@3={row.get('recall@3', '-')}")
    return pd.DataFrame(rows)


def write_case_candidates(df: pd.DataFrame, out: Path, strategies: list[str]) -> None:
    lines = ["# Gợi ý case để phân tích (EVAL-05)", ""]
    scored = df[df["recall@3"].notna()]
    for strat in strategies:
        d = scored[scored.strategy == strat].copy()
        d["score"] = d["recall@3"] + d["precision@3"] + d["mrr"]
        best, worst = d.nlargest(3, "score"), d.nsmallest(3, "score")
        lines += [f"## Chiến lược `{strat}`", "", "**Tốt nhất:**"]
        lines += [f"- {r.id} ({r.type}): P@3={r['precision@3']:.2f}, R@3={r['recall@3']:.2f}, MRR={r.mrr:.2f} – {r.question}"
                  for _, r in best.iterrows()]
        lines += ["", "**Kém nhất (ứng viên case thất bại):**"]
        lines += [f"- {r.id} ({r.type}): P@3={r['precision@3']:.2f}, R@3={r['recall@3']:.2f}, MRR={r.mrr:.2f} – "
                  f"{r.question}\n  - Lấy được: {r.retrieved_pages}\n  - Ground truth: {r.ground_truth}"
                  for _, r in worst.iterrows()]
        lines.append("")
    if len(strategies) >= 2:
        a, b = strategies[:2]
        pa = scored[scored.strategy == a].set_index("id")
        pb = scored[scored.strategy == b].set_index("id")
        diff = ((pa["recall@3"] + pa["precision@3"]) - (pb["recall@3"] + pb["precision@3"])).dropna()
        lines += [f"## Khác biệt rõ nhất giữa `{a}` và `{b}` (R@3 + P@3)", ""]
        for qid in diff.abs().sort_values(ascending=False).index[:5]:
            lines.append(f"- {qid}: {a}={pa.loc[qid, 'recall@3'] + pa.loc[qid, 'precision@3']:.2f} vs "
                         f"{b}={pb.loc[qid, 'recall@3'] + pb.loc[qid, 'precision@3']:.2f} – {pa.loc[qid, 'question']}")
    out.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", default=str(config.EVAL_DIR / "questions.csv"))
    ap.add_argument("--strategies", nargs="+", default=None)
    ap.add_argument("--top-k", type=int, default=config.TOP_K, help="Số chunk lấy ra (context)")
    ap.add_argument("--answers", action="store_true", help="Sinh câu trả lời bằng Gemini")
    ap.add_argument("--judge", action="store_true", help="Dùng Gemini chấm điểm câu trả lời (cần --answers)")
    ap.add_argument("--sleep", type=float, default=4.0, help="Nghỉ giữa các lần gọi LLM (tránh vượt rate limit)")
    args = ap.parse_args()

    questions = pd.read_csv(args.questions).fillna({"ground_truth": "", "notes": ""})
    strategies = args.strategies or available_strategies(config.INDEX_DIR)
    if not strategies:
        sys.exit("Chưa có index. Chạy scripts/build_index.py trước.")

    first = FaissStore.load(config.INDEX_DIR / strategies[0])
    embedder = get_embedder(config, provider_of(first))
    llm = make_llm(config) if args.answers else None

    out_dir = config.EVAL_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for strat in strategies:
        df = evaluate_strategy(strat, questions, args, embedder, llm)
        df.to_csv(out_dir / f"results_{strat}.csv", index=False, encoding="utf-8-sig")
        frames.append(df)
    all_df = pd.concat(frames, ignore_index=True)

    metric_cols = [c for c in ["precision@3", "recall@3", "hit@3", "mrr", "ndcg@3", f"recall@{args.top_k}",
                               f"redundancy@{args.top_k}", "retrieval_ms", "context_tokens_est",
                               "citation_precision", "correct_refusal", "generation_ms",
                               "judge_correctness", "judge_completeness", "judge_faithfulness"]
                   if c in all_df.columns]
    for c in metric_cols:
        all_df[c] = pd.to_numeric(all_df[c], errors="coerce")
    summary = all_df.groupby("strategy")[metric_cols].mean().round(3).reset_index()
    summary.insert(1, "n_questions", all_df.groupby("strategy").size().values)
    by_type = all_df.groupby(["strategy", "type"])[metric_cols].mean().round(3).reset_index()
    summary.to_csv(out_dir / "summary.csv", index=False, encoding="utf-8-sig")
    by_type.to_csv(out_dir / "by_type.csv", index=False, encoding="utf-8-sig")
    write_case_candidates(all_df, out_dir / "case_candidates.md", strategies)

    with pd.ExcelWriter(out_dir / "eval_results.xlsx") as xw:
        summary.to_excel(xw, sheet_name="summary", index=False)
        by_type.to_excel(xw, sheet_name="by_type", index=False)
        for strat, df in zip(strategies, frames):
            df.to_excel(xw, sheet_name=f"detail_{strat}"[:31], index=False)
        questions.to_excel(xw, sheet_name="questions", index=False)

    print("\n=== TÓM TẮT ===")
    print(summary.to_string(index=False))
    print(f"\nĐã ghi kết quả vào {out_dir}")


if __name__ == "__main__":
    main()
