"""Compare chunking settings: python -m evals.run"""
import json
import time
from pathlib import Path
from statistics import mean

from app.ingest import chunk_pages
from app.llm import LLM
from app.store import Store

HERE = Path(__file__).parent
CONFIGS = [(15, 5), (30, 10), (180, 40)]  # (chunk size, overlap) in words
TOP_K = 3


def retrieval_rank(chunks: list[dict], evidence: str) -> int | None:
    """Position (from 1) of the first retrieved chunk containing the evidence."""
    return next((i for i, c in enumerate(chunks, 1) if evidence.lower() in c["text"].lower()), None)


def is_refusal(answer: str) -> bool:
    return answer.strip().lower().replace("’", "'").rstrip(".") == "i don't know"


def evaluate(llm, pages: list[str], cases: list[dict], size: int, overlap: int) -> dict:
    store = Store()
    chunks = chunk_pages(pages, "handbook", size, overlap)
    store.add(chunks, llm.embed([c["text"] for c in chunks]))
    tokens_before = llm.chat_tokens
    judge_tokens = 0
    rows = []
    for case in cases:
        start = time.perf_counter()
        found = store.search(case["question"], llm.embed([case["question"]])[0], k=TOP_K)
        answer = llm.answer(case["question"], found)
        row = {**case, "answer": answer, "seconds": time.perf_counter() - start,
               "refused": is_refusal(answer)}
        if case["expected"] is not None:
            row["rank"] = retrieval_rank(found, case["evidence"])
            before = llm.chat_tokens
            # A refusal on an answerable question is wrong; no need to judge it.
            verdict = {"correct": False, "faithful": None} if row["refused"] else \
                llm.judge(answer, found, case["expected"])
            judge_tokens += llm.chat_tokens - before
            row.update(verdict)
        rows.append(row)

    answerable = [r for r in rows if r["expected"] is not None]
    unanswerable = [r for r in rows if r["expected"] is None]
    judged = [r["faithful"] for r in answerable if r["faithful"] is not None]
    summary = {
        "chunk": f"{size}/{overlap}",
        f"hit@{TOP_K}": mean(r["rank"] is not None for r in answerable),
        "mrr": mean(1 / r["rank"] if r["rank"] else 0 for r in answerable),
        "correct": mean(r["correct"] for r in answerable),
        "faithful": mean(judged) if judged else None,
        "refusal": mean(r["refused"] for r in unanswerable),
        "sec/q": mean(r["seconds"] for r in rows),
        "tokens/q": (llm.chat_tokens - tokens_before - judge_tokens) / len(rows),
    }
    return {"summary": summary, "rows": rows}


def table(summaries: list[dict]) -> str:
    def cell(value):
        if value is None:
            return "n/a"
        return f"{value:.2f}" if isinstance(value, float) else str(value)

    keys = list(summaries[0])
    lines = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    lines += ["| " + " | ".join(cell(s[k]) for k in keys) + " |" for s in summaries]
    return "\n".join(lines)


def main():
    llm = LLM()
    pages = json.loads((HERE / "handbook.json").read_text())
    cases = [json.loads(line) for line in (HERE / "dataset.jsonl").read_text().splitlines()]
    results = [evaluate(llm, pages, cases, size, overlap) for size, overlap in CONFIGS]
    report = table([r["summary"] for r in results])
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    (out / "report.md").write_text(report + "\n")
    (out / "details.json").write_text(json.dumps(results, indent=2))
    print(report)


if __name__ == "__main__":
    main()
