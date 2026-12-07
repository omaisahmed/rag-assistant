import json

import pytest

from app.llm import parse_verdict
from evals.run import HERE, evaluate, is_refusal, retrieval_rank, table
from tests.test_app import FakeLLM


class FakeEvalLLM(FakeLLM):
    chat_tokens = 0

    def answer(self, question, chunks):
        self.chat_tokens += 10
        return "I don't know." if "bonus" in question else "14 days [1]"

    def judge(self, answer, chunks, expected):
        self.chat_tokens += 100
        return {"correct": expected in answer, "faithful": True}


def test_metrics():
    cases = [
        {"question": "refund time?", "expected": "14 days", "evidence": "14 days"},
        {"question": "salary bonus?", "expected": None, "evidence": None},
    ]
    summary = evaluate(FakeEvalLLM(), ["Refund takes 14 days."], cases, 30, 10)["summary"]
    assert summary["hit@3"] == summary["mrr"] == summary["correct"] == summary["refusal"] == 1
    assert summary["tokens/q"] == 10  # judge tokens are excluded
    assert "30/10" in table([summary])


def test_helpers():
    assert retrieval_rank([{"text": "a"}, {"text": "the B"}], "b") == 2
    assert retrieval_rank([{"text": "a"}], "z") is None
    assert is_refusal("I don’t know.") and not is_refusal("I don't know, maybe 5")
    assert parse_verdict('```json\n{"correct": true, "faithful": false}\n```') == \
        {"correct": True, "faithful": False}
    with pytest.raises(ValueError):
        parse_verdict("looks good")


def test_dataset_evidence_exists():
    pages = json.loads((HERE / "handbook.json").read_text())
    for line in (HERE / "dataset.jsonl").read_text().splitlines():
        evidence = json.loads(line)["evidence"]
        assert evidence is None or any(evidence in p for p in pages)
