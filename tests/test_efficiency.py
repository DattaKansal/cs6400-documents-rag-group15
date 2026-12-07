import json

import pytest

from scripts.measure_efficiency import latency_summary, llm_section
from src.llm.client import open_cache


def test_latency_summary_reports_milliseconds():
    s = latency_summary([0.001, 0.002, 0.003, 0.004, 0.100])
    assert s["n"] == 5
    assert s["median_ms"] == pytest.approx(3.0)
    assert s["p95_ms"] > s["median_ms"]


def test_llm_section_averages_tokens_per_call(tmp_path):
    path = tmp_path / "llm.sqlite"
    db = open_cache(path)
    for i, tag in enumerate(["answer-generation", "answer-generation", "aspect-selection"]):
        request = json.dumps({"model": "claude-haiku-5-5", "i": i})
        response = json.dumps({"usage": {"input_tokens": 1000, "output_tokens": 100}})
        db.execute("INSERT INTO responses VALUES (?, ?, ?, ?, ?, ?)", (str(i), request, response, "t", "batch", tag))
    db.commit()
    section = llm_section(path)
    by_tag = {r["tag"]: r for r in section["by_tag"]}
    assert section["total_calls"] == 3
    assert by_tag["answer-generation"]["avg_input_tokens"] == 1000
    assert by_tag["aspect-selection"]["calls"] == 1


def test_llm_section_handles_missing_cache(tmp_path):
    section = llm_section(tmp_path / "missing.sqlite")
    assert section["by_tag"] == [] and section["total_calls"] == 0 and section["total_cost_usd"] == 0
