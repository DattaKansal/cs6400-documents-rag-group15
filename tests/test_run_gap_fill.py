import pytest

from scripts.run_gap_fill import _parse_gap_review_retry
from src.llm.client import cost_usd, estimate_cost_upper_bound


def test_gap_fill_cost_bound_uses_input_bytes_and_max_output_tokens():
    request = {
        "system": "sys",
        "messages": "é",
        "max_tokens": 100,
    }

    estimate = estimate_cost_upper_bound([request])
    expected = cost_usd("claude-haiku-5-5", 3 + 2 + 256, 100, batch=True)

    assert estimate == pytest.approx(expected)


def test_invalid_gap_review_retry_keeps_original_evidence_explicitly():
    response = {"content": [{"type": "text", "text": "not valid json"}]}

    decision = _parse_gap_review_retry(response)

    assert decision["missing"] is False
    assert decision["query"] is None
    assert decision["fallback"] is True
    assert "kept the original evidence" in decision["reason"]
