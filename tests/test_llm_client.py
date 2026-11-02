"""LLM client tests with a fake Anthropic client (no network, no key)."""
from types import SimpleNamespace

import pytest

from src.llm.client import CacheMiss, LLMClient, cost_usd, response_text, usage_summary


class FakeMessage:
    def __init__(self, text):
        self.text = text

    def model_dump(self, mode="json"):
        return {"model": "claude-haiku-5-5", "stop_reason": "end_turn",
                "content": [{"type": "thinking", "thinking": "", "signature": "s"},
                            {"type": "text", "text": self.text}],
                "usage": {"input_tokens": 1000, "output_tokens": 200}}


class FakeBatches:
    def __init__(self):
        self.submitted = []

    def create(self, requests):
        self.submitted = requests
        return SimpleNamespace(id="b1", processing_status="ended")

    def retrieve(self, batch_id):
        return SimpleNamespace(id=batch_id, processing_status="ended")

    def results(self, batch_id):
        for r in self.submitted:
            msg = FakeMessage(r["params"]["messages"][0]["content"].upper())
            yield SimpleNamespace(custom_id=r["custom_id"], result=SimpleNamespace(type="succeeded", message=msg))


class FakeAnthropic:
    def __init__(self):
        self.calls = 0
        self.messages = SimpleNamespace(create=self._create, batches=FakeBatches())

    def _create(self, **request):
        self.calls += 1
        return FakeMessage(f"answer to {request['messages'][0]['content']}")


@pytest.fixture
def llm(tmp_path):
    fake = FakeAnthropic()
    return LLMClient(tmp_path / "c.sqlite", offline=False, client=fake), fake


def test_cache_hit_skips_api(llm):
    client, fake = llm
    first = client.complete("hi", system="sys")
    second = client.complete("hi", system="sys")
    assert fake.calls == 1 and first == second
    assert response_text(first) == "answer to hi"
    assert client.stats["hits"] == 1 and client.stats["misses"] == 1


def test_different_params_are_different_keys(llm):
    client, fake = llm
    client.complete("hi")
    client.complete("hi", effort="medium")
    assert fake.calls == 2


def test_offline_reads_cache_and_raises_on_miss(llm, tmp_path):
    client, _ = llm
    client.complete("hi")
    offline = LLMClient(tmp_path / "c.sqlite", offline=True, client=None)
    assert response_text(offline.complete("hi")) == "answer to hi"
    with pytest.raises(CacheMiss):
        offline.complete("never asked")


def test_usage_summary_from_cache(llm, tmp_path):
    client, _ = llm
    client.complete("hi", tag="answer")
    client.complete("hi", tag="answer")  # cache hit: counted once
    client.complete_batch([{"messages": "b"}], tag="judge")
    rows = {r["tag"]: r for r in usage_summary(tmp_path / "c.sqlite")}
    assert rows["answer"]["calls"] == 1 and rows["answer"]["mode"] == "sync"
    assert rows["answer"]["cost_usd"] == pytest.approx(cost_usd("claude-haiku-5-5", 1000, 200))
    assert rows["judge"]["cost_usd"] == pytest.approx(cost_usd("claude-haiku-5-5", 1000, 200) / 2)


def test_batch_skips_cached_and_keeps_order(llm):
    client, fake = llm
    client.complete("a")
    out = client.complete_batch([{"messages": "b"}, {"messages": "a"}, {"messages": "c"}])
    assert [response_text(r) for r in out] == ["B", "answer to a", "C"]
    assert len(fake.messages.batches.submitted) == 2
    assert cost_usd("claude-haiku-5-5", 1000, 200, batch=True) == pytest.approx(
        cost_usd("claude-haiku-5-5", 1000, 200) / 2)
