"""LLM client tests with a fake Anthropic client (no network, no key)."""
import io
import json
from email.message import Message
from types import SimpleNamespace
from urllib.error import HTTPError

import pytest

from src.llm.client import (
    CacheMiss,
    LLMClient,
    cost_usd,
    estimate_cost_upper_bound,
    request_limit_error,
    response_text,
    usage_summary,
)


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


def test_cost_upper_bound_accounts_for_input_bytes_and_output_limit():
    request = {"system": "sys", "messages": "é", "max_tokens": 100}

    estimate = estimate_cost_upper_bound([request])
    expected = cost_usd("claude-haiku-5-5", 3 + 2 + 256, 100, batch=True)

    assert estimate == pytest.approx(expected)


def test_request_limit_counts_uncached_retries_across_waves():
    request_groups = [[{}] * 100, [{}] * 60, [{}] * 41]

    error = request_limit_error(
        request_groups,
        limit=200,
        allow_large_run=False,
        request_type="answer-generation",
    )

    assert error is not None
    assert "201 uncached answer-generation requests" in error
    assert request_limit_error(
        [[{}] * 200],
        limit=200,
        allow_large_run=False,
        request_type="answer-generation",
    ) is None
    assert request_limit_error(
        request_groups,
        limit=200,
        allow_large_run=True,
        request_type="answer-generation",
    ) is None


def test_complete_many_dispatches_to_sync_or_batch(llm):
    client, fake = llm
    sync = client.complete_many([{"messages": "sync"}], sync=True, tag="one")
    batch = client.complete_many([{"messages": "batch"}], tag="many")
    assert response_text(sync[0]) == "answer to sync"
    assert response_text(batch[0]) == "BATCH"
    assert fake.calls == 1
    assert len(fake.messages.batches.submitted) == 1


class FakeHTTPResponse:
    def __init__(self, body):
        self.body = body.encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return self.body


def patch_http_opener(monkeypatch, llm_client, fake_urlopen):
    class FakeOpener:
        def open(self, request, timeout):
            return fake_urlopen(request, timeout)

    monkeypatch.setattr(llm_client, "build_opener", lambda *handlers: FakeOpener())


def test_http_client_posts_messages_with_auth_and_version(monkeypatch, tmp_path):
    from src.llm import client as llm_client

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    captured = []

    def fake_urlopen(request, timeout):
        captured.append(request)
        return FakeHTTPResponse(json.dumps({
            "content": [{"type": "text", "text": "answer"}],
            "usage": {"input_tokens": 2, "output_tokens": 1},
        }))

    patch_http_opener(monkeypatch, llm_client, fake_urlopen)
    client = LLMClient(tmp_path / "http.sqlite")
    response = client.complete("question", system="system", tag="test")

    assert response_text(response) == "answer"
    assert captured[0].full_url == "https://api.anthropic.com/v1/messages"
    assert captured[0].method == "POST"
    assert captured[0].get_header("X-api-key") == "test-key"
    assert captured[0].get_header("Anthropic-version") == "2023-06-01"
    assert json.loads(captured[0].data)["messages"] == [{"role": "user", "content": "question"}]
    assert client.stats["cost_usd"] > 0


def test_http_client_reads_batch_results_and_preserves_cache_order(monkeypatch, tmp_path):
    from src.llm import client as llm_client

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    calls = []
    submitted_requests = []

    def fake_urlopen(request, timeout):
        calls.append(request)
        if request.full_url.endswith("/messages/batches"):
            submitted_requests.extend(json.loads(request.data)["requests"])
            assert len(submitted_requests) == 2
            return FakeHTTPResponse(json.dumps({"id": "batch-1", "processing_status": "in_progress"}))
        if request.full_url.endswith("/messages/batches/batch-1"):
            return FakeHTTPResponse(json.dumps({"id": "batch-1", "processing_status": "ended"}))
        if request.full_url.endswith("/results"):
            return FakeHTTPResponse("\n".join(
                json.dumps({"custom_id": item["custom_id"], "result": {
                    "type": "succeeded",
                    "message": {"content": [{"type": "text", "text": item["params"]["messages"][0]["content"]}],
                                "usage": {"input_tokens": 2, "output_tokens": 1}},
                }})
                for item in reversed(submitted_requests)
            ))
        raise AssertionError(f"unexpected API path: {request.full_url}")

    patch_http_opener(monkeypatch, llm_client, fake_urlopen)
    client = LLMClient(tmp_path / "batch.sqlite")
    responses = client.complete_batch(
        [{"messages": "first"}, {"messages": "second"}], tag="test", poll_seconds=0
    )

    assert [response_text(response) for response in responses] == ["first", "second"]
    assert calls[0].full_url == "https://api.anthropic.com/v1/messages/batches"
    assert calls[1].full_url == "https://api.anthropic.com/v1/messages/batches/batch-1"
    assert calls[2].get_header("Accept") == "application/x-jsonl"
    assert client.stats["misses"] == 2


def test_http_client_reports_authentication_errors_without_exposing_key(monkeypatch, tmp_path):
    from src.llm import client as llm_client

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-secret")

    def fake_urlopen(request, timeout):
        raise HTTPError(request.full_url, 401, "Unauthorized", {}, io.BytesIO(b"test-secret"))

    patch_http_opener(monkeypatch, llm_client, fake_urlopen)
    client = LLMClient(tmp_path / "auth.sqlite")
    with pytest.raises(RuntimeError, match="Claude API rejected the key") as error:
        client.complete("question")
    assert "test-secret" not in str(error.value)


def test_http_client_retries_transient_errors_with_server_delay(monkeypatch, tmp_path):
    from src.llm import client as llm_client

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    responses = []
    delays = []

    def fake_urlopen(request, timeout):
        responses.append(request)
        if len(responses) == 1:
            headers = Message()
            headers["Retry-After"] = "0"
            raise HTTPError(request.full_url, 429, "Rate limited", headers, io.BytesIO(b"retry"))
        return FakeHTTPResponse(json.dumps({
            "content": [{"type": "text", "text": "answer"}],
            "usage": {"input_tokens": 2, "output_tokens": 1},
        }))

    patch_http_opener(monkeypatch, llm_client, fake_urlopen)
    monkeypatch.setattr(llm_client.time, "sleep", delays.append)
    client = LLMClient(tmp_path / "retry.sqlite")
    assert response_text(client.complete("question")) == "answer"
    assert len(responses) == 2
    assert delays == [0]


def test_http_client_does_not_retry_terminal_errors(monkeypatch, tmp_path):
    from src.llm import client as llm_client

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    calls = []

    def fake_urlopen(request, timeout):
        calls.append(request)
        raise HTTPError(request.full_url, 400, "Bad request", {}, io.BytesIO(b"invalid"))

    patch_http_opener(monkeypatch, llm_client, fake_urlopen)
    client = LLMClient(tmp_path / "terminal.sqlite")
    with pytest.raises(RuntimeError, match="HTTP 400"):
        client.complete("question")
    assert len(calls) == 1


def test_http_client_rejects_nonlocal_http_base_urls(monkeypatch, tmp_path):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://example.test")
    client = LLMClient(tmp_path / "insecure.sqlite")
    with pytest.raises(RuntimeError, match="ANTHROPIC_BASE_URL must use HTTPS"):
        _ = client.client
