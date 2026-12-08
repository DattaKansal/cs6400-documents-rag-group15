"""Claude client with a SQLite response cache.

Every request is keyed by a hash of its exact parameters. Cached responses are returned without an
API call, so re-running an experiment is free and gives identical outputs. Set LLM_OFFLINE=1 to
only read from the cache (no key needed); a miss then raises CacheMiss. Token usage is stored with
each response, so `usage_summary` reports calls, tokens and cost straight from the cache.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import sqlite3
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from dotenv import load_dotenv

from src.paths import CACHE, ROOT

load_dotenv(ROOT / ".env")

DEFAULT_MODEL = "claude-haiku-5-5"
DEFAULT_EFFORT = "low"
DEFAULT_MAX_TOKENS = 2048

# USD per million tokens (input, output), standard tier, prompts <= 100K tokens. Batch API is 50% off.
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
}
BATCH_DISCOUNT = 0.5
API_VERSION = "2023-06-01"
MAX_RETRIES = 2
INITIAL_RETRY_DELAY = 0.5
MAX_RETRY_DELAY = 8.0


class _AuthenticationError(RuntimeError):
    pass


class _NoRedirectHandler(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class _APIResponse(dict):
    def model_dump(self, mode: str = "json") -> dict:
        return dict(self)


class _AnthropicBatchAPI:
    def __init__(self, client: "_AnthropicHTTPClient"):
        self.client = client

    def create(self, requests: list[dict]):
        payload = self.client._request_json("POST", "/v1/messages/batches", {"requests": requests})
        return SimpleNamespace(**payload)

    def retrieve(self, batch_id: str):
        path = f"/v1/messages/batches/{quote(batch_id, safe='')}"
        return SimpleNamespace(**self.client._request_json("GET", path))

    def results(self, batch_id: str):
        path = f"/v1/messages/batches/{quote(batch_id, safe='')}/results"
        response = self.client._request_text("GET", path, accept="application/x-jsonl")
        for line in response.splitlines():
            payload = json.loads(line)
            result = payload["result"]
            if result["type"] == "succeeded":
                result["message"] = _APIResponse(result["message"])
            yield SimpleNamespace(
                custom_id=payload["custom_id"], result=SimpleNamespace(**result)
            )


class _AnthropicMessages:
    def __init__(self, client: "_AnthropicHTTPClient"):
        self.client = client
        self.batches = _AnthropicBatchAPI(client)

    def create(self, **request) -> _APIResponse:
        return _APIResponse(self.client._request_json("POST", "/v1/messages", request))


class _AnthropicHTTPClient:
    def __init__(self):
        self.api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise RuntimeError("ANTHROPIC_API_KEY must be set to make Claude API requests")
        self.base_url = os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com").rstrip("/")
        parsed_url = urlsplit(self.base_url)
        if not parsed_url.hostname or (
            parsed_url.scheme != "https"
            and not (parsed_url.scheme == "http" and parsed_url.hostname in {"localhost", "127.0.0.1", "::1"})
        ):
            raise RuntimeError("ANTHROPIC_BASE_URL must use HTTPS (HTTP is allowed for localhost)")
        self.opener = build_opener(_NoRedirectHandler())
        self.messages = _AnthropicMessages(self)

    @staticmethod
    def _should_retry(error: HTTPError) -> bool:
        retry_hint = error.headers.get("x-should-retry") if error.headers else None
        if retry_hint == "true":
            return True
        if retry_hint == "false":
            return False
        return error.code in {408, 409, 429} or error.code >= 500

    @staticmethod
    def _retry_delay(attempt: int, headers=None) -> float:
        if headers:
            delay_ms = headers.get("retry-after-ms") or headers.get("x-should-retry-after-ms")
            if delay_ms:
                try:
                    return min(float(delay_ms) / 1000, MAX_RETRY_DELAY)
                except ValueError:
                    pass
            retry_after = headers.get("retry-after")
            if retry_after:
                try:
                    delay = float(retry_after)
                except ValueError:
                    try:
                        retry_at = parsedate_to_datetime(retry_after)
                        if retry_at.tzinfo is None:
                            retry_at = retry_at.replace(tzinfo=timezone.utc)
                        delay = (retry_at - datetime.now(timezone.utc)).total_seconds()
                    except (TypeError, ValueError, OverflowError):
                        delay = 0
                return min(max(delay, 0), MAX_RETRY_DELAY)
        ceiling = min(INITIAL_RETRY_DELAY * (2 ** attempt), MAX_RETRY_DELAY)
        return random.uniform(ceiling / 2, ceiling)

    def _request(self, method: str, path: str, payload: dict | None = None,
                 accept: str = "application/json") -> dict | str:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
        headers = {
            "accept": accept,
            "anthropic-version": API_VERSION,
            "x-api-key": self.api_key,
        }
        if data is not None:
            headers["content-type"] = "application/json"
        request = Request(f"{self.base_url}{path}", data=data, headers=headers, method=method)
        for attempt in range(MAX_RETRIES + 1):
            try:
                with self.opener.open(request, timeout=300) as response:
                    body = response.read().decode("utf-8")
                break
            except HTTPError as error:
                message = error.read().decode("utf-8", errors="replace")
                if self._should_retry(error) and attempt < MAX_RETRIES:
                    time.sleep(self._retry_delay(attempt, error.headers))
                    continue
                if error.code in {401, 403}:
                    raise _AuthenticationError from error
                raise RuntimeError(f"Anthropic API returned HTTP {error.code}: {message}") from error
            except (URLError, TimeoutError, ConnectionError) as error:
                if attempt < MAX_RETRIES:
                    time.sleep(self._retry_delay(attempt))
                    continue
                reason = error.reason if isinstance(error, URLError) else str(error)
                raise RuntimeError(f"Anthropic API request failed: {reason}") from error
        else:
            raise RuntimeError("Anthropic API request exhausted its retry attempts")
        if accept == "application/x-jsonl":
            return body
        return json.loads(body)

    def _request_json(self, method: str, path: str, payload: dict | None = None) -> dict:
        response = self._request(method, path, payload)
        if not isinstance(response, dict):
            raise RuntimeError("Anthropic API returned a non-JSON response")
        return response

    def _request_text(self, method: str, path: str, accept: str) -> str:
        response = self._request(method, path, accept=accept)
        if not isinstance(response, str):
            raise RuntimeError("Anthropic API returned a non-text response")
        return response

class CacheMiss(RuntimeError):
    pass


def cost_usd(model: str, input_tokens: int, output_tokens: int, batch: bool = False) -> float:
    p_in, p_out = PRICES[model]
    cost = (input_tokens * p_in + output_tokens * p_out) / 1e6
    return cost * BATCH_DISCOUNT if batch else cost


def estimate_cost_upper_bound(requests: list[dict], batch: bool = True) -> float:
    """Estimate spend from UTF-8 input bytes, a per-request overhead, and output limits."""
    total = 0.0
    for request in requests:
        input_bytes = len(request.get("system", "").encode("utf-8")) + 256
        messages = request["messages"]
        if isinstance(messages, str):
            input_bytes += len(messages.encode("utf-8"))
        else:
            input_bytes += sum(len(message["content"].encode("utf-8")) for message in messages)
        total += cost_usd(
            request.get("model", DEFAULT_MODEL),
            input_bytes,
            request.get("max_tokens", DEFAULT_MAX_TOKENS),
            batch=batch,
        )
    return total


def request_limit_error(
    request_groups: list[list[dict]],
    *,
    limit: int,
    allow_large_run: bool,
    request_type: str,
) -> str | None:
    request_count = sum(len(group) for group in request_groups)
    if request_count > limit and not allow_large_run:
        return (
            f"{request_count} uncached {request_type} requests exceed the {limit}-request "
            "safety limit. Rerun with --allow-large-run after budget approval."
        )
    return None


def response_text(response: dict) -> str:
    """Concatenated text blocks (thinking blocks are skipped)."""
    return "".join(b["text"] for b in response["content"] if b["type"] == "text")


def open_cache(path: str | Path) -> sqlite3.Connection:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, request TEXT, response TEXT, "
               "created_at TEXT, mode TEXT DEFAULT 'sync', tag TEXT DEFAULT '')")
    cols = {row[1] for row in db.execute("PRAGMA table_info(responses)")}
    for col, default in (("mode", "'sync'"), ("tag", "''")):
        if col not in cols:
            db.execute(f"ALTER TABLE responses ADD COLUMN {col} TEXT DEFAULT {default}")
    return db


def usage_summary(cache_path: str | Path = CACHE / "llm.sqlite") -> list[dict]:
    """Calls, tokens and cost per (tag, model, mode), computed from the cached responses."""
    groups: dict[tuple, dict] = {}
    for request, response, mode, tag in open_cache(cache_path).execute(
            "SELECT request, response, mode, tag FROM responses"):
        model, usage = json.loads(request)["model"], json.loads(response)["usage"]
        g = groups.setdefault((tag, model, mode), {"tag": tag, "model": model, "mode": mode, "calls": 0,
                                                    "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0})
        g["calls"] += 1
        g["input_tokens"] += usage["input_tokens"]
        g["output_tokens"] += usage["output_tokens"]
        g["cost_usd"] += cost_usd(model, usage["input_tokens"], usage["output_tokens"], batch=mode == "batch")
    return sorted(groups.values(), key=lambda g: (g["tag"], g["model"], g["mode"]))


class LLMClient:
    def __init__(self, cache_path: str | Path = CACHE / "llm.sqlite",
                 offline: bool | None = None, client=None):
        self.offline = os.environ.get("LLM_OFFLINE") == "1" if offline is None else offline
        self._client = client
        self.db = open_cache(cache_path)
        self.stats = {"hits": 0, "misses": 0, "cost_usd": 0.0}

    @property
    def client(self):
        if self._client is None:
            self._client = _AnthropicHTTPClient()
        return self._client

    @staticmethod
    def build_request(messages: list[dict] | str, system: str | None = None, model: str = DEFAULT_MODEL,
                      max_tokens: int = DEFAULT_MAX_TOKENS, effort: str = DEFAULT_EFFORT, **params) -> dict:
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        request = {"model": model, "max_tokens": max_tokens, "messages": messages, **params}
        if system is not None:
            request["system"] = system
        request["output_config"] = {"effort": effort, **params.get("output_config", {})}
        return request

    @staticmethod
    def cache_key(request: dict) -> str:
        return hashlib.sha256(json.dumps(request, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    def _get(self, key: str) -> dict | None:
        row = self.db.execute("SELECT response FROM responses WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def _put(self, key: str, request: dict, response: dict, mode: str, tag: str):
        self.db.execute("INSERT OR REPLACE INTO responses VALUES (?, ?, ?, ?, ?, ?)",
                        (key, json.dumps(request, sort_keys=True), json.dumps(response),
                         datetime.now(timezone.utc).isoformat(), mode, tag))
        self.db.commit()
        usage = response["usage"]
        self.stats["cost_usd"] += cost_usd(request["model"], usage["input_tokens"], usage["output_tokens"],
                                           batch=mode == "batch")

    def _lookup(self, request: dict) -> tuple[str, dict | None]:
        key = self.cache_key(request)
        cached = self._get(key)
        if cached is not None:
            self.stats["hits"] += 1
        elif self.offline:
            raise CacheMiss(f"request {key[:12]} is not in the cache; unset LLM_OFFLINE and set "
                            "ANTHROPIC_API_KEY in .env to call the API")
        else:
            self.stats["misses"] += 1
        return key, cached

    def complete(self, messages: list[dict] | str, tag: str = "", **kwargs) -> dict:
        """One request. Returns the response as a dict (see `response_text`)."""
        request = self.build_request(messages, **kwargs)
        key, cached = self._lookup(request)
        if cached is not None:
            return cached
        try:
            response = self.client.messages.create(**request).model_dump(mode="json")
        except _AuthenticationError as e:
            raise RuntimeError("Claude API rejected the key: check ANTHROPIC_API_KEY in .env") from e
        self._put(key, request, response, "sync", tag)
        return response

    def complete_many(self, requests: list[dict], tag: str = "", sync: bool = False) -> list[dict]:
        """Complete multiple requests synchronously or through the Batch API."""
        if sync:
            return [self.complete(tag=tag, **request) for request in requests]
        return self.complete_batch(requests, tag=tag)

    def complete_batch(self, requests: list[dict], tag: str = "", poll_seconds: int = 30) -> list[dict]:
        """Many requests (each a dict of `complete` kwargs) via the Batch API, 50% off.

        Cached requests are skipped; results come back in input order.
        """
        built = [self.build_request(**r) for r in requests]
        keys, out, todo = [], {}, {}
        for req in built:
            key, cached = self._lookup(req)
            keys.append(key)
            if cached is not None:
                out[key] = cached
            else:
                todo[key] = req
        if todo:
            batch = self.client.messages.batches.create(
                requests=[{"custom_id": k, "params": r} for k, r in todo.items()])
            while batch.processing_status != "ended":
                time.sleep(poll_seconds)
                batch = self.client.messages.batches.retrieve(batch.id)
            failed = []
            for result in self.client.messages.batches.results(batch.id):
                if result.result.type == "succeeded":
                    response = result.result.message.model_dump(mode="json")
                    self._put(result.custom_id, todo[result.custom_id], response, "batch", tag)
                    out[result.custom_id] = response
                else:
                    failed.append(result.custom_id)
            if failed:
                raise RuntimeError(f"{len(failed)} batch requests did not succeed; re-run to retry them "
                                   "(succeeded ones are cached)")
        return [out[k] for k in keys]
