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
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path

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

class CacheMiss(RuntimeError):
    pass


def cost_usd(model: str, input_tokens: int, output_tokens: int, batch: bool = False) -> float:
    p_in, p_out = PRICES[model]
    cost = (input_tokens * p_in + output_tokens * p_out) / 1e6
    return cost * BATCH_DISCOUNT if batch else cost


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
            # The SDK's top-level package imports thousands of generated types.
            # Defer it until a real API call; cache-only and dry-run commands do
            # not need the network client at all.
            import anthropic
            self._client = anthropic.Anthropic()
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
        except Exception as e:
            import anthropic
            if not isinstance(e, anthropic.AuthenticationError):
                raise
            raise RuntimeError("Claude API rejected the key: check ANTHROPIC_API_KEY in .env") from e
        self._put(key, request, response, "sync", tag)
        return response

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
