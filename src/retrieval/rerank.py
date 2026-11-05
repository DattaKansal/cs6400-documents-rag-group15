"""BGE cross-encoding and content-addressed, resumable relevance-score caching."""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from collections.abc import Callable, Sequence
from pathlib import Path

from src.io_utils import read_jsonl

DEFAULT_MODEL = "BAAI/bge-reranker-v2-m3"
DEFAULT_REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"


def default_device() -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class CrossEncoderScorer:
    """Lazy model loading: fully cached runs do not load or download a model.

    Return raw relevance logits, following the model card's transformers example.
    Sequence pairs use longest-first truncation at max_length total tokens.
    """

    def __init__(self, model_name: str = DEFAULT_MODEL, revision: str = DEFAULT_REVISION,
                 device: str | None = None, batch_size: int = 8, max_length: int = 512,
                 precision: str = "float32", local_files_only: bool = False):
        if batch_size <= 0 or max_length <= 0 or precision not in {"float32", "float16"}:
            raise ValueError("invalid batch size, max length, or precision")
        self.model_name, self.revision = model_name, revision
        self.device = device or default_device()
        if self.device == "cpu" and precision == "float16":
            raise ValueError("use float32 on CPU")
        self.batch_size, self.max_length = batch_size, max_length
        self.precision, self.local_files_only = precision, local_files_only
        self._model = self._tokenizer = None

    @property
    def config(self) -> dict:
        return {"model": self.model_name, "revision": self.revision, "device": self.device,
                "precision": self.precision, "max_length": self.max_length,
                "score_type": "raw_logit", "truncation": "longest_first", "schema": 1}

    def _load(self):
        if self._model is None:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            kwargs = {"revision": self.revision, "local_files_only": self.local_files_only}
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, **kwargs)
            self._model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name, dtype=getattr(torch, self.precision), **kwargs,
            ).to(self.device).eval()

    def __call__(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []
        import torch
        self._load()
        # Similar-length batches avoid padding every passage to the longest one.
        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
        scores = [0.0] * len(pairs)
        with torch.inference_mode():
            for start in range(0, len(order), self.batch_size):
                indices = order[start:start + self.batch_size]
                inputs = self._tokenizer([pairs[i] for i in indices], padding=True,
                                         truncation=True, max_length=self.max_length,
                                         return_tensors="pt").to(self.device)
                values = self._model(**inputs, return_dict=True).logits.reshape(-1).float().cpu().tolist()
                if len(values) != len(indices):
                    raise ValueError("expected one relevance logit per query-passage pair")
                for i, score in zip(indices, values):
                    scores[i] = float(score)
        return scores


class ScoreCache:
    """Cache each pair by model configuration, question text, and passage text.

    Each completed question is committed, so interruptions lose at most one
    question. Text/model/truncation/precision changes cannot silently reuse scores.
    """

    def __init__(self, path: str | Path, config: dict, cache_only: bool = False):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS scores (key TEXT PRIMARY KEY, score REAL NOT NULL)")
        self.config_json = json.dumps(config, sort_keys=True)
        self.cache_only = cache_only
        self.hits = self.misses = 0

    def close(self):
        self.db.close()

    def score(self, pairs: Sequence[tuple[str, str]],
              scorer: Callable[[Sequence[tuple[str, str]]], Sequence[float]]) -> list[float]:
        keys = [hashlib.sha256(json.dumps([self.config_json, q, p], ensure_ascii=False).encode()).hexdigest()
                for q, p in pairs]
        values: dict[str, float] = {}
        todo: dict[str, tuple[str, str]] = {}
        for key, pair in zip(keys, pairs):
            row = self.db.execute("SELECT score FROM scores WHERE key = ?", (key,)).fetchone()
            if row is not None:
                values[key] = row[0]
                self.hits += 1
            else:
                todo[key] = pair
        if todo:
            if self.cache_only:
                raise RuntimeError(f"{len(todo)} query-passage pairs missing from score cache")
            computed = list(scorer(list(todo.values())))
            if len(computed) != len(todo) or not all(math.isfinite(s) for s in computed):
                raise ValueError("scorer must return one finite score per uncached pair")
            with self.db:
                self.db.executemany("INSERT OR REPLACE INTO scores VALUES (?, ?)",
                                    [(key, float(s)) for key, s in zip(todo, computed)])
            values.update(zip(todo, map(float, computed)))
            self.misses += len(todo)
        return [values[key] for key in keys]


def rerank_question(question: dict, candidates: Sequence[str], chunks: dict[str, dict],
                    cache: ScoreCache, scorer: Callable, k: int = 50) -> tuple[dict, dict]:
    """Rank a full union and export ALL its scores for subsequent set selection."""
    if k <= 0 or len(set(candidates)) != len(candidates):
        raise ValueError("k must be positive and candidates unique")
    if any(cid not in chunks or chunks[cid]["paper_id"] != question["paper_id"] for cid in candidates):
        raise ValueError(f"{question['question_id']}: unknown or cross-paper candidate")
    pairs = [(question["question"], chunks[cid]["text"]) for cid in candidates]
    values = cache.score(pairs, scorer)
    scores = dict(zip(candidates, values))
    ranked = sorted(candidates, key=scores.__getitem__, reverse=True)[:k]
    qid = question["question_id"]
    return ({"question_id": qid, "ranked": ranked, "scores": [scores[cid] for cid in ranked]},
            {"question_id": qid, "scores": scores})


def replay_scores(path: str | Path, questions: list[dict], candidates: list[dict],
                  k: int = 50) -> tuple[list[dict], list[dict]]:
    """Rebuild rankings from the shared score artifact with no model or SQLite.

    Require exactly the expected questions and full candidate union. An export
    from a different depth/split must not silently become a partial ranking.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    exported = {}
    for row in read_jsonl(path):
        qid = row["question_id"]
        if qid in exported:
            raise ValueError(f"duplicate question_id {qid} in score export")
        exported[qid] = row["scores"]
    if set(exported) != {q["question_id"] for q in questions}:
        raise ValueError("score export question coverage mismatch")
    rows, score_rows = [], []
    for q, candidate in zip(questions, candidates, strict=True):
        qid = q["question_id"]
        if candidate["question_id"] != qid:
            raise ValueError("candidate/question alignment mismatch")
        scores = exported[qid]
        if set(scores) != set(candidate["ranked"]) or not all(math.isfinite(s) for s in scores.values()):
            raise ValueError(f"{qid}: score export must cover the full union with finite scores")
        ranked = sorted(candidate["ranked"], key=scores.__getitem__, reverse=True)[:k]
        rows.append({"question_id": qid, "ranked": ranked, "scores": [scores[cid] for cid in ranked]})
        score_rows.append({"question_id": qid, "scores": scores})
    return rows, score_rows
