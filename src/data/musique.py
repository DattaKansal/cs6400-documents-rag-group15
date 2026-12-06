"""Deterministic MuSiQue-Ans sampling and pooled-corpus construction."""
from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

from src.paths import DATA_RAW

RAW_FILES = {"tune": "musique_ans_v1.0_train.jsonl", "val": "musique_ans_v1.0_dev.jsonl"}
SAMPLE_SIZES = {"tune": 200, "val": 1000}
SEED = 6400


def load_raw(split: str, raw_dir: Path = DATA_RAW) -> list[dict]:
    path = raw_dir / RAW_FILES[split]
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def hop_count(row: dict) -> int:
    match = re.match(r"(\d+)hop__", row["id"])
    if match:
        return int(match.group(1))
    decomposition = row.get("question_decomposition", [])
    if decomposition:
        return len(decomposition)
    raise ValueError(f"cannot determine hop count for {row.get('id')}")


def stratified_sample(rows: list[dict], size: int, seed: int = SEED) -> list[dict]:
    """Sample by hop count with largest-remainder proportional allocation."""
    if size <= 0 or size > len(rows):
        raise ValueError("sample size must be positive and no larger than the source split")
    groups: dict[int, list[dict]] = {}
    for row in rows:
        if not row.get("answerable", True):
            continue
        groups.setdefault(hop_count(row), []).append(row)
    available = sum(map(len, groups.values()))
    if size > available:
        raise ValueError("not enough answerable rows for requested sample")
    exact = {hop: size * len(group) / available for hop, group in groups.items()}
    allocation = {hop: int(value) for hop, value in exact.items()}
    remaining = size - sum(allocation.values())
    order = sorted(groups, key=lambda hop: (exact[hop] - allocation[hop], -hop), reverse=True)
    for hop in order[:remaining]:
        allocation[hop] += 1
    rng = random.Random(seed)
    sampled = []
    for hop in sorted(groups):
        sampled.extend(rng.sample(groups[hop], allocation[hop]))
    rng.shuffle(sampled)
    return sampled


def paragraph_key(paragraph: dict) -> str:
    title = " ".join((paragraph.get("title") or "").split())
    text = " ".join((paragraph.get("paragraph_text") or "").split())
    return f"{title}\n{text}"


def chunk_id(paragraph: dict) -> str:
    digest = hashlib.sha256(paragraph_key(paragraph).encode("utf-8")).hexdigest()[:20]
    return f"musique::{digest}"


def build_split(split: str, rows: list[dict] | None = None, size: int | None = None,
                seed: int = SEED) -> tuple[list[dict], list[dict], dict]:
    source = rows if rows is not None else load_raw(split)
    requested = size if size is not None else SAMPLE_SIZES[split]
    sampled = stratified_sample(source, requested, seed)
    pool_id = f"musique::{split}::pool"
    chunks_by_id: dict[str, dict] = {}
    questions = []
    paragraph_occurrences = 0
    supporting_occurrences = 0
    for row in sampled:
        gold = []
        for paragraph in row["paragraphs"]:
            paragraph_occurrences += 1
            cid = chunk_id(paragraph)
            key = paragraph_key(paragraph)
            title, text = key.split("\n", 1)
            existing = chunks_by_id.get(cid)
            if existing is not None and existing["source_key"] != key:
                raise ValueError(f"chunk hash collision: {cid}")
            if existing is None:
                chunks_by_id[cid] = {
                    "chunk_id": cid, "paper_id": pool_id, "section": title,
                    "position": len(chunks_by_id), "type": "paragraph",
                    "text": f"{title}\n{text}" if title else text, "source_key": key,
                }
            if paragraph.get("is_supporting"):
                supporting_occurrences += 1
                gold.append(cid)
        gold = list(dict.fromkeys(gold))
        expected = {item["paragraph_support_idx"] for item in row.get("question_decomposition", [])}
        annotated = {p["idx"] for p in row["paragraphs"] if p.get("is_supporting")}
        if expected and expected != annotated:
            raise ValueError(f"support mismatch for {row['id']}: {expected} != {annotated}")
        if not gold:
            raise ValueError(f"answerable question has no supporting paragraphs: {row['id']}")
        questions.append({
            "question_id": row["id"], "paper_id": pool_id, "question": row["question"],
            "answer_type": "abstractive", "evidence_sets": [gold], "is_multi": len(gold) >= 2,
            "hop_count": hop_count(row), "answer": row["answer"],
            "answer_aliases": row.get("answer_aliases", []),
        })
    chunks = []
    for chunk in chunks_by_id.values():
        chunk = dict(chunk)
        chunk.pop("source_key")
        chunks.append(chunk)
    stats = {
        "dataset": "musique-ans", "split": split, "seed": seed,
        "source_questions": len(source), "sample_questions": len(questions),
        "hop_counts": dict(sorted(Counter(q["hop_count"] for q in questions).items())),
        "paragraph_occurrences": paragraph_occurrences, "unique_chunks": len(chunks),
        "supporting_occurrences": supporting_occurrences,
        "gold_chunks_per_question": dict(sorted(Counter(len(q["evidence_sets"][0]) for q in questions).items())),
    }
    return chunks, questions, stats
