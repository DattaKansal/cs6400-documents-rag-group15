"""Retriever interface. Retrieval is per paper: a question only searches its own paper's chunks."""
from __future__ import annotations

from collections import defaultdict
from typing import Protocol

from tqdm import tqdm

from src.io_utils import read_jsonl
from src.paths import chunks_path, questions_path


class Retriever(Protocol):
    def retrieve(self, question: str, paper_id: str, k: int) -> list[tuple[str, float]]:
        """Return up to k (chunk_id, score) pairs from `paper_id`, best first."""
        ...


def load_chunks_by_paper(split: str) -> dict[str, list[dict]]:
    by_paper: dict[str, list[dict]] = defaultdict(list)
    for c in read_jsonl(chunks_path(split)):
        by_paper[c["paper_id"]].append(c)
    return dict(by_paper)


def load_questions(split: str) -> list[dict]:
    return list(read_jsonl(questions_path(split)))


def run_retriever(retriever: Retriever, questions: list[dict], k: int = 50) -> list[dict]:
    rows = []
    for q in tqdm(questions, desc="retrieve"):
        hits = retriever.retrieve(q["question"], q["paper_id"], k)
        rows.append({
            "question_id": q["question_id"],
            "ranked": [cid for cid, _ in hits],
            "scores": [float(s) for _, s in hits],
        })
    return rows
