"""BM25 sparse retriever using rank_bm25 (BM25Okapi).

Retrieval is per paper: each question searches only chunks belonging to its paper.
"""
from __future__ import annotations

import re
from typing import Sequence

from rank_bm25 import BM25Okapi

from src.retrieval.base import load_chunks_by_paper


def tokenize(text: str) -> list[str]:
    """Tokenize by lowercase alphanumeric words."""
    return re.findall(r"\w+", text.lower())


class BM25Retriever:
    """Per-paper BM25 retriever using BM25Okapi."""

    def __init__(
        self,
        chunks_by_paper: dict[str, list[dict]],
        k1: float = 1.5,
        b: float = 0.75,
    ):
        self.k1 = k1
        self.b = b
        self.chunks_by_paper = chunks_by_paper
        self.chunk_ids_by_paper: dict[str, list[str]] = {}
        self.tokenized_corpus_by_paper: dict[str, list[list[str]]] = {}
        self.index_by_paper: dict[str, BM25Okapi] = {}

        for paper_id, chunks in chunks_by_paper.items():
            self.chunk_ids_by_paper[paper_id] = [c["chunk_id"] for c in chunks]
            tokenized = [tokenize(c.get("text", "")) for c in chunks]
            self.tokenized_corpus_by_paper[paper_id] = tokenized
            self.index_by_paper[paper_id] = BM25Okapi(tokenized, k1=k1, b=b)

    @classmethod
    def from_split(cls, split: str, k1: float = 1.5, b: float = 0.75,
                   dataset: str = "qasper") -> BM25Retriever:
        chunks = load_chunks_by_paper(split, dataset)
        return cls(chunks, k1=k1, b=b)

    def set_params(self, k1: float, b: float) -> None:
        """Update BM25 hyperparameters and re-index corpus without re-tokenizing."""
        self.k1 = k1
        self.b = b
        for paper_id, corpus in self.tokenized_corpus_by_paper.items():
            self.index_by_paper[paper_id] = BM25Okapi(corpus, k1=k1, b=b)

    def retrieve(self, question: str, paper_id: str, k: int = 50) -> list[tuple[str, float]]:
        """Return up to k (chunk_id, score) pairs for paper_id, highest score first."""
        if paper_id not in self.index_by_paper:
            return []
        chunk_ids = self.chunk_ids_by_paper[paper_id]
        if not chunk_ids:
            return []

        tokens = tokenize(question)
        scores = self.index_by_paper[paper_id].get_scores(tokens)

        # Stable sort preserving original paper chunk order on ties
        ranked_idx = sorted(range(len(scores)), key=lambda i: float(scores[i]), reverse=True)[:k]
        return [(chunk_ids[i], float(scores[i])) for i in ranked_idx]
