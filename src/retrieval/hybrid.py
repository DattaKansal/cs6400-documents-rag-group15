"""Reciprocal Rank Fusion of per-paper rankings (one-based ranks)."""
from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

from src.io_utils import read_jsonl
from src.retrieval.base import Retriever

RRF_K = 60
CANDIDATE_DEPTH = 30


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]],
    candidate_depth: int = CANDIDATE_DEPTH,
    rrf_k: float = RRF_K,
) -> list[tuple[str, float]]:
    """Fuse each source's top N; ties preserve source order then source rank.

    Return the full union (up to N * number of sources), without padding it
    with zero-scored candidates from deeper ranks.
    """
    if candidate_depth <= 0 or not math.isfinite(rrf_k) or rrf_k < 0:
        raise ValueError("candidate_depth must be positive and rrf_k finite and nonnegative")
    scores: dict[str, float] = {}
    for ranking in rankings:
        if len(set(ranking)) != len(ranking):
            raise ValueError("duplicate chunk ids in source ranking")
        for rank, cid in enumerate(ranking[:candidate_depth], 1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


class HybridRetriever:
    """Live Retriever adapter; the file-based workflow reuses baseline runs."""

    def __init__(self, retrievers: Sequence[Retriever], candidate_depth: int = CANDIDATE_DEPTH,
                 rrf_k: float = RRF_K):
        reciprocal_rank_fusion([], candidate_depth, rrf_k)  # validate configuration
        self.retrievers = list(retrievers)
        self.candidate_depth = candidate_depth
        self.rrf_k = rrf_k

    def retrieve(self, question: str, paper_id: str, k: int = 50) -> list[tuple[str, float]]:
        if k <= 0:
            return []
        rankings = [[cid for cid, _ in r.retrieve(question, paper_id, self.candidate_depth)]
                    for r in self.retrievers]
        return reciprocal_rank_fusion(rankings, self.candidate_depth, self.rrf_k)[:k]


def load_rankings(path: str | Path) -> dict[str, list[str]]:
    """Read a run, rejecting duplicates that the original load_run would overwrite."""
    run = {}
    for row in read_jsonl(path):
        qid, ranked = row["question_id"], row["ranked"]
        if qid in run:
            raise ValueError(f"{path}: duplicate question_id {qid}")
        if len(set(ranked)) != len(ranked):
            raise ValueError(f"{qid}: duplicate chunk ids")
        if len(ranked) != len(row["scores"]) or not all(math.isfinite(s) for s in row["scores"]):
            raise ValueError(f"{qid}: invalid source scores")
        run[qid] = ranked
    return run


def fuse_runs(questions: list[dict], source_runs: Sequence[dict[str, list[str]]],
              chunks_by_paper: dict[str, list[dict]], candidate_depth: int = CANDIDATE_DEPTH,
              rrf_k: float = RRF_K, k: int | None = None) -> list[dict]:
    """Fuse saved runs, strictly checking question coverage and paper isolation.

    k=None keeps the full candidate union for cross-encoding and evidence set selection.
    """
    if not source_runs:
        raise ValueError("at least one source run is required")
    if k is not None and k <= 0:
        raise ValueError("k must be positive")
    qids = {q["question_id"] for q in questions}
    if len(qids) != len(questions):
        raise ValueError("duplicate question ids")
    for run in source_runs:
        if set(run) != qids:
            raise ValueError(f"source question coverage mismatch: missing={len(qids - set(run))}, "
                             f"extra={len(set(run) - qids)}")
    allowed = {pid: {c["chunk_id"] for c in cs} for pid, cs in chunks_by_paper.items()}
    rows = []
    for q in questions:
        rankings = [run[q["question_id"]] for run in source_runs]
        paper_ids = allowed[q["paper_id"]]
        if any(cid not in paper_ids for ranked in rankings for cid in ranked):
            raise ValueError(f"{q['question_id']}: source contains unknown or cross-paper chunk")
        hits = reciprocal_rank_fusion(rankings, candidate_depth, rrf_k)
        hits = hits if k is None else hits[:k]
        rows.append({"question_id": q["question_id"], "ranked": [cid for cid, _ in hits],
                     "scores": [score for _, score in hits]})
    return rows
