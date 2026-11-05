"""Greedy Maximal Marginal Relevance (MMR) evidence-set selection.

Cross-encoder logits and MiniLM cosine similarities live on different scales.  We
therefore normalize relevance within each question and clip negative cosine
similarities to zero before combining them.  Candidate order is the final,
deterministic tie breaker.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np


def normalize_relevance(scores: Mapping[str, float], method: str = "minmax") -> dict[str, float]:
    """Normalize finite relevance scores to [0, 1], preserving their ordering."""
    if not scores:
        return {}
    if method not in {"minmax", "rank"}:
        raise ValueError("normalization must be 'minmax' or 'rank'")
    if not all(math.isfinite(float(value)) for value in scores.values()):
        raise ValueError("relevance scores must be finite")
    if method == "rank":
        values = sorted(set(scores.values()))
        if len(values) == 1:
            return {cid: 1.0 for cid in scores}
        percentile = {value: rank / (len(values) - 1) for rank, value in enumerate(values)}
        return {cid: percentile[value] for cid, value in scores.items()}
    low, high = min(scores.values()), max(scores.values())
    if high == low:
        return {cid: 1.0 for cid in scores}
    return {cid: (float(value) - low) / (high - low) for cid, value in scores.items()}


def _unit_rows(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or not np.isfinite(vectors).all():
        raise ValueError("embeddings must be a finite two-dimensional array")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("embeddings must be nonzero")
    return vectors / norms


def mmr_select(
    candidates: Sequence[str],
    relevance: Mapping[str, float],
    embeddings: Mapping[str, Sequence[float] | np.ndarray],
    k: int,
    lambda_: float,
    normalization: str = "minmax",
) -> tuple[list[str], list[float]]:
    """Return an MMR ordering and the score used when each item was selected.

    MMR(d) = lambda * normalized_relevance(d)
             - (1 - lambda) * max(0, max cosine(d, selected)).
    """
    candidates = list(candidates)
    if k <= 0:
        raise ValueError("k must be positive")
    if not 0.0 <= lambda_ <= 1.0 or not math.isfinite(lambda_):
        raise ValueError("lambda must be finite and in [0, 1]")
    if len(set(candidates)) != len(candidates):
        raise ValueError("candidates must be unique")
    if set(candidates) != set(relevance):
        raise ValueError("relevance scores must exactly cover candidates")
    if any(cid not in embeddings for cid in candidates):
        raise ValueError("embeddings must cover every candidate")
    if not candidates:
        return [], []

    normalized = normalize_relevance(relevance, normalization)
    matrix = _unit_rows(np.stack([np.asarray(embeddings[cid]) for cid in candidates]))
    similarity = matrix @ matrix.T
    limit = min(k, len(candidates))
    remaining = list(range(len(candidates)))
    selected: list[int] = []
    selection_scores: list[float] = []

    while remaining and len(selected) < limit:
        best_index, best_value = remaining[0], -math.inf
        for index in remaining:
            redundancy = max(0.0, max((float(similarity[index, prior]) for prior in selected), default=0.0))
            value = lambda_ * normalized[candidates[index]] - (1.0 - lambda_) * redundancy
            # Strict comparison deliberately preserves source order for ties.
            if value > best_value:
                best_index, best_value = index, value
        selected.append(best_index)
        remaining.remove(best_index)
        selection_scores.append(float(best_value))

    return [candidates[index] for index in selected], selection_scores
