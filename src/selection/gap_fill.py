"""Candidate merging helpers for bounded, one-step gap-filling retrieval."""
from __future__ import annotations

from collections.abc import Sequence

from src.retrieval.hybrid import reciprocal_rank_fusion


def followup_candidates(original: Sequence[str], bm25: Sequence[str], dense: Sequence[str],
                        depth: int) -> list[str]:
    """Keep the original union and append unseen follow-up RRF hits."""
    if depth <= 0 or len(set(original)) != len(original):
        raise ValueError("depth must be positive and original candidates unique")
    fused = [cid for cid, _ in reciprocal_rank_fusion([bm25, dense], candidate_depth=depth)]
    return list(original) + [cid for cid in fused if cid not in set(original)]
