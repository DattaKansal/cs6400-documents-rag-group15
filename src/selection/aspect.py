"""Parsing and assembly for LLM aspect-coverage selection."""
from __future__ import annotations

from src.llm.parsing import json_object


def parse_aspect_selection(text: str, n_candidates: int, k: int) -> dict:
    value = json_object(text)
    if set(value) != {"aspects", "selected"}:
        raise ValueError("aspect response must contain exactly aspects and selected")
    aspects, selected = value["aspects"], value["selected"]
    if not isinstance(aspects, list) or not aspects or not all(isinstance(x, str) and x.strip() for x in aspects):
        raise ValueError("aspects must be a nonempty string array")
    if (not isinstance(selected, list) or not selected or len(selected) > k
            or any(type(x) is not int or not 1 <= x <= n_candidates for x in selected)
            or len(set(selected)) != len(selected)):
        raise ValueError("selected must contain unique in-range paragraph numbers")
    return {"aspects": [x.strip() for x in aspects], "selected": selected}


def assemble_selection(selected: list[int], candidate_ids: list[str], k: int) -> list[str]:
    """Selected candidates in reranker order, then the best unselected candidates up to k."""
    chosen = [candidate_ids[index - 1] for index in sorted(selected)]
    return chosen + [cid for cid in candidate_ids if cid not in chosen][:k - len(chosen)]
