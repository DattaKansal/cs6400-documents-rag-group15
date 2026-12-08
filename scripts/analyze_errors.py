"""Locate where aspect selection loses gold evidence, and count answer abstentions.

Usage: python -m scripts.analyze_errors
For each QASPER test question, a complete gold set is either selected in the aspect top 5,
present in the reranker top 20 (the selector's candidates) but not selected, present only
deeper in the reranked candidate pool, or missing from the pool. Also reports how often each
answer file abstains ("Unanswerable"). Writes results/error_analysis_test.json.
"""
from __future__ import annotations

import json

from src.io_utils import read_jsonl
from src.llm.parsing import answer_for_scoring
from src.paths import RESULTS, RUNS, questions_path

ASPECT_DEPTH = 20
ANSWER_FILES = [f"answers_v2_{s}_test" for s in ("bm25", "dense", "hybrid", "rerank", "aspect")] + \
               [f"answers_musique_{s}_val" for s in ("rerank", "aspect")]


def complete(ranked: list[str], question: dict) -> bool:
    chosen = set(ranked)
    return any(set(evidence) <= chosen for evidence in question["evidence_sets"])


def failure_breakdown(questions: list[dict], rerank: dict, aspect: dict) -> dict:
    n = len(questions)
    selected = sum(complete(aspect[q["question_id"]][:5], q) for q in questions)
    in_depth = sum(complete(rerank[q["question_id"]][:ASPECT_DEPTH], q) for q in questions)
    in_pool = sum(complete(rerank[q["question_id"]], q) for q in questions)
    return {"n": n,
            "aspect_complete_recall@5": selected / n,
            "ceiling_top20": in_depth / n,
            "ceiling_pool": in_pool / n,
            "in_top20_not_selected": (in_depth - selected) / n,
            "retrieved_below_top20": (in_pool - in_depth) / n,
            "not_in_pool": 1 - in_pool / n}


def abstention_rate(path) -> dict:
    rows = list(read_jsonl(path))
    abstained = sum(answer_for_scoring(r["predicted_answer"]).lower().startswith("unanswerable")
                    for r in rows)
    return {"n": len(rows), "abstained": abstained, "rate": abstained / len(rows)}


def main():
    questions = list(read_jsonl(questions_path("test")))
    rerank = {r["question_id"]: r["ranked"] for r in read_jsonl(RUNS / "rerank_test.jsonl")}
    aspect = {r["question_id"]: r["ranked"] for r in read_jsonl(RUNS / "aspect_test.jsonl")}
    subsets = {"overall": questions,
               "single": [q for q in questions if not q["is_multi"]],
               "multi": [q for q in questions if q["is_multi"]]}
    result = {"split": "test", "aspect_candidate_depth": ASPECT_DEPTH,
              "qasper_evidence_failures": {name: failure_breakdown(qs, rerank, aspect)
                                           for name, qs in subsets.items()},
              "abstention": {name: abstention_rate(RESULTS / f"{name}.jsonl") for name in ANSWER_FILES
                             if (RESULTS / f"{name}.jsonl").exists()}}
    out = RESULTS / "error_analysis_test.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    for name, row in result["qasper_evidence_failures"].items():
        print(f"{name:8s} selected {row['aspect_complete_recall@5']:.3f} | top-20 not selected "
              f"{row['in_top20_not_selected']:.3f} | below top-20 {row['retrieved_below_top20']:.3f} | "
              f"not in pool {row['not_in_pool']:.3f}")
    for name, row in result["abstention"].items():
        print(f"{name}: abstains on {row['abstained']}/{row['n']} ({row['rate']:.1%})")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
