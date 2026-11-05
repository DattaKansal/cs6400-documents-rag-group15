"""Sweep MMR lambda on the held-out tune split; never selects on validation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.run_mmr import make_mmr_rows
from src.eval.metrics import score_question
from src.paths import INDEXES, RESULTS, RUNS
from src.retrieval.base import load_questions
from src.selection.io import load_embeddings, load_score_export


def summarize(rows: list[dict], questions: list[dict]) -> dict:
    ranking = {row["question_id"]: row["ranked"] for row in rows}
    scored = [(q, score_question(ranking[q["question_id"]], q["evidence_sets"])) for q in questions]
    output = {}
    for subset, pairs in {
        "overall": scored,
        "single": [pair for pair in scored if not pair[0]["is_multi"]],
        "multi": [pair for pair in scored if pair[0]["is_multi"]],
    }.items():
        output[subset] = {
            key: sum(metrics[key] for _, metrics in pairs) / len(pairs)
            for key in pairs[0][1]
        } if pairs else {}
    return output


def choose_best(trials: list[dict]) -> dict:
    """Primary objective is overall CR@5; multi CR@5 and Recall@5 break ties."""
    return max(trials, key=lambda row: (
        row["metrics"]["overall"]["complete_recall@5"],
        row["metrics"]["multi"]["complete_recall@5"],
        row["metrics"]["overall"]["recall@5"],
        row["lambda"],
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=RUNS / "rerank_scores_tune.jsonl")
    parser.add_argument("--embeddings", type=Path, default=INDEXES / "dense_tune.npz")
    parser.add_argument("--lambdas", type=float, nargs="+",
                        default=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    parser.add_argument("--normalization", choices=["minmax", "rank"], nargs="+",
                        default=["minmax", "rank"])
    parser.add_argument("--out", type=Path, default=RESULTS / "mmr_tuning.json")
    args = parser.parse_args()
    if not args.lambdas or any(not 0 <= value <= 1 for value in args.lambdas):
        parser.error("all lambda values must be in [0, 1]")
    questions = load_questions("tune")
    scores, embeddings = load_score_export(args.scores), load_embeddings(args.embeddings)
    trials = []
    for normalization in args.normalization:
        for lambda_ in args.lambdas:
            rows = make_mmr_rows(questions, scores, embeddings, lambda_, 50, normalization)
            trials.append({"lambda": lambda_, "normalization": normalization,
                           "metrics": summarize(rows, questions)})
    best = choose_best(trials)
    result = {
        "split": "tune", "n_questions": len(questions),
        "selection_objective": ["overall complete_recall@5", "multi complete_recall@5",
                                "overall recall@5", "larger lambda"],
        "best": best, "trials": trials,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Best: lambda={best['lambda']}, normalization={best['normalization']}, "
          f"CR@5={best['metrics']['overall']['complete_recall@5']:.4f}")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
