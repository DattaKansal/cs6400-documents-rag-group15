"""Grid search over BM25 k1 and b hyperparameters on the tune split (300 questions).

Usage:
    python -m scripts.tune_bm25 [--out results/bm25_tuning.json]
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

from tqdm import tqdm

from src.eval.metrics import KS, _mean, score_question
from src.paths import RESULTS, questions_path
from src.retrieval.base import load_chunks_by_paper, load_questions
from src.retrieval.bm25 import BM25Retriever


def tune_bm25(
    k1_values: list[float] | None = None,
    b_values: list[float] | None = None,
    split: str = "tune",
    metric_key: str = "recall@5",
) -> tuple[dict, list[dict]]:
    if k1_values is None:
        k1_values = [0.5, 0.8, 1.0, 1.2, 1.5, 1.8, 2.0]
    if b_values is None:
        b_values = [0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 0.85]

    questions = load_questions(split)
    all_chunks = load_chunks_by_paper(split)

    # Filter chunks to only papers present in the tuning set for fast indexing
    paper_ids = set(q["paper_id"] for q in questions)
    tune_chunks = {pid: all_chunks[pid] for pid in paper_ids if pid in all_chunks}

    # Initialize retriever once with dummy params
    retriever = BM25Retriever(tune_chunks, k1=1.5, b=0.75)

    grid = list(itertools.product(k1_values, b_values))
    results = []

    print(f"Sweeping {len(grid)} (k1, b) configurations on split '{split}' ({len(questions)} questions)...")

    for k1, b in tqdm(grid, desc="Tuning BM25"):
        retriever.set_params(k1=k1, b=b)

        rows = {}
        for q in questions:
            hits = retriever.retrieve(q["question"], q["paper_id"], k=50)
            ranked = [cid for cid, _ in hits]
            rows[q["question_id"]] = score_question(ranked, q["evidence_sets"], KS)

        single = [rows[q["question_id"]] for q in questions if not q["is_multi"]]
        multi = [rows[q["question_id"]] for q in questions if q["is_multi"]]

        mean_overall = _mean(list(rows.values()))
        mean_single = _mean(single)
        mean_multi = _mean(multi)

        res = {
            "k1": round(k1, 2),
            "b": round(b, 2),
            "overall": {k: round(v, 4) for k, v in mean_overall.items()},
            "single": {k: round(v, 4) for k, v in mean_single.items()},
            "multi": {k: round(v, 4) for k, v in mean_multi.items()},
        }
        results.append(res)

    # Sort results by the primary tuning metric (e.g., recall@5 or complete_recall@5)
    # Tie-break with complete_recall@5, then MRR
    results.sort(
        key=lambda r: (
            r["overall"].get(metric_key, 0.0),
            r["overall"].get("complete_recall@5", 0.0),
            r["overall"].get("mrr", 0.0),
        ),
        reverse=True,
    )

    best = results[0]
    return best, results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="tune", choices=["tune", "val"])
    ap.add_argument("--metric", default="recall@5", help="Metric to maximize (default: recall@5)")
    ap.add_argument("--out", default=str(RESULTS / "bm25_tuning.json"))
    args = ap.parse_args()

    best, all_results = tune_bm25(split=args.split, metric_key=args.metric)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "best": best,
                "tuning_metric": args.metric,
                "split": args.split,
                "grid_size": len(all_results),
                "top_10": all_results[:10],
                "all_configs": all_results,
            },
            indent=2,
        )
    )

    print("\n" + "=" * 80)
    print(f"Top 5 BM25 Configurations on '{args.split}' (ranked by {args.metric}):")
    print("=" * 80)
    header = f"{'Rank':<6}{'k1':<8}{'b':<8}{'CompRec@5':<12}{'Rec@5':<10}{'Hit@5':<10}{'MRR':<10}"
    print(header)
    print("-" * len(header))
    for i, r in enumerate(all_results[:5], 1):
        o = r["overall"]
        print(
            f"{i:<6}{r['k1']:<8.2f}{r['b']:<8.2f}"
            f"{o['complete_recall@5']:<12.4f}{o['recall@5']:<10.4f}{o['hit@5']:<10.4f}{o['mrr']:<10.4f}"
        )
    print("=" * 80)
    print(f"Best configuration: k1={best['k1']}, b={best['b']}")
    print(f"Saved full tuning results to {out_path}\n")


if __name__ == "__main__":
    main()
