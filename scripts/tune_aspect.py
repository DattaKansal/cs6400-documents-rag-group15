"""Tune aspect-selection candidate depth on the training tuning sample."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.run_aspect_selection import run_aspect_selection
from src.paths import RESULTS, RUNS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depths", default="10,20",
                        help="depth 5 would return the reranker's top 5 unchanged")
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--sync", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-large-run", action="store_true",
                        help="after team budget approval, allow more than 200 uncached requests")
    args = parser.parse_args()
    try:
        depths = sorted({int(value) for value in args.depths.split(",")})
    except ValueError as error:
        parser.error(f"invalid candidate depths: {error}")
    if not depths or depths[0] < args.k:
        parser.error("all candidate depths must be at least k")

    rows = []
    for depth in depths:
        suffix = f"candidate{depth}"
        result = run_aspect_selection(
            split="tune", candidate_k=depth, k=args.k,
            output_run=RUNS / f"aspect_tune_{suffix}.jsonl",
            output_metrics=RESULTS / f"aspect_tune_{suffix}.json",
            sync=args.sync, offline=args.offline, dry_run=args.dry_run,
            allow_large_run=args.allow_large_run, tag=f"aspect-tune-{suffix}"
        )
        rows.append({"candidate_k": depth, **result})
    if args.dry_run:
        return

    def rank(row):
        metrics = row["metrics"]
        return (metrics["multi"]["complete_recall@5"],
                metrics["overall"]["complete_recall@5"], -row["candidate_k"])

    best = max(rows, key=rank)
    summary = {"split": "tune", "n_questions": rows[0]["n_questions"],
               "selection_objective": ["multi complete_recall@5", "overall complete_recall@5",
                                       "smaller candidate depth"],
               "best_candidate_k": best["candidate_k"],
               "candidates": [{"candidate_k": row["candidate_k"],
                               "overall": row["metrics"]["overall"],
                               "single": row["metrics"]["single"],
                               "multi": row["metrics"]["multi"],
                               "llm_stats": row["llm_stats"]} for row in rows]}
    (RESULTS / "aspect_tuning.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Best candidate depth: {best['candidate_k']} -> results/aspect_tuning.json")


if __name__ == "__main__":
    main()
