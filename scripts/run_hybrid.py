"""Fuse saved BM25/dense rankings; no model, embeddings, or API key required."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from src.eval.runs import save_run
from src.paths import DATASETS, RESULTS, RUNS, artifact_stem
from src.retrieval.base import load_chunks_by_paper, load_questions
from src.retrieval.hybrid import CANDIDATE_DEPTH, RRF_K, fuse_runs, load_rankings


def add_candidate_arguments(parser: argparse.ArgumentParser):
    parser.add_argument("--split", default="val", choices=["val", "tune", "train", "test"])
    parser.add_argument("--dataset", default="qasper", choices=sorted(DATASETS))
    parser.add_argument("--bm25-run", type=Path, help="defaults to runs/bm25_<split>.jsonl")
    parser.add_argument("--dense-run", type=Path, help="defaults to runs/dense_<split>.jsonl")
    parser.add_argument("--candidate-depth", type=int, default=CANDIDATE_DEPTH)
    parser.add_argument("--rrf-k", type=float, default=RRF_K)
    parser.add_argument("-k", type=int, default=50, help="maximum output ranking length")


def load_candidates(args):
    questions = load_questions(args.split, args.dataset)
    chunks = load_chunks_by_paper(args.split, args.dataset)
    paths = [args.bm25_run or RUNS / f"{artifact_stem('bm25', args.split, args.dataset)}.jsonl",
             args.dense_run or RUNS / f"{artifact_stem('dense', args.split, args.dataset)}.jsonl"]
    rows = fuse_runs(questions, [load_rankings(p) for p in paths], chunks,
                     args.candidate_depth, args.rrf_k)
    return questions, chunks, rows, paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_candidate_arguments(parser)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.dataset == "musique" and args.split not in {"tune", "val"}:
        parser.error("MuSiQue supports tune and val splits")
    if args.k <= 0:
        parser.error("-k must be positive")
    started = time.perf_counter()
    questions, _, candidates, paths = load_candidates(args)
    rows = [{**r, "ranked": r["ranked"][:args.k], "scores": r["scores"][:args.k]} for r in candidates]
    out = args.out or RUNS / f"{artifact_stem('hybrid', args.split, args.dataset)}.jsonl"
    save_run(out, rows)
    metadata = {"system": "hybrid", "dataset": args.dataset, "split": args.split,
                "n_questions": len(questions),
                "candidate_depth_per_source": args.candidate_depth, "rrf_k": args.rrf_k,
                "ranking_limit": args.k, "source_runs": [str(p.relative_to(p.parent.parent)) for p in paths],
                "candidate_pairs": sum(len(r["ranked"]) for r in candidates),
                "elapsed_seconds": time.perf_counter() - started}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{out.stem}_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved {len(rows)} hybrid rankings to {out}; full union: {metadata['candidate_pairs']} pairs")


if __name__ == "__main__":
    main()
