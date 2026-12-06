"""Run retrieval systems (BM25, Dense) to produce run files in runs/<system>_<split>.jsonl.

Usage:
    python -m scripts.run_retrieval --system bm25 --split val
    python -m scripts.run_retrieval --system dense --split val
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from src.eval.runs import save_run
from src.paths import DATASETS, RUNS, artifact_stem
from src.retrieval.base import load_questions, run_retriever

# Tuned hyperparameters from tuning on split 'tune'
TUNED_BM25_K1 = 0.8
TUNED_BM25_B = 0.4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True, choices=["bm25", "dense"])
    ap.add_argument("--split", default="val", choices=["val", "tune", "train", "test"])
    ap.add_argument("--dataset", default="qasper", choices=sorted(DATASETS))
    ap.add_argument("-k", type=int, default=50, help="Number of chunks to retrieve per question")
    ap.add_argument("--k1", type=float, default=TUNED_BM25_K1, help="BM25 k1 parameter")
    ap.add_argument("--b", type=float, default=TUNED_BM25_B, help="BM25 b parameter")
    ap.add_argument("--device", choices=["cpu", "mps", "cuda"],
                    help="dense encoder device; use cpu if Apple MPS is unstable")
    ap.add_argument("--batch-size", type=int, default=64, help="dense encoder batch size")
    ap.add_argument("--out", help="Output path (defaults to runs/<system>_<split>.jsonl)")
    args = ap.parse_args()

    if args.dataset == "musique" and args.split not in {"tune", "val"}:
        ap.error("MuSiQue supports tune and val splits")
    out_path = Path(args.out) if args.out else RUNS / f"{artifact_stem(args.system, args.split, args.dataset)}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading questions for split '{args.split}'...")
    questions = load_questions(args.split, args.dataset)
    print(f"Loaded {len(questions)} questions.")

    t0 = time.time()
    if args.system == "bm25":
        from src.retrieval.bm25 import BM25Retriever
        print(f"Initializing BM25 retriever (k1={args.k1}, b={args.b}) for split '{args.split}'...")
        retriever = BM25Retriever.from_split(args.split, k1=args.k1, b=args.b, dataset=args.dataset)
    elif args.system == "dense":
        from src.retrieval.dense import DenseRetriever
        print(f"Initializing Dense retriever (all-MiniLM-L6-v2 + FAISS) for split '{args.split}'...")
        retriever = DenseRetriever.from_split(
            args.split, dataset=args.dataset, device=args.device, batch_size=args.batch_size
        )
        print("Precomputing query embeddings in batch...")
        retriever.precompute_queries(questions)
    else:
        raise ValueError(f"Unknown system: {args.system}")

    t_init = time.time()
    print(f"Retriever initialized in {t_init - t0:.2f}s. Running retrieval (k={args.k})...")
    rows = run_retriever(retriever, questions, k=args.k)
    t_ret = time.time()
    print(f"Retrieved {len(rows)} rankings in {t_ret - t_init:.2f}s.")

    saved_count = save_run(out_path, rows)
    print(f"Saved {saved_count} rows to {out_path}")


if __name__ == "__main__":
    main()
