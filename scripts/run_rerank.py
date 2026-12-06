"""Rerank the full fused top-30-per-source union, exporting scores for evidence set selection."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
from tqdm import tqdm

from scripts.run_hybrid import add_candidate_arguments, load_candidates
from src.eval.runs import save_run
from src.io_utils import write_jsonl
from src.paths import CACHE, RESULTS, RUNS, artifact_stem
from src.retrieval.rerank import (DEFAULT_MODEL, DEFAULT_REVISION, CrossEncoderScorer,
                                  ScoreCache, replay_scores, rerank_question)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_candidate_arguments(parser)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", default=DEFAULT_REVISION, help="pinned Hugging Face model commit")
    parser.add_argument("--device", choices=["mps", "cuda", "cpu"])
    parser.add_argument("--precision", choices=["float32", "float16"], default="float32")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--cache-only", action="store_true", help="fail on missing scores; never load a model")
    parser.add_argument("--cache", type=Path, default=CACHE / "rerank.sqlite")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--scores-out", type=Path)
    parser.add_argument("--scores-in", type=Path, help="rebuild rankings from exported scores, without model weights")
    parser.add_argument("--limit", type=int, help="smoke test on first N questions, with separate output names")
    args = parser.parse_args()
    if args.k <= 0 or (args.limit is not None and args.limit <= 0):
        parser.error("-k and --limit must be positive")
    started = time.perf_counter()
    questions, by_paper, candidates, paths = load_candidates(args)
    if args.limit is not None:
        questions, candidates = questions[:args.limit], candidates[:args.limit]
    suffix = artifact_stem("rerank", args.split, args.dataset)
    score_suffix = artifact_stem("rerank_scores", args.split, args.dataset)
    if args.limit is not None:
        suffix, score_suffix = f"{suffix}_first{args.limit}", f"{score_suffix}_first{args.limit}"
    out = args.out or RUNS / f"{suffix}.jsonl"
    scores_out = args.scores_out or RUNS / f"{score_suffix}.jsonl"
    if args.scores_in:
        rows, _ = replay_scores(args.scores_in, questions, candidates, args.k)
        save_run(out, rows)
        # Preserve the original inference metadata and score export.
        metadata = {"mode": "replay", "scores_source": args.scores_in.name,
                    "scores_sha256": hashlib.sha256(args.scores_in.read_bytes()).hexdigest(),
                    "n_questions": len(rows), "ranking_limit": args.k,
                    "candidate_depth_per_source": args.candidate_depth, "rrf_k": args.rrf_k,
                    "elapsed_seconds": time.perf_counter() - started}
        RESULTS.mkdir(parents=True, exist_ok=True)
        (RESULTS / f"{out.stem}_replay_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(f"Replayed {len(rows)} rankings from {args.scores_in} to {out}; no model loaded")
        return
    scorer = CrossEncoderScorer(args.model, args.revision, args.device, args.batch_size,
                                args.max_length, args.precision, args.local_files_only)
    cache = ScoreCache(args.cache, scorer.config, args.cache_only)
    chunks = {c["chunk_id"]: c for cs in by_paper.values() for c in cs}
    rows, score_rows, latencies = [], [], []
    try:
        for q, candidate in tqdm(list(zip(questions, candidates)), desc="rerank", mininterval=5):
            tick = time.perf_counter()
            row, score_row = rerank_question(q, candidate["ranked"], chunks, cache, scorer, args.k)
            rows.append(row)
            score_rows.append(score_row)
            latencies.append(time.perf_counter() - tick)
        save_run(out, rows)
        write_jsonl(scores_out, score_rows)
        metadata = {"system": "rerank", "dataset": args.dataset, "split": args.split,
                    "n_questions": len(questions),
                    "model_config": scorer.config, "batch_size": args.batch_size,
                    "candidate_depth_per_source": args.candidate_depth, "rrf_k": args.rrf_k,
                    "candidate_policy": "full union of per-source top-N, before top-50 truncation",
                    "ranking_limit": args.k, "candidate_pairs": sum(len(r["scores"]) for r in score_rows),
                    "cache_hits": cache.hits, "cache_misses": cache.misses,
                    "elapsed_seconds": time.perf_counter() - started,
                    "question_seconds_median": float(np.median(latencies)),
                    "question_seconds_p95": float(np.percentile(latencies, 95)),
                    "latency_note": "end-to-end scoring per question; first cache miss includes model load; cache affects latency",
                    "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                    "platform": platform.platform(),
                    "versions": {name: version(name) for name in ["torch", "transformers", "numpy"]}}
        RESULTS.mkdir(parents=True, exist_ok=True)
        (RESULTS / f"{out.stem}_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(f"Saved {len(rows)} rankings to {out} and full candidate scores to {scores_out}")
        print(f"Cache hits={cache.hits}, newly scored pairs={cache.misses}; {metadata['elapsed_seconds']:.1f}s")
    finally:
        cache.close()


if __name__ == "__main__":
    main()
