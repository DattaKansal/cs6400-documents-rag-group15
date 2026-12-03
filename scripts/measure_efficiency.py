"""Per-stage latency, index build time, and LLM usage for one split.

Usage: python -m scripts.measure_efficiency --split val
Times BM25, dense, RRF and MMR here; reranker timings come from its run metadata (the model is not
reloaded); LLM calls, tokens and cost come from the response cache.
"""
from __future__ import annotations

import argparse
import json
import random
import time

import numpy as np

from src.llm.client import usage_summary
from src.paths import CACHE, INDEXES, RESULTS, RUNS
from src.retrieval.base import load_chunks_by_paper, load_questions
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.hybrid import load_rankings, reciprocal_rank_fusion

SEED = 6400


def latency_summary(seconds: list[float]) -> dict:
    ms = np.asarray(seconds) * 1000
    return {"n": len(ms), "median_ms": float(np.median(ms)), "p95_ms": float(np.percentile(ms, 95))}


def timed(fn, items) -> list[float]:
    out = []
    for item in items:
        start = time.perf_counter()
        fn(item)
        out.append(time.perf_counter() - start)
    return out


def llm_section(cache_path) -> dict:
    rows = usage_summary(cache_path) if cache_path.exists() else []
    for r in rows:
        r["avg_input_tokens"] = r["input_tokens"] / r["calls"]
        r["avg_output_tokens"] = r["output_tokens"] / r["calls"]
    return {"scope": "entire response cache (all splits)", "by_tag": rows,
            "total_calls": sum(r["calls"] for r in rows), "total_cost_usd": sum(r["cost_usd"] for r in rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("-n", type=int, default=200, help="questions sampled for per-query timing")
    parser.add_argument("--skip-dense", action="store_true", help="skip stages that load MiniLM")
    parser.add_argument("--lambda", dest="lambda_", type=float, default=1.0)
    args = parser.parse_args()

    questions = load_questions(args.split)
    sample = random.Random(SEED).sample(questions, min(args.n, len(questions)))
    chunks = load_chunks_by_paper(args.split)
    result = {"split": args.split, "n_questions": len(questions), "n_timed": len(sample)}

    start = time.perf_counter()
    bm25 = BM25Retriever(chunks, k1=0.8, b=0.4)
    result["bm25"] = {"index_build_s": time.perf_counter() - start,
                      **latency_summary(timed(lambda q: bm25.retrieve(q["question"], q["paper_id"], 50), sample))}

    if args.skip_dense:
        result["dense"] = {"skipped": "--skip-dense"}
    else:
        from src.retrieval.dense import DenseRetriever
        start = time.perf_counter()
        dense = DenseRetriever(chunks, index_path=None)  # no cache: a full embedding build
        build = time.perf_counter() - start
        dense.retrieve(sample[0]["question"], sample[0]["paper_id"], 50)  # warm-up, not timed
        result["dense"] = {"index_build_s": build, "build_includes_model_load": True,
                           "chunks": sum(len(c) for c in chunks.values()),
                           **latency_summary(timed(lambda q: dense.retrieve(q["question"], q["paper_id"], 50),
                                                   sample[1:]))}

    bm25_run, dense_run = RUNS / f"bm25_{args.split}.jsonl", RUNS / f"dense_{args.split}.jsonl"
    if bm25_run.exists() and dense_run.exists():
        runs = [load_rankings(bm25_run), load_rankings(dense_run)]
        result["rrf"] = latency_summary(timed(
            lambda q: reciprocal_rank_fusion([r[q["question_id"]] for r in runs]), sample))

    meta = RESULTS / f"rerank_{args.split}_metadata.json"
    if meta.exists():
        m = json.loads(meta.read_text())
        result["rerank"] = {"median_ms": m["question_seconds_median"] * 1000,
                            "p95_ms": m["question_seconds_p95"] * 1000,
                            "pairs_per_question": m["candidate_pairs"] / m["n_questions"],
                            "total_s": m["elapsed_seconds"], "device": m["model_config"]["device"],
                            "source": meta.name}

    scores_path, emb_path = RUNS / f"rerank_scores_{args.split}.jsonl", INDEXES / f"dense_{args.split}.npz"
    if scores_path.exists() and emb_path.exists():
        from src.selection.io import load_embeddings, load_score_export
        from src.selection.mmr import mmr_select
        scores, emb = load_score_export(scores_path), load_embeddings(emb_path)
        result["mmr"] = latency_summary(timed(
            lambda q: mmr_select(list(scores[q["question_id"]]), scores[q["question_id"]], emb, 5,
                                 args.lambda_), sample))

    result["llm"] = llm_section(CACHE / "llm.sqlite")

    out = RESULTS / f"efficiency_{args.split}.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print("| stage | index build (s) | median (ms) | p95 (ms) |\n|---|---|---|---|")
    for stage in ("bm25", "dense", "rrf", "rerank", "mmr"):
        s = result.get(stage)
        if s and "median_ms" in s:
            build = f"{s['index_build_s']:.1f}" if "index_build_s" in s else "-"
            print(f"| {stage} | {build} | {s['median_ms']:.2f} | {s['p95_ms']:.2f} |")
    llm = result["llm"]
    print(f"LLM: {llm['total_calls']} cached calls, ${llm['total_cost_usd']:.4f} total -> {out}")


if __name__ == "__main__":
    main()
