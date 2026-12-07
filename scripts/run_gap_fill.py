"""One-step LLM gap review, targeted hybrid retrieval, BGE scoring, and MMR selection."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.eval.runs import load_run, save_run
from src.io_utils import read_jsonl, write_jsonl
from src.llm.client import LLMClient, response_text
from src.llm.parsing import parse_gap_review
from src.llm.prompts import GAP_REVIEW_SYSTEM, gap_review_prompt
from src.paths import CACHE, INDEXES, RESULTS, RUNS, chunks_path
from src.retrieval.base import load_chunks_by_paper, load_questions
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.dense import DenseRetriever
from src.retrieval.rerank import CrossEncoderScorer, ScoreCache
from src.selection.gap_fill import followup_candidates
from src.selection.io import load_embeddings, load_score_export
from src.selection.mmr import mmr_select

FOLLOWUP_BM25_K1 = 0.8
FOLLOWUP_BM25_B = 0.4


def llm_responses(llm: LLMClient, requests: list[dict], sync: bool, tag: str) -> list[dict]:
    if sync:
        return [llm.complete(tag=tag, **request) for request in requests]
    return llm.complete_batch(requests, tag=tag)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["val", "tune", "train", "test"], default="val")
    parser.add_argument("--run", type=Path, help="evidence reviewed for gaps; defaults to mmr_<split>")
    parser.add_argument("--scores", type=Path, help="full Stage 3 BGE export")
    parser.add_argument("--embeddings", type=Path)
    parser.add_argument("--review-k", type=int, default=5)
    parser.add_argument("--followup-depth", type=int, default=10)
    parser.add_argument("--lambda", dest="lambda_", type=float, default=1.0)
    parser.add_argument("--ranking-limit", type=int, default=50)
    parser.add_argument("--limit", type=int, help="smoke test on the first N questions")
    parser.add_argument("--sync", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--rerank-cache-only", action="store_true",
                        help="fail rather than compute a missing BGE score")
    parser.add_argument("--cache", type=Path, default=CACHE / "rerank.sqlite")
    parser.add_argument("--device", choices=["mps", "cuda", "cpu"])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--feedback-out", type=Path)
    args = parser.parse_args()
    if min(args.review_k, args.followup_depth, args.ranking_limit) <= 0:
        parser.error("review-k, followup-depth, and ranking-limit must be positive")
    questions = load_questions(args.split)
    if args.limit is not None:
        if args.limit <= 0:
            parser.error("limit must be positive")
        questions = questions[:args.limit]
    run_path = args.run or RUNS / f"mmr_{args.split}.jsonl"
    score_path = args.scores or RUNS / f"rerank_scores_{args.split}.jsonl"
    embedding_path = args.embeddings or INDEXES / f"dense_{args.split}.npz"
    source_run, source_scores = load_run(run_path), load_score_export(score_path)
    qids = {q["question_id"] for q in questions}
    if any(qid not in source_run or qid not in source_scores for qid in qids):
        raise ValueError("source run and score export must cover every selected question")
    chunks_by_paper = load_chunks_by_paper(args.split)
    chunks = {c["chunk_id"]: c for rows in chunks_by_paper.values() for c in rows}
    requests = []
    for q in questions:
        ids = source_run[q["question_id"]][:args.review_k]
        requests.append({"messages": gap_review_prompt(q["question"], [chunks[cid]["text"] for cid in ids]),
                         # Low-effort adaptive thinking can occasionally consume the
                         # entire output allowance before emitting JSON.
                         "system": GAP_REVIEW_SYSTEM, "max_tokens": 512})
    llm = LLMClient(offline=args.offline)
    responses = llm_responses(llm, requests, args.sync, "gap-review")
    decisions: list[dict | None] = []
    retry_indices = []
    for index, response in enumerate(responses):
        try:
            decisions.append(parse_gap_review(response_text(response)))
        except ValueError:
            decisions.append(None)
            retry_indices.append(index)
    if retry_indices:
        retry_requests = [{**requests[index], "max_tokens": 1024} for index in retry_indices]
        retry_responses = llm_responses(llm, retry_requests, args.sync, "gap-review-retry")
        for index, response in zip(retry_indices, retry_responses, strict=True):
            decisions[index] = parse_gap_review(response_text(response))
    decisions = [decision for decision in decisions if decision is not None]

    gap_questions = [q for q, decision in zip(questions, decisions, strict=True) if decision["missing"]]
    bm25 = BM25Retriever(chunks_by_paper, FOLLOWUP_BM25_K1, FOLLOWUP_BM25_B) if gap_questions else None
    dense = DenseRetriever.from_split(args.split) if gap_questions else None
    if dense:
        dense.precompute_queries([decision["query"] for decision in decisions if decision["missing"]])
    embeddings = load_embeddings(embedding_path)
    scorer = CrossEncoderScorer(device=args.device)
    cache = ScoreCache(args.cache, scorer.config, cache_only=args.rerank_cache_only)
    rows, feedback = [], []
    try:
        for q, decision in zip(questions, decisions, strict=True):
            qid = q["question_id"]
            relevance = dict(source_scores[qid])
            # Preserve the source BGE/MMR order, followed by lower union candidates.
            original = source_run[qid] + [cid for cid in relevance if cid not in set(source_run[qid])]
            added = []
            if decision["missing"]:
                query = decision["query"]
                sparse = [cid for cid, _ in bm25.retrieve(query, q["paper_id"], args.followup_depth)]
                semantic = [cid for cid, _ in dense.retrieve(query, q["paper_id"], args.followup_depth)]
                combined = followup_candidates(original, sparse, semantic, args.followup_depth)
                added = [cid for cid in combined if cid not in relevance]
                pairs = [(q["question"], chunks[cid]["text"]) for cid in added]
                relevance.update(zip(added, cache.score(pairs, scorer)))
            else:
                combined = original
            ranked, selection_scores = mmr_select(combined, relevance, embeddings, args.ranking_limit,
                                                   args.lambda_, "minmax")
            rows.append({"question_id": qid, "ranked": ranked, "scores": selection_scores})
            feedback.append({"question_id": qid, **decision, "added_candidates": added,
                             "selected_top_k": ranked[:args.review_k]})
        rerank_stats = {"hits": cache.hits, "misses": cache.misses}
    finally:
        cache.close()
    suffix = args.split + (f"_first{args.limit}" if args.limit else "")
    out = args.out or RUNS / f"gap_fill_{suffix}.jsonl"
    feedback_out = args.feedback_out or RESULTS / f"gap_fill_feedback_{suffix}.jsonl"
    save_run(out, rows)
    write_jsonl(feedback_out, feedback)
    metadata = {"system": "gap_fill", "split": args.split, "n_questions": len(rows),
                "questions_with_gap": sum(d["missing"] for d in decisions),
                "gap_review_retries": len(retry_indices),
                "new_candidates": sum(len(row["added_candidates"]) for row in feedback),
                "review_k": args.review_k, "followup_depth": args.followup_depth,
                "followup_bm25": {"k1": FOLLOWUP_BM25_K1, "b": FOLLOWUP_BM25_B},
                "lambda": args.lambda_, "ranking_limit": args.ranking_limit,
                "llm_mode": "sync" if args.sync else "batch", "llm_stats": llm.stats,
                "reranker": scorer.config, "rerank_cache": rerank_stats}
    (RESULTS / f"{out.stem}_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved {len(rows)} rows to {out}; gaps={metadata['questions_with_gap']}, "
          f"new candidates={metadata['new_candidates']}")


if __name__ == "__main__":
    main()
