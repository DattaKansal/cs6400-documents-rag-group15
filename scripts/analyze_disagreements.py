"""Analyze disagreements between BM25 and Dense retrieval on the QASPER val set.

Identifies cases where BM25 succeeds while Dense fails, and vice versa,
providing detailed qualitative error analysis on lexical vs semantic behavior.

Usage:
    python -m scripts.analyze_disagreements [--out results/disagreements.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.eval.runs import load_run
from src.io_utils import read_jsonl
from src.paths import RESULTS, chunks_path, questions_path


def get_rank(ranked_list: list[str], target_cids: set[str]) -> int | None:
    for idx, cid in enumerate(ranked_list, start=1):
        if cid in target_cids:
            return idx
    return None


def truncate(text: str, max_chars: int = 280) -> str:
    text = " ".join(text.split())
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "..."


def find_disagreements(
    bm25_run_path: str | Path,
    dense_run_path: str | Path,
    split: str = "val",
) -> dict:
    bm25_run = load_run(bm25_run_path)
    dense_run = load_run(dense_run_path)
    questions = list(read_jsonl(questions_path(split)))
    chunks = {c["chunk_id"]: c for c in read_jsonl(chunks_path(split))}

    bm25_wins = []
    dense_wins = []

    for q in questions:
        qid = q["question_id"]
        if qid not in bm25_run or qid not in dense_run:
            continue

        bm_ranked = bm25_run[qid]
        dense_ranked = dense_run[qid]
        gold_sets = [set(g) for g in q["evidence_sets"]]

        # Check if full gold evidence is retrieved in top 5
        bm_complete_5 = any(g.issubset(set(bm_ranked[:5])) for g in gold_sets)
        dense_complete_5 = any(g.issubset(set(dense_ranked[:5])) for g in gold_sets)

        # Check if any gold chunk is retrieved in top 5
        bm_hit_5 = any(len(g & set(bm_ranked[:5])) > 0 for g in gold_sets)
        dense_hit_5 = any(len(g & set(dense_ranked[:5])) > 0 for g in gold_sets)

        # BM25 wins: BM25 gets full gold in top-5, Dense gets 0 hits in top-5
        if bm_complete_5 and not dense_hit_5:
            # Find which gold set was matched
            matched_gold = next(g for g in gold_sets if g.issubset(set(bm_ranked[:5])))
            first_gold_cid = next(cid for cid in bm_ranked if cid in matched_gold)
            bm_rank = bm_ranked.index(first_gold_cid) + 1
            dense_rank = get_rank(dense_ranked, matched_gold)

            bm25_wins.append({
                "question_id": qid,
                "paper_id": q["paper_id"],
                "question": q["question"],
                "is_multi": q["is_multi"],
                "winner": "bm25",
                "gold_set": list(matched_gold),
                "gold_snippets": [
                    {"chunk_id": cid, "section": chunks[cid]["section"], "text": truncate(chunks[cid]["text"])}
                    for cid in matched_gold if cid in chunks
                ],
                "bm25_rank": bm_rank,
                "dense_rank": dense_rank,
                "bm25_top1": {
                    "chunk_id": bm_ranked[0],
                    "section": chunks[bm_ranked[0]]["section"],
                    "text": truncate(chunks[bm_ranked[0]]["text"]),
                },
                "dense_top1": {
                    "chunk_id": dense_ranked[0],
                    "section": chunks[dense_ranked[0]]["section"],
                    "text": truncate(chunks[dense_ranked[0]]["text"]),
                },
            })

        # Dense wins: Dense gets full gold in top-5, BM25 gets 0 hits in top-5
        elif dense_complete_5 and not bm_hit_5:
            matched_gold = next(g for g in gold_sets if g.issubset(set(dense_ranked[:5])))
            first_gold_cid = next(cid for cid in dense_ranked if cid in matched_gold)
            dense_rank = dense_ranked.index(first_gold_cid) + 1
            bm_rank = get_rank(bm_ranked, matched_gold)

            dense_wins.append({
                "question_id": qid,
                "paper_id": q["paper_id"],
                "question": q["question"],
                "is_multi": q["is_multi"],
                "winner": "dense",
                "gold_set": list(matched_gold),
                "gold_snippets": [
                    {"chunk_id": cid, "section": chunks[cid]["section"], "text": truncate(chunks[cid]["text"])}
                    for cid in matched_gold if cid in chunks
                ],
                "bm25_rank": bm_rank,
                "dense_rank": dense_rank,
                "bm25_top1": {
                    "chunk_id": bm_ranked[0],
                    "section": chunks[bm_ranked[0]]["section"],
                    "text": truncate(chunks[bm_ranked[0]]["text"]),
                },
                "dense_top1": {
                    "chunk_id": dense_ranked[0],
                    "section": chunks[dense_ranked[0]]["section"],
                    "text": truncate(chunks[dense_ranked[0]]["text"]),
                },
            })

    return {
        "summary": {
            "total_questions": len(questions),
            "bm25_complete5_dense_zero_hits": len(bm25_wins),
            "dense_complete5_bm25_zero_hits": len(dense_wins),
        },
        "bm25_wins": bm25_wins,
        "dense_wins": dense_wins,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bm25_run", default="runs/bm25_val.jsonl")
    ap.add_argument("--dense_run", default="runs/dense_val.jsonl")
    ap.add_argument("--split", default="val")
    ap.add_argument("--out", default=str(RESULTS / "disagreements.json"))
    args = ap.parse_args()

    data = find_disagreements(args.bm25_run, args.dense_run, split=args.split)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2))

    print(f"Total questions analyzed: {data['summary']['total_questions']}")
    print(f"BM25 complete@5 wins (Dense 0 hits@5): {data['summary']['bm25_complete5_dense_zero_hits']}")
    print(f"Dense complete@5 wins (BM25 0 hits@5): {data['summary']['dense_complete5_bm25_zero_hits']}")
    print(f"Saved disagreements data to {out_path}")


if __name__ == "__main__":
    main()
