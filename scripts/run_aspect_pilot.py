"""Run the fixed 30-question LLM aspect-coverage pilot and compare with BGE."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from src.eval.metrics import score_question
from src.eval.runs import load_run, save_run
from src.io_utils import read_jsonl
from src.llm.client import LLMClient, response_text
from src.llm.prompts import ASPECT_SELECTION_SYSTEM, aspect_selection_prompt
from src.paths import RESULTS, RUNS, chunks_path, questions_path
from src.selection.aspect import parse_aspect_selection

PILOT_SEED = 6400


def choose_pilot(questions: list[dict], n: int = 30, seed: int = PILOT_SEED) -> list[dict]:
    multi = [q for q in questions if q["is_multi"]]
    if n <= 0 or n > len(multi):
        raise ValueError("pilot size must be positive and no larger than the multi-evidence pool")
    chosen = set(random.Random(seed).sample(range(len(multi)), n))
    return [q for index, q in enumerate(multi) if index in chosen]


def mean_metrics(rows: list[dict]) -> dict[str, float]:
    return {key: sum(row[key] for row in rows) / len(rows) for key in rows[0]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--seed", type=int, default=PILOT_SEED)
    parser.add_argument("--candidate-k", type=int, default=10)
    parser.add_argument("-k", type=int, default=5, help="final evidence budget")
    parser.add_argument("--sync", action="store_true", help="use sync calls instead of the discounted Batch API")
    parser.add_argument("--offline", action="store_true", help="require every response to exist in the LLM cache")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.candidate_k < args.k or args.k <= 0:
        parser.error("candidate-k must be at least k, and k must be positive")
    all_questions = list(read_jsonl(questions_path("val")))
    questions = choose_pilot(all_questions, args.n, args.seed)
    chunks = {c["chunk_id"]: c for c in read_jsonl(chunks_path("val"))}
    baseline = load_run(RUNS / "rerank_val.jsonl")
    requests, candidate_ids = [], []
    for q in questions:
        ids = baseline[q["question_id"]][:args.candidate_k]
        candidate_ids.append(ids)
        requests.append({"messages": aspect_selection_prompt(q["question"], [chunks[c]["text"] for c in ids], args.k),
                         "system": ASPECT_SELECTION_SYSTEM, "max_tokens": 512})
    llm = LLMClient(offline=args.offline)
    if args.sync:
        responses = [llm.complete(tag="aspect-pilot", **request) for request in requests]
    else:
        responses = llm.complete_batch(requests, tag="aspect-pilot")
    rows, details, pilot_scores, baseline_scores = [], [], [], []
    for q, ids, response in zip(questions, candidate_ids, responses, strict=True):
        parsed = parse_aspect_selection(response_text(response), len(ids), args.k)
        selected = [ids[index - 1] for index in parsed["selected"]]
        # Keep the same budget if the LLM chose fewer than k: append unseen BGE candidates.
        selected += [cid for cid in ids if cid not in selected][:args.k - len(selected)]
        rows.append({"question_id": q["question_id"], "ranked": selected,
                     "scores": [float(args.k - i) for i in range(len(selected))]})
        details.append({"question_id": q["question_id"], **parsed, "selected_chunk_ids": selected})
        pilot_scores.append(score_question(selected, q["evidence_sets"]))
        baseline_scores.append(score_question(ids[:args.k], q["evidence_sets"]))
    suffix = "" if args.n == 30 else f"_n{args.n}"
    run_out = args.out or RUNS / f"aspect_pilot_val{suffix}.jsonl"
    save_run(run_out, rows)
    result = {"status": "complete", "design": {"n": args.n, "seed": args.seed,
              "population": "multi-evidence validation questions", "candidate_k": args.candidate_k,
              "final_k": args.k, "mode": "sync" if args.sync else "batch"},
              "baseline": mean_metrics(baseline_scores), "aspect": mean_metrics(pilot_scores),
              "llm_stats": llm.stats, "questions": details}
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"aspect_pilot_val{suffix}.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Aspect CR@5={result['aspect']['complete_recall@5']:.3f}; "
          f"BGE CR@5={result['baseline']['complete_recall@5']:.3f}; -> {out}")


if __name__ == "__main__":
    main()
