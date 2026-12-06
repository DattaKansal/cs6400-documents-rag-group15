"""Generate cached, cited answers from a standard evidence run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.run_gap_fill import llm_responses
from src.eval.runs import load_run
from src.io_utils import read_jsonl, write_jsonl
from src.llm.client import LLMClient, response_text
from src.llm.parsing import parse_cited_answer, recover_cited_answer_text
from src.llm.prompts import ANSWER_SYSTEM, answer_prompt
from src.paths import DATASETS, RESULTS, RUNS, artifact_stem, chunks_path, questions_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["val", "tune", "train", "test"], default="val")
    parser.add_argument("--dataset", default="qasper", choices=sorted(DATASETS))
    parser.add_argument("--run", type=Path, help="defaults to runs/gap_fill_<split>.jsonl")
    parser.add_argument("-k", type=int, default=5, help="evidence paragraphs supplied to the LLM")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--sync", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="count cache misses without calling the API")
    parser.add_argument("--allow-large-run", action="store_true",
                        help="after team budget approval, allow more than 200 uncached API requests")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.dataset == "musique" and args.split not in {"tune", "val"}:
        parser.error("MuSiQue supports tune and val splits")
    if args.k <= 0 or (args.limit is not None and args.limit <= 0):
        parser.error("k and limit must be positive")
    default_system = "gap_fill" if args.dataset == "qasper" else "aspect"
    run_path = args.run or RUNS / f"{artifact_stem(default_system, args.split, args.dataset)}.jsonl"
    ranking = load_run(run_path)
    questions = list(read_jsonl(questions_path(args.split, args.dataset)))
    if args.limit:
        questions = questions[:args.limit]
    chunks = {c["chunk_id"]: c for c in read_jsonl(chunks_path(args.split, args.dataset))}
    requests, evidence = [], []
    for q in questions:
        if q["question_id"] not in ranking:
            raise ValueError(f"{run_path} is missing {q['question_id']}")
        ids = ranking[q["question_id"]][:args.k]
        evidence.append(ids)
        requests.append({"messages": answer_prompt(q["question"], [chunks[cid]["text"] for cid in ids]),
                         "system": ANSWER_SYSTEM, "max_tokens": 1024})
    llm = LLMClient(offline=args.offline)
    usage_tag = "answer-generation" if args.dataset == "qasper" else f"{args.dataset}-answer-generation"
    built_requests = [llm.build_request(**request) for request in requests]
    uncached = sum(llm._get(llm.cache_key(request)) is None for request in built_requests)
    if args.dry_run:
        print(f"split={args.split} questions={len(requests)} source={run_path} "
              f"cached={len(requests) - uncached} uncached={uncached}; no requests sent")
        llm.db.close()
        return
    if uncached > 200 and not args.allow_large_run:
        llm.db.close()
        raise RuntimeError(
            f"{uncached} uncached requests exceed the 200-request safety limit. "
            "Coordinate with the team about the shared API budget, then rerun with --allow-large-run."
        )
    responses = llm_responses(llm, requests, args.sync, usage_tag)
    parsed_answers: list[dict | None] = []
    retry_indices = []
    locally_repaired_indices = []
    for index, (ids, response) in enumerate(zip(evidence, responses, strict=True)):
        try:
            parsed_answers.append(parse_cited_answer(response_text(response), len(ids)))
        except ValueError:
            try:
                parsed_answers.append(parse_cited_answer(
                    response_text(response), len(ids), repair_inline=True
                ))
                locally_repaired_indices.append(index)
            except ValueError:
                parsed_answers.append(None)
                retry_indices.append(index)
    if retry_indices:
        retry_requests = [{**requests[index], "max_tokens": 2048} for index in retry_indices]
        retry_responses = llm_responses(llm, retry_requests, args.sync, f"{usage_tag}-retry")
        second_retry_indices = []
        for index, response in zip(retry_indices, retry_responses, strict=True):
            try:
                parsed_answers[index] = parse_cited_answer(
                    response_text(response), len(evidence[index]), repair_inline=True
                )
            except ValueError:
                second_retry_indices.append(index)
        if second_retry_indices:
            second_retry_requests = [
                {**requests[index], "max_tokens": 4096} for index in second_retry_indices
            ]
            second_retry_responses = llm_responses(
                llm, second_retry_requests, args.sync, f"{usage_tag}-retry2"
            )
            fallback_indices = []
            for index, response in zip(
                second_retry_indices, second_retry_responses, strict=True
            ):
                try:
                    parsed_answers[index] = parse_cited_answer(
                        response_text(response), len(evidence[index]), repair_inline=True
                    )
                except ValueError:
                    fallback_indices.append(index)
                    parsed_answers[index] = recover_cited_answer_text(
                        response_text(response), len(evidence[index])
                    )
        else:
            fallback_indices = []
    else:
        second_retry_indices = []
        fallback_indices = []
    parsed_answers = [parsed for parsed in parsed_answers if parsed is not None]
    rows = []
    for q, ids, parsed in zip(questions, evidence, parsed_answers, strict=True):
        cited_ids = [ids[index - 1] for index in parsed["citations"]]
        rows.append({
            "question_id": q["question_id"], "paper_id": q["paper_id"],
            "predicted_answer": parsed["answer"], "citation_numbers": parsed["citations"],
            "predicted_evidence": [chunks[cid]["text"] for cid in cited_ids],
            "support": [{"chunk_id": cid, "section": chunks[cid]["section"],
                         "text": chunks[cid]["text"]} for cid in cited_ids],
        })
    limit_suffix = f"_first{args.limit}" if args.limit else ""
    suffix = "" if limit_suffix and run_path.stem.endswith(limit_suffix) else limit_suffix
    out = args.out or RESULTS / f"answers_{run_path.stem}{suffix}.jsonl"
    write_jsonl(out, rows)
    metadata = {"system": "answer_generation", "dataset": args.dataset,
                "split": args.split, "source_run": str(run_path),
                "n_questions": len(rows), "evidence_k": args.k,
                "llm_mode": "sync" if args.sync else "batch", "llm_stats": llm.stats,
                "answer_local_repairs": len(locally_repaired_indices),
                "answer_retries": len(retry_indices),
                "answer_second_retries": len(second_retry_indices),
                "answer_text_fallbacks": len(fallback_indices)}
    out.with_name(out.stem + "_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved {len(rows)} cited answers to {out}")


if __name__ == "__main__":
    main()
