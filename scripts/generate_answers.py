"""Generate cached, cited answers from a standard evidence run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.eval.runs import load_run
from src.io_utils import read_jsonl, write_jsonl
from src.llm.client import (
    LLMClient,
    estimate_cost_upper_bound,
    request_limit_error,
    response_text,
)
from src.llm.parsing import parse_cited_answer, recover_cited_answer_text
from src.llm.prompts import ANSWER_SYSTEM, answer_prompt
from src.paths import DATASETS, RESULTS, RUNS, artifact_stem, chunks_path, questions_path


def _is_parseable_answer(response: dict, evidence_count: int) -> bool:
    text = response_text(response)
    try:
        parse_cited_answer(text, evidence_count)
    except ValueError:
        try:
            parse_cited_answer(text, evidence_count, repair_inline=True)
        except ValueError:
            return False
    return True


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
    parser.add_argument("--max-cost-usd", type=float, help="stop before requests exceed this spend cap")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.dataset == "musique" and args.split not in {"tune", "val"}:
        parser.error("MuSiQue supports tune and val splits")
    if args.k <= 0 or (args.limit is not None and args.limit <= 0):
        parser.error("k and limit must be positive")
    if args.max_cost_usd is not None and args.max_cost_usd <= 0:
        parser.error("max-cost-usd must be positive")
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
    uncached_requests = []
    retry_candidate_indices = []
    for index, (request, built, ids) in enumerate(
        zip(requests, built_requests, evidence, strict=True)
    ):
        cached = llm._get(llm.cache_key(built))
        if cached is None:
            uncached_requests.append(request)
            retry_candidate_indices.append(index)
        elif not _is_parseable_answer(cached, len(ids)):
            retry_candidate_indices.append(index)
    retry_requests = [
        {**requests[index], "max_tokens": 2048} for index in retry_candidate_indices
    ]
    uncached_retry_requests = [
        request for request in retry_requests
        if llm._get(llm.cache_key(llm.build_request(**request))) is None
    ]
    second_retry_candidate_indices = []
    for index, request in zip(retry_candidate_indices, retry_requests, strict=True):
        cached = llm._get(llm.cache_key(llm.build_request(**request)))
        if cached is None or not _is_parseable_answer(cached, len(evidence[index])):
            second_retry_candidate_indices.append(index)
    second_retry_requests = [
        {**requests[index], "max_tokens": 4096} for index in second_retry_candidate_indices
    ]
    uncached_second_retry_requests = [
        request for request in second_retry_requests
        if llm._get(llm.cache_key(llm.build_request(**request))) is None
    ]
    uncached = len(uncached_requests)
    worst_case_cost = sum(estimate_cost_upper_bound(requests, batch=not args.sync) for requests in (
        uncached_requests, uncached_retry_requests, uncached_second_retry_requests
    ))
    if args.dry_run:
        print(f"split={args.split} questions={len(requests)} source={run_path} "
              f"cached={len(requests) - uncached} uncached={uncached} "
              f"worst_case_cost<=${worst_case_cost:.4f}; no requests sent")
        llm.db.close()
        return
    limit_error = request_limit_error(
        [uncached_requests, uncached_retry_requests, uncached_second_retry_requests],
        limit=200,
        allow_large_run=args.allow_large_run,
        request_type="answer-generation",
    )
    if limit_error:
        llm.db.close()
        raise RuntimeError(limit_error)
    if args.max_cost_usd is not None and worst_case_cost > args.max_cost_usd:
        llm.db.close()
        raise RuntimeError(
            f"worst-case answer-generation spend ${worst_case_cost:.4f} exceeds the "
            f"${args.max_cost_usd:.2f} cap; no requests sent"
        )
    responses = llm.complete_many(requests, sync=args.sync, tag=usage_tag)
    if args.max_cost_usd is not None and llm.stats["cost_usd"] > args.max_cost_usd:
        raise RuntimeError(f"answer-generation spend ${llm.stats['cost_usd']:.4f} exceeded the cap")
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
        uncached_retry_requests = [
            request for request in retry_requests
            if llm._get(llm.cache_key(llm.build_request(**request))) is None
        ]
        retry_cost_bound = estimate_cost_upper_bound(
            uncached_retry_requests, batch=not args.sync
        )
        if (args.max_cost_usd is not None
                and llm.stats["cost_usd"] + retry_cost_bound > args.max_cost_usd):
            raise RuntimeError(
                f"answer-generation retries could exceed the ${args.max_cost_usd:.2f} cap; "
                "retry requests were not sent"
            )
        retry_responses = llm.complete_many(
            retry_requests, sync=args.sync, tag=f"{usage_tag}-retry"
        )
        if args.max_cost_usd is not None and llm.stats["cost_usd"] > args.max_cost_usd:
            raise RuntimeError(f"answer-generation spend ${llm.stats['cost_usd']:.4f} exceeded the cap")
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
            uncached_second_retry_requests = [
                request for request in second_retry_requests
                if llm._get(llm.cache_key(llm.build_request(**request))) is None
            ]
            second_retry_cost_bound = estimate_cost_upper_bound(
                uncached_second_retry_requests, batch=not args.sync
            )
            if (args.max_cost_usd is not None
                    and llm.stats["cost_usd"] + second_retry_cost_bound > args.max_cost_usd):
                raise RuntimeError(
                    f"second answer retries could exceed the ${args.max_cost_usd:.2f} cap; "
                    "retry requests were not sent"
                )
            second_retry_responses = llm.complete_many(
                second_retry_requests, sync=args.sync, tag=f"{usage_tag}-retry2"
            )
            if args.max_cost_usd is not None and llm.stats["cost_usd"] > args.max_cost_usd:
                raise RuntimeError(f"answer-generation spend ${llm.stats['cost_usd']:.4f} exceeded the cap")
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
