"""Run LLM aspect coverage over a complete split and compare it with reranking."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.eval.bootstrap import compare_results
from src.eval.metrics import evaluate
from src.eval.runs import load_run, save_run
from src.io_utils import read_jsonl
from src.llm.client import LLMClient, response_text
from src.llm.prompts import ASPECT_SELECTION_SYSTEM, aspect_selection_prompt
from src.paths import DATASETS, RESULTS, RUNS, artifact_stem, chunks_path, questions_path
from src.retrieval.base import load_questions
from src.selection.aspect import assemble_selection, parse_aspect_selection

LARGE_RUN_LIMIT = 200


def _prepared(dataset: str, split: str, source_run: Path, candidate_k: int, k: int):
    questions = load_questions(split, dataset)
    chunks = {row["chunk_id"]: row for row in read_jsonl(chunks_path(split, dataset))}
    baseline = load_run(source_run)
    requests, candidate_ids = [], []
    for question in questions:
        qid = question["question_id"]
        if qid not in baseline:
            raise ValueError(f"{source_run} is missing question {qid}")
        ids = baseline[qid][:candidate_k]
        if not ids:
            raise ValueError(f"{source_run} has no candidates for question {qid}")
        candidate_ids.append(ids)
        requests.append({"messages": aspect_selection_prompt(
            question["question"], [chunks[cid]["text"] for cid in ids], k
        ), "system": ASPECT_SELECTION_SYSTEM, "max_tokens": 768})
    return questions, chunks, requests, candidate_ids, baseline


def run_aspect_selection(*, split: str, dataset: str = "qasper", candidate_k: int = 10, k: int = 5,
                         source_run: Path | None = None, output_run: Path | None = None,
                         output_metrics: Path | None = None, sync: bool = False,
                         offline: bool = False, dry_run: bool = False,
                         allow_large_run: bool = False, tag: str = "aspect-selection") -> dict:
    if k <= 0 or candidate_k < k:
        raise ValueError("candidate_k must be at least k, and k must be positive")
    source_run = source_run or RUNS / f"{artifact_stem('rerank', split, dataset)}.jsonl"
    output_run = output_run or RUNS / f"{artifact_stem('aspect', split, dataset)}.jsonl"
    output_metrics = output_metrics or RESULTS / f"{artifact_stem('aspect', split, dataset)}.json"
    questions, chunks, requests, candidate_ids, baseline = _prepared(
        dataset, split, source_run, candidate_k, k
    )

    llm = LLMClient(offline=offline)
    built = [llm.build_request(**request) for request in requests]
    uncached = sum(llm._get(llm.cache_key(request)) is None for request in built)
    if dry_run:
        print(f"dataset={dataset} split={split} questions={len(questions)} candidate_k={candidate_k} k={k} "
              f"cached={len(requests) - uncached} uncached={uncached}; no requests sent")
        llm.db.close()
        return {"dry_run": True, "dataset": dataset, "split": split, "n_questions": len(questions),
                "candidate_k": candidate_k, "k": k, "cached": len(requests) - uncached,
                "uncached": uncached}
    if uncached > LARGE_RUN_LIMIT and not allow_large_run:
        llm.db.close()
        raise RuntimeError(
            f"{uncached} uncached requests exceed the {LARGE_RUN_LIMIT}-request safety limit. "
            "Coordinate with the team about the shared API budget, then rerun with --allow-large-run."
        )

    try:
        if sync:
            responses = [llm.complete(tag=tag, **request) for request in requests]
        else:
            responses = llm.complete_batch(requests, tag=tag)

        parsed: list[dict | None] = []
        retry_indices = []
        for index, response in enumerate(responses):
            try:
                parsed.append(parse_aspect_selection(
                    response_text(response), len(candidate_ids[index]), k
                ))
            except ValueError:
                parsed.append(None)
                retry_indices.append(index)

        if retry_indices:
            retry_requests = [{**requests[index], "max_tokens": 1536} for index in retry_indices]
            if sync:
                retry_responses = [llm.complete(tag=f"{tag}-retry", **request)
                                   for request in retry_requests]
            else:
                retry_responses = llm.complete_batch(retry_requests, tag=f"{tag}-retry")
            for index, response in zip(retry_indices, retry_responses, strict=True):
                try:
                    parsed[index] = parse_aspect_selection(
                        response_text(response), len(candidate_ids[index]), k
                    )
                except ValueError:
                    parsed[index] = {"aspects": [], "selected": [], "fallback": True}

        rows, details = [], []
        for question, ids, selection in zip(questions, candidate_ids, parsed, strict=True):
            assert selection is not None
            chosen = assemble_selection(selection["selected"], ids, k)
            rows.append({"question_id": question["question_id"], "ranked": chosen,
                         "scores": [float(k - i) for i in range(len(chosen))]})
            details.append({"question_id": question["question_id"], **selection,
                            "selected_chunk_ids": chosen})

        save_run(output_run, rows)
        evaluated = evaluate(output_run, questions_path(split, dataset), per_question=True)
        payload = {"system": "aspect", "dataset": dataset, "split": split,
                   "design": {"candidate_k": candidate_k, "final_k": k,
                              "source_run": str(source_run), "mode": "sync" if sync else "batch"},
                   "n_questions": len(questions), "metrics": evaluated,
                   "retry_questions": len(retry_indices),
                   "fallback_questions": sum(bool(row.get("fallback")) for row in parsed),
                   "llm_stats": llm.stats, "questions": details}
        rerank_path = RESULTS / f"{artifact_stem('rerank', split, dataset)}.json"
        if split != "tune" and rerank_path.exists():
            rerank_metrics = json.loads(rerank_path.read_text())
            payload["paired_bootstrap_vs_rerank"] = compare_results(
                {"rerank": rerank_metrics, "aspect": evaluated}, questions,
                [("rerank", "aspect")], n_resamples=1000, seed=6400
            )
        output_metrics.parent.mkdir(parents=True, exist_ok=True)
        output_metrics.write_text(json.dumps(payload, indent=2) + "\n")
        metadata = {key: payload[key] for key in
                    ("system", "dataset", "split", "design", "n_questions", "retry_questions",
                     "fallback_questions", "llm_stats")}
        output_metrics.with_name(output_metrics.stem + "_metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n"
        )
        print(f"Saved {len(rows)} aspect selections to {output_run}; metrics -> {output_metrics}")
        return payload
    finally:
        llm.db.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["tune", "val", "test"], default="val")
    parser.add_argument("--dataset", default="qasper", choices=sorted(DATASETS))
    parser.add_argument("--candidate-k", type=int, default=10)
    parser.add_argument("-k", type=int, default=5, help="final evidence budget")
    parser.add_argument("--run", type=Path, help="source ranking; defaults to rerank_<split>")
    parser.add_argument("--out-run", type=Path)
    parser.add_argument("--out-metrics", type=Path)
    parser.add_argument("--sync", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="count cache misses without calling the API")
    parser.add_argument("--allow-large-run", action="store_true",
                        help="after team budget approval, allow more than 200 uncached API requests")
    parser.add_argument("--tag", help="usage tag; defaults to a dataset-specific name")
    args = parser.parse_args()
    if args.dataset == "musique" and args.split not in {"tune", "val"}:
        parser.error("MuSiQue supports tune and val splits")
    tag = args.tag or ("aspect-selection" if args.dataset == "qasper"
                       else f"{args.dataset}-aspect-selection")
    run_aspect_selection(split=args.split, dataset=args.dataset,
                         candidate_k=args.candidate_k, k=args.k,
                         source_run=args.run, output_run=args.out_run,
                         output_metrics=args.out_metrics, sync=args.sync,
                         offline=args.offline, dry_run=args.dry_run,
                         allow_large_run=args.allow_large_run, tag=tag)


if __name__ == "__main__":
    main()
