"""Summarize MuSiQue retrieval by hop and candidate-pool coverage."""
from __future__ import annotations

import json

from src.eval.runs import load_run
from src.io_utils import read_jsonl
from src.paths import RESULTS, RUNS, artifact_stem, questions_path
from src.selection.io import load_score_export

SYSTEMS = ("bm25", "dense", "hybrid", "rerank", "mmr", "aspect")


def main():
    questions = list(read_jsonl(questions_path("val", "musique")))
    rows = {}
    for system in SYSTEMS:
        path = RESULTS / f"{artifact_stem(system, 'val', 'musique')}.json"
        if not path.exists():
            continue
        result = json.loads(path.read_text())
        result = result.get("metrics", result)
        rows[system] = {
            "overall": result["overall"],
            "by_hop": result.get("by_hop", {}),
        }

    payload = {"dataset": "musique", "split": "val", "n_questions": len(questions),
               "systems": rows}
    scores_path = RUNS / f"{artifact_stem('rerank_scores', 'val', 'musique')}.jsonl"
    if scores_path.exists():
        pools = load_score_export(scores_path)
        complete = recall = 0.0
        by_hop = {}
        for question in questions:
            gold = set(question["evidence_sets"][0])
            pool = set(pools[question["question_id"]])
            found = len(gold & pool)
            complete += found == len(gold)
            recall += found / len(gold)
            stats = by_hop.setdefault(str(question["hop_count"]), [0, 0.0, 0.0])
            stats[0] += 1
            stats[1] += found == len(gold)
            stats[2] += found / len(gold)
        payload["candidate_pool_ceiling"] = {
            "complete_recall": complete / len(questions), "recall": recall / len(questions),
            "by_hop": {hop: {"n": values[0], "complete_recall": values[1] / values[0],
                              "recall": values[2] / values[0]}
                       for hop, values in by_hop.items()},
        }

    rerank_path = RUNS / f"{artifact_stem('rerank', 'val', 'musique')}.jsonl"
    aspect_path = RUNS / f"{artifact_stem('aspect', 'val', 'musique')}.jsonl"
    if rerank_path.exists() and aspect_path.exists():
        rerank, aspect = load_run(rerank_path), load_run(aspect_path)
        gains = losses = 0
        for question in questions:
            gold = set(question["evidence_sets"][0])
            base = len(gold & set(rerank[question["question_id"]][:5]))
            selected = len(gold & set(aspect[question["question_id"]][:5]))
            gains += selected > base
            losses += selected < base
        payload["aspect_vs_rerank"] = {"questions_with_more_gold": gains,
                                        "questions_with_less_gold": losses}

    out = RESULTS / "musique_analysis_val.json"
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print("| system | CR@5 | R@5 | Hit@5 | MRR |")
    print("|---|---:|---:|---:|---:|")
    for system, result in rows.items():
        overall = result["overall"]
        print(f"| {system} | {overall['complete_recall@5']:.3f} | "
              f"{overall['recall@5']:.3f} | {overall['hit@5']:.3f} | {overall['mrr']:.3f} |")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
