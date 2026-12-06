"""Retrieval metrics, max over annotator evidence sets (official QASPER convention).

  complete_recall@k  all gold chunks in the top k
  recall@k           |top k ∩ gold| / |gold|
  precision@k        |top k ∩ gold| / k   (always k, even for papers with < k chunks)
  hit@k              any gold chunk in the top k
  mrr                1 / rank of the first gold chunk
"""
from __future__ import annotations

from pathlib import Path

from src.eval.runs import load_run
from src.io_utils import read_jsonl

KS = (1, 3, 5, 10)
METRICS = ("complete_recall", "recall", "precision", "hit")


def score_question(ranked: list[str], evidence_sets: list[list[str]], ks=KS) -> dict[str, float]:
    scores: dict[str, float] = {}
    for k in ks:
        top = set(ranked[:k])
        per_set = []
        for gold in evidence_sets:
            found = len(top & set(gold))
            per_set.append({
                "complete_recall": float(found == len(gold)),
                "recall": found / len(gold),
                "precision": found / k,
                "hit": float(found > 0),
            })
        for m in METRICS:
            scores[f"{m}@{k}"] = max(s[m] for s in per_set)

    rr = 0.0
    for gold in evidence_sets:
        g = set(gold)
        rank = next((i for i, cid in enumerate(ranked, 1) if cid in g), None)
        if rank:
            rr = max(rr, 1 / rank)
    scores["mrr"] = rr
    return scores


def _mean(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    return {key: sum(r[key] for r in rows) / len(rows) for key in rows[0]}


def evaluate(run_path: str | Path, questions_path: str | Path, ks=KS, per_question: bool = False) -> dict:
    run = load_run(run_path)
    questions = list(read_jsonl(questions_path))
    rows, missing = {}, 0
    for q in questions:
        ranked = run.get(q["question_id"])
        if ranked is None:
            missing += 1
            ranked = []
        rows[q["question_id"]] = score_question(ranked, q["evidence_sets"], ks)

    single = [rows[q["question_id"]] for q in questions if not q["is_multi"]]
    multi = [rows[q["question_id"]] for q in questions if q["is_multi"]]
    result = {
        "run": str(run_path),
        "questions": str(questions_path),
        "n": {"overall": len(questions), "single": len(single), "multi": len(multi), "missing_from_run": missing},
        "overall": _mean(list(rows.values())),
        "single": _mean(single),
        "multi": _mean(multi),
    }
    hop_values = sorted({q["hop_count"] for q in questions if "hop_count" in q})
    if hop_values:
        result["by_hop"] = {}
        for hop in hop_values:
            selected = [rows[q["question_id"]] for q in questions if q.get("hop_count") == hop]
            result["by_hop"][str(hop)] = _mean(selected)
            result["n"][f"hop_{hop}"] = len(selected)
    if per_question:
        result["per_question"] = rows
    return result


def format_table(result: dict, ks=KS, subsets=("overall", "single", "multi")) -> str:
    """Markdown table: one row per subset, columns = metric@k + MRR."""
    cols = [f"{m}@{k}" for m in METRICS for k in ks] + ["mrr"]
    lines = ["| subset | n | " + " | ".join(cols) + " |",
             "|---|---|" + "---|" * len(cols)]
    for s in subsets:
        if result[s]:
            vals = " | ".join(f"{result[s][c]:.3f}" for c in cols)
            lines.append(f"| {s} | {result['n'][s]} | {vals} |")
    return "\n".join(lines)
