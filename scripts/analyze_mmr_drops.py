"""Analyze gold evidence entering and leaving the top five after MMR."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.eval.runs import load_run
from src.io_utils import read_jsonl
from src.paths import RESULTS, RUNS, chunks_path, questions_path


def analyze(questions: list[dict], chunks: dict[str, dict], baseline: dict[str, list[str]],
            mmr: dict[str, list[str]], k: int = 5) -> dict:
    qids = {q["question_id"] for q in questions}
    if set(baseline) != qids or set(mmr) != qids:
        raise ValueError("both runs must exactly cover the question set")
    rows = []
    for q in questions:
        qid = q["question_id"]
        gold = set().union(*map(set, q["evidence_sets"]))
        before, after = baseline[qid][:k], mmr[qid][:k]
        lost = [cid for cid in before if cid in gold and cid not in after]
        gained = [cid for cid in after if cid in gold and cid not in before]
        rows.append({
            "question_id": qid, "question": q["question"], "paper_id": q["paper_id"],
            "is_multi": q["is_multi"], "gold_union": sorted(gold),
            "rerank_top5": before, "mmr_top5": after, "gold_dropped": lost, "gold_gained": gained,
        })
    summary = {}
    for name, subset in {
        "overall": rows, "single": [r for r in rows if not r["is_multi"]],
        "multi": [r for r in rows if r["is_multi"]],
    }.items():
        summary[name] = {
            "questions": len(subset),
            "questions_with_gold_dropped": sum(bool(r["gold_dropped"]) for r in subset),
            "questions_with_gold_gained": sum(bool(r["gold_gained"]) for r in subset),
            "gold_paragraphs_dropped": sum(len(r["gold_dropped"]) for r in subset),
            "gold_paragraphs_gained": sum(len(r["gold_gained"]) for r in subset),
        }
    harmed = sorted(rows, key=lambda r: (len(r["gold_dropped"]) - len(r["gold_gained"]),
                                         len(r["gold_dropped"])), reverse=True)
    examples = []
    for row in [r for r in harmed if r["gold_dropped"]][:3]:
        examples.append({**row, "dropped_text": [chunks[cid]["text"] for cid in row["gold_dropped"]],
                         "gained_text": [chunks[cid]["text"] for cid in row["gold_gained"]]})
    return {"k": k, "gold_definition": "union of all annotator evidence sets",
            "summary": summary, "examples": examples, "per_question": rows}


def markdown(result: dict) -> str:
    lines = ["# MMR gold-drop analysis", "",
             "Gold is the union of all annotator evidence sets; comparisons use the top 5.", "",
             "| subset | n | questions dropped | questions gained | paragraphs dropped | paragraphs gained |",
             "|---|---:|---:|---:|---:|---:|"]
    for name, row in result["summary"].items():
        lines.append(f"| {name} | {row['questions']} | {row['questions_with_gold_dropped']} | "
                     f"{row['questions_with_gold_gained']} | {row['gold_paragraphs_dropped']} | "
                     f"{row['gold_paragraphs_gained']} |")
    lines += ["", "## Three drop examples", ""]
    for index, row in enumerate(result["examples"], 1):
        lines += [f"### {index}. {row['question_id']}", "", row["question"], "",
                  f"Dropped gold IDs: {', '.join(row['gold_dropped'])}", ""]
        for text in row["dropped_text"]:
            lines.append(f"> {text[:800]}")
            lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["val", "tune"], default="val")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--mmr", type=Path)
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    baseline = args.baseline or RUNS / f"rerank_{args.split}.jsonl"
    mmr_path = args.mmr or RUNS / f"mmr_{args.split}.jsonl"
    questions = list(read_jsonl(questions_path(args.split)))
    chunks = {row["chunk_id"]: row for row in read_jsonl(chunks_path(args.split))}
    result = analyze(questions, chunks, load_run(baseline), load_run(mmr_path), args.k)
    out = args.out or RESULTS / f"mmr_drop_analysis_{args.split}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    md = out.with_suffix(".md")
    md.write_text(markdown(result) + "\n")
    print(markdown(result))
    print(f"-> {out}, {md}")


if __name__ == "__main__":
    main()
