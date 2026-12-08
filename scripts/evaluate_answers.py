"""Evaluate generated answers with the official QASPER token-F1 contract."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data.qasper import load_raw
from src.eval.answers import evaluate_answers, references_from_raw
from src.eval.musique_answers import evaluate_musique_answers
from src.io_utils import read_jsonl
from src.llm.parsing import strip_inline_citations
from src.paths import DATASETS, RESULTS, questions_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, nargs="+", required=True,
                        help="one or more answer JSONL files; multiple files produce a per-system report")
    parser.add_argument("--split", choices=["train", "tune", "val", "test"], default="val")
    parser.add_argument("--dataset", default="qasper", choices=sorted(DATASETS))
    parser.add_argument("--partial", action="store_true",
                        help="score only predicted question IDs (for smoke tests)")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.dataset == "musique" and args.split not in {"tune", "val"}:
        parser.error("MuSiQue supports tune and val splits")
    questions = list(read_jsonl(questions_path(args.split, args.dataset)))
    qids = {q["question_id"] for q in questions}
    raw = load_raw("train" if args.split == "tune" else args.split) if args.dataset == "qasper" else None
    results = {}
    for path in args.predictions:
        predictions = {}
        for row in read_jsonl(path):
            qid = row["question_id"]
            if qid in predictions:
                raise ValueError(f"{path}: duplicate prediction for {qid}")
            predictions[qid] = strip_inline_citations(row["predicted_answer"])
        if not set(predictions) <= qids:
            raise ValueError(f"{path}: predictions contain question IDs outside the requested split")
        evaluation_qids = set(predictions) if args.partial else qids
        if args.dataset == "qasper":
            result = evaluate_answers(references_from_raw(raw, evaluation_qids), predictions)
        else:
            selected = [q for q in questions if q["question_id"] in evaluation_qids]
            result = evaluate_musique_answers(selected, predictions)
        result["partial"] = args.partial
        results[path.stem] = result
    multi = len(results) > 1
    payload = ({"dataset": args.dataset, "split": args.split, "systems": results}
               if multi else next(iter(results.values())))
    if multi:
        name = (f"answer_eval_{args.split}.json" if args.dataset == "qasper"
                else f"answer_eval_{args.dataset}_{args.split}.json")
        out = args.out or RESULTS / name
    else:
        out = args.out or RESULTS / f"{args.predictions[0].stem}_answer_eval.json"
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
