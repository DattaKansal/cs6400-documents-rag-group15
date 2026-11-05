"""Evaluate generated answers with the official QASPER token-F1 contract."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data.qasper import load_raw
from src.eval.answers import evaluate_answers, references_from_raw
from src.io_utils import read_jsonl
from src.llm.parsing import strip_inline_citations
from src.paths import RESULTS, questions_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "tune", "val"], default="val")
    parser.add_argument("--partial", action="store_true",
                        help="score only predicted question IDs (for smoke tests)")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    qids = {q["question_id"] for q in read_jsonl(questions_path(args.split))}
    predictions = {}
    for row in read_jsonl(args.predictions):
        qid = row["question_id"]
        if qid in predictions:
            raise ValueError(f"duplicate prediction for {qid}")
        predictions[qid] = strip_inline_citations(row["predicted_answer"])
    if not set(predictions) <= qids:
        raise ValueError("predictions contain question IDs outside the requested split")
    evaluation_qids = set(predictions) if args.partial else qids
    result = evaluate_answers(references_from_raw(
        load_raw("train" if args.split == "tune" else args.split), evaluation_qids), predictions)
    result["partial"] = args.partial
    out = args.out or RESULTS / f"{args.predictions.stem}_answer_eval.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
