"""Score an answer file with QASPER's official evaluator and compare with our Answer F1.

Usage: python -m scripts.check_official_f1 --predictions results/answers_v2_rerank_val.jsonl --split val
Both evaluators see the same questions (our evaluation subset), so Answer F1 should match.
Also reports the official Evidence F1, which our retrieval metrics don't compute.
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from src.data.qasper import load_raw
from src.eval.answers import evaluate_answers, references_from_raw
from src.io_utils import read_jsonl, write_jsonl
from src.llm.parsing import strip_inline_citations
from src.paths import DATA_RAW, RESULTS, questions_path

EVALUATOR = DATA_RAW / "qasper_evaluator.py"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--tolerance", type=float, default=1e-6)
    args = parser.parse_args()
    if not EVALUATOR.exists():
        sys.exit(f"{EVALUATOR} not found; run `make data` to download the test release")

    qids = {q["question_id"] for q in read_jsonl(questions_path(args.split))}
    raw = load_raw(args.split)
    rows = [{"question_id": r["question_id"],
             "predicted_answer": strip_inline_citations(r["predicted_answer"]),
             "predicted_evidence": r["predicted_evidence"]}
            for r in read_jsonl(args.predictions) if r["question_id"] in qids]
    gold = {pid: {**paper, "qas": [qa for qa in paper["qas"] if qa["question_id"] in qids]}
            for pid, paper in raw.items()}

    with tempfile.TemporaryDirectory() as tmp:
        pred_path, gold_path = Path(tmp) / "pred.jsonl", Path(tmp) / "gold.json"
        write_jsonl(pred_path, rows)
        gold_path.write_text(json.dumps(gold))
        out = subprocess.run([sys.executable, "-I", str(EVALUATOR), "--predictions", str(pred_path),
                              "--gold", str(gold_path)], capture_output=True, text=True, check=True)
    official = json.loads(out.stdout)
    ours = evaluate_answers(references_from_raw(raw, qids),
                            {r["question_id"]: r["predicted_answer"] for r in rows})

    diff = abs(official["Answer F1"] - ours["answer_f1"])
    result = {"predictions": str(args.predictions), "split": args.split, "n_questions": len(qids),
              "official": official, "ours": ours, "answer_f1_abs_diff": diff,
              "match": diff <= args.tolerance}
    out_path = RESULTS / f"{args.predictions.stem}_official_check.json"
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"official Answer F1 {official['Answer F1']:.4f} | ours {ours['answer_f1']:.4f} | "
          f"diff {diff:.2e} | Evidence F1 {official['Evidence F1']:.4f} -> {out_path}")
    if not result["match"]:
        sys.exit("Answer F1 differs from the official evaluator")


if __name__ == "__main__":
    main()
