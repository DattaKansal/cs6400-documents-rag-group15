"""Usage: python -m scripts.evaluate --run runs/bm25_val.jsonl --split val"""
import argparse
import json
from pathlib import Path

from src.eval.metrics import evaluate, format_table
from src.paths import DATASETS, RESULTS, questions_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="val", choices=["train", "tune", "val", "test"])
    ap.add_argument("--dataset", default="qasper", choices=sorted(DATASETS))
    ap.add_argument("--out", help="defaults to results/<run name>.json")
    args = ap.parse_args()

    result = evaluate(args.run, questions_path(args.split, args.dataset), per_question=True)
    result["dataset"] = args.dataset
    out = Path(args.out) if args.out else RESULTS / f"{Path(args.run).stem}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))

    print(f"{args.run}  (n={result['n']})")
    print(format_table(result))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
