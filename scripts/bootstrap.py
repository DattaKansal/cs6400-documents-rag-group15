"""Compare hybrid vs each baseline and rerank vs hybrid on paired questions."""
import argparse
import json
from pathlib import Path

from src.eval.bootstrap import compare_results
from src.paths import RESULTS
from src.retrieval.base import load_questions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="val", choices=["val", "tune", "train", "test"])
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--resamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=6400)
    parser.add_argument("--unit", choices=["question", "paper"], default="question")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    results = {name: json.loads((args.results_dir / f"{name}_{args.split}.json").read_text())
               for name in ("bm25", "dense", "hybrid", "rerank")}
    result = compare_results(results, load_questions(args.split),
                             [("bm25", "hybrid"), ("dense", "hybrid"), ("hybrid", "rerank")],
                             n_resamples=args.resamples, seed=args.seed, unit=args.unit)
    suffix = "_paper" if args.unit == "paper" else ""
    out = args.out or args.results_dir / f"bootstrap_{args.split}{suffix}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print("| comparison | subset | metric | delta | 95% CI | p | p (Holm) |")
    print("|---|---|---|---|---|---|---|")
    for r in result["comparisons"]:
        print(f"| {r['candidate']} - {r['baseline']} | {r['subset']} | {r['metric']} | "
              f"{r['delta']:+.4f} | [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] | "
              f"{r['p_value']:.4f} | {r['p_value_holm']:.4f} |")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
