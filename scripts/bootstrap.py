"""Compare hybrid vs each baseline and rerank vs hybrid on paired questions."""
import argparse
import json
from pathlib import Path

from src.eval.bootstrap import compare_results
from src.paths import DATASETS, RESULTS, artifact_stem
from src.retrieval.base import load_questions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="val", choices=["val", "tune", "train", "test"])
    parser.add_argument("--dataset", default="qasper", choices=sorted(DATASETS))
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--resamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=6400)
    parser.add_argument("--unit", choices=["question", "paper"], default="question")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    names = ["bm25", "dense", "hybrid", "rerank"]
    aspect_path = args.results_dir / f"{artifact_stem('aspect', args.split, args.dataset)}.json"
    if aspect_path.exists():
        names.append("aspect")
    gap_fill_path = args.results_dir / f"{artifact_stem('gap_fill', args.split, args.dataset)}.json"
    if gap_fill_path.exists():
        names.append("gap_fill")
    results = {name: json.loads(
        (args.results_dir / f"{artifact_stem(name, args.split, args.dataset)}.json").read_text()
    ) for name in names}
    comparisons = [("bm25", "hybrid"), ("dense", "hybrid"), ("hybrid", "rerank")]
    if "aspect" in results:
        # Aspect result files wrap the standard evaluator payload under metrics.
        results["aspect"] = results["aspect"].get("metrics", results["aspect"])
        comparisons.append(("rerank", "aspect"))
    if "gap_fill" in results:
        comparisons.append(("rerank", "gap_fill"))
    result = compare_results(results, load_questions(args.split, args.dataset), comparisons,
                             n_resamples=args.resamples, seed=args.seed, unit=args.unit)
    suffix = "_paper" if args.unit == "paper" else ""
    out_stem = artifact_stem("bootstrap", args.split, args.dataset)
    out = args.out or args.results_dir / f"{out_stem}{suffix}.json"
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
