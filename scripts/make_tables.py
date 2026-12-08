"""Build Overleaf-ready ablation tables and vector/raster Recall@k plots."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.eval.metrics import KS
from src.paths import RESULTS

LABELS = {
    "bm25": "BM25",
    "dense": "Dense (MiniLM)",
    "hybrid": "Hybrid (RRF)",
    "rerank": "RRF + BGE",
    "mmr": "MMR",
    "aspect": "Aspect selection",
    "gap_fill": "Gap-fill",
}
COLUMNS = [("complete_recall@5", "CR@5"), ("complete_recall@10", "CR@10"),
           ("recall@5", "R@5"), ("recall@10", "R@10"),
           ("precision@5", "P@5"), ("hit@5", "Hit@5"), ("mrr", "MRR")]


def load_results(results_dir: Path, systems: list[str], split: str) -> dict[str, dict]:
    results = {s: json.loads((results_dir / f"{s}_{split}.json").read_text()) for s in systems}
    results = {system: result.get("metrics", result) for system, result in results.items()}
    first = results[systems[0]]
    for system, result in results.items():
        if (result["n"] != first["n"] or result["n"]["missing_from_run"] or
                set(result["per_question"]) != set(first["per_question"])):
            raise ValueError(f"{system}: results must cover the same complete question set")
    return results


def make_latex_table(results: dict[str, dict], split: str = "val") -> str:
    lines = [r"\begin{table*}[t]", r"\centering", r"\small",
             r"\begin{tabular}{llr" + "r" * len(COLUMNS) + "}", r"\hline",
             "Subset & System & $n$ & " + " & ".join(label for _, label in COLUMNS) + r" \\", r"\hline"]
    for subset in ("overall", "single", "multi"):
        for system, result in results.items():
            if not result[subset]:
                continue
            cells = []
            for key, _ in COLUMNS:
                value = result[subset][key]
                best = max(r[subset][key] for r in results.values())
                cell = f"{value:.3f}"
                cells.append(r"\textbf{" + cell + "}" if abs(value - best) < 1e-12 else cell)
            lines.append(f"{subset.capitalize()} & {LABELS.get(system, system)} & {result['n'][subset]} & "
                         + " & ".join(cells) + r" \\")
        lines.append(r"\hline")
    lines += [r"\end{tabular}",
              r"\caption{QASPER " + split + r" retrieval ablation. CR: complete evidence recall; R: evidence recall. "
              r"All systems use identical chunks and evidence budgets. Best scores within each subset are bold.}",
              r"\label{tab:retrieval-" + split + "}", r"\end{table*}"]
    return "\n".join(lines) + "\n"


def make_markdown_table(results: dict[str, dict]) -> str:
    lines = ["| subset | system | n | " + " | ".join(label for _, label in COLUMNS) + " |",
             "|---|---|---|" + "---|" * len(COLUMNS)]
    for subset in ("overall", "single", "multi"):
        for system, r in results.items():
            if r[subset]:
                lines.append(f"| {subset} | {LABELS.get(system, system)} | {r['n'][subset]} | " +
                             " | ".join(f"{r[subset][key]:.3f}" for key, _ in COLUMNS) + " |")
    return "\n".join(lines) + "\n"


def make_bootstrap_table(result: dict) -> str:
    first = result["comparisons"][0]
    lines = [r"\begin{table*}[t]", r"\centering\small", r"\begin{tabular}{lllrrr}", r"\hline",
             r"Comparison & Subset & Metric & $\Delta$ & 95\% CI & $p_{\mathrm{Holm}}$ \\", r"\hline"]
    for r in result["comparisons"]:
        metric = r["metric"].replace("complete_recall", "CR").replace("recall", "R").replace("mrr", "MRR")
        label = LABELS[r["candidate"]] + " - " + LABELS[r["baseline"]]
        lines.append(f"{label} & {r['subset']} & {metric} & {r['delta']:+.3f} & "
                     f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] & {r['p_value_holm']:.3f}" + r" \\")
    lines += [r"\hline", r"\end{tabular}",
              r"\caption{Paired bootstrap (" + f"{first['n_resamples']:,} resamples, seed {first['seed']}; "
              + result["resampling_unit"] + r" units). "
              r"Differences are candidate minus baseline. Percentile intervals are unadjusted; "
              r"two-sided null-centered $p$-values use Holm correction over all "
              + str(result["holm_family_size"]) + r" hypotheses.}",
              r"\label{tab:retrieval-bootstrap}", r"\end{table*}"]
    return "\n".join(lines) + "\n"


def make_plots(results: dict[str, dict], out_dir: Path, split: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "ps.fonttype": 42})
    for metric, title in [("recall", "Evidence Recall@k"), ("complete_recall", "Complete Evidence Recall@k")]:
        fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharex=True, sharey=True, layout="constrained")
        for axis, subset in zip(axes, ("overall", "single", "multi")):
            for system, r in results.items():
                if r[subset]:
                    axis.plot(KS, [r[subset][f"{metric}@{k}"] for k in KS], marker="o",
                              markersize=4, label=LABELS.get(system, system))
            n = next(iter(results.values()))["n"][subset]
            axis.set_title(f"{subset.capitalize()} (n={n})")
            axis.set_xlabel("Evidence budget k")
            axis.set_xticks(KS)
            axis.set_ylim(0, 1)
            axis.grid(alpha=0.25)
        axes[0].set_ylabel(title)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=len(results), frameon=False)
        for ext in ("pdf", "png"):
            fig.savefig(out_dir / f"{metric}_at_k_{split}.{ext}", dpi=180,
                        metadata={"CreationDate": None} if ext == "pdf" else None)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="val", choices=["val", "tune", "train", "test"])
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--systems", nargs="+", choices=list(LABELS))
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args()
    systems = args.systems or [
        name for name in LABELS if (args.results_dir / f"{name}_{args.split}.json").exists()
    ]
    if not systems:
        parser.error(f"no retrieval results found for split {args.split}")
    results = load_results(args.results_dir, systems, args.split)
    out = args.out_dir or args.results_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / f"retrieval_{args.split}.tex").write_text(make_latex_table(results, args.split))
    (out / f"retrieval_{args.split}.md").write_text(make_markdown_table(results))
    bootstrap = args.results_dir / f"bootstrap_{args.split}.json"
    if bootstrap.exists():
        (out / f"bootstrap_{args.split}.tex").write_text(make_bootstrap_table(json.loads(bootstrap.read_text())))
    make_plots(results, out, args.split)
    print(f"Wrote LaTeX/Markdown tables and PDF/PNG Recall@k plots to {out}")


if __name__ == "__main__":
    main()
