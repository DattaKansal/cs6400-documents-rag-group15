"""Paired bootstrap mean differences, percentile CIs, and null-centered tests.

The sign is always candidate minus baseline. Resample aligned questions with
replacement. Optional paper clusters preserve within-paper dependence while
retaining the question-weighted mean. p-values use the centered bootstrap null,
NOT the fraction of uncentered confidence samples on the other side of zero.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def paired_bootstrap(baseline: Sequence[float], candidate: Sequence[float],
                     n_resamples: int = 1000, seed: int = 6400,
                     confidence: float = 0.95, clusters: Sequence[str] | None = None) -> dict:
    a, b = np.asarray(baseline, dtype=float), np.asarray(candidate, dtype=float)
    if a.ndim != 1 or a.shape != b.shape or not len(a):
        raise ValueError("paired inputs must be nonempty one-dimensional arrays of equal length")
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise ValueError("all scores must be finite")
    if n_resamples <= 0 or not 0 < confidence < 1:
        raise ValueError("positive resamples and confidence in (0, 1) required")
    differences = b - a
    delta = float(differences.mean())
    if clusters is None:
        sums, counts = differences, np.ones(len(differences), dtype=int)
    else:
        if len(clusters) != len(a):
            raise ValueError("one cluster label required per paired observation")
        groups: dict[str, list[float]] = {}
        for label, difference in zip(clusters, differences):
            groups.setdefault(label, []).append(float(difference))
        sums = np.array([sum(group) for group in groups.values()])
        counts = np.array([len(group) for group in groups.values()])
    rng = np.random.default_rng(seed)
    samples = np.empty(n_resamples)
    # Bound memory even for large experiments.
    for start in range(0, n_resamples, 128):
        stop = min(start + 128, n_resamples)
        indices = rng.integers(0, len(sums), size=(stop - start, len(sums)))
        samples[start:stop] = sums[indices].sum(axis=1) / counts[indices].sum(axis=1)
    alpha = (1 - confidence) / 2
    low, high = np.quantile(samples, [alpha, 1 - alpha])
    # Center each observation at the observed question-weighted mean under H0.
    # For clusters this is equivalent to resampling (sum - delta * count).
    null_samples = samples - delta
    extreme = np.count_nonzero(np.abs(null_samples) >= abs(delta) - 1e-12)
    p_value = float((extreme + 1) / (n_resamples + 1))
    return {"n": len(a), "n_units": len(sums), "baseline_mean": float(a.mean()),
            "candidate_mean": float(b.mean()), "delta": delta,
            "ci_low": float(low), "ci_high": float(high), "confidence": confidence,
            "p_value": p_value, "n_resamples": n_resamples, "seed": seed,
            "resampling_unit": "paper" if clusters is not None else "question"}


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Holm family-wise correction, returned in the original hypothesis order."""
    if any(not np.isfinite(p) or not 0 <= p <= 1 for p in p_values):
        raise ValueError("p-values must lie in [0, 1]")
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted = [0.0] * len(p_values)
    previous = 0.0
    for rank, i in enumerate(order):
        previous = max(previous, min(1.0, (len(p_values) - rank) * p_values[i]))
        adjusted[i] = previous
    return adjusted


def compare_results(results: dict[str, dict], questions: list[dict],
                    comparisons: Sequence[tuple[str, str]],
                    metrics: Sequence[str] = ("complete_recall@5", "recall@5", "mrr"),
                    n_resamples: int = 1000, seed: int = 6400, unit: str = "question") -> dict:
    """Compare (baseline, candidate) pairs using evaluator per-question scores.

    Fail on incomplete or mismatched evaluations; never silently intersect qids.
    Holm correction spans every comparison, metric, and nonempty subset reported.
    """
    if unit not in {"question", "paper"}:
        raise ValueError("unit must be question or paper")
    qids = {q["question_id"] for q in questions}
    if not qids or len(qids) != len(questions):
        raise ValueError("questions must be nonempty with unique ids")
    systems = {name for pair in comparisons for name in pair}
    for name in systems:
        result = results[name]
        if set(result.get("per_question", {})) != qids or result["n"]["missing_from_run"]:
            raise ValueError(f"{name}: incomplete or mismatched per-question evaluation")
    rows = []
    if any("hop_count" in q for q in questions):
        subsets = [("overall", questions)] + [
            (f"hop_{hop}", [q for q in questions if q.get("hop_count") == hop])
            for hop in sorted({q["hop_count"] for q in questions})
        ]
    else:
        subsets = [(subset, [q for q in questions if subset == "overall" or
                             q["is_multi"] == (subset == "multi")])
                   for subset in ("overall", "single", "multi")]
    for baseline, candidate in comparisons:
        for subset, selected in subsets:
            if not selected:
                continue
            labels = [q["paper_id"] for q in selected] if unit == "paper" else None
            for metric in metrics:
                a = [results[baseline]["per_question"][q["question_id"]][metric] for q in selected]
                b = [results[candidate]["per_question"][q["question_id"]][metric] for q in selected]
                stats = paired_bootstrap(a, b, n_resamples, seed, clusters=labels)
                rows.append({"baseline": baseline, "candidate": candidate, "subset": subset,
                             "metric": metric, **stats})
    for row, adjusted in zip(rows, holm_adjust([r["p_value"] for r in rows])):
        row["p_value_holm"] = adjusted
        row["significant_holm_0.05"] = adjusted < 0.05
    return {"method": "paired bootstrap; percentile CI; two-sided null-centered p-value with +1 correction",
            "difference_direction": "candidate minus baseline", "resampling_unit": unit,
            "holm_family_size": len(rows), "comparisons": rows}
