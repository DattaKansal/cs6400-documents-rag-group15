"""Estimate full-project LLM cost from real prompt sizes on the 20-question sample.

Input tokens come from the free count_tokens endpoint when a key is set, otherwise from a
chars/4 approximation (marked as approximate). Output tokens are assumptions (flags below).
"""
import argparse
import json
from statistics import mean

from src.io_utils import read_jsonl
from src.llm.client import DEFAULT_MODEL, PRICES, cost_usd
from src.llm.prompts import (ANSWER_SYSTEM, DECOMPOSE_SYSTEM, GAP_REVIEW_SYSTEM, answer_prompt,
                             decompose_prompt, gap_review_prompt)
from src.paths import DATA_SAMPLE, RESULTS

K = 5
# Planned calls for the full project: QASPER test (~1,450) + MuSiQue (1,000) questions.
N_QUESTIONS = 1450 + 1000
N_CONFIGS = 8


def sample_prompts():
    chunks = list(read_jsonl(DATA_SAMPLE / "qasper_val_sample_chunks.jsonl"))
    text = {c["chunk_id"]: c["text"] for c in chunks}
    by_paper = {}
    for c in chunks:
        by_paper.setdefault(c["paper_id"], []).append(c["chunk_id"])
    for q in read_jsonl(DATA_SAMPLE / "qasper_val_sample_questions.jsonl"):
        gold = min(q["evidence_sets"], key=len)[:K]
        ids = gold + [i for i in by_paper[q["paper_id"]] if i not in gold][:K - len(gold)]
        paragraphs = [text[i] for i in ids]
        yield {
            "answer": (ANSWER_SYSTEM, answer_prompt(q["question"], paragraphs)),
            "decompose": (DECOMPOSE_SYSTEM, decompose_prompt(q["question"])),
            "gap": (GAP_REVIEW_SYSTEM, gap_review_prompt(q["question"], paragraphs)),
            "judge": ("", f"Aspect: {q['question']}\n\nParagraph: {paragraphs[0]}\n\nDoes the paragraph cover the aspect? yes/no"),
        }


def counter(use_api: bool):
    if not use_api:
        return lambda system, user: (len(system) + len(user)) // 4
    import anthropic
    client = anthropic.Anthropic()

    def count(system, user):
        kwargs = {"system": system} if system else {}
        return client.messages.count_tokens(model=DEFAULT_MODEL, messages=[{"role": "user", "content": user}],
                                            **kwargs).input_tokens
    return count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", action="store_true", help="count tokens with the API (free; needs a key)")
    ap.add_argument("--answer-out", type=int, default=150, help="assumed output tokens per answer")
    ap.add_argument("--decompose-out", type=int, default=100)
    ap.add_argument("--gap-out", type=int, default=100)
    ap.add_argument("--judge-out", type=int, default=20)
    args = ap.parse_args()

    count = counter(args.api)
    sizes = {"answer": [], "decompose": [], "gap": [], "judge": []}
    for prompts in sample_prompts():
        for kind, (system, user) in prompts.items():
            sizes[kind].append(count(system, user))
    avg_in = {k: round(mean(v)) for k, v in sizes.items()}

    workloads = [  # (name, kind, calls, output tokens)
        ("answer generation", "answer", N_QUESTIONS * N_CONFIGS, args.answer_out),
        ("question decomposition", "decompose", N_QUESTIONS, args.decompose_out),
        ("gap review (one bounded step)", "gap", N_QUESTIONS, args.gap_out),
        ("aspect-coverage judge check", "judge", 3000, args.judge_out),
    ]
    rows = []
    for name, kind, calls, out in workloads:
        row = {"workload": name, "calls": calls, "avg_input_tokens": avg_in[kind], "output_tokens": out}
        for model in PRICES:
            row[model] = cost_usd(model, calls * avg_in[kind], calls * out)
        rows.append(row)

    source = "count_tokens API" if args.api else "chars/4 approximation"
    print(f"Input sizes from 20 sample questions ({source}), k={K}: {avg_in}")
    models = list(PRICES)
    print("| workload | calls | in/out tokens | " + " | ".join(models) + " |")
    print("|---|---|---|" + "---|" * len(models))
    for r in rows:
        costs = " | ".join(f"${r[m]:.2f}" for m in models)
        print(f"| {r['workload']} | {r['calls']:,} | {r['avg_input_tokens']}/{r['output_tokens']} | {costs} |")
    totals = {m: sum(r[m] for r in rows) for m in models}
    print("| **total** (standard / batch) | | | " +
          " | ".join(f"${t:.2f} / ${t / 2:.2f}" for t in totals.values()) + " |")
    print("Output tokens are assumptions; at effort=low any thinking adds to them.")

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "cost_estimate.json").write_text(json.dumps(
        {"input_token_source": source, "avg_input_tokens": avg_in, "workloads": rows, "totals_standard": totals},
        indent=2))


if __name__ == "__main__":
    main()
