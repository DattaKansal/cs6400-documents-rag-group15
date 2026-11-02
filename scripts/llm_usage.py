"""Usage: python -m scripts.llm_usage [--cache cache/llm.sqlite]"""
import argparse

from src.llm.client import usage_summary
from src.paths import CACHE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=CACHE / "llm.sqlite")
    args = ap.parse_args()

    rows = usage_summary(args.cache)
    print("| tag | model | mode | calls | input tokens | output tokens | avg in/out per call | cost |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        avg = f"{r['input_tokens'] / r['calls']:.0f}/{r['output_tokens'] / r['calls']:.0f}"
        print(f"| {r['tag'] or '-'} | {r['model']} | {r['mode']} | {r['calls']:,} | {r['input_tokens']:,} | "
              f"{r['output_tokens']:,} | {avg} | ${r['cost_usd']:.4f} |")
    print(f"| **total** | | | {sum(r['calls'] for r in rows):,} | {sum(r['input_tokens'] for r in rows):,} | "
          f"{sum(r['output_tokens'] for r in rows):,} | | ${sum(r['cost_usd'] for r in rows):.4f} |")


if __name__ == "__main__":
    main()
