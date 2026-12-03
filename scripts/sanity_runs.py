"""Oracle (gold first) and random runs: upper and lower bounds for the metrics."""
import argparse
import random

from src.eval.runs import save_run
from src.paths import RUNS
from src.retrieval.base import load_chunks_by_paper, load_questions

SEED = 6400


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["train", "tune", "val", "test"])
    args = ap.parse_args()

    chunks = load_chunks_by_paper(args.split)
    questions = load_questions(args.split)
    rng = random.Random(SEED)

    oracle, rand = [], []
    for q in questions:
        ids = [c["chunk_id"] for c in chunks[q["paper_id"]]]
        gold = min(q["evidence_sets"], key=len)
        ranked = gold + [i for i in ids if i not in set(gold)]
        oracle.append({"question_id": q["question_id"], "ranked": ranked,
                       "scores": [float(-r) for r in range(len(ranked))]})
        shuffled = ids[:]
        rng.shuffle(shuffled)
        rand.append({"question_id": q["question_id"], "ranked": shuffled,
                     "scores": [float(-r) for r in range(len(shuffled))]})

    save_run(RUNS / f"oracle_{args.split}.jsonl", oracle)
    save_run(RUNS / f"random_{args.split}.jsonl", rand)
    print(f"wrote runs/oracle_{args.split}.jsonl and runs/random_{args.split}.jsonl ({len(questions)} questions)")


if __name__ == "__main__":
    main()
