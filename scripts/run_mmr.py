"""Reorder the full BGE candidate union with greedy MMR."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from src.eval.runs import save_run
from src.paths import DATASETS, INDEXES, RESULTS, ROOT, RUNS, artifact_stem
from src.retrieval.base import load_questions
from src.selection.io import load_embeddings, load_score_export
from src.selection.mmr import mmr_select

# Selected by scripts.tune_mmr on the 300-question tune split.
DEFAULT_LAMBDA = 1.0


def make_mmr_rows(questions: list[dict], score_rows: dict[str, dict[str, float]],
                  embeddings, lambda_: float, k: int, normalization: str) -> list[dict]:
    qids = {q["question_id"] for q in questions}
    if len(qids) != len(questions) or set(score_rows) != qids:
        raise ValueError("score export and questions must have identical unique question IDs")
    rows = []
    for question in questions:
        qid = question["question_id"]
        scores = score_rows[qid]
        # JSON preserves Stage 3's fused candidate order, which is our stable tie breaker.
        ranked, mmr_scores = mmr_select(list(scores), scores, embeddings, k, lambda_, normalization)
        rows.append({"question_id": qid, "ranked": ranked, "scores": mmr_scores})
    return rows


def display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["train", "tune", "val", "test"], default="val")
    parser.add_argument("--dataset", default="qasper", choices=sorted(DATASETS))
    parser.add_argument("--scores", type=Path)
    parser.add_argument("--embeddings", type=Path)
    parser.add_argument("--lambda", dest="lambda_", type=float, default=DEFAULT_LAMBDA)
    parser.add_argument("--normalization", choices=["minmax", "rank"], default="minmax")
    parser.add_argument("-k", type=int, default=50, help="maximum output ranking length")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.dataset == "musique" and args.split not in {"tune", "val"}:
        parser.error("MuSiQue supports tune and val splits")
    if args.k <= 0:
        parser.error("-k must be positive")
    started = time.perf_counter()
    score_path = args.scores or RUNS / f"{artifact_stem('rerank_scores', args.split, args.dataset)}.jsonl"
    # Match DenseRetriever.from_split's cache naming.  The tune index contains
    # train chunks but is intentionally named dense_tune.npz by Stage 2.
    embedding_suffix = args.split if args.dataset == "qasper" else f"{args.dataset}_{args.split}"
    embedding_path = args.embeddings or INDEXES / f"dense_{embedding_suffix}.npz"
    out = args.out or RUNS / f"{artifact_stem('mmr', args.split, args.dataset)}.jsonl"
    questions = load_questions(args.split, args.dataset)
    rows = make_mmr_rows(questions, load_score_export(score_path), load_embeddings(embedding_path),
                         args.lambda_, args.k, args.normalization)
    save_run(out, rows)
    metadata = {
        "system": "mmr", "dataset": args.dataset, "split": args.split, "n_questions": len(rows),
        "lambda": args.lambda_, "normalization": args.normalization,
        "redundancy": "max clipped-at-zero MiniLM cosine to selected set",
        "ranking_limit": args.k, "score_source": display_path(score_path),
        "embedding_source": display_path(embedding_path),
        "source_sha256": {
            score_path.name: hashlib.sha256(score_path.read_bytes()).hexdigest(),
            embedding_path.name: hashlib.sha256(embedding_path.read_bytes()).hexdigest(),
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{out.stem}_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved {len(rows)} MMR rankings to {out} (lambda={args.lambda_}, {args.normalization})")


if __name__ == "__main__":
    main()
