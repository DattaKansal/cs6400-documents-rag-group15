"""Strict loaders shared by set-selection experiments."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from src.io_utils import read_jsonl


def load_score_export(path: str | Path) -> dict[str, dict[str, float]]:
    rows: dict[str, dict[str, float]] = {}
    for row in read_jsonl(path):
        qid, scores = row["question_id"], row["scores"]
        if qid in rows:
            raise ValueError(f"duplicate question_id {qid} in {path}")
        if not scores or not all(math.isfinite(float(value)) for value in scores.values()):
            raise ValueError(f"{qid}: scores must be a nonempty finite mapping")
        rows[qid] = {cid: float(value) for cid, value in scores.items()}
    return rows


def load_embeddings(path: str | Path) -> dict[str, np.ndarray]:
    """Load the Stage 2 dense NPZ and validate its chunk-id alignment."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} does not exist; run the dense retriever for this chunk split first"
        )
    with np.load(path) as data:
        ids = data["chunk_ids"].tolist()
        vectors = data["embeddings"].astype(np.float32)
    if len(ids) != len(vectors) or len(set(ids)) != len(ids):
        raise ValueError(f"{path}: invalid or duplicate embedding rows")
    if vectors.ndim != 2 or not np.isfinite(vectors).all():
        raise ValueError(f"{path}: embeddings must be a finite matrix")
    norms = np.linalg.norm(vectors, axis=1)
    if np.any(norms == 0):
        raise ValueError(f"{path}: embeddings must be nonzero")
    vectors /= norms[:, None]
    return dict(zip(ids, vectors))
