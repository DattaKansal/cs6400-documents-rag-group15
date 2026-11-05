"""Tests for Dense retriever using sample data and synthetic fixtures."""
from collections import defaultdict
from pathlib import Path

import faiss
import numpy as np

from src.eval.runs import save_run
from src.io_utils import read_jsonl
from src.paths import DATA_SAMPLE
from src.retrieval.base import run_retriever
from src.retrieval.dense import DenseRetriever


def test_faiss_inner_product_ranking():
    # Unit vectors
    dim = 4
    vecs = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.7071, 0.7071, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    index = faiss.IndexFlatIP(dim)
    index.add(vecs)

    query = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    scores, idxs = index.search(query, 3)

    assert idxs[0][0] == 0  # Perfect match
    assert idxs[0][1] == 2  # Partial match (0.7071)
    assert idxs[0][2] == 1  # Orthogonal (0.0)
    assert np.isclose(scores[0][0], 1.0, atol=1e-4)
    assert np.isclose(scores[0][1], 0.7071, atol=1e-4)
    assert np.isclose(scores[0][2], 0.0, atol=1e-4)


def test_dense_retriever_on_sample(tmp_path, monkeypatch):
    # Exercise batching, FAISS, persistence and the run contract offline.
    # Model quality is measured by the full validation experiment.
    import hashlib

    class FakeEncoder:
        def encode(self, texts, **kwargs):
            vectors = np.array([list(hashlib.sha256(t.encode()).digest()) for t in texts], dtype=np.float32)
            return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    monkeypatch.setattr("src.retrieval.dense.load_sentence_transformer", lambda *args: FakeEncoder())
    sample_c = list(read_jsonl(DATA_SAMPLE / "qasper_val_sample_chunks.jsonl"))
    sample_q = list(read_jsonl(DATA_SAMPLE / "qasper_val_sample_questions.jsonl"))

    by_paper = defaultdict(list)
    for c in sample_c:
        by_paper[c["paper_id"]].append(c)

    index_path = tmp_path / "sample_dense.npz"

    # 1. Initialize and build index
    retriever = DenseRetriever(dict(by_paper), index_path=index_path)
    assert index_path.exists(), "Dense index file was not created"

    # Test precompute queries
    retriever.precompute_queries(sample_q)
    assert len(retriever._query_cache) == len(sample_q)

    # 2. Retrieve for sample questions
    run_rows = run_retriever(retriever, sample_q, k=10)
    assert len(run_rows) == len(sample_q)
    for r in run_rows:
        assert len(r["ranked"]) == len(r["scores"])
        assert len(r["ranked"]) <= 10
        # Check scores are sorted descending
        for i in range(len(r["scores"]) - 1):
            assert r["scores"][i] >= r["scores"][i + 1]

    # Validate with save_run
    out_file = tmp_path / "dense_sample_run.jsonl"
    count = save_run(out_file, run_rows)
    assert count == len(sample_q)

    # 3. Reload from cached index file
    retriever2 = DenseRetriever(dict(by_paper), index_path=index_path)
    assert len(retriever2.paper_indices) == len(retriever.paper_indices)
    hits = retriever2.retrieve(sample_q[0]["question"], sample_q[0]["paper_id"], k=5)
    assert len(hits) == 5
    assert hits[0][0] == run_rows[0]["ranked"][0]
