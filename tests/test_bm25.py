"""Tests for BM25 retriever using sample data and synthetic fixtures."""
from collections import defaultdict

from src.data.qasper import chunk_paper
from src.eval.runs import save_run
from src.io_utils import read_jsonl
from src.paths import DATA_SAMPLE
from src.retrieval.base import run_retriever
from src.retrieval.bm25 import BM25Retriever, tokenize


def test_tokenize():
    assert tokenize("Hello, World! 123") == ["hello", "world", "123"]
    assert tokenize("") == []
    assert tokenize("Multi-word tokens & hyphen-separated") == ["multi", "word", "tokens", "hyphen", "separated"]


def test_bm25_synthetic_isolation_and_ranking():
    chunks_by_paper = {
        "p1": [
            {"chunk_id": "p1::0", "paper_id": "p1", "text": "The cat sat on the mat."},
            {"chunk_id": "p1::1", "paper_id": "p1", "text": "Neural networks are trained using backpropagation."},
            {"chunk_id": "p1::2", "paper_id": "p1", "text": "Reinforcement learning optimizes policy gradients."},
        ],
        "p2": [
            {"chunk_id": "p2::0", "paper_id": "p2", "text": "Backpropagation in deep neural networks."},
            {"chunk_id": "p2::1", "paper_id": "p2", "text": "Quantum computing uses qubits."},
            {"chunk_id": "p2::2", "paper_id": "p2", "text": "Another document about information theory."},
        ],
    }
    retriever = BM25Retriever(chunks_by_paper, k1=1.5, b=0.75)

    # Retrieval in p1 should only return p1 chunks
    hits_p1 = retriever.retrieve("neural networks backpropagation", "p1", k=2)
    assert len(hits_p1) == 2
    assert hits_p1[0][0] == "p1::1"
    assert all(cid.startswith("p1::") for cid, _ in hits_p1)
    assert hits_p1[0][1] >= hits_p1[1][1]

    # Retrieval in p2 should only return p2 chunks
    hits_p2 = retriever.retrieve("qubits", "p2", k=2)
    assert hits_p2[0][0] == "p2::1"
    assert all(cid.startswith("p2::") for cid, _ in hits_p2)

    # Non-existent paper returns empty list
    assert retriever.retrieve("test", "nonexistent", k=5) == []


def test_bm25_set_params():
    chunks_by_paper = {
        "p1": [
            {"chunk_id": "p1::0", "paper_id": "p1", "text": "cat dog bird"},
            {"chunk_id": "p1::1", "paper_id": "p1", "text": "dog dog dog dog cat"},
        ]
    }
    retriever = BM25Retriever(chunks_by_paper, k1=1.5, b=0.75)
    hits1 = retriever.retrieve("dog", "p1", k=2)

    retriever.set_params(k1=0.5, b=0.2)
    hits2 = retriever.retrieve("dog", "p1", k=2)

    assert retriever.k1 == 0.5
    assert retriever.b == 0.2
    assert len(hits1) == 2
    assert len(hits2) == 2


def test_bm25_on_sample_data(tmp_path):
    sample_c = list(read_jsonl(DATA_SAMPLE / "qasper_val_sample_chunks.jsonl"))
    sample_q = list(read_jsonl(DATA_SAMPLE / "qasper_val_sample_questions.jsonl"))

    by_paper = defaultdict(list)
    for c in sample_c:
        by_paper[c["paper_id"]].append(c)

    retriever = BM25Retriever(dict(by_paper), k1=0.8, b=0.4)
    run_rows = run_retriever(retriever, sample_q, k=10)

    assert len(run_rows) == len(sample_q)
    for r in run_rows:
        assert len(r["ranked"]) == len(r["scores"])
        assert len(r["ranked"]) <= 10
        # Check scores are sorted descending
        for i in range(len(r["scores"]) - 1):
            assert r["scores"][i] >= r["scores"][i + 1]

    # Check save_run validates correctly
    out_file = tmp_path / "bm25_sample_run.jsonl"
    count = save_run(out_file, run_rows)
    assert count == len(sample_q)
