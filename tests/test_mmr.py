import json

import numpy as np
import pytest

from scripts.analyze_mmr_drops import analyze
from scripts.run_mmr import make_mmr_rows
from scripts.tune_mmr import choose_best
from src.selection.io import load_embeddings, load_score_export
from src.selection.mmr import mmr_select, normalize_relevance


def test_lambda_one_reproduces_relevance_order_and_stable_ties():
    candidates = ["a", "b", "c"]
    relevance = {"a": 2.0, "b": 2.0, "c": -4.0}
    embeddings = {"a": [1, 0], "b": [1, 0], "c": [0, 1]}
    ranked, _ = mmr_select(candidates, relevance, embeddings, 3, 1.0)
    assert ranked == candidates


def test_mmr_diversifies_redundant_candidates():
    candidates = ["a", "b", "c"]
    relevance = {"a": 10.0, "b": 9.0, "c": 8.0}
    embeddings = {"a": [1, 0], "b": [1, 0], "c": [0, 1]}
    ranked, scores = mmr_select(candidates, relevance, embeddings, 2, 0.5)
    assert ranked == ["a", "c"]
    assert scores[0] == pytest.approx(0.5)


def test_validation_and_normalization():
    assert normalize_relevance({"a": 3, "b": 3}) == {"a": 1, "b": 1}
    assert normalize_relevance({"a": 0, "b": 5}, "rank") == {"a": 0, "b": 1}
    with pytest.raises(ValueError, match="exactly cover"):
        mmr_select(["a"], {}, {"a": [1]}, 1, 0.5)
    with pytest.raises(ValueError, match="nonzero"):
        mmr_select(["a"], {"a": 1}, {"a": [0]}, 1, 0.5)


def test_strict_loaders_and_run_alignment(tmp_path):
    scores_path = tmp_path / "scores.jsonl"
    scores_path.write_text(json.dumps({"question_id": "q", "scores": {"a": 2, "b": 1}}) + "\n")
    index_path = tmp_path / "dense.npz"
    np.savez(index_path, chunk_ids=np.array(["a", "b"]), embeddings=np.eye(2, dtype=np.float32))
    scores, embeddings = load_score_export(scores_path), load_embeddings(index_path)
    rows = make_mmr_rows([{"question_id": "q"}], scores, embeddings, 1.0, 2, "minmax")
    assert rows[0]["ranked"] == ["a", "b"]
    with pytest.raises(ValueError, match="identical"):
        make_mmr_rows([{"question_id": "missing"}], scores, embeddings, 0.5, 2, "minmax")


def test_tuning_objective_and_drop_analysis():
    trial_a = {"lambda": 0.5, "metrics": {"overall": {"complete_recall@5": .4, "recall@5": .5},
                                              "multi": {"complete_recall@5": .2}}}
    trial_b = {"lambda": 0.7, "metrics": {"overall": {"complete_recall@5": .4, "recall@5": .5},
                                              "multi": {"complete_recall@5": .3}}}
    assert choose_best([trial_a, trial_b]) is trial_b
    questions = [{"question_id": "q", "question": "?", "paper_id": "p", "is_multi": True,
                  "evidence_sets": [["gold1", "gold2"]]}]
    chunks = {cid: {"text": cid} for cid in ["gold1", "gold2", "x"]}
    result = analyze(questions, chunks, {"q": ["gold1", "x"]}, {"q": ["gold2", "x"]}, k=2)
    assert result["summary"]["multi"]["gold_paragraphs_dropped"] == 1
    assert result["summary"]["multi"]["gold_paragraphs_gained"] == 1
    assert result["examples"][0]["dropped_text"] == ["gold1"]
