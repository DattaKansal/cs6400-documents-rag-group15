import pytest

from src.eval.metrics import score_question


def test_perfect_single():
    s = score_question(["a", "b", "c"], [["a"]])
    assert s["complete_recall@1"] == s["recall@1"] == s["hit@1"] == s["precision@1"] == 1.0
    assert s["precision@3"] == pytest.approx(1 / 3)
    assert s["mrr"] == 1.0


def test_partial_multi():
    s = score_question(["a", "x", "y", "b"], [["a", "b"]])
    assert s["hit@1"] == 1.0
    assert s["recall@3"] == 0.5
    assert s["complete_recall@3"] == 0.0
    assert s["complete_recall@5"] == 1.0
    assert s["precision@5"] == pytest.approx(2 / 5)


def test_max_over_annotators():
    # annotator 2's single paragraph is ranked first -> complete at k=1
    s = score_question(["c", "a", "b"], [["a", "b"], ["c"]])
    assert s["complete_recall@1"] == 1.0
    assert s["mrr"] == 1.0
    # recall@1 takes the max per metric: 1/1 for annotator 2
    assert s["recall@1"] == 1.0


def test_miss():
    s = score_question(["x", "y"], [["a"]])
    assert all(v == 0.0 for v in s.values())


def test_mrr_uses_full_ranking():
    s = score_question([f"n{i}" for i in range(11)] + ["a"], [["a"]])
    assert s["hit@10"] == 0.0
    assert s["mrr"] == pytest.approx(1 / 12)


def test_oracle_on_sample():
    from src.io_utils import read_jsonl
    from src.paths import DATA_SAMPLE

    for q in read_jsonl(DATA_SAMPLE / "qasper_val_sample_questions.jsonl"):
        gold = min(q["evidence_sets"], key=len)
        s = score_question(gold + ["filler"], q["evidence_sets"])
        assert s["hit@1"] == s["mrr"] == 1.0
        assert s["complete_recall@10"] == 1.0 or len(gold) > 10
        if not q["is_multi"]:
            assert s["complete_recall@1"] == 1.0
