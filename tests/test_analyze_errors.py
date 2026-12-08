from scripts.analyze_errors import failure_breakdown


def test_failure_breakdown_assigns_each_question_to_one_outcome():
    questions = [{"question_id": q, "evidence_sets": [["g"]]} for q in "abcd"]
    rerank = {"a": ["g"], "b": ["g"], "c": ["x"] * 25 + ["g"], "d": ["x"]}
    aspect = {"a": ["g"], "b": ["x"], "c": ["x"], "d": ["x"]}
    row = failure_breakdown(questions, rerank, aspect)
    assert row["aspect_complete_recall@5"] == 0.25
    assert row["in_top20_not_selected"] == 0.25
    assert row["retrieved_below_top20"] == 0.25
    assert row["not_in_pool"] == 0.25
