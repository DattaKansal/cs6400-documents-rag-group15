import pytest

from src.eval.answers import answer_text, evaluate_answers, normalize_answer, token_f1_score
from src.llm.parsing import (
    parse_cited_answer, parse_gap_review, recover_cited_answer_text, strip_inline_citations,
)
from src.selection.gap_fill import followup_candidates


def test_gap_review_parser_enforces_bounded_query_contract():
    assert parse_gap_review('{"missing":true,"query":"dataset results","reason":"results absent"}') == {
        "missing": True, "query": "dataset results", "reason": "results absent"}
    assert parse_gap_review('{"missing":false,"query":null,"reason":"complete"}')["query"] is None
    with pytest.raises(ValueError, match="requires"):
        parse_gap_review('{"missing":true,"query":null,"reason":"gap"}')
    with pytest.raises(ValueError, match="must be null"):
        parse_gap_review('{"missing":false,"query":"extra","reason":"complete"}')


def test_cited_answer_parser_and_cleaning():
    parsed = parse_cited_answer('{"answer":"It uses QASPER [2] and MuSiQue [1].","citations":[2,1]}', 3)
    assert parsed["citations"] == [2, 1]
    assert strip_inline_citations(parsed["answer"]) == "It uses QASPER and MuSiQue."
    assert parse_cited_answer('{"answer":"Unanswerable.","citations":[]}', 2)["citations"] == []
    with pytest.raises(ValueError, match="exactly match"):
        parse_cited_answer('{"answer":"Claim [1].","citations":[2]}', 2)
    assert parse_cited_answer(
        '{"answer":"Claim [1].","citations":[2]}', 2, repair_inline=True
    ) == {"answer": "Claim. [2]", "citations": [2]}
    with pytest.raises(ValueError, match="cannot cite"):
        parse_cited_answer('{"answer":"Unanswerable.","citations":[1]}', 2)
    recovered = parse_cited_answer(
        'A preface that should be ignored.\n{"answer":"Concise [1].","citations":[1]}', 2)
    assert recovered["answer"] == "Concise [1]."
    revised = parse_cited_answer(
        '{"answer":"Draft [2].","citations":[2]}\nFinal:\n'
        '{"answer":"Concise [1].","citations":[1]}', 2)
    assert revised["answer"] == "Concise [1]."


def test_followup_candidates_preserve_original_and_append_rrf_union():
    combined = followup_candidates(["old1", "old2"], ["new1", "old1"], ["new2", "new1"], 2)
    assert combined[:2] == ["old1", "old2"]
    assert combined[2:] == ["new1", "new2"]
    assert len(combined) == len(set(combined))


def test_plain_text_answer_recovery_is_bounded_and_cited():
    recovered = recover_cited_answer_text(
        "Answer: The result improved [2].\nCitations: [2], [9]", 5
    )
    assert recovered == {"answer": "The result improved [2].", "citations": [2]}


def test_official_qasper_answer_text_and_token_f1_contract():
    base = {"unanswerable": False, "extractive_spans": [], "free_form_answer": "", "yes_no": None}
    assert answer_text({**base, "extractive_spans": ["A", "B"]}) == ("A, B", "extractive")
    assert answer_text({**base, "free_form_answer": "free"}) == ("free", "abstractive")
    assert answer_text({**base, "yes_no": True}) == ("Yes", "boolean")
    assert answer_text({**base, "yes_no": False}) == ("No", "boolean")
    assert answer_text({**base, "unanswerable": True}) == ("Unanswerable", "none")
    assert normalize_answer("The Model, an Encoder!") == "model encoder"
    assert token_f1_score("red blue", "red green") == pytest.approx(0.5)


def test_answer_evaluation_maxes_over_annotators_and_breaks_down_type():
    refs = {"q1": [{"answer": "yes", "type": "boolean"},
                   {"answer": "probably yes", "type": "abstractive"}],
            "q2": [{"answer": "alpha beta", "type": "extractive"}],
            "missing": [{"answer": "x", "type": "extractive"}]}
    result = evaluate_answers(refs, {"q1": "yes", "q2": "alpha"})
    assert result["answer_f1"] == pytest.approx((1 + 2 / 3 + 0) / 3)
    assert result["answer_f1_by_type"]["boolean"] == 1
    assert result["answer_f1_by_type"]["extractive"] == pytest.approx(2 / 3)
    assert result["missing_predictions"] == 1
