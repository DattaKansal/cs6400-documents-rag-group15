"""Yes/no answer handling, which must not depend on the gold answer type."""
import inspect

import pytest

from src.llm.parsing import answer_for_scoring, parse_cited_answer, recover_cited_answer_text
from src.llm.prompts import answer_prompt


def test_yes_no_answer_keeps_provenance_in_citations():
    parsed = parse_cited_answer('{"answer":"Yes","citations":[2]}', 3)
    assert parsed == {"answer": "Yes", "citations": [2]}


def test_yes_no_answer_requires_citations():
    with pytest.raises(ValueError):
        parse_cited_answer('{"answer":"No","citations":[]}', 3)


def test_other_answers_still_need_matching_inline_citations():
    with pytest.raises(ValueError):
        parse_cited_answer('{"answer":"Yes, it uses BERT.","citations":[1]}', 3)
    parsed = parse_cited_answer('{"answer":"It uses BERT [1].","citations":[1]}', 3)
    assert parsed["answer"] == "It uses BERT [1]."


def test_unanswerable_is_unchanged():
    assert parse_cited_answer('{"answer":"Unanswerable","citations":[]}', 3)["citations"] == []


def test_recovery_reduces_bare_yes_no():
    assert recover_cited_answer_text("Answer: Yes. [2]", 3) == {"answer": "Yes", "citations": [2]}
    recovered = recover_cited_answer_text("Answer: No significant gain was reported [1]", 3)
    assert recovered["answer"].startswith("No significant gain")


def test_answer_prompt_takes_no_gold_answer_type():
    assert list(inspect.signature(answer_prompt).parameters) == ["question", "paragraphs"]
    assert "answer type" not in answer_prompt("Is it open source?", ["Text."]).lower()


@pytest.mark.parametrize("stored, expected", [
    ('{"answer": "Unanswerable", "citations": []}', "Unanswerable"),
    ('```json\n{"answer": "220 dialogs [1]", "citations": [1]}\n```', "220 dialogs"),
    ('{"answer":"Yes","citations":[2], "note": ', "Yes"),
    ("BERT, BERT-Joint [1][2]", "BERT, BERT-Joint"),
])
def test_answer_for_scoring_unwraps_stored_json(stored, expected):
    assert answer_for_scoring(stored) == expected
