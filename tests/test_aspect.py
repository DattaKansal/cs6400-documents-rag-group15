import pytest

from scripts.run_aspect_pilot import choose_pilot
from src.selection.aspect import parse_aspect_selection


def test_parse_aspect_selection_and_fences():
    value = parse_aspect_selection('```json\n{"aspects":["data", "results"],"selected":[2,1]}\n```', 3, 2)
    assert value == {"aspects": ["data", "results"], "selected": [2, 1]}
    with pytest.raises(ValueError, match="unique"):
        parse_aspect_selection('{"aspects":["x"],"selected":[1,1]}', 2, 2)
    with pytest.raises(ValueError, match="exactly"):
        parse_aspect_selection('{"aspects":["x"],"selected":[1],"extra":0}', 2, 2)


def test_pilot_sample_is_deterministic_and_multi_only():
    questions = [{"question_id": str(i), "is_multi": i % 2 == 0} for i in range(20)]
    first = choose_pilot(questions, 5, 6400)
    assert first == choose_pilot(questions, 5, 6400)
    assert len(first) == 5 and all(q["is_multi"] for q in first)
