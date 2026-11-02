"""Data checks. Uses the committed sample, so no `make data` needed."""
from src.data.qasper import EvidenceMapper, chunk_paper
from src.io_utils import read_jsonl
from src.paths import DATA_SAMPLE

SAMPLE_Q = DATA_SAMPLE / "qasper_val_sample_questions.jsonl"
SAMPLE_C = DATA_SAMPLE / "qasper_val_sample_chunks.jsonl"

PAPER = {
    "full_text": [
        {"section_name": "Intro", "paragraphs": ["First  paragraph.", "", "Second paragraph."]},
        {"section_name": None, "paragraphs": ["Third."]},
    ],
    "figures_and_tables": [{"file": "f.png", "caption": "Table 1: Results."}],
}


def test_chunk_ids_and_positions():
    chunks = chunk_paper("p1", PAPER)
    assert [c["chunk_id"] for c in chunks] == ["p1::0::0", "p1::0::2", "p1::1::0", "p1::fig::0"]
    assert [c["position"] for c in chunks] == [0, 1, 2, 3]
    assert chunks[-1]["type"] == "caption"


def test_mapper_exact_float_and_heading():
    m = EvidenceMapper(chunk_paper("p1", PAPER), headings={"intro"})
    assert m.map("first paragraph.") == "p1::0::0"
    assert m.map("FLOAT SELECTED: Table 1: Results.") == "p1::fig::0"
    assert m.is_heading("Intro")
    assert m.map("not in the paper at all") is None


def test_sample_contract():
    chunks = list(read_jsonl(SAMPLE_C))
    questions = list(read_jsonl(SAMPLE_Q))
    ids = {c["chunk_id"] for c in chunks}
    assert len(questions) == 20
    assert len(ids) == len(chunks), "duplicate chunk ids"
    for q in questions:
        assert {"question_id", "paper_id", "question", "answer_type", "evidence_sets", "is_multi"} <= q.keys()
        assert q["evidence_sets"] and all(q["evidence_sets"])
        for s in q["evidence_sets"]:
            assert all(cid in ids and cid.startswith(q["paper_id"] + "::") for cid in s)
        assert q["is_multi"] == all(len(s) >= 2 for s in q["evidence_sets"])
