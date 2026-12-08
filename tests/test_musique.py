import pytest

from src.data.musique import build_split, chunk_id, stratified_sample
from src.eval.musique_answers import answer_scores, evaluate_musique_answers
from src.paths import artifact_stem, chunks_path, questions_path


def row(qid, hop, supports):
    paragraphs = [
        {"idx": index, "title": f"Title {index}", "paragraph_text": f"Text {index}",
         "is_supporting": index in supports}
        for index in range(4)
    ]
    return {"id": f"{hop}hop__{qid}", "question": f"Question {qid}?", "answer": f"Answer {qid}",
            "answer_aliases": [f"Alias {qid}"], "answerable": True, "paragraphs": paragraphs,
            "question_decomposition": [
                {"id": index, "question": "sub", "answer": "x", "paragraph_support_idx": support}
                for index, support in enumerate(supports)
            ]}


def test_stratified_sample_is_deterministic_and_proportional():
    rows = [row(str(i), 2, [0, 1]) for i in range(6)] + [row(str(i + 6), 3, [0, 1, 2]) for i in range(4)]
    first = stratified_sample(rows, 5, seed=6400)
    second = stratified_sample(rows, 5, seed=6400)
    assert [item["id"] for item in first] == [item["id"] for item in second]
    assert sum(item["id"].startswith("2hop") for item in first) == 3
    assert sum(item["id"].startswith("3hop") for item in first) == 2


def test_build_split_deduplicates_pool_and_maps_support():
    rows = [row("a", 2, [0, 1]), row("b", 2, [1, 2])]
    chunks, questions, stats = build_split("val", rows=rows, size=2)
    assert len(chunks) == 4
    assert len(questions) == 2
    assert questions[0]["paper_id"] == questions[1]["paper_id"]
    assert all(len(question["evidence_sets"][0]) == 2 for question in questions)
    assert stats["paragraph_occurrences"] == 8
    assert stats["unique_chunks"] == 4
    assert chunk_id(rows[0]["paragraphs"][0]).startswith("musique::")


def test_musique_paths_and_artifacts_are_namespaced():
    assert chunks_path("val", "musique").name == "musique_val_chunks.jsonl"
    assert questions_path("tune", "musique").name == "musique_tune_questions.jsonl"
    assert artifact_stem("rerank", "val", "musique") == "rerank_musique_val"
    assert artifact_stem("rerank", "val") == "rerank_val"


def test_musique_answer_metrics_use_aliases_and_hops():
    assert answer_scores("Alias", ["Gold", "alias"]) == (1.0, 1.0)
    questions = [
        {"question_id": "a", "answer": "New York", "answer_aliases": ["NYC"], "hop_count": 2},
        {"question_id": "b", "answer": "red fox", "answer_aliases": [], "hop_count": 3},
    ]
    result = evaluate_musique_answers(questions, {"a": "NYC", "b": "fox"})
    assert result["answer_em"] == 0.5
    assert result["answer_f1"] == pytest.approx((1 + 2 / 3) / 2)
    assert result["by_hop"]["2"]["answer_f1"] == 1.0
