from src.data.qasper import RAW_FILES
from src.paths import chunks_path, questions_path


def test_test_split_has_its_own_files():
    assert RAW_FILES["test"] == "qasper-test-v0.3.json"
    assert chunks_path("test").name == "qasper_test_chunks.jsonl"
    assert questions_path("test").name == "qasper_test_questions.jsonl"


def test_tune_reuses_train_chunks():
    assert chunks_path("tune") == chunks_path("train")
