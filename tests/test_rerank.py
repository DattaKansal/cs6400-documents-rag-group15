"""Offline score-cache and reranking tests; no model download or GPU required."""
import pytest

from src.io_utils import write_jsonl
from src.retrieval.rerank import CrossEncoderScorer, ScoreCache, replay_scores, rerank_question


def test_rerank_saves_full_scores_stable_ties_and_reuses_cache(tmp_path):
    q = {"question_id": "q", "paper_id": "p", "question": "query"}
    chunks = {f"p::{i}": {"paper_id": "p", "text": str(i)} for i in range(4)}
    calls = []

    def scorer(pairs):
        calls.append(pairs)
        return [-5, 9, 9, 2]

    cache = ScoreCache(tmp_path / "scores.sqlite", {"model": "fake"})
    run, exported = rerank_question(q, list(chunks), chunks, cache, scorer, k=2)
    assert run["ranked"] == ["p::1", "p::2"]
    assert run["scores"] == [9, 9]
    assert len(exported["scores"]) == 4  # low-scoring candidates still available to MMR
    cache.close()
    resumed = ScoreCache(tmp_path / "scores.sqlite", {"model": "fake"}, cache_only=True)
    assert rerank_question(q, list(chunks), chunks, resumed, scorer, k=2) == (run, exported)
    assert len(calls) == 1 and resumed.hits == 4 and resumed.misses == 0
    resumed.close()


def test_cache_invalidates_question_passage_and_model_changes(tmp_path):
    path = tmp_path / "scores.sqlite"
    cache = ScoreCache(path, {"model": "v1", "max_length": 512})
    assert cache.score([("q", "p"), ("q", "p")], lambda pairs: [3] * len(pairs)) == [3, 3]
    assert cache.misses == 1  # duplicate text pairs computed only once
    cache.close()
    for config, pair in [({"model": "v2", "max_length": 512}, ("q", "p")),
                         ({"model": "v1", "max_length": 256}, ("q", "p")),
                         ({"model": "v1", "max_length": 512}, ("changed", "p")),
                         ({"model": "v1", "max_length": 512}, ("q", "changed"))]:
        cache = ScoreCache(path, config, cache_only=True)
        with pytest.raises(RuntimeError, match="missing"):
            cache.score([pair], lambda _: pytest.fail("must not call scorer"))
        cache.close()


@pytest.mark.parametrize("values", [[float("nan")], [float("inf")], []])
def test_invalid_model_output_is_not_cached(tmp_path, values):
    cache = ScoreCache(tmp_path / "scores.sqlite", {})
    with pytest.raises(ValueError, match="finite score"):
        cache.score([("q", "p")], lambda _: values)
    assert cache.db.execute("SELECT COUNT(*) FROM scores").fetchone()[0] == 0
    cache.close()


def test_rerank_rejects_cross_paper_candidates_before_inference(tmp_path):
    cache = ScoreCache(tmp_path / "scores.sqlite", {})
    with pytest.raises(ValueError, match="cross-paper"):
        rerank_question({"question_id": "q", "paper_id": "p"}, ["wrong"],
                        {"wrong": {"paper_id": "other"}}, cache, lambda _: pytest.fail())
    cache.close()


def test_cross_encoder_load_is_lazy():
    scorer = CrossEncoderScorer(device="cpu", local_files_only=True)
    assert scorer([]) == []
    assert scorer._model is None
    assert scorer.config["score_type"] == "raw_logit"


def test_shared_export_replays_without_model_and_rejects_partial_union(tmp_path):
    path = tmp_path / "scores.jsonl"
    questions = [{"question_id": "q"}]
    candidates = [{"question_id": "q", "ranked": ["a", "b", "c"]}]
    write_jsonl(path, [{"question_id": "q", "scores": {"c": 9, "a": -1, "b": 9}}])
    run, scores = replay_scores(path, questions, candidates, k=2)
    assert run[0]["ranked"] == ["b", "c"]  # tie order follows RRF, not JSON key order
    assert run[0]["scores"] == [9, 9] and len(scores[0]["scores"]) == 3
    write_jsonl(path, [{"question_id": "q", "scores": {"a": 1, "b": 2}}])
    with pytest.raises(ValueError, match="full union"):
        replay_scores(path, questions, candidates)
