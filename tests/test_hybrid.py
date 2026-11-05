"""RRF arithmetic, candidate budgets, alignment, and paper isolation."""
import pytest

from src.io_utils import write_jsonl
from src.retrieval.hybrid import HybridRetriever, fuse_runs, load_rankings, reciprocal_rank_fusion


def test_rrf_one_based_ranks_overlap_and_cutoff():
    hits = reciprocal_rank_fusion([["a", "b", "ignored"], ["b", "c", "ignored"]], candidate_depth=2)
    assert dict(hits) == pytest.approx({"a": 1 / 61, "b": 1 / 62 + 1 / 61, "c": 1 / 62})
    assert hits[0][0] == "b"
    assert len(hits) == 3  # full union, not N total
    assert reciprocal_rank_fusion([["z"], ["a"]])[0][0] == "z"  # stable source-order tie


def test_live_adapter_preserves_paper_depth_and_output_budget():
    class FakeRetriever:
        def __init__(self, hits):
            self.hits = hits

        def retrieve(self, question, paper_id, k):
            assert question == "query" and paper_id == "p" and k == 2
            return self.hits[:k]

    retriever = HybridRetriever([FakeRetriever([("p::a", 100), ("p::b", 1)]),
                                 FakeRetriever([("p::b", 0.2), ("p::c", 0.1)])], candidate_depth=2)
    assert retriever.retrieve("query", "p", k=1)[0][0] == "p::b"
    assert retriever.retrieve("query", "p", k=0) == []


@pytest.mark.parametrize("kwargs", [{"candidate_depth": 0}, {"rrf_k": -1}, {"rrf_k": float("nan")}])
def test_rrf_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([], **kwargs)


def test_fusion_rejects_missing_extra_duplicate_and_cross_paper(tmp_path):
    q = [{"question_id": "q", "paper_id": "p"}]
    chunks = {"p": [{"chunk_id": "p::a"}, {"chunk_id": "p::b"}]}
    assert fuse_runs(q, [{"q": ["p::a"]}, {"q": ["p::b"]}], chunks)[0]["ranked"] == ["p::a", "p::b"]
    for run in [{}, {"q": [], "extra": []}, {"q": ["other::a"]}, {"q": ["p::a", "p::a"]}]:
        with pytest.raises(ValueError):
            fuse_runs(q, [run], chunks)
    path = tmp_path / "bad.jsonl"
    write_jsonl(path, [{"question_id": "q", "ranked": [], "scores": []}] * 2)
    with pytest.raises(ValueError, match="duplicate question_id"):
        load_rankings(path)


def test_full_union_is_available_before_top50_truncation():
    chunks = {"p": [{"chunk_id": f"p::{i}"} for i in range(60)]}
    sources = [{"q": [f"p::{i}" for i in range(30)]}, {"q": [f"p::{i}" for i in range(30, 60)]}]
    questions = [{"question_id": "q", "paper_id": "p"}]
    assert len(fuse_runs(questions, sources, chunks)[0]["ranked"]) == 60
    assert len(fuse_runs(questions, sources, chunks, k=50)[0]["ranked"]) == 50
