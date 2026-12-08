import pytest

from scripts.make_tables import COLUMNS, load_results, make_latex_table


def test_table_bolds_subset_best_and_keeps_counts():
    scores = {key: 0.2 for key, _ in COLUMNS}
    results = {"bm25": {"n": dict.fromkeys(["overall", "single", "multi"], 4),
                         **{s: scores.copy() for s in ["overall", "single", "multi"]}},
               "hybrid": {"n": dict.fromkeys(["overall", "single", "multi"], 4),
                           **{s: {k: 0.4 for k in scores} for s in ["overall", "single", "multi"]}}}
    table = make_latex_table(results)
    assert "Overall & BM25 & 4 & 0.200" in table
    assert "Overall & Hybrid (RRF) & 4 & \\textbf{0.400}" in table
    assert "\\begin{tabular}{llrrrrrrrr}" in table


def test_report_refuses_incomplete_evaluations(tmp_path):
    import json
    common = {"n": {"overall": 1, "missing_from_run": 0}, "per_question": {"q": {}}}
    (tmp_path / "bm25_val.json").write_text(json.dumps(common))
    (tmp_path / "hybrid_val.json").write_text(json.dumps({**common, "per_question": {"other": {}}}))
    with pytest.raises(ValueError, match="same complete"):
        load_results(tmp_path, ["bm25", "hybrid"], "val")


def test_load_results_unwraps_aspect_metrics(tmp_path):
    import json

    metrics = {"n": {"overall": 1, "single": 1, "multi": 0, "missing_from_run": 0},
               "overall": {}, "single": {"mrr": 1}, "multi": {},
               "per_question": {"q": {"mrr": 1}}}
    (tmp_path / "rerank_test.json").write_text(json.dumps(metrics))
    (tmp_path / "aspect_test.json").write_text(json.dumps({"metrics": metrics}))

    results = load_results(tmp_path, ["rerank", "aspect"], "test")

    assert results["aspect"] == metrics
