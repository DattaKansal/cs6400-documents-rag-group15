"""Known differences, pairing, reproducibility, clustering, and multiple tests."""
import json
import sys

import numpy as np
import pytest

from scripts import bootstrap as bootstrap_script
from src.eval.bootstrap import compare_results, holm_adjust, paired_bootstrap


def test_identical_systems_have_zero_interval_and_p_one():
    result = paired_bootstrap([0, 1, 0.5], [0, 1, 0.5])
    assert result["delta"] == result["ci_low"] == result["ci_high"] == 0
    assert result["p_value"] == 1


def test_pairing_constant_improvement_has_degenerate_interval():
    a = np.arange(100, dtype=float)
    r = paired_bootstrap(a, a + 0.25, n_resamples=1000)
    assert r["delta"] == r["ci_low"] == r["ci_high"] == 0.25
    assert r["p_value"] == pytest.approx(1 / 1001)
    assert r == paired_bootstrap(a, a + 0.25, n_resamples=1000)


def test_sign_reversal_and_paired_question_alignment():
    a, b = [0, 1, 0, 0, 0.5], [1, 0, 1, 0.5, 0.5]
    r = paired_bootstrap(a, b)
    reverse = paired_bootstrap(b, a)
    assert r["delta"] == -reverse["delta"]
    assert r["ci_low"] == pytest.approx(-reverse["ci_high"])
    assert r["p_value"] == reverse["p_value"]


def test_paper_clusters_preserve_question_weighting():
    r = paired_bootstrap([0, 0, 0], [1, 1, 0], clusters=["a", "a", "b"])
    assert r["n_units"] == 2 and r["n"] == 3
    assert r["delta"] == pytest.approx(2 / 3)
    assert r["ci_low"] == 0 and r["ci_high"] == 1


@pytest.mark.parametrize("a,b,kwargs", [([], [], {}), ([1], [1, 2], {}),
                                        ([float("nan")], [1], {}), ([0], [1], {"n_resamples": 0}),
                                        ([0], [1], {"clusters": []})])
def test_invalid_bootstrap_inputs(a, b, kwargs):
    with pytest.raises(ValueError):
        paired_bootstrap(a, b, **kwargs)


def test_holm_known_values_and_original_order():
    assert holm_adjust([0.04, 0.01, 0.03]) == pytest.approx([0.06, 0.03, 0.06])


def test_bootstrap_cli_includes_qasper_aspect_and_gap_fill_results(tmp_path, monkeypatch):
    for name in ("bm25", "dense", "hybrid", "rerank"):
        (tmp_path / f"{name}_test.json").write_text(json.dumps({}))
    (tmp_path / "aspect_test.json").write_text(json.dumps({"metrics": {"per_question": {}}}))
    (tmp_path / "gap_fill_test.json").write_text(json.dumps({"per_question": {}}))
    captured = {}

    def fake_compare_results(results, questions, comparisons, **kwargs):
        captured["results"] = results
        captured["comparisons"] = comparisons
        return {"comparisons": []}

    monkeypatch.setattr(bootstrap_script, "load_questions", lambda *args: [])
    monkeypatch.setattr(bootstrap_script, "compare_results", fake_compare_results)
    monkeypatch.setattr(sys, "argv", [
        "bootstrap.py", "--split", "test", "--results-dir", str(tmp_path),
    ])

    bootstrap_script.main()

    assert "aspect" in captured["results"]
    assert ("rerank", "aspect") in captured["comparisons"]
    assert "gap_fill" in captured["results"]
    assert ("rerank", "gap_fill") in captured["comparisons"]


def test_comparisons_align_by_id_and_reject_missing_scores():
    questions = [{"question_id": "a", "paper_id": "p", "is_multi": False},
                 {"question_id": "b", "paper_id": "p", "is_multi": True}]
    results = {"a": {"n": {"missing_from_run": 0}, "per_question": {"a": {"mrr": 0}, "b": {"mrr": 1}}},
               "b": {"n": {"missing_from_run": 0}, "per_question": {"b": {"mrr": 1}, "a": {"mrr": 1}}}}
    r = compare_results(results, questions, [("a", "b")], metrics=["mrr"])
    assert r["comparisons"][0]["delta"] == 0.5
    assert r["holm_family_size"] == 3
    del results["b"]["per_question"]["a"]
    with pytest.raises(ValueError, match="mismatched"):
        compare_results(results, questions, [("a", "b")], metrics=["mrr"])
