PY ?= .venv/bin/python

.PHONY: setup data test sanity cost llm-usage tune-bm25 bm25 dense baselines disagreements hybrid rerank bootstrap tables retrieval-report tune-mmr mmr mmr-analysis aspect-pilot gap-fill answers answer-eval

setup:
	python3 -m venv .venv
	$(PY) -m pip install -r requirements.txt

data:
	$(PY) -m scripts.download_qasper
	$(PY) -m scripts.build_qasper

test:
	$(PY) -m pytest -q

sanity:
	$(PY) -m scripts.sanity_runs --split val
	$(PY) -m scripts.evaluate --run runs/oracle_val.jsonl --split val
	$(PY) -m scripts.evaluate --run runs/random_val.jsonl --split val

cost:
	$(PY) -m scripts.estimate_cost

llm-usage:
	$(PY) -m scripts.llm_usage

tune-bm25:
	$(PY) -m scripts.tune_bm25

bm25:
	$(PY) -m scripts.run_retrieval --system bm25 --split val
	$(PY) -m scripts.evaluate --run runs/bm25_val.jsonl --split val

dense:
	$(PY) -m scripts.run_retrieval --system dense --split val
	$(PY) -m scripts.evaluate --run runs/dense_val.jsonl --split val

baselines: bm25 dense

disagreements:
	$(PY) -m scripts.analyze_disagreements

# Reuse the committed baseline runs; make baselines to regenerate them.
hybrid:
	$(PY) -m scripts.run_hybrid --split val
	$(PY) -m scripts.evaluate --run runs/hybrid_val.jsonl --split val

rerank:
	$(PY) -m scripts.run_rerank --split val
	$(PY) -m scripts.evaluate --run runs/rerank_val.jsonl --split val

bootstrap:
	$(PY) -m scripts.bootstrap --split val
	$(PY) -m scripts.bootstrap --split val --unit paper

tables:
	$(PY) -m scripts.make_tables --split val

# Keep dependencies sequential even when make is invoked with -j.
retrieval-report:
	$(MAKE) hybrid
	$(MAKE) rerank
	$(MAKE) bootstrap
	$(MAKE) tables

# First create tune retrieval/reranker inputs as documented in the Stage 4 handoff.
tune-mmr:
	$(PY) -m scripts.tune_mmr

mmr:
	$(PY) -m scripts.run_mmr --split val
	$(PY) -m scripts.evaluate --run runs/mmr_val.jsonl --split val

mmr-analysis:
	$(PY) -m scripts.analyze_mmr_drops --split val

aspect-pilot:
	$(PY) -m scripts.run_aspect_pilot

# Post-milestone LLM pipeline. Both stages use the Batch API and exact-request cache.
gap-fill:
	$(PY) -m scripts.run_gap_fill --split val
	$(PY) -m scripts.evaluate --run runs/gap_fill_val.jsonl --split val

answers:
	$(PY) -m scripts.generate_answers --split val

answer-eval:
	$(PY) -m scripts.evaluate_answers --split val --predictions results/answers_gap_fill_val.jsonl
