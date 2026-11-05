PY ?= .venv/bin/python

.PHONY: setup data test sanity cost llm-usage tune-bm25 bm25 dense baselines disagreements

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
