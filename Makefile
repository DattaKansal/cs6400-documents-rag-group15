PY ?= .venv/bin/python

.PHONY: setup data test sanity cost llm-usage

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
