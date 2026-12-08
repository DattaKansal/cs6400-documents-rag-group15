PY ?= .venv/bin/python
SPLIT ?= val
ASPECT_DEPTH ?= 20
MUSIQUE_ANSWER_SYSTEMS ?= rerank aspect
ANSWER_SYSTEMS ?= rerank mmr gap_fill bm25 dense hybrid aspect

.PHONY: setup data data-musique test sanity cost llm-usage tune-bm25 bm25 dense baselines disagreements hybrid rerank bootstrap tables retrieval-report tune-mmr mmr mmr-analysis aspect-pilot tune-aspect aspect gap-fill answers answers-all answer-eval answer-eval-all retrieval-runs official-check efficiency musique-retrieval musique-aspect musique-answers musique-answer-eval musique-analysis musique-dry-run error-analysis

setup:
	python3 -m venv .venv
	$(PY) -m pip install -r requirements.txt

data:
	$(PY) -m scripts.download_qasper
	$(PY) -m scripts.build_qasper

data-musique:
	$(PY) -m scripts.download_musique
	$(PY) -m scripts.build_musique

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
	$(PY) -m scripts.run_retrieval --system bm25 --split $(SPLIT)
	$(PY) -m scripts.evaluate --run runs/bm25_$(SPLIT).jsonl --split $(SPLIT)

dense:
	$(PY) -m scripts.run_retrieval --system dense --split $(SPLIT)
	$(PY) -m scripts.evaluate --run runs/dense_$(SPLIT).jsonl --split $(SPLIT)

baselines: bm25 dense

disagreements:
	$(PY) -m scripts.analyze_disagreements

# Reuse the committed baseline runs; make baselines to regenerate them.
hybrid:
	$(PY) -m scripts.run_hybrid --split $(SPLIT)
	$(PY) -m scripts.evaluate --run runs/hybrid_$(SPLIT).jsonl --split $(SPLIT)

rerank:
	$(PY) -m scripts.run_rerank --split $(SPLIT)
	$(PY) -m scripts.evaluate --run runs/rerank_$(SPLIT).jsonl --split $(SPLIT)

bootstrap:
	$(PY) -m scripts.bootstrap --split $(SPLIT)
	$(PY) -m scripts.bootstrap --split $(SPLIT) --unit paper

tables:
	$(PY) -m scripts.make_tables --split $(SPLIT)

# No-API systems for one split, e.g. make retrieval-runs SPLIT=test
retrieval-runs:
	$(MAKE) bm25 dense hybrid rerank mmr

efficiency:
	$(PY) -m scripts.measure_efficiency --split $(SPLIT)

# Keep dependencies sequential even when make is invoked with -j.
retrieval-report:
	$(MAKE) hybrid
	$(MAKE) rerank
	$(MAKE) bootstrap
	$(MAKE) tables

# Needs the tune-split retrieval and reranker runs first.
tune-mmr:
	$(PY) -m scripts.tune_mmr

mmr:
	$(PY) -m scripts.run_mmr --split $(SPLIT)
	$(PY) -m scripts.evaluate --run runs/mmr_$(SPLIT).jsonl --split $(SPLIT)

mmr-analysis:
	$(PY) -m scripts.analyze_mmr_drops --split val

aspect-pilot:
	$(PY) -m scripts.run_aspect_pilot

# Dry-run first. The scripts stop before >200 uncached LLM requests unless
# ASPECT_ARGS includes --allow-large-run after the team approves the shared budget.
tune-aspect:
	$(PY) -m scripts.tune_aspect $(ASPECT_ARGS)

aspect:
	$(PY) -m scripts.run_aspect_selection --split $(SPLIT) --candidate-k $(ASPECT_DEPTH) $(ASPECT_ARGS)

# Post-milestone LLM pipeline. Both stages use the Batch API and exact-request cache.
gap-fill:
	$(PY) -m scripts.run_gap_fill --split $(SPLIT) $(GAP_FILL_ARGS)
	$(PY) -m scripts.evaluate --run runs/gap_fill_$(SPLIT).jsonl --split $(SPLIT)

answers:
	$(PY) -m scripts.generate_answers --split val

# Rerank first: mmr then hits the cache entirely and gap_fill differs on 12 questions.
# Dry-run one system: make answers-all ANSWER_SYSTEMS=rerank ANSWERS_ARGS=--dry-run
answers-all:
	for s in $(ANSWER_SYSTEMS); do \
		$(PY) -m scripts.generate_answers --split $(SPLIT) --run runs/$${s}_$(SPLIT).jsonl \
			--out results/answers_v2_$${s}_$(SPLIT).jsonl $(ANSWERS_ARGS) || exit 1; \
	done

answer-eval-all:
	$(PY) -m scripts.evaluate_answers --split $(SPLIT) --predictions $(foreach s,$(ANSWER_SYSTEMS),results/answers_v2_$(s)_$(SPLIT).jsonl)

error-analysis:
	$(PY) -m scripts.analyze_errors

official-check:
	$(PY) -m scripts.check_official_f1 --split $(SPLIT) --predictions results/answers_v2_rerank_$(SPLIT).jsonl

answer-eval:
	$(PY) -m scripts.evaluate_answers --split val --predictions results/answers_gap_fill_val.jsonl

# Stage 3 MuSiQue-Ans: pooled corpora, frozen QASPER settings, five unique systems.
musique-retrieval:
	$(PY) -m scripts.run_retrieval --dataset musique --system bm25 --split val
	$(PY) -m scripts.evaluate --dataset musique --run runs/bm25_musique_val.jsonl --split val
	TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
		$(PY) -m scripts.run_retrieval --dataset musique --system dense --split val \
			--device cpu --batch-size 16
	$(PY) -m scripts.evaluate --dataset musique --run runs/dense_musique_val.jsonl --split val
	$(PY) -m scripts.run_hybrid --dataset musique --split val
	$(PY) -m scripts.evaluate --dataset musique --run runs/hybrid_musique_val.jsonl --split val
	$(PY) -m scripts.run_rerank --dataset musique --split val
	$(PY) -m scripts.evaluate --dataset musique --run runs/rerank_musique_val.jsonl --split val
	$(PY) -m scripts.run_mmr --dataset musique --split val
	$(PY) -m scripts.evaluate --dataset musique --run runs/mmr_musique_val.jsonl --split val

musique-aspect:
	$(PY) -m scripts.run_aspect_selection --dataset musique --split val --candidate-k $(ASPECT_DEPTH) $(ASPECT_ARGS)

musique-answers:
	for s in $(MUSIQUE_ANSWER_SYSTEMS); do \
		$(PY) -m scripts.generate_answers --dataset musique --split val \
			--run runs/$${s}_musique_val.jsonl --out results/answers_musique_$${s}_val.jsonl \
			$(ANSWERS_ARGS) || exit 1; \
	done

musique-answer-eval:
	$(PY) -m scripts.evaluate_answers --dataset musique --split val \
		--predictions $(foreach s,$(MUSIQUE_ANSWER_SYSTEMS),results/answers_musique_$(s)_val.jsonl)

musique-analysis:
	$(PY) -m scripts.analyze_musique_results
	$(PY) -m scripts.bootstrap --dataset musique --split val

musique-dry-run:
	$(MAKE) musique-aspect ASPECT_ARGS="--dry-run"
	$(MAKE) musique-answers ANSWERS_ARGS="--dry-run"
