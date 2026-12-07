# CS 6400 Group 15: Evidence-Set Selection for RAG

Retrieval over QASPER and MuSiQue that selects a *set* of paragraphs covering a question, compared against sparse (BM25) and dense (MiniLM + FAISS) baselines. Committed evaluation artifacts cover QASPER validation/test retrieval and MuSiQue validation retrieval.

Team: Akshar Ravichandran, Ananya Shetty, Anish Lodh, Dattathreya Kansal.

## Quick start
```bash
make setup     # .venv + pinned deps (Python 3.11+, developed on 3.12)
make data      # download QASPER v0.3 (train/dev/test), build chunks/questions, print stats
make test      # unit tests (run without `make data`, using data/sample/)
make sanity    # oracle + random runs on val, evaluated
make baselines # run BM25 and Dense (k=50) & evaluate; every run target takes SPLIT=val|test
make hybrid    # fuse saved BM25/Dense runs with RRF & evaluate
make rerank    # rerank with BGE (downloads weights once) & evaluate
make tune-mmr  # sweep MMR lambda/normalization on tune inputs
make mmr       # diversify the full BGE candidate union & evaluate
make mmr-analysis # count and inspect gold paragraphs displaced by MMR
make aspect-pilot # fixed 30-question LLM pilot (Batch API; requires project key)
make tune-aspect # tune full aspect-selection candidate depth on train sample
make aspect      # run selected aspect depth over QASPER validation
make gap-fill  # one cached gap review + bounded targeted retrieval per question
make answers   # generate cited answers from the gap-filled evidence
make answers-all # cited answers for every retrieval system (results/answers_v2_*)
make answer-eval # official QASPER token F1 overall and by answer type
make data-musique # download/build deterministic 200-tune and 1,000-dev MuSiQue samples
make musique-retrieval # BM25, dense, RRF, BGE, and MMR on pooled MuSiQue corpus
make musique-analysis # summarize retrieval metrics and compare systems by hop count
make musique-dry-run # count uncached aspect/answer requests without API calls
make answer-eval-all # compare answer F1 by type across configurations
make bootstrap # compare retrieval runs with paired bootstrap tests
make tables    # generate LaTeX tables and Recall@k plots
make retrieval-runs SPLIT=test # BM25, dense, hybrid, rerank and MMR on one split (no API)
make official-check # compare our Answer F1 with QASPER's official evaluator
make efficiency # per-stage latency, index build time, LLM calls/tokens/cost
```
LLM targets (`tune-aspect`, `aspect`, `gap-fill`, `answers-all`) accept `--dry-run` via `ASPECT_ARGS`/`ANSWERS_ARGS` and stop before more than 200 uncached requests unless given `--allow-large-run`.

## Layout
```
src/data/        QASPER and MuSiQue loading, chunking, gold-evidence mapping
src/retrieval/   Retriever interface (base.py); BM25, dense, hybrid, rerank go here
src/selection/   evidence-set selection (MMR, aspect coverage, gap filling)
src/llm/         Claude client + response cache
src/eval/        run files (runs.py) and metrics (metrics.py)
scripts/         command-line entry points (python -m scripts.<name>)
data/sample/     20 val questions + their papers' chunks (committed, for quick dev/tests)
runs/            run files, one per system and split
results/         metric JSONs, tables, figures
```
`data/raw`, `data/processed`, `indexes/`, `cache/` and `.env` are gitignored. Scripts rebuild them.

## Report-to-code and evidence map

| Report component | Implementation | Reproducible evidence |
|---|---|---|
| QASPER loading, chunking, and evidence mapping | `src/data/qasper.py`; `scripts/download_qasper.py`; `scripts/build_qasper.py` | `results/data_stats.json`; `make data` |
| MuSiQue-Ans sampling, pooled corpus, and evidence mapping | `src/data/musique.py`; `scripts/download_musique.py`; `scripts/build_musique.py` | `results/musique_data_stats.json`; `make data-musique` |
| Sparse BM25 and parameter tuning | `src/retrieval/bm25.py`; `scripts/tune_bm25.py`; `scripts/run_retrieval.py` | `runs/bm25_val.jsonl`; `results/bm25_tuning.json`; `results/bm25_val.json` |
| Dense MiniLM + FAISS | `src/retrieval/dense.py`; `scripts/run_retrieval.py` | `runs/dense_val.jsonl`; `results/dense_val.json` |
| Hybrid retrieval and cross-encoder reranking | `src/retrieval/hybrid.py`; `src/retrieval/rerank.py`; `scripts/run_hybrid.py`; `scripts/run_rerank.py` | `runs/hybrid_val.jsonl`; `runs/rerank_val.jsonl`; `results/hybrid_val.json`; `results/rerank_val.json`; `results/retrieval_val.md` |
| Evidence-set selection and gap handling | `src/selection/mmr.py`; `src/selection/gap_fill.py`; `src/selection/aspect.py`; `scripts/run_mmr.py`; `scripts/run_gap_fill.py`; `scripts/run_aspect_pilot.py`; `scripts/run_aspect_selection.py`; `scripts/tune_aspect.py` | `runs/mmr_val.jsonl`; `runs/gap_fill_val.jsonl`; `results/mmr_tuning.json`; `results/mmr_drop_analysis_val.md`; `results/aspect_pilot_val.json` |
| Cited answers and answer scoring | `src/llm/prompts.py`; `src/llm/parsing.py`; `scripts/generate_answers.py`; `src/eval/answers.py`; `scripts/evaluate_answers.py` | `results/answers_v2_<system>_<split>.jsonl`; `results/answer_eval_<split>.json`; `scripts/check_official_f1.py` |
| MuSiQue answer generation and EM/F1 by hop | `scripts/generate_answers.py`; `src/eval/musique_answers.py`; `scripts/evaluate_answers.py` | `results/answers_musique_{rerank,aspect}_val.jsonl`; `results/answers_musique_{rerank,aspect}_val_metadata.json`; `results/answer_eval_musique_val.json` |
| Retrieval metrics, significance, and figures | `src/eval/metrics.py`; `src/eval/bootstrap.py`; `scripts/bootstrap.py`; `scripts/make_tables.py` | `results/bootstrap_val.json`; `results/retrieval_val.tex`; `results/complete_recall_at_k_val.png` |
| MuSiQue retrieval and hop analysis | `scripts/analyze_musique_results.py`; `scripts/bootstrap.py` | `runs/*_musique_val.jsonl`; `results/*_musique_val.json`; `results/musique_analysis_val.json`; `results/bootstrap_musique_val.json` |
| LLM caching, usage, cost, and efficiency | `src/llm/client.py`; `scripts/llm_usage.py`; `scripts/estimate_cost.py`; `scripts/measure_efficiency.py` | `results/cost_estimate.json`; `results/efficiency_<split>.json` |

## AI usage

Parts of this code were written with AI coding assistants (Claude Code, OpenAI Codex) and reviewed and tested by the team.

## Data contract
| File | Row schema |
|---|---|
| `data/processed/qasper_{train,val,test}_chunks.jsonl` | `chunk_id, paper_id, section, position, type ("paragraph"/"caption"), text` |
| `data/processed/qasper_{train,val,test,tune}_questions.jsonl` | `question_id, paper_id, question, answer_type, evidence_sets: [[chunk_id]], is_multi` |
| `runs/{system}_{split}.jsonl` | QASPER: `question_id, ranked: [chunk_id], scores: [float]` |
| `runs/{system}_musique_{split}.jsonl` | MuSiQue, using the same standard run schema |

- Splits: `val` = QASPER dev, our milestone evaluation set. `tune` = 300 train questions (seed 6400) for hyperparameter tuning. `train` = all train questions.
- MuSiQue uses a deterministic 200-question train sample (`tune`) and 1,000-question dev sample (`val`), stratified by hop count with seed 6400. Candidate paragraphs are deduplicated into one split-wide retrieval pool.
- QASPER retrieval is per paper; MuSiQue retrieval uses a deduplicated split-wide corpus. A retriever implements `retrieve(question, paper_id, k) -> [(chunk_id, score)]` (`src/retrieval/base.py`). `run_retriever` and `save_run` write the run file. `python -m scripts.evaluate --run runs/<system>_val.jsonl --split val` scores a QASPER run; add `--dataset musique` for MuSiQue.

## Metrics
Complete Evidence Recall@k, Evidence Recall@k, Precision@k, Hit@k (k = 1, 3, 5, 10) and MRR.
- Each metric is scored per annotator evidence set, keeping the max.
- Results are reported overall and split into single- and multi-evidence questions.
- See the docstring of `src/eval/metrics.py` for the exact definitions.

## MuSiQue validation results

On the 1,000-question validation sample, aspect selection improves retrieval over the BGE reranker. The paired bootstrap uses 1,000 question-level resamples with seed 6400; aspect gains +0.119 in Complete Evidence Recall@5 over reranking (95% CI [+0.100, +0.140], Holm-adjusted p = 0.048).

| Retrieval system | Complete Evidence Recall@5 | Evidence Recall@5 | Hit@5 | MRR |
|---|---:|---:|---:|---:|
| BM25 | 0.079 | 0.371 | 0.735 | 0.613 |
| Dense | 0.135 | 0.491 | 0.892 | 0.753 |
| Hybrid | 0.128 | 0.480 | 0.888 | 0.735 |
| BGE reranker | 0.240 | 0.597 | 0.948 | 0.874 |
| Aspect selection | 0.359 | 0.685 | 0.975 | 0.907 |

Cited answers were generated from the five selected passages for the reranker and aspect systems. Both scored all 1,000 questions; answer quality falls as the number of supporting hops increases.

| Evidence system | Answer EM | Answer F1 | 2-hop F1 | 3-hop F1 | 4-hop F1 |
|---|---:|---:|---:|---:|---:|
| BGE reranker | 0.152 | 0.220 | 0.295 | 0.185 | 0.052 |
| Aspect selection | 0.213 | 0.307 | 0.377 | 0.282 | 0.134 |

Full retrieval and answer metrics by hop are in `results/musique_analysis_val.json` and `results/answer_eval_musique_val.json`; generation counts and LLM usage are in the answer metadata files listed above.
The local LLM cache records approximately $0.77 in Batch API costs for MuSiQue aspect selection and these two answer runs, including answer-format retries.

## LLM calls
Only the answer-generation and aspect/gap-filling steps call Claude; retrieval and evaluation never do.
```python
from src.llm.client import LLMClient, response_text
llm = LLMClient()                      # default model claude-haiku-5-5, effort low
r = llm.complete("Question ...", system="...", tag="answer")
print(response_text(r))
```
- Key: copy `.env.example` to `.env` and add your own key.
- Every response is cached in `cache/llm.sqlite`, keyed on the exact request, so repeat runs are free and identical.
- `LLM_OFFLINE=1` reads only from the cache (no key needed) and raises `CacheMiss` on anything new.
- `complete_batch` sends uncached requests through the Batch API (50% off).
- `make llm-usage` totals calls, tokens and cost from the cache. `make cost` estimates the full-project cost.

## Git workflow
- Work on a feature branch and open a PR into `main`; a teammate reviews before merging.
- API keys live only in your local `.env` (see `.env.example`). Never commit them.
