# CS 6400 Group 15: Evidence-Set Selection for RAG

Retrieval over QASPER that selects a *set* of paragraphs covering a question, compared against sparse (BM25) and dense (MiniLM + FAISS) baselines. The current checked-in evaluation artifacts cover QASPER dev/validation; MuSiQue was in the plan but is not implemented in this checkout.

Team: Akshar Ravichandran, Ananya Shetty, Anish Lodh, Dattathreya Kansal.

## Quick start
```bash
make setup     # .venv + pinned deps (Python 3.11+, developed on 3.12)
make data      # download QASPER v0.3, build chunks/questions, print stats
make test      # unit tests (run without `make data`, using data/sample/)
make sanity    # oracle + random runs on val, evaluated
make baselines # run BM25 and Dense on val (k=50) & evaluate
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
make answers-all # generate cited answers for all saved retrieval configurations
make answer-eval # official QASPER token F1 overall and by answer type
make answer-eval-all # compare answer F1 by type across configurations
make bootstrap # compare retrieval runs with paired bootstrap tests
make tables    # generate LaTeX tables and Recall@k plots
```

## Layout
```
src/data/        QASPER loading, chunking, gold-evidence mapping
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
| Sparse BM25 and parameter tuning | `src/retrieval/bm25.py`; `scripts/tune_bm25.py`; `scripts/run_retrieval.py` | `runs/bm25_val.jsonl`; `results/bm25_tuning.json`; `results/bm25_val.json` |
| Dense MiniLM + FAISS | `src/retrieval/dense.py`; `scripts/run_retrieval.py` | `runs/dense_val.jsonl`; `results/dense_val.json` |
| Hybrid retrieval and cross-encoder reranking | `src/retrieval/hybrid.py`; `src/retrieval/rerank.py`; `scripts/run_hybrid.py`; `scripts/run_rerank.py` | `runs/hybrid_val.jsonl`; `runs/rerank_val.jsonl`; `results/hybrid_val.json`; `results/rerank_val.json`; `results/retrieval_val.md` |
| Evidence-set selection and gap handling | `src/selection/mmr.py`; `src/selection/gap_fill.py`; `src/selection/aspect.py`; `scripts/run_mmr.py`; `scripts/run_gap_fill.py`; `scripts/run_aspect_pilot.py`; `scripts/run_aspect_selection.py`; `scripts/tune_aspect.py` | `runs/mmr_val.jsonl`; `runs/gap_fill_val.jsonl`; `results/mmr_tuning.json`; `results/mmr_drop_analysis_val.md`; `results/aspect_pilot_val.json` |
| Cited answers and answer scoring | `src/llm/prompts.py`; `src/llm/parsing.py`; `scripts/generate_answers.py`; `src/eval/answers.py`; `scripts/evaluate_answers.py` | `results/answers_gap_fill_val.jsonl`; `results/answers_gap_fill_val_answer_eval.json`; full Stage 1 output pending (see `stage1.md`) |
| Retrieval metrics, significance, and figures | `src/eval/metrics.py`; `src/eval/bootstrap.py`; `scripts/bootstrap.py`; `scripts/make_tables.py` | `results/bootstrap_val.json`; `results/retrieval_val.tex`; `results/complete_recall_at_k_val.png` |
| LLM caching, usage, and cost estimates | `src/llm/client.py`; `scripts/llm_usage.py`; `scripts/estimate_cost.py` | `results/cost_estimate.json`; actual usage requires local `cache/llm.sqlite` |

Run files and results above are the saved QASPER dev/validation artifacts. The current repository does not contain a MuSiQue data loader, evaluation run, or results, so do not report it as a completed second benchmark.

See [stage1.md](stage1.md) for the current final-project stage breakdown, Stage 1 details, and the MuSiQue Stage 2 handoff. Use the project history and team contribution assessment for individual attribution. Disclose substantial AI-assisted code in this README and add the required AI Usage Statement to the final report with the tools used and how outputs were reviewed.

## AI usage disclosure

OpenAI Codex was used to review the current repository, implement the final Stage 1 aspect/QA changes, and draft the Stage 1 handoff in this update. The team should add any AI tools used during earlier implementation or writing, identify affected components, and verify all generated code and claims before submission.

## Data contract
| File | Row schema |
|---|---|
| `data/processed/qasper_{train,val}_chunks.jsonl` | `chunk_id, paper_id, section, position, type ("paragraph"/"caption"), text` |
| `data/processed/qasper_{train,val,tune}_questions.jsonl` | `question_id, paper_id, question, answer_type, evidence_sets: [[chunk_id]], is_multi` |
| `runs/{system}_{split}.jsonl` | `question_id, ranked: [chunk_id] (best first), scores: [float]` |

- Splits: `val` = QASPER dev, our milestone evaluation set. `tune` = 300 train questions (seed 6400) for hyperparameter tuning. `train` = all train questions.
- Retrieval is per paper. A retriever implements `retrieve(question, paper_id, k) -> [(chunk_id, score)]` (`src/retrieval/base.py`). `run_retriever` and `save_run` write the run file. `python -m scripts.evaluate --run runs/<system>_val.jsonl --split val` scores it.

## Metrics
Complete Evidence Recall@k, Evidence Recall@k, Precision@k, Hit@k (k = 1, 3, 5, 10) and MRR.
- Each metric is scored per annotator evidence set, keeping the max.
- Results are reported overall and split into single- and multi-evidence questions.
- See the docstring of `src/eval/metrics.py` for the exact definitions.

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
