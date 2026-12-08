# Evidence-Set Selection for Retrieval-Augmented QA (CS 6400 Group 15)

Akshar Ravichandran, Ananya Shetty, Anish Lodh, Dattathreya Kansal

This repository implements the system and experiments in our final report. We compare BM25 and dense retrieval, RRF fusion, BGE cross-encoder reranking, and three ways of selecting a five-passage evidence set (MMR, LLM aspect selection, and one-step gap filling) on QASPER and MuSiQue. This README maps each report section, table, and figure to the code and result files behind it.

## Setup
```bash
make setup         # .venv with pinned dependencies (Python 3.11+, developed on 3.12)
make data          # download QASPER v0.3 (train/dev/test) and build chunks + questions
make data-musique  # download MuSiQue-Ans and build the 200-question tune and 1,000-question val samples
make test          # unit tests (use the committed data/sample/; no data download or API key needed)
```
Datasets, indexes, and model caches are not committed; the commands above download or rebuild them. Steps that call Claude (aspect selection, gap filling, answer generation) need an Anthropic key in `.env` (copy `.env.example`). Every run, metric, and answer file the report cites is committed under `runs/` and `results/`, so the reported numbers can be checked without rerunning paid steps.

## Repository layout
```
src/data/        dataset loading, chunking, gold-evidence mapping (QASPER, MuSiQue)
src/retrieval/   BM25, dense (MiniLM + FAISS), RRF fusion, BGE cross-encoder reranking
src/selection/   evidence-set selection: MMR, aspect selection, gap-filling candidates
src/llm/         Claude client with exact-request cache, prompts, response parsing
src/eval/        retrieval metrics, answer F1/EM, paired bootstrap
scripts/         experiment entry points (python -m scripts.<name>, wrapped by make targets)
runs/            ranked passages per system and split: {question_id, ranked, scores}
results/         metrics, answers, significance tests, tables, and figures
data/sample/     small committed QASPER subset used by the tests
```

## Report-to-code map

**§2.1 System Architecture (Figure 1)**
- `src/data/qasper.py::chunk_paper`: one chunk per paragraph and per figure/table caption, with ID `paper::section::position`.
- `src/data/qasper.py::EvidenceMapper.map`: maps gold evidence strings to chunks (exact, then containment, then RapidFuzz ratio ≥ 90) and skips section headings; `build_split` builds each split.
- `src/data/musique.py::stratified_sample`, `build_split`: hop-stratified samples and the deduplicated split-wide passage pool.
- `src/retrieval/base.py::Retriever`, `run_retriever`: shared retriever interface and run-file writer, so every system uses the same chunks, corpus, and evidence budget.

**§2.2 Proposed Approach**
- Sparse index: `src/retrieval/bm25.py::BM25Retriever` (k1 = 0.8, b = 0.4); grid search in `scripts/tune_bm25.py`.
- Dense index: `src/retrieval/dense.py::DenseRetriever` (MiniLM embeddings, normalized, FAISS inner product).
- Fusion: `src/retrieval/hybrid.py::reciprocal_rank_fusion` (k = 60, top 30 from each list), `fuse_runs`.
- Reranking: `src/retrieval/rerank.py::CrossEncoderScorer`, `rerank_question`, with scores cached by `ScoreCache`.
- Redundancy-aware selection: `src/selection/mmr.py::mmr_select`, `normalize_relevance`; λ sweep in `scripts/tune_mmr.py`.
- Aspect selection: prompt `ASPECT_SELECTION_SYSTEM` / `aspect_selection_prompt` in `src/llm/prompts.py`; output parsing in `src/selection/aspect.py::parse_aspect_selection`; ordering and fill to five in `src/selection/aspect.py::assemble_selection`; batching, retry, and fallback in `scripts/run_aspect_selection.py::run_aspect_selection`; depth tuning in `scripts/tune_aspect.py`.
- Gap filling: review prompt `gap_review_prompt` in `src/llm/prompts.py`, `src/llm/parsing.py::parse_gap_review`, follow-up retrieval in `src/selection/gap_fill.py::followup_candidates`, pipeline in `scripts/run_gap_fill.py`.
- Cited answers: `answer_prompt` / `ANSWER_SYSTEM` in `src/llm/prompts.py`; `src/llm/parsing.py::parse_cited_answer`, `recover_cited_answer_text`; generation and provenance records (chunk ID, section, paragraph text) in `scripts/generate_answers.py`.

**§2.3 Implementation Decisions**
- `src/llm/client.py::LLMClient`: Claude Haiku 5.5 at low effort, Batch API, SQLite exact-request cache (`open_cache`), request and spend limits (`request_limit_error`, `estimate_cost_upper_bound`), and usage accounting (`usage_summary`).

**§3.1 Benchmarks and Workloads**
- Split construction: `scripts/build_qasper.py`, `scripts/build_musique.py`. Counts: `results/data_stats.json`, `results/musique_data_stats.json`.

**§3.2 Baselines, Metrics, and Environment**
- Retrieval metrics (Complete Evidence Recall@k, Recall@k, Precision@k, Hit@k, MRR; max over annotators): `src/eval/metrics.py::score_question`, `evaluate`; CLI `scripts/evaluate.py`.
- QASPER Answer F1: `src/eval/answers.py::evaluate_answers`, `token_f1_score`; answers are extracted for scoring by `src/llm/parsing.py::answer_for_scoring`. `scripts/check_official_f1.py` runs QASPER's official evaluator on the same predictions.
- MuSiQue EM/F1 by hop: `src/eval/musique_answers.py::evaluate_musique_answers`.
- Paired bootstrap with Holm correction: `src/eval/bootstrap.py::paired_bootstrap`, `holm_adjust`, `compare_results`; CLI `scripts/bootstrap.py`.
- Latency and LLM cost: `scripts/measure_efficiency.py`, `scripts/llm_usage.py`.

**§4 Evaluation and §5 Lessons Learned**: see the next table.

## Tables, figures, and supporting results

| Report item | Result files | Produced by |
|---|---|---|
| Table 1: QASPER test retrieval and Answer F1 | `results/{bm25,dense,hybrid,rerank,mmr,gap_fill,aspect}_test.json`, `results/retrieval_test.md`, `results/answer_eval_test.json` | `make retrieval-runs SPLIT=test`, `make aspect SPLIT=test`, `make gap-fill SPLIT=test`, `make answers-all SPLIT=test`, `make answer-eval-all SPLIT=test` |
| §4.1 confidence intervals and p-values | `results/bootstrap_test.json`, `results/bootstrap_musique_val.json` | `make bootstrap SPLIT=test`, `make musique-analysis` |
| §4.1 validation ordering | `results/{bm25,dense,hybrid,rerank,aspect}_val.json` | same targets with `SPLIT=val` |
| Figure 2: Complete Evidence Recall@k | `results/complete_recall_at_k_test.png` | `make tables SPLIT=test` |
| Table 2: MuSiQue retrieval | `results/{bm25,dense,hybrid,rerank,aspect}_musique_val.json`, `results/musique_analysis_val.json` | `make musique-retrieval`, `make musique-aspect`, `make musique-analysis` |
| Table 3: Answer F1 by type; official evaluator check | `results/answer_eval_test.json`, `results/answers_v2_{rerank,gap_fill,aspect}_test_official_check.json` | `make answer-eval-all SPLIT=test`, `python -m scripts.check_official_f1 --split test --predictions <answers file>` |
| Table 4: MuSiQue EM/F1 by hop | `results/answer_eval_musique_val.json`, `results/answers_musique_{rerank,aspect}_val.jsonl` | `make musique-answers`, `make musique-answer-eval` |
| §4.2 provenance examples | `results/answers_v2_aspect_test.jsonl` and `answers_v2_rerank_test.jsonl` (question IDs `397a1e85…`, `baad4b6f…`) | `make answers-all SPLIT=test` |
| Table 5: latency; API cost | `results/efficiency_test.json`; answer `*_metadata.json` files | `make efficiency SPLIT=test`, `make llm-usage` |
| §4.3 MMR negative result | `results/mmr_tuning.json`, `results/mmr_drop_analysis_lambda0.7_val.md` | `make tune-mmr`, `make mmr-analysis` |
| §4.3 gap filling | `results/gap_fill_test.json`, `results/gap_fill_feedback_test.jsonl` | `make gap-fill SPLIT=test` |
| §4.3 candidate depth | `results/aspect_tuning.json` | `make tune-aspect` |
| Table 6 and §4.3 error analysis, abstention rates | `results/error_analysis_test.json`, `results/musique_analysis_val.json` | `make error-analysis` |
| §2.2 BM25 tuning | `results/bm25_tuning.json` | `make tune-bm25` |

Paid targets accept `ASPECT_ARGS=--dry-run`, `GAP_FILL_ARGS=--dry-run`, or `ANSWERS_ARGS=--dry-run`, which count uncached requests without calling the API. `LLM_OFFLINE=1` replays responses from a local cache and fails on any cache miss. The frozen aspect depth is `ASPECT_DEPTH=20`.

## Our code and reused components

All code in `src/`, `scripts/`, and `tests/` was written by our team. This includes data preparation and evidence mapping, RRF fusion, MMR, aspect selection, gap filling, prompts and response parsing, the LLM client and cache, all evaluation metrics, the bootstrap tests, and the experiment scripts. No third-party source code is copied into the repository.

We reuse these components through their public interfaces:

| Component | Used for | Source |
|---|---|---|
| `rank_bm25` | BM25 scoring inside `BM25Retriever` | Robertson & Zaragoza (2009) |
| Sentence Transformers, `sentence-transformers/all-MiniLM-L6-v2` | dense embeddings | Reimers & Gurevych (2019) |
| FAISS (`faiss-cpu`) | inner-product vector search | Johnson et al. (2021) |
| Hugging Face Transformers, `BAAI/bge-reranker-v2-m3` (pinned revision) | cross-encoder scores | Chen et al. (2024) |
| Anthropic Messages and Batch APIs, Claude Haiku 5.5 | aspect selection, gap review, answers | Anthropic |
| RapidFuzz | fuzzy evidence matching | — |
| QASPER official evaluator (`qasper_evaluator.py`) | downloaded with the test release and run unmodified by `scripts/check_official_f1.py`; not committed | Dasigi et al. (2021) |

Datasets: QASPER v0.3 (Dasigi et al., 2021) and MuSiQue-Ans v1.0 (Trivedi et al., 2022), both CC BY 4.0. Algorithms we implemented from the literature: reciprocal rank fusion (Cormack et al., 2009), maximal marginal relevance (Carbonell & Goldstein, 1998), aspect-based diversification (Santos et al., 2010), and single-step iterative retrieval inspired by IRCoT (Trivedi et al., 2023). Full citations are in the report.

## AI usage
ChatGPT and Claude Code assisted with coding and testing and with verifying the report.

The team designed the method and experiments, reviewed all AI-assisted code through pull requests, and checked it with the unit tests. Our Answer F1 implementation matches QASPER's official evaluator exactly. Every number in the report was cross-checked against the committed result files in `results/`.
