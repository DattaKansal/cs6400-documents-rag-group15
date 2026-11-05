# CS 6400 Group 15: Evidence-Set Selection for RAG

Retrieval over QASPER (and MuSiQue later) that selects a *set* of paragraphs covering a question, compared against sparse (BM25) and dense (MiniLM + FAISS) baselines.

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
make gap-fill  # one cached gap review + bounded targeted retrieval per question
make answers   # generate cited answers from the gap-filled evidence
make answer-eval # official QASPER token F1 overall and by answer type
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
