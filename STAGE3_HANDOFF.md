# Stage 3 — MuSiQue benchmark handoff

Branch: `stage3-musique` · Base: `origin/stage2-qasper` · Date: 2026-12-06

## Status

The deterministic MuSiQue-Ans data pipeline and all no-API retrieval experiments are complete. The paid aspect-selection and answer-generation runs remain pending; the API cache dry-runs confirmed 1,000 uncached aspect requests and 1,000 uncached answer requests for each selected answer system. No MuSiQue API requests were sent in this stage.

## Dataset and protocol

- Source: MuSiQue-Ans train and dev JSONL files from the pinned Hugging Face mirror revision `a7d9f9a`.
- SHA-256: train `83a75b1e11e4e9bb8f8308e72ac40ca617ae4431b3a0d955b61cab259248490a`; dev `15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b`.
- Deterministic, hop-stratified samples (seed 6400): 200 train questions for `tune`; 1,000 dev questions for `val`.
- Hop distribution: tune 144 two-hop / 44 three-hop / 12 four-hop; val 518 / 314 / 168.
- Each question contributes its 20 paragraphs to a deduplicated split-wide corpus. Tune has 3,572 unique chunks; val has 11,650. Gold support paragraphs are mapped by stable content hash and checked against decomposition support indices.
- The same BM25 `k1=0.8, b=0.4`, dense MiniLM, RRF (`k=60`, top 30/source), BGE reranker, MMR (`lambda=1.0`), and aspect depth 20 selected for QASPER are reused. Retrieval budget is top 5 for primary comparisons.

## Completed retrieval results

| system | CR@5 | Recall@5 | Hit@5 | MRR |
|---|---:|---:|---:|---:|
| BM25 | 0.079 | 0.371 | 0.735 | 0.613 |
| Dense MiniLM | 0.135 | 0.491 | 0.892 | 0.753 |
| Hybrid RRF | 0.128 | 0.480 | 0.888 | 0.735 |
| RRF + BGE | **0.240** | **0.597** | **0.948** | **0.874** |
| MMR (`lambda=1`) | 0.240 | 0.597 | 0.948 | 0.874 |

The full metric JSONs include hop-2/3/4 breakdowns. Paired bootstrap (1,000 resamples, seed 6400, Holm correction) finds BGE significantly above hybrid overall in CR@5 (`+0.112`, adjusted `p=0.036`). The hybrid-versus-dense CR@5 difference is not significant. MMR equals BGE under the frozen QASPER setting.

## Next steps for Stage 4 owner

1. Confirm the shared API budget. Planned paid evaluation is aspect selection on 1,000 questions, then cited answer generation for reranker and aspect runs (2,000 questions total). Estimated combined Batch cost is about `$0.30–$0.45`; verify with the current prompts/cache before submission.
2. Run `python -m scripts.run_aspect_selection --dataset musique --split val --candidate-k 20 --allow-large-run`. Then compare `rerank_musique_val` with `aspect_musique_val` using `python -m scripts.bootstrap --dataset musique --split val` and refresh `python -m scripts.analyze_musique_results`.
3. Generate answers for `runs/rerank_musique_val.jsonl` and `runs/aspect_musique_val.jsonl`, each with `scripts.generate_answers --dataset musique --split val --allow-large-run` after confirming the shared API budget. Evaluate both with `scripts.evaluate_answers --dataset musique --split val`.
4. Record Answer EM/F1 overall and by hop, actual API tokens/cost by `musique-*` usage tag, aspect/reranker retrieval comparison, and limitations in the final report.
5. Run `make test`, resolve failures, and provide the completed handoff.

## API SDK issue and workaround

The local Anthropic SDK (`anthropic==2.3.0`) import repeatedly stalled while loading generated type modules, including during the first paid Batch API initialization. The stalled process was interrupted before a request was submitted. `src/llm/client.py` now imports the SDK lazily, so local dry-runs work, but an actual SDK initialization still needs validation. Do not claim the aspect or QA experiments are complete until Batch outputs and evaluation artifacts exist.

## Reproduction

```bash
make data-musique
make musique-retrieval
make musique-analysis
make test
```

The retrieval run/score artifacts and results are committed with this branch. Raw downloads, processed data, dense indexes, reranker cache, `.env`, and LLM cache are local and gitignored.
