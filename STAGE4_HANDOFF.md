# Stage 4 — Evidence-set selection + feedback analysis (Akshar)

Branch: `stage4-set-selection` (based directly on `origin/stage3-hybrid-rerank`) · Date: 2026-11-04

## 1. What I built

| File | What it does | Status |
|---|---|---|
| `src/selection/mmr.py` | Deterministic greedy MMR with min-max/rank relevance normalization, clipped MiniLM cosine redundancy, strict validation and stable ties | done |
| `src/selection/io.py` | Strict Stage 3 score-export and Stage 2 embedding-index loaders | done |
| `scripts/tune_mmr.py` | Sweeps 11 λ values × 2 normalization policies on the 300-question `tune` split | done |
| `scripts/run_mmr.py` | Reorders the full BGE candidate union and writes a standard run plus reproducibility metadata | done |
| `scripts/analyze_mmr_drops.py` | Counts gold paragraphs entering/leaving top 5 and emits a table plus three qualitative drop examples | done |
| `runs/mmr_val.jsonl` | Tuned MMR validation run (λ=1.0, min-max) | done |
| `runs/mmr_lambda0.7_val.jsonl` | Clearly labeled diagnostic diversification run; not the selected system | done |
| `results/mmr_tuning.json` | Complete tune-only sweep with overall/single/multi metrics | done |
| `results/mmr_{,lambda0.7_}val.json` | Full validation metrics for selected and diagnostic settings | done |
| `results/mmr_drop_analysis*.{json,md}` | Selected-setting and λ=0.7 gold-drop analyses | done |
| `src/selection/aspect.py`, `scripts/run_aspect_pilot.py` | Fixed, cached 30-multi-question aspect-coverage pilot using the Batch API | done |
| `src/llm/prompts.py` | Adds a strict-JSON complementary aspect/evidence selection prompt | done |
| `tests/test_mmr.py`, `tests/test_aspect.py` | MMR math/ties/validation/alignment, tuning objective, drop analysis, pilot parsing/sampling | passing |
| `Makefile`, `README.md` | Adds `tune-mmr`, `mmr`, `mmr-analysis`, and `aspect-pilot` commands | done |

The Stage 1 cache, usage accounting, and cost tracking are reused unchanged. No LLM call is part of the MMR experiment.

## 2. How to run (from a clean clone)

```bash
git fetch origin
git switch stage4-set-selection
make setup
make data
HF_HUB_OFFLINE=1 make test       # 61 passed with post-milestone modules

# Recreate tune-only inputs. The BGE step is resumable through cache/rerank.sqlite.
.venv/bin/python -m scripts.run_retrieval --system bm25 --split tune
.venv/bin/python -m scripts.run_retrieval --system dense --split tune
.venv/bin/python -m scripts.run_rerank --split tune

make tune-mmr                     # choose λ/normalization only on tune
make mmr                          # selected λ=1.0 validation run + evaluation
make mmr-analysis                 # selected-setting gold-drop analysis

# Reproduce the explanatory, non-selected λ=0.7 diagnostic:
.venv/bin/python -m scripts.run_mmr --split val --lambda 0.7 \
  --out runs/mmr_lambda0.7_val.jsonl
.venv/bin/python -m scripts.evaluate --run runs/mmr_lambda0.7_val.jsonl --split val
.venv/bin/python -m scripts.analyze_mmr_drops --split val \
  --mmr runs/mmr_lambda0.7_val.jsonl \
  --out results/mmr_drop_analysis_lambda0.7_val.json
```

The optional pilot requires the shared key in `.env`:

```bash
make aspect-pilot                 # 30 Batch API calls, cached with tag aspect-pilot
LLM_OFFLINE=1 make aspect-pilot   # exact cache-only replay
```

## 3. Method and data contract

For each question, Stage 4 reads the complete Stage 3 union from `runs/rerank_scores_<split>.jsonl`, not the truncated top-50 ranking. BGE raw logits are normalized within the question to `[0,1]`. MiniLM chunk vectors are loaded from `indexes/dense_<split>.npz`, normalized to unit length, and used only for redundancy.

At each step the selector chooses

```text
MMR(d) = λ · normalized_BGE(d)
         - (1 - λ) · max(0, max cosine(d, already_selected)).
```

Negative cosine is clipped to zero because semantic opposition is not redundancy. Exact ties preserve Stage 3's fused candidate order. The selector reorders the same candidate set and returns the same evidence budgets, so comparisons remain fair.

The sweep uses λ ∈ {0.0, 0.1, ..., 1.0} with min-max and rank normalization. The primary selection objective is overall Complete Recall@5; multi-evidence Complete Recall@5 and overall Recall@5 break ties. No validation metric selects a parameter.

## 4. Results

### Tune selection (`n=300`, including 104 multi-evidence)

| normalization | λ | overall CR@5 | overall R@5 | multi CR@5 | multi R@5 |
|---|---:|---:|---:|---:|---:|
| min-max | 0.5 | 0.450 | 0.539 | 0.067 | 0.323 |
| min-max | 0.7 | 0.527 | 0.613 | 0.144 | 0.391 |
| min-max | 0.8 | 0.530 | 0.608 | 0.154 | 0.378 |
| min-max | 0.9 | 0.537 | 0.615 | 0.164 | 0.388 |
| **min-max** | **1.0** | **0.540** | **0.619** | **0.164** | **0.390** |

The sweep selects λ=1.0. This is a valid negative result: after BGE reranking, penalizing MiniLM similarity does not improve tune Complete Recall@5. λ=1.0 exactly reproduces the BGE ranking while still exercising the MMR implementation and run contract.

### Validation benchmark (`n=923`)

| subset | system | CR@5 | R@5 | P@5 | Hit@5 | MRR |
|---|---|---:|---:|---:|---:|---:|
| overall | RRF + BGE | 0.566 | 0.637 | 0.174 | 0.736 | 0.537 |
| overall | **Tuned MMR (λ=1.0)** | **0.566** | **0.637** | **0.174** | **0.736** | **0.537** |
| single | Tuned MMR (λ=1.0) | 0.695 | 0.719 | 0.164 | 0.747 | 0.545 |
| multi | Tuned MMR (λ=1.0) | 0.161 | 0.382 | 0.204 | 0.701 | 0.511 |

The selected system is intentionally identical to BGE because tune selected λ=1.0. It neither improves nor degrades validation performance.

### Diagnostic diversification (λ=0.7; not selected)

| subset | CR@5 | R@5 | P@5 | Hit@5 | MRR |
|---|---:|---:|---:|---:|---:|
| overall | 0.569 | 0.644 | 0.177 | 0.749 | 0.536 |
| single | 0.701 | 0.727 | 0.167 | 0.757 | 0.543 |
| multi | 0.156 | 0.387 | 0.209 | 0.723 | 0.515 |

These validation numbers are explanatory only and were not used to replace the tune-selected setting. λ=0.7 raises overall CR@5 by 0.003 and R@5 by 0.007, but lowers multi CR@5 by 0.004. This mixed behavior agrees with the tune decision not to claim a reliable MMR improvement.

## 5. Gold-drop feedback analysis

The selected λ=1.0 run changes no ranks, so it drops and gains zero gold paragraphs. To examine the failure mechanism requested in feedback 3, the λ=0.7 diagnostic compares top 5 against BGE using the union of all annotator evidence sets:

| subset | n | questions with gold dropped | questions with gold gained | gold paragraphs dropped | gold paragraphs gained |
|---|---:|---:|---:|---:|---:|
| overall | 923 | 37 | 50 | 37 | 52 |
| single | 699 | 20 | 28 | 20 | 29 |
| multi | 224 | 17 | 22 | 17 | 23 |

Three representative dropped paragraphs are recorded with full text in `results/mmr_drop_analysis_lambda0.7_val.md`:

1. **Encoder architecture** (`fa527bec...`): MMR drops the paragraph that explicitly describes the character embeddings and LSTM encoder/decoder.
2. **Source and target domains** (`9176d2ba...`): MMR drops the experimental paragraph specifying source-domain training and target-domain evaluation.
3. **End-to-end speech recognition model** (`b8d7d05...`): MMR drops the paragraph enumerating the convolutional, bidirectional recurrent, softmax, and CTC architecture.

The error pattern is consistent: two paragraphs can be semantically similar because both discuss the same method or experiment, yet one contains a distinct gold detail. Generic embedding similarity therefore overestimates harmful redundancy.

## 6. Aspect-coverage pilot design and results

The pilot is fixed before execution:

- Population: 30 multi-evidence validation questions sampled with seed 6400.
- Candidate pool: BGE top 10; final evidence budget: 5.
- One strict-JSON Claude request per question identifies information needs and selects complementary paragraph numbers.
- Batch API mode is the default; requests use tag `aspect-pilot` and the existing exact-request SQLite cache.
- The script reports the same retrieval metrics for BGE top 5 and aspect-selected top 5 on exactly those questions.
- Invalid JSON, duplicate IDs, out-of-range IDs, missing cache rows, or incomplete candidate coverage fail loudly.

The fixed pilot completed after a three-question synchronous smoke test. The full run reused three cached responses and submitted 27 requests through the discounted Batch API.

| system | CR@5 | R@5 | P@5 | Hit@5 | MRR |
|---|---:|---:|---:|---:|---:|
| BGE top 5 | 0.133 | 0.354 | 0.213 | 0.667 | 0.490 |
| **Aspect selection** | **0.233** | **0.481** | **0.287** | **0.800** | **0.550** |

These are pilot results on 30 sampled multi-evidence questions, not estimates for all 923 validation questions. The 27 batch calls used 62,131 input and 2,445 output tokens and cost approximately $0.0037. Including the three synchronous aspect smoke calls, total aspect-pilot cost was approximately $0.0047.

## 7. Decisions and deviations from the proposal

- **Current Stage 4 versus original division of work:** the milestone handoffs define Stage 4 as MMR plus feedback analyses and an optional aspect pilot. The proposal separately assigns Dattathreya gap filling, prompts, answer generation, caching, and cost tracking. Those components are now complete and documented in `POST_MILESTONE_HANDOFF.md`.
- **Tune split instead of validation tuning:** later handoffs corrected the proposal's validation-tuning plan by creating a separate 300-question training sample. Stage 4 follows the stricter protocol.
- **Full candidate union:** selection reads all exported Stage 3 candidates rather than the standard top-50 file.
- **Score normalization:** raw BGE logits are unbounded and cannot be combined directly with cosine similarity. Both normalization policy and λ are swept on tune.
- **Negative result retained:** λ=1.0 is reported rather than choosing λ=0.7 after observing a small validation improvement.
- **Diagnostic run:** λ=0.7 exists solely to answer the gold-drop feedback question and is labeled everywhere as non-selected.

## 8. Known issues / gotchas

- `indexes/dense_val.npz` and `indexes/dense_tune.npz` are ignored and must be rebuilt locally. The committed run/metric artifacts do not require them for inspection.
- Creating tune BGE scores took 374.8 seconds for 11,454 pairs on Apple MPS after the model download. It is resumable through `cache/rerank.sqlite`.
- The MMR score stored beside each selected chunk is its score at selection time; it is not a calibrated probability and need not be monotonically decreasing.
- A λ=1.0 run has identical ranking metrics to BGE but stores normalized selection scores rather than raw BGE logits.
- Gold-drop counts use the union of annotator sets for interpretability, while official metrics continue to score each annotator set separately and take the maximum.
- Aspect-pilot output covers only the fixed 30-question sample and must not be passed to the full 923-question evaluator as though it were a complete run.

## 9. Remaining work

| Work | Status |
|---|---|
| MMR implementation, tests, tune sweep, validation run | done |
| Gold-drop table and three examples | done |
| 30-question aspect-pilot implementation/design | done |
| Aspect-pilot API execution and numeric results | done |
| Gap-filling retrieval | done; see post-milestone handoff |
| Final answer generation and QASPER Answer F1 | done; see post-milestone handoff |
| MuSiQue experiments | post-milestone |
| Overleaf integration | remaining |

## 10. Report notes

**Evidence-set selection.** We apply greedy Maximal Marginal Relevance to the complete RRF/BGE candidate union. Per-question BGE logits are normalized to `[0,1]`; redundancy is the maximum nonnegative MiniLM cosine similarity to an already selected paragraph. We sweep λ from 0 to 1 in increments of 0.1 and compare min-max with rank normalization on a separate 300-question training sample. The objective is Complete Evidence Recall@5, with multi-evidence complete recall and overall recall as tie breakers. The sweep selects λ=1.0, so the tuned method reduces to the BGE ranking. On the 923-question validation set it therefore retains BGE's Complete Recall@5 of 0.566, Recall@5 of 0.637, Hit@5 of 0.736, and MRR of 0.537. This negative result suggests that generic paragraph-level semantic similarity does not reliably distinguish redundant evidence from complementary paragraphs about the same experiment.

**Feedback analysis.** We additionally inspect λ=0.7 as a pre-labeled diagnostic, not as the selected system. Relative to BGE top 5, it removes 37 gold paragraphs and adds 52 across validation. Although overall Complete Recall@5 changes from 0.566 to 0.569, multi-evidence Complete Recall@5 changes from 0.161 to 0.156. Qualitative cases show that MMR often penalizes two paragraphs discussing the same model or experiment even when the second paragraph contains a distinct architecture, domain, or evaluation detail required by the annotation. This explains why stronger redundancy penalties fail to improve the tune objective.

**Aspect pilot and scope.** We run a fixed 30-question multi-evidence pilot in which Claude identifies question aspects and chooses five complementary paragraphs from BGE's top ten. Requests use strict JSON, the Batch API, and the Stage 1 exact-request cache. On this pilot, aspect selection raises Complete Recall@5 from 0.133 to 0.233, Recall@5 from 0.354 to 0.481, Hit@5 from 0.667 to 0.800, and MRR from 0.490 to 0.550. Because the sample contains only 30 multi-evidence questions, these values are exploratory and are not presented as full-validation results. Gap-filling retrieval and final answer generation are implemented in the separate post-milestone handoff.
